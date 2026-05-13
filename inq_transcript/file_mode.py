"""Transcribe a single audio/video file via parallel whisper-cli workers."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.text import Text

from .audio import extract_segments, list_segments, probe_duration_seconds
from .srt import Cue, dump_srt, dump_txt, parse_srt
from .whisper_env import (
    build_whisper_env,
    check_ffmpeg,
    probe_whisper,
    resolve_model,
    resolve_whisper_bin,
)

DEFAULT_SEGMENT_SECONDS = 30


@dataclass
class FileTranscribeOptions:
    input_path: Path
    output_path: Path | None = None
    output_format: str = "srt"  # srt | txt | both
    language: str = "auto"
    translate_to_english: bool = False
    accuracy: str = "balanced"  # fast | balanced | high
    segment_seconds: int = DEFAULT_SEGMENT_SECONDS
    workers: int | None = None
    threads_per_worker: int | None = None
    live_lines: int = 6
    keep_chunks: bool = False


def _decode_params(accuracy: str) -> tuple[str, str]:
    if accuracy == "high":
        return "5", "5"
    if accuracy == "fast":
        return "1", "1"
    return "3", "3"


def _plan_parallelism(workers: int | None, threads_per_worker: int | None) -> tuple[int, int]:
    cores = os.cpu_count() or 2
    if workers and threads_per_worker:
        return workers, threads_per_worker
    if workers:
        return workers, max(1, cores // workers)
    if threads_per_worker:
        return max(1, cores // threads_per_worker), threads_per_worker
    # Default: 2 workers x half the cores. Good balance on a 12-thread laptop.
    if cores >= 8:
        w = 2
    elif cores >= 4:
        w = 2
    else:
        w = 1
    t = max(1, cores // w)
    return w, t


def _transcribe_chunk(
    chunk: Path,
    whisper_bin: Path,
    model_path: Path,
    env: dict[str, str],
    language: str,
    translate: bool,
    best_of: str,
    beam_size: str,
    threads: int,
) -> list[Cue]:
    out_base = chunk.with_suffix("")
    cmd = [
        str(whisper_bin),
        "-m", str(model_path),
        "-l", language,
        "-bo", best_of,
        "-bs", beam_size,
        "-t", str(threads),
        "-osrt",
        "-of", str(out_base),
        "-np",
        "-f", str(chunk),
    ]
    if translate:
        cmd.append("-tr")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"whisper-cli failed on {chunk.name}: {proc.stderr.strip()[:500]}"
        )
    srt_path = out_base.with_suffix(".srt")
    if not srt_path.exists():
        return []
    return parse_srt(srt_path.read_text(encoding="utf-8"))


def transcribe_file(opts: FileTranscribeOptions, console: Console | None = None) -> Path:
    console = console or Console()

    if not opts.input_path.exists():
        raise FileNotFoundError(opts.input_path)

    check_ffmpeg()
    whisper_bin = resolve_whisper_bin()
    env = build_whisper_env(whisper_bin)
    probe_whisper(whisper_bin, env)
    model_path = resolve_model(None if opts.language == "auto" else opts.language)

    duration = probe_duration_seconds(opts.input_path)
    best_of, beam_size = _decode_params(opts.accuracy)
    workers, threads_per_worker = _plan_parallelism(opts.workers, opts.threads_per_worker)

    output_path = opts.output_path or opts.input_path.with_suffix(".srt")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    console.print(
        f"[bold cyan]inq-transcript[/] file mode\n"
        f"  input:    [white]{opts.input_path}[/]\n"
        f"  duration: [white]{_fmt_duration(duration)}[/]\n"
        f"  model:    [white]{model_path.name}[/]\n"
        f"  language: [white]{opts.language}[/]"
        f"{' (translate to en)' if opts.translate_to_english else ''}\n"
        f"  accuracy: [white]{opts.accuracy}[/] (best_of={best_of}, beam={beam_size})\n"
        f"  workers:  [white]{workers}[/] x {threads_per_worker} threads\n"
        f"  chunk:    [white]{opts.segment_seconds}s[/]\n"
        f"  output:   [white]{output_path}[/]"
    )

    with tempfile.TemporaryDirectory(prefix="inq_transcript_") as tmpdir:
        tmp = Path(tmpdir)
        chunks_dir = tmp / "chunks"

        with console.status("[cyan]Decoding + segmenting with ffmpeg...", spinner="dots"):
            extract_segments(opts.input_path, chunks_dir, opts.segment_seconds)
        chunks = list_segments(chunks_dir)
        if not chunks:
            raise RuntimeError("No audio chunks produced (input may have no audio).")

        results: dict[int, list[Cue]] = {}
        live_buffer: deque[str] = deque(maxlen=opts.live_lines)
        start_time = time.time()

        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]Transcribing"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("•"),
            TextColumn("ETA"),
            TimeRemainingColumn(),
            TextColumn("•"),
            TextColumn("[green]{task.fields[rate]}"),
            console=console,
            transient=False,
        )
        task_id = progress.add_task("transcribe", total=len(chunks), rate="--")

        def render() -> Group:
            body = Text("\n".join(live_buffer) if live_buffer else "(waiting for first chunk...)")
            return Group(progress, Panel(body, title="latest transcript", border_style="blue"))

        with Live(render(), console=console, refresh_per_second=8) as live:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_idx = {}
                for idx, chunk in enumerate(chunks):
                    fut = pool.submit(
                        _transcribe_chunk,
                        chunk,
                        whisper_bin,
                        model_path,
                        env,
                        opts.language,
                        opts.translate_to_english,
                        best_of,
                        beam_size,
                        threads_per_worker,
                    )
                    future_to_idx[fut] = idx

                done = 0
                for fut in as_completed(future_to_idx):
                    idx = future_to_idx[fut]
                    cues = fut.result()
                    results[idx] = cues
                    done += 1
                    elapsed = time.time() - start_time
                    audio_done = sum(_chunk_duration(chunks[i], opts.segment_seconds) for i in results)
                    rate = audio_done / elapsed if elapsed > 0 else 0.0
                    progress.update(task_id, advance=1, rate=f"{rate:.1f}x realtime")
                    for cue in cues[-2:]:
                        offset = idx * opts.segment_seconds
                        stamp = _fmt_duration(cue.start + offset)
                        live_buffer.append(f"[{stamp}] {cue.text}")
                    live.update(render())

        ordered_cues: list[Cue] = []
        for idx in sorted(results):
            offset = idx * opts.segment_seconds
            for cue in results[idx]:
                ordered_cues.append(cue.shifted(offset))

        _write_output(ordered_cues, output_path, opts.output_format)

    total = time.time() - start_time
    console.print(
        f"\n[bold green]Done[/] in {_fmt_duration(total)} "
        f"({duration / total:.1f}x realtime), wrote {len(ordered_cues)} cues to {output_path}"
    )
    return output_path


def _chunk_duration(chunk: Path, default_seconds: int) -> float:
    try:
        size = chunk.stat().st_size
        # 16kHz mono 16-bit PCM = 32000 bytes/sec; subtract 44-byte wav header.
        return max(0.0, (size - 44) / 32000.0)
    except OSError:
        return float(default_seconds)


def _fmt_duration(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"


def _write_output(cues: list[Cue], output_path: Path, fmt: str) -> None:
    if fmt == "srt":
        output_path.write_text(dump_srt(cues), encoding="utf-8")
    elif fmt == "txt":
        output_path.write_text(dump_txt(cues), encoding="utf-8")
    elif fmt == "both":
        srt_path = output_path.with_suffix(".srt")
        txt_path = output_path.with_suffix(".txt")
        srt_path.write_text(dump_srt(cues), encoding="utf-8")
        txt_path.write_text(dump_txt(cues), encoding="utf-8")
    else:
        raise ValueError(f"unknown output format: {fmt}")
