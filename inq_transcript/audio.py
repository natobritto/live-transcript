"""ffmpeg/ffprobe helpers."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def probe_duration_seconds(path: Path) -> float:
    if shutil.which("ffprobe") is None:
        raise RuntimeError("ffprobe not found in PATH (install ffmpeg).")
    proc = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {proc.stderr.strip()}")
    info = json.loads(proc.stdout)
    if "format" in info and "duration" in info["format"]:
        return float(info["format"]["duration"])
    for stream in info.get("streams", []):
        if "duration" in stream:
            return float(stream["duration"])
    raise RuntimeError(f"Could not determine duration of {path}")


def extract_segments(
    input_path: Path,
    out_dir: Path,
    segment_seconds: int,
    sample_rate: int = 16000,
) -> None:
    """Decode input to 16kHz mono PCM and split into fixed-length wav segments."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / "chunk_%06d.wav"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-loglevel", "error",
        "-i", str(input_path),
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        "-f", "segment",
        "-segment_time", str(segment_seconds),
        "-reset_timestamps", "1",
        str(pattern),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg segmentation failed: {proc.stderr.strip()}")


def list_segments(out_dir: Path) -> list[Path]:
    segments = sorted(out_dir.glob("chunk_*.wav"))
    return [s for s in segments if s.stat().st_size > 44]
