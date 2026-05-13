"""inq-transcript CLI.

Usage:
    transcript file <input> [-o OUTPUT] [--format srt|txt|both] [--language LANG]
                            [--translate] [--accuracy fast|balanced|high]
                            [--chunk-seconds N] [--workers N] [--threads N]
    transcript live [--language-mode auto|single|multi-pass]
                    [--language LANG] [--languages CSV]
                    [--translation-mode original|english]
                    [--accuracy-mode fast|balanced|high]
                    [--source PULSE_SOURCE] [--no-tail]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console


def _add_file_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("file", help="Transcribe an audio or video file")
    p.add_argument("input", type=Path, help="Path to audio/video file")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="Output path (default: <input>.srt)")
    p.add_argument("--format", choices=["srt", "txt", "both"], default="srt",
                   help="Output format (default: srt)")
    p.add_argument("--language", default="auto",
                   help="Language code or 'auto' (default: auto)")
    p.add_argument("--translate", action="store_true",
                   help="Translate output to English")
    p.add_argument("--accuracy", choices=["fast", "balanced", "high"],
                   default="balanced",
                   help="Decoding accuracy / speed tradeoff (default: balanced)")
    p.add_argument("--chunk-seconds", type=int, default=30,
                   help="Audio chunk length in seconds (default: 30)")
    p.add_argument("--workers", type=int, default=None,
                   help="Parallel whisper-cli workers (default: auto)")
    p.add_argument("--threads", type=int, default=None,
                   help="Threads per worker (default: auto)")
    p.add_argument("--live-lines", type=int, default=6,
                   help="Lines shown in the live tail panel (default: 6)")


def _add_live_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("live", help="Live desktop audio transcription (PulseAudio)")
    p.add_argument("--language-mode", choices=["auto", "single", "multi-pass"],
                   default="auto", help="Language selection strategy (default: auto)")
    p.add_argument("--language", default="en",
                   help="Language code for single mode (default: en)")
    p.add_argument("--languages", default="en,pt",
                   help="Comma-separated languages for multi-pass (default: en,pt)")
    p.add_argument("--translation-mode", choices=["original", "english"],
                   default="original",
                   help="Keep original language text or translate to English")
    p.add_argument("--accuracy-mode", choices=["fast", "balanced", "high"],
                   default="balanced",
                   help="Decoding accuracy / speed tradeoff (default: balanced)")
    p.add_argument("--source", default="asr_sink.monitor",
                   help="PulseAudio source (default: asr_sink.monitor)")
    p.add_argument("--no-tail", action="store_true",
                   help="Do not print transcribed lines to stdout")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="transcript",
        description="Convert audio or video files to transcripts via whisper.cpp.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_file_parser(sub)
    _add_live_parser(sub)
    args = parser.parse_args(argv)

    if args.command == "file":
        from .file_mode import FileTranscribeOptions, transcribe_file

        opts = FileTranscribeOptions(
            input_path=args.input,
            output_path=args.output,
            output_format=args.format,
            language=args.language,
            translate_to_english=args.translate,
            accuracy=args.accuracy,
            segment_seconds=args.chunk_seconds,
            workers=args.workers,
            threads_per_worker=args.threads,
            live_lines=args.live_lines,
        )
        try:
            transcribe_file(opts, console=Console())
        except (RuntimeError, FileNotFoundError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.command == "live":
        from .live_mode import LiveOptions, run_live

        opts = LiveOptions(
            language_mode=args.language_mode,
            language=args.language,
            languages=args.languages,
            translation_mode=args.translation_mode,
            accuracy_mode=args.accuracy_mode,
            source=args.source,
            tail=not args.no_tail,
        )
        try:
            run_live(opts)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
