"""SRT parsing + offset utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass

TS_RE = re.compile(
    r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)"
)


@dataclass
class Cue:
    start: float
    end: float
    text: str

    def shifted(self, offset: float) -> "Cue":
        return Cue(self.start + offset, self.end + offset, self.text)


def _hms_ms_to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _fmt_srt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms == 1000:
        ms = 0
        s += 1
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def parse_srt(text: str) -> list[Cue]:
    cues: list[Cue] = []
    blocks = re.split(r"\n\s*\n", text.strip())
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        ts_line = lines[1] if lines[0].strip().isdigit() and len(lines) > 1 else lines[0]
        body_lines = lines[2:] if lines[0].strip().isdigit() and len(lines) > 1 else lines[1:]
        m = TS_RE.search(ts_line)
        if not m:
            continue
        start = _hms_ms_to_seconds(*m.group(1, 2, 3, 4))
        end = _hms_ms_to_seconds(*m.group(5, 6, 7, 8))
        text_body = " ".join(line.strip() for line in body_lines).strip()
        if not text_body or text_body == "[BLANK_AUDIO]":
            continue
        cues.append(Cue(start, end, text_body))
    return cues


def dump_srt(cues: list[Cue]) -> str:
    out: list[str] = []
    for i, cue in enumerate(cues, start=1):
        out.append(str(i))
        out.append(f"{_fmt_srt_time(cue.start)} --> {_fmt_srt_time(cue.end)}")
        out.append(cue.text)
        out.append("")
    return "\n".join(out)


def dump_txt(cues: list[Cue]) -> str:
    return "\n".join(cue.text for cue in cues) + ("\n" if cues else "")
