"""Resolve whisper.cpp binary, model file, and runtime env."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
MODELS_DIR = PROJECT_DIR / "models"

ENGLISH_MODEL = "ggml-base.en.bin"
MULTILINGUAL_MODEL = "ggml-base.bin"


def resolve_whisper_bin() -> Path:
    env_bin = os.getenv("WHISPER_BIN")
    candidates: list[Path] = []
    if env_bin:
        candidates.append(Path(env_bin).expanduser())
    candidates.extend(
        [
            PROJECT_DIR / "whisper.cpp" / "build" / "bin" / "whisper-cli",
            Path.home() / "whisper.cpp" / "build" / "bin" / "whisper-cli",
        ]
    )
    for candidate in candidates:
        if candidate.exists() and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError(
        "whisper-cli not found. Set WHISPER_BIN or build whisper.cpp under transcript/whisper.cpp."
    )


def build_whisper_env(whisper_bin: Path) -> dict[str, str]:
    env = os.environ.copy()
    build_dir = whisper_bin.parent.parent
    lib_dirs: list[str] = []
    for lib_dir in [build_dir / "src", build_dir / "ggml" / "src"]:
        if lib_dir.exists():
            lib_dirs.append(str(lib_dir))
    if lib_dirs:
        current = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([current] if current else []))
    return env


def resolve_model(language: str | None = None) -> Path:
    MODELS_DIR.mkdir(exist_ok=True)
    env_model = os.getenv("WHISPER_MODEL")
    if env_model:
        src = Path(env_model).expanduser()
        if not src.exists():
            raise RuntimeError(f"WHISPER_MODEL does not exist: {src}")
        return src

    want_multilingual = language is not None and language.lower() not in {"en", "english"}
    model_name = MULTILINGUAL_MODEL if want_multilingual else ENGLISH_MODEL
    target = MODELS_DIR / model_name
    if target.exists():
        return target

    # Fall back to either model that exists.
    for fallback in (MULTILINGUAL_MODEL, ENGLISH_MODEL):
        candidate = MODELS_DIR / fallback
        if candidate.exists():
            return candidate

    # Try copying from the whisper.cpp models dir.
    for fallback in (model_name, MULTILINGUAL_MODEL, ENGLISH_MODEL):
        candidate = PROJECT_DIR / "whisper.cpp" / "models" / fallback
        if candidate.exists():
            shutil.copy2(candidate, MODELS_DIR / fallback)
            return MODELS_DIR / fallback

    raise RuntimeError(
        f"No whisper model found in {MODELS_DIR}. "
        f"Download with: cd whisper.cpp && ./models/download-ggml-model.sh base.en"
    )


def check_ffmpeg() -> str:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH.")
    return "ffmpeg"


def probe_whisper(whisper_bin: Path, env: dict[str, str]) -> None:
    proc = subprocess.run(
        [str(whisper_bin), "-h"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "whisper-cli could not start. Check shared libraries (LD_LIBRARY_PATH)."
        )
