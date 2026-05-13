# inq-transcript

Convert audio or video files to transcripts via `whisper.cpp`, with a Rich
terminal UI that shows progress, ETA, throughput, and the latest transcribed
lines as they come in. Includes a `live` subcommand that streams desktop audio
through whisper in near real time.

## Install

The package depends only on `rich` and the `whisper.cpp` build under
`transcript/whisper.cpp`. From the project root:

```bash
pip install -e ./transcript
```

System requirements:

- `ffmpeg` and `ffprobe` in PATH
- `transcript/whisper.cpp` built (binary at `whisper.cpp/build/bin/whisper-cli`)
- A whisper model in `transcript/models/` (`ggml-base.en.bin` for English,
  `ggml-base.bin` for multilingual)

Build whisper.cpp once:

```bash
cd transcript/whisper.cpp
cmake -S . -B build
cmake --build build -j
./models/download-ggml-model.sh base.en
./models/download-ggml-model.sh base    # only for multilingual
```

## File mode

```bash
transcript file path/to/video.mp4
transcript file recording.wav -o out.srt --format srt
transcript file talk.mp4 --language pt --accuracy high --format both
transcript file lecture.mp4 --translate --workers 3 --threads 4
```

What you get on a CPU-only machine with 12 threads: roughly 10x realtime on
`--accuracy fast`, 4-6x on `balanced`, and 1.5-3x on `high`, depending on the
model and language.

How it works:

1. `ffprobe` reads the duration.
2. `ffmpeg` decodes to 16kHz mono PCM and splits into fixed-length wav chunks
   (default 30s) in a temp directory.
3. A `ThreadPoolExecutor` runs N parallel `whisper-cli` workers, each writing
   SRT for its chunk.
4. As each chunk finishes, the latest cues are appended to the live tail panel
   and the progress bar updates with elapsed time, ETA, and throughput
   relative to audio duration.
5. When all chunks complete, the SRT cues are sorted by chunk index, shifted
   by their chunk offset, and written to the output file.

Output formats: `srt` (default), `txt`, `both`.

Tuning knobs:

| Flag             | Default     | Notes |
|------------------|-------------|-------|
| `--accuracy`     | `balanced`  | `fast` (bo=bs=1), `balanced` (3), `high` (5) |
| `--chunk-seconds`| `30`        | Smaller = finer-grained progress + more parallelism, but more whisper startup cost |
| `--workers`      | auto (2)    | Parallel whisper processes |
| `--threads`      | auto        | Threads per whisper process (cores / workers) |
| `--language`     | `auto`      | `auto`, `en`, `pt`, etc. |
| `--translate`    | off         | Translate output to English |

The default parallelism (2 workers x ~half cores each) is tuned for a 12-thread
laptop CPU. Bump `--workers` if you have more cores.

## Live mode

Streams desktop audio (PulseAudio / PipeWire) through whisper as it plays. This
preserves the original `live_transcript.py` behavior, just routed through the
package CLI.

```bash
transcript live                                     # auto language detect (EN/PT)
transcript live --language-mode single --language en
transcript live --language-mode multi-pass --languages en,pt
transcript live --translation-mode english          # translate to English
transcript live --accuracy-mode high                # slower, higher quality
transcript live --no-tail                           # do not echo lines to stdout
```

Prerequisites for live mode (one-time PulseAudio setup):

```bash
pactl load-module module-null-sink sink_name=asr_sink
pactl set-default-sink asr_sink
# Forward to headset/speakers so you still hear audio:
pactl load-module module-loopback source=asr_sink.monitor sink=<your_sink>
```

Live mode writes:

- `transcript_live.txt` (cumulative transcript with absolute timestamps)
- `asr_consumer.log` (operational logs)
- `chunks/run_<epoch>/` (transient wav chunks; auto-pruned)

Stop with Ctrl+C.

The original `live_transcript.py` script is preserved at the project root and
still works standalone for users who prefer it.

## Environment overrides

- `WHISPER_BIN` — path to a custom `whisper-cli` binary
- `WHISPER_MODEL` — path to a custom `.bin` model file
- `ASR_ALLOW_ENGLISH_FALLBACK=1` — fall back to English-only model when
  multilingual mode is requested but no multilingual model is available
- `ASR_AUTO_DOWNLOAD_MODEL=0` — disable auto-download of the multilingual
  model during live mode

## Layout

```
transcript/
  pyproject.toml
  inq_transcript/
    __init__.py
    cli.py            # argparse entrypoint
    file_mode.py      # file transcription + Rich UI
    live_mode.py      # desktop audio streaming
    audio.py          # ffmpeg / ffprobe helpers
    srt.py            # SRT parsing + cue manipulation
    whisper_env.py    # whisper.cpp binary / model / LD_LIBRARY_PATH
  live_transcript.py  # legacy standalone script (preserved)
  models/             # whisper model files
  whisper.cpp/        # built whisper.cpp source tree
  sample.mp4          # reference test input
```
