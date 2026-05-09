# Desktop Audio Microphone Transcriber

A Windows 11 desktop app that listens to both the **microphone** and the **system audio**
(WASAPI loopback), transcribes everything with local Whisper, and attaches two kinds of
attribution to each utterance:

1. **Speaker attribution** — who is speaking, via cloud diarization plus a learned
   speaker-memory store and an LLM fallback.
2. **Source attribution** — whether the audio came from an in-person speaker on the mic,
   or from a video / call / browser tab on the system. Detected via the audio stream of
   origin (mic vs loopback) and the active window / browser tab at the time the segment
   was captured.

When automatic attribution is uncertain, the user can label a speaker once in the UI and
the system remembers it for future sessions.

## Status

v0.1 scaffold. The mic → live-transcript path is functional; loopback capture, cloud
diarization, source attribution, agentic fallback, speaker memory, and the polished UI
are interfaces with working stubs that need provider keys / Windows-native testing to
fully exercise.

## Architecture

See [`docs/architecture.md`](docs/architecture.md) for the full design.

```
mic ─┐                          ┌─► local Whisper ─► segments ─┐
     ├─► dual-stream capturer ──┤                              ├─► attribution ─► UI / store
loopback ┘                      └─► cloud diarization ─► spk ──┘    ▲
                                                                    │
                                       active-window probe ─────────┤
                                       speaker memory ──────────────┤
                                       Claude agentic fallback ─────┘
```

## Layout

```
src/transcriber/
  capture/         # mic + WASAPI loopback streams
  transcription/   # faster-whisper wrapper
  diarization/     # cloud diarization client (AssemblyAI default)
  attribution/     # source (mic vs loopback), active window, agentic fallback
  memory/          # speaker memory (sqlite)
  ui/              # PySide6 UI
  pipeline.py      # orchestration
  models.py        # shared dataclasses
  config.py        # settings / env loading
```

## Running

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env   # then fill in keys
python -m transcriber
```

The first launch will download the chosen Whisper model into `./models/`.

## Privacy notes

- Mic + loopback audio is processed locally for transcription.
- Audio is uploaded to the configured cloud diarization provider only if a key is set.
- The agentic speaker-naming fallback sends transcript text (not audio) to Claude.
- Nothing leaves the machine until you opt in by setting an API key.
