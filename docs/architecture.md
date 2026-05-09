# Architecture

## Goals

- Live transcription of everything the computer hears.
- Reliable separation of *in-person* speech from *media playback / calls*.
- Speaker labels that improve over time as the user corrects them.
- Graceful fallback when automatic attribution fails: ask the user, or guess with an
  LLM that has access to the user's prior corrections.

## Pipeline

The app runs an event loop with three concurrent producers feeding one consumer:

| Producer | Output | Notes |
| --- | --- | --- |
| `capture.mic.MicCapture` | `AudioChunk(source=MIC, pcm, t0, t1)` | sounddevice, 16 kHz mono |
| `capture.loopback.LoopbackCapture` | `AudioChunk(source=LOOPBACK, ...)` | `soundcard` WASAPI loopback on the default speaker |
| `attribution.window.WindowProbe` | `WindowSnapshot(t, app, title, url?)` | sampled at ~2 Hz |

A `pipeline.Pipeline` consumes these:

1. Buffers audio per source until a VAD-friendly boundary (silence, ~5–15 s).
2. Sends the buffered audio through `transcription.whisper_local.WhisperTranscriber`
   to get word-level segments.
3. Sends a parallel copy through `diarization.Client.diarize()` (cloud) to get
   speaker turns. Speaker turns are aligned with Whisper segments by timestamp.
4. Each resulting `Utterance` is enriched by `attribution`:
   - **Source**: trivially `MIC` or `LOOPBACK` from the capture stream of origin.
     LOOPBACK chunks are further tagged with the active window/tab snapshot whose
     time interval overlaps. A YouTube tab → `Source(kind=VIDEO, app="Chrome",
     url=..., title=...)`.
   - **Speaker**: the diarizer returns anonymous IDs (`speaker_0`, `speaker_1`).
     We resolve them to a *named* `Speaker` via:
     1. `memory.SpeakerStore.lookup_by_voiceprint(...)` — exact prior match.
     2. If unknown and the source is a video/call, the speaker name is often
        derivable from the source metadata (e.g. video title, call participant
        list); attempt that next.
     3. If still unknown, queue an `AttributionTask` for the agentic fallback,
        which prompts Claude with the recent transcript + user memory and asks
        for the most likely speaker. Confidence below a threshold → leave
        unlabeled and surface in the UI for manual tagging.
5. Emits `Utterance` to the UI and persists to the local sqlite store.

## Modules

### `capture/`
- `mic.py` — pulls mic frames from `sounddevice` into an `asyncio.Queue`.
- `loopback.py` — `soundcard.get_microphone(..., include_loopback=True)`. Captures
  whatever is being played out of the default speaker. Windows-only.

### `transcription/whisper_local.py`
- Wraps `faster-whisper`. Uses CUDA if available, CPU int8 otherwise.
- Returns `[TranscriptSegment(start, end, text, words=[...])]`.

### `diarization/`
- `base.py` — `DiarizationClient` ABC.
- `assemblyai_client.py` — default impl. Uploads audio, requests `speaker_labels=True`,
  reads back utterance-level speaker IDs. We discard their transcript and align
  speakers onto Whisper's segments by overlap of `[start, end]`.
- Adding a different provider (Deepgram, pyannote-hosted) is one new file.

### `attribution/`
- `source.py` — folds `AudioChunk.source` + recent `WindowSnapshot`s into a
  `Source` value: `MIC_PERSON`, `VIDEO`, `CALL`, `MUSIC`, `OTHER`.
- `window.py` — Win32 + UIAutomation: foreground window, process name, window title.
  For Chrome/Edge/Firefox it walks the UIA tree to read the active tab URL/title.
- `agentic.py` — last-resort speaker naming via Claude. Inputs: utterance text,
  surrounding transcript, source metadata, speaker memory summary. Output: best
  guess + confidence + reasoning. The user can accept (which writes to memory)
  or reject.

### `memory/speakers.py`
- SQLite at `%APPDATA%/desktop-audio-microphone-transcriber/speakers.db`.
- Tables:
  - `speaker(id, display_name, notes)`
  - `voiceprint(speaker_id, embedding_blob, source)` — optional, for future
    pyannote-embedding-based matching.
  - `alias(speaker_id, anon_id, session_id)` — links a session's `speaker_0` →
    a stable `Speaker`.

### `ui/main_window.py`
- PySide6. Three panes:
  1. **Live transcript** — utterance feed with speaker chip + source chip.
     Click a chip → rename / relabel; the change is written to memory and
     applied retroactively to ambiguous past utterances in this session.
  2. **Speakers** — list of known speakers with utterance counts.
  3. **Sources** — group by source (which video, which call, in-person).

## Failure modes & fallbacks

| Failure | Fallback |
| --- | --- |
| No `ANTHROPIC_API_KEY` | Agentic naming disabled; unknown speakers stay anonymous and prompt the user in the UI. |
| No `ASSEMBLYAI_API_KEY` | Diarization disabled; all utterances on a stream merge into one anonymous speaker per source. |
| Loopback unavailable (non-Windows / no permission) | App still runs mic-only. Source detection degrades to `MIC_PERSON` for everything. |
| Whisper download fails | UI shows a setup error and offers to retry / pick a smaller model. |

## Out of scope for v0.1

- Multi-mic / array beamforming.
- Realtime (sub-second) transcription. We aim for ~5–15 s latency with VAD chunks.
- Mobile / non-Windows platforms.
