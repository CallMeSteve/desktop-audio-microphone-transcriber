"""End-to-end orchestration: capture → transcribe → diarize → attribute → emit.

The pipeline runs a single worker thread that pulls ``AudioChunk``s from the mic
and (optional) loopback queues, processes each chunk, and pushes ``Utterance``s
onto a sink callback supplied by the UI.

Design notes:
* Mic and loopback chunks are processed independently so source attribution is
  trivially correct (mic chunks are MIC; loopback chunks are LOOPBACK).
* Whisper runs on every chunk. Cloud diarization runs only if a key is set.
* When diarization is unavailable, every utterance from a chunk is assigned to
  ``speaker_0`` (one anonymous speaker per stream).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from typing import Callable, Optional

from .attribution.agentic import AgenticAttributor
from .attribution.source import resolve_source
from .attribution.window import WindowProbe
from .capture.loopback import LoopbackCapture, LoopbackUnavailable
from .capture.mic import MicCapture
from .config import Config
from .diarization import AssemblyAIDiarizer, DiarizationClient
from .memory import SpeakerStore
from .models import (
    AudioChunk,
    Source,
    SourceKind,
    Speaker,
    StreamSource,
    TranscriptSegment,
    Utterance,
)
from .transcription.whisper_local import WhisperTranscriber

log = logging.getLogger(__name__)

UtteranceSink = Callable[[Utterance], None]


class Pipeline:
    def __init__(
        self,
        sink: UtteranceSink,
        cfg: Optional[Config] = None,
        diarizer: Optional[DiarizationClient] = None,
        enable_loopback: bool = True,
        enable_window_probe: bool = True,
    ) -> None:
        self.cfg = cfg or Config.from_env()
        self.sink = sink
        self.session_id = uuid.uuid4().hex

        self.mic = MicCapture(sample_rate=self.cfg.sample_rate)
        self.loopback: Optional[LoopbackCapture] = (
            LoopbackCapture(sample_rate=self.cfg.sample_rate) if enable_loopback else None
        )
        self.window = WindowProbe() if enable_window_probe else None

        self.transcriber = WhisperTranscriber(self.cfg)
        self.diarizer = diarizer or AssemblyAIDiarizer(self.cfg.assemblyai_api_key)
        self.attributor = AgenticAttributor(
            self.cfg.anthropic_api_key, model=self.cfg.anthropic_model
        )
        self.speakers = SpeakerStore(self.cfg.data_dir / "speakers.db")

        self._stop = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._recent: list[Utterance] = []

    # --- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        self.mic.start()
        if self.loopback is not None:
            try:
                self.loopback.start()
            except LoopbackUnavailable as e:
                log.info("loopback disabled: %s", e)
                self.loopback = None
        if self.window is not None:
            self.window.start()
        self._stop.clear()
        self._worker = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop.set()
        self.mic.stop()
        if self.loopback is not None:
            self.loopback.stop()
        if self.window is not None:
            self.window.stop()
        if self._worker is not None:
            self._worker.join(timeout=5.0)
            self._worker = None

    # --- worker --------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            chunk = self._next_chunk()
            if chunk is None:
                continue
            try:
                self._process(chunk)
            except Exception:
                log.exception("pipeline failed on chunk t=[%.2f, %.2f]", chunk.t_start, chunk.t_end)

    def _next_chunk(self) -> Optional[AudioChunk]:
        # Round-robin across streams without busy-spinning.
        for q in self._queues():
            try:
                return q.get(timeout=0.1)
            except queue.Empty:
                continue
        return None

    def _queues(self):
        yield self.mic.out
        if self.loopback is not None:
            yield self.loopback.out

    def _process(self, chunk: AudioChunk) -> None:
        segments = self.transcriber.transcribe(chunk)
        if not segments:
            return

        turns = self.diarizer.diarize(chunk) if self.diarizer else []
        seg_to_anon = self.diarizer.assign(segments, turns) if turns else {}

        window = self.window.recent(chunk.t_start, chunk.t_end) if self.window else None
        source = resolve_source(chunk.source, window)

        for i, seg in enumerate(segments):
            anon_id = seg_to_anon.get(i, "speaker_0")
            speaker = self.speakers.resolve(self.session_id, anon_id)
            utt = Utterance(
                t_start=seg.t_start,
                t_end=seg.t_end,
                text=seg.text,
                speaker=speaker,
                source=source,
                stream=chunk.source,
                needs_user_label=speaker.display_name is None and source.kind == SourceKind.MIC_PERSON,
            )
            utt = self._maybe_agentic_attribute(utt, source)
            self._recent.append(utt)
            if len(self._recent) > 200:
                self._recent = self._recent[-200:]
            self.sink(utt)

    def _maybe_agentic_attribute(self, utt: Utterance, source: Source) -> Utterance:
        # Only invoke the LLM when the speaker is unnamed AND the source is the
        # kind where guessing has signal (in-person, calls, certain videos).
        if utt.speaker.display_name is not None:
            return utt
        if not self.cfg.anthropic_api_key:
            return utt
        if source.kind not in (SourceKind.MIC_PERSON, SourceKind.CALL):
            return utt

        guess = self.attributor.guess_speaker(
            utt,
            self._recent,
            self.speakers.known_named(),
            source,
        )
        if guess.name and guess.confidence >= 0.75:
            self.speakers.rename(utt.speaker.id, guess.name, notes=f"agentic: {guess.reasoning}")
            utt.speaker = Speaker(
                id=utt.speaker.id, display_name=guess.name, confidence=guess.confidence
            )
            utt.needs_user_label = False
        return utt
