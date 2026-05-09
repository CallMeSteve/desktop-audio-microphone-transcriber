"""Microphone capture via sounddevice.

Produces ~chunk_seconds-long mono float32 ``AudioChunk``s on a queue. The chunker
emits a chunk whenever it accumulates ``chunk_seconds`` of audio OR observes a
trailing silence longer than ``silence_seconds`` (a cheap VAD substitute) so that
utterances aren't sliced mid-word.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Optional

import numpy as np

from ..models import AudioChunk, StreamSource


class MicCapture:
    def __init__(
        self,
        sample_rate: int = 16_000,
        chunk_seconds: float = 8.0,
        silence_seconds: float = 0.6,
        silence_rms: float = 0.005,
        device: Optional[int | str] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_seconds = chunk_seconds
        self.silence_seconds = silence_seconds
        self.silence_rms = silence_rms
        self.device = device
        self.out: "queue.Queue[AudioChunk]" = queue.Queue()
        self._stream = None
        self._stop = threading.Event()
        self._t0 = 0.0
        self._buf: list[np.ndarray] = []
        self._buf_samples = 0
        self._silence_samples = 0
        self._chunk_origin: Optional[float] = None

    def start(self) -> None:
        import sounddevice as sd  # local import keeps test envs lighter

        self._t0 = time.monotonic()
        self._stop.clear()
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device,
            blocksize=0,
            callback=self._on_audio,
        )
        self._stream.start()

    def stop(self) -> None:
        self._stop.set()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self._flush()

    # --- internals -----------------------------------------------------------

    def _on_audio(self, indata, frames, time_info, status) -> None:  # noqa: D401
        if self._stop.is_set():
            return
        block = indata[:, 0].copy()
        if self._chunk_origin is None:
            self._chunk_origin = time.monotonic() - self._t0
        self._buf.append(block)
        self._buf_samples += len(block)

        rms = float(np.sqrt(np.mean(block * block) + 1e-12))
        if rms < self.silence_rms:
            self._silence_samples += len(block)
        else:
            self._silence_samples = 0

        chunk_target = int(self.chunk_seconds * self.sample_rate)
        silence_target = int(self.silence_seconds * self.sample_rate)
        if self._buf_samples >= chunk_target or (
            self._silence_samples >= silence_target and self._buf_samples > silence_target * 2
        ):
            self._flush()

    def _flush(self) -> None:
        if not self._buf:
            return
        pcm = np.concatenate(self._buf).astype(np.float32, copy=False)
        t_start = self._chunk_origin or 0.0
        t_end = time.monotonic() - self._t0
        self.out.put(
            AudioChunk(
                source=StreamSource.MIC,
                pcm=pcm,
                sample_rate=self.sample_rate,
                t_start=t_start,
                t_end=t_end,
            )
        )
        self._buf.clear()
        self._buf_samples = 0
        self._silence_samples = 0
        self._chunk_origin = None
