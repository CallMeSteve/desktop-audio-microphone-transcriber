"""WASAPI loopback capture (Windows only).

Uses the ``soundcard`` package, which exposes the default speaker as a
"microphone with loopback" on Windows. The audio captured is exactly what the
system is playing out — i.e. YouTube, Spotify, Zoom remote-participant audio.

Outputs ``AudioChunk(source=LOOPBACK, ...)`` onto a queue with the same chunking
semantics as ``MicCapture``.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from typing import Optional

import numpy as np

from ..models import AudioChunk, StreamSource


class LoopbackUnavailable(RuntimeError):
    pass


class LoopbackCapture:
    def __init__(
        self,
        sample_rate: int = 16_000,
        chunk_seconds: float = 8.0,
        silence_seconds: float = 0.6,
        silence_rms: float = 0.003,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_seconds = chunk_seconds
        self.silence_seconds = silence_seconds
        self.silence_rms = silence_rms
        self.out: "queue.Queue[AudioChunk]" = queue.Queue()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = 0.0

    def start(self) -> None:
        if sys.platform != "win32":
            raise LoopbackUnavailable("WASAPI loopback is only supported on Windows.")
        try:
            import soundcard  # noqa: F401
        except Exception as e:  # pragma: no cover
            raise LoopbackUnavailable(f"soundcard import failed: {e}") from e

        self._t0 = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="loopback", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    # --- internals -----------------------------------------------------------

    def _run(self) -> None:
        import soundcard as sc

        speaker = sc.default_speaker()
        loopback = sc.get_microphone(id=str(speaker.name), include_loopback=True)
        block_frames = int(self.sample_rate * 0.1)  # 100 ms reads
        chunk_target = int(self.chunk_seconds * self.sample_rate)
        silence_target = int(self.silence_seconds * self.sample_rate)
        buf: list[np.ndarray] = []
        buf_samples = 0
        silence_samples = 0
        chunk_origin: Optional[float] = None

        with loopback.recorder(samplerate=self.sample_rate, channels=1) as rec:
            while not self._stop.is_set():
                data = rec.record(numframes=block_frames)
                if data.ndim > 1:
                    data = data.mean(axis=1)
                data = data.astype(np.float32, copy=False)
                if chunk_origin is None:
                    chunk_origin = time.monotonic() - self._t0
                buf.append(data)
                buf_samples += len(data)

                rms = float(np.sqrt(np.mean(data * data) + 1e-12))
                if rms < self.silence_rms:
                    silence_samples += len(data)
                else:
                    silence_samples = 0

                if buf_samples >= chunk_target or (
                    silence_samples >= silence_target and buf_samples > silence_target * 2
                ):
                    pcm = np.concatenate(buf)
                    self.out.put(
                        AudioChunk(
                            source=StreamSource.LOOPBACK,
                            pcm=pcm,
                            sample_rate=self.sample_rate,
                            t_start=chunk_origin,
                            t_end=time.monotonic() - self._t0,
                        )
                    )
                    buf.clear()
                    buf_samples = 0
                    silence_samples = 0
                    chunk_origin = None
