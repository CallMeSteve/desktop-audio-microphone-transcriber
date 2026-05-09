"""faster-whisper wrapper.

Loaded lazily so the UI can start before the model is downloaded.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import Config
from ..models import AudioChunk, TranscriptSegment


class WhisperTranscriber:
    def __init__(self, cfg: Optional[Config] = None) -> None:
        self.cfg = cfg or Config.from_env()
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        device = self.cfg.whisper_device
        compute = self.cfg.whisper_compute_type
        if device == "auto":
            try:
                import torch  # type: ignore

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        if compute == "auto":
            compute = "float16" if device == "cuda" else "int8"

        self._model = WhisperModel(
            self.cfg.whisper_model,
            device=device,
            compute_type=compute,
            download_root=str(self.cfg.data_dir / "whisper"),
        )
        return self._model

    def transcribe(self, chunk: AudioChunk) -> list[TranscriptSegment]:
        if chunk.pcm.size == 0:
            return []
        model = self._ensure_model()
        # faster-whisper accepts a 1-D float32 numpy array directly.
        audio = chunk.pcm.astype(np.float32, copy=False)
        segments_iter, _info = model.transcribe(
            audio,
            language=None,            # auto-detect
            vad_filter=True,
            word_timestamps=True,
            beam_size=1,
        )
        out: list[TranscriptSegment] = []
        for seg in segments_iter:
            words = [
                {"start": w.start, "end": w.end, "word": w.word, "prob": w.probability}
                for w in (seg.words or [])
            ]
            out.append(
                TranscriptSegment(
                    t_start=chunk.t_start + float(seg.start or 0.0),
                    t_end=chunk.t_start + float(seg.end or 0.0),
                    text=seg.text.strip(),
                    words=words,
                    stream=chunk.source,
                )
            )
        return out
