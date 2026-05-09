"""AssemblyAI-based diarization.

We use AssemblyAI as a *diarization-only* provider: we already have a Whisper
transcript locally, so we discard AssemblyAI's transcription text and keep just
the per-utterance speaker IDs. The IDs are anonymous (``A``, ``B``, ...) and are
mapped to ``Speaker``s downstream by the speaker-memory layer.

If no API key is configured, ``diarize`` returns ``[]`` and the pipeline falls
back to one anonymous speaker per stream.
"""

from __future__ import annotations

import io
import logging
import time
from typing import Optional

import numpy as np
import requests
import soundfile as sf

from ..models import AudioChunk
from .base import DiarizationClient, SpeakerTurn

log = logging.getLogger(__name__)

_API = "https://api.assemblyai.com/v2"


class AssemblyAIDiarizer(DiarizationClient):
    def __init__(self, api_key: Optional[str], poll_interval: float = 1.5) -> None:
        self.api_key = api_key
        self.poll_interval = poll_interval

    def diarize(self, chunk: AudioChunk) -> list[SpeakerTurn]:
        if not self.api_key:
            return []
        try:
            audio_url = self._upload(chunk.pcm, chunk.sample_rate)
            transcript_id = self._submit(audio_url)
            utterances = self._poll(transcript_id)
        except Exception as e:  # pragma: no cover - network
            log.warning("AssemblyAI diarization failed: %s", e)
            return []

        turns: list[SpeakerTurn] = []
        for u in utterances or []:
            turns.append(
                SpeakerTurn(
                    t_start=chunk.t_start + (u.get("start", 0) / 1000.0),
                    t_end=chunk.t_start + (u.get("end", 0) / 1000.0),
                    anon_speaker_id=f"speaker_{u.get('speaker', '?')}",
                )
            )
        return turns

    # --- HTTP helpers --------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {"authorization": self.api_key or ""}

    def _upload(self, pcm: np.ndarray, sample_rate: int) -> str:
        buf = io.BytesIO()
        sf.write(buf, pcm, sample_rate, format="WAV", subtype="PCM_16")
        buf.seek(0)
        r = requests.post(f"{_API}/upload", headers=self._headers(), data=buf.read(), timeout=60)
        r.raise_for_status()
        return r.json()["upload_url"]

    def _submit(self, audio_url: str) -> str:
        body = {"audio_url": audio_url, "speaker_labels": True}
        r = requests.post(f"{_API}/transcript", headers=self._headers(), json=body, timeout=30)
        r.raise_for_status()
        return r.json()["id"]

    def _poll(self, transcript_id: str) -> list[dict]:
        url = f"{_API}/transcript/{transcript_id}"
        for _ in range(120):  # ~3 minutes max
            r = requests.get(url, headers=self._headers(), timeout=30)
            r.raise_for_status()
            data = r.json()
            status = data.get("status")
            if status == "completed":
                return data.get("utterances") or []
            if status == "error":
                raise RuntimeError(data.get("error", "diarization error"))
            time.sleep(self.poll_interval)
        raise TimeoutError("AssemblyAI diarization timed out")
