"""Diarization provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..models import AudioChunk, TranscriptSegment


@dataclass
class SpeakerTurn:
    t_start: float
    t_end: float
    anon_speaker_id: str   # e.g. "speaker_0"


class DiarizationClient(ABC):
    @abstractmethod
    def diarize(self, chunk: AudioChunk) -> list[SpeakerTurn]:
        """Return speaker turns for the given audio chunk, or [] on failure."""

    def assign(
        self, segments: list[TranscriptSegment], turns: list[SpeakerTurn]
    ) -> dict[int, str]:
        """Map each Whisper segment index to its best-matching anonymous speaker id.

        Pure overlap-based alignment. Segments with no overlap fall back to the
        nearest turn by midpoint.
        """
        out: dict[int, str] = {}
        if not turns:
            return out
        for i, seg in enumerate(segments):
            best_id = turns[0].anon_speaker_id
            best_overlap = 0.0
            for t in turns:
                overlap = max(0.0, min(seg.t_end, t.t_end) - max(seg.t_start, t.t_start))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_id = t.anon_speaker_id
            if best_overlap == 0.0:
                seg_mid = 0.5 * (seg.t_start + seg.t_end)
                best_id = min(
                    turns,
                    key=lambda t: abs(0.5 * (t.t_start + t.t_end) - seg_mid),
                ).anon_speaker_id
            out[i] = best_id
        return out
