"""Shared dataclasses for the transcription pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class StreamSource(str, Enum):
    """Which capture stream produced the audio."""

    MIC = "mic"
    LOOPBACK = "loopback"


class SourceKind(str, Enum):
    """Higher-level source classification surfaced to the user."""

    MIC_PERSON = "mic_person"   # in-person voice on the mic
    VIDEO = "video"             # YouTube, video player, etc.
    CALL = "call"               # Zoom, Teams, Meet, Slack huddle
    MUSIC = "music"             # Spotify, etc.
    OTHER = "other"
    UNKNOWN = "unknown"


@dataclass
class AudioChunk:
    """A buffered region of audio from a single stream."""

    source: StreamSource
    pcm: np.ndarray              # float32 mono, sample_rate from Config
    sample_rate: int
    t_start: float               # seconds since session start
    t_end: float


@dataclass
class WindowSnapshot:
    """Foreground-window state at a point in time."""

    t: float
    app: str                     # e.g. "chrome.exe"
    title: str
    url: Optional[str] = None    # populated for browsers via UIA


@dataclass
class TranscriptSegment:
    """A Whisper segment, before speaker attribution."""

    t_start: float
    t_end: float
    text: str
    words: list[dict] = field(default_factory=list)
    stream: StreamSource = StreamSource.MIC


@dataclass
class Source:
    """Resolved source attribution for an utterance."""

    kind: SourceKind
    app: Optional[str] = None
    title: Optional[str] = None
    url: Optional[str] = None


@dataclass
class Speaker:
    """A named (or anonymous) speaker."""

    id: str                      # stable id; anonymous IDs look like "anon:speaker_0"
    display_name: Optional[str] = None
    confidence: float = 1.0      # 1.0 = certain, 0.0 = unknown


@dataclass
class Utterance:
    """The unit emitted to the UI and persisted."""

    t_start: float
    t_end: float
    text: str
    speaker: Speaker
    source: Source
    stream: StreamSource
    needs_user_label: bool = False
