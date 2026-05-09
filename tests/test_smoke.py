"""Smoke tests covering the bits that don't need audio hardware or network."""

from __future__ import annotations

from transcriber.attribution.source import resolve_source
from transcriber.diarization.base import DiarizationClient, SpeakerTurn
from transcriber.memory.speakers import SpeakerStore
from transcriber.models import (
    Source,
    SourceKind,
    StreamSource,
    TranscriptSegment,
    WindowSnapshot,
)


class _DummyDiarizer(DiarizationClient):
    def diarize(self, chunk):
        return []


def test_source_resolution_youtube_loopback():
    snap = WindowSnapshot(t=1.0, app="chrome.exe", title="cat video - YouTube",
                          url="https://www.youtube.com/watch?v=abc")
    src = resolve_source(StreamSource.LOOPBACK, snap)
    assert src.kind == SourceKind.VIDEO
    assert src.url and "youtube.com" in src.url


def test_source_resolution_in_person_mic():
    src = resolve_source(StreamSource.MIC, None)
    assert src.kind == SourceKind.MIC_PERSON


def test_source_resolution_mic_during_zoom_is_call():
    snap = WindowSnapshot(t=1.0, app="Zoom.exe", title="Zoom Meeting")
    src = resolve_source(StreamSource.MIC, snap)
    assert src.kind == SourceKind.CALL


def test_diarization_alignment_picks_most_overlap():
    segs = [
        TranscriptSegment(t_start=0.0, t_end=2.0, text="hi"),
        TranscriptSegment(t_start=2.0, t_end=4.0, text="there"),
    ]
    turns = [
        SpeakerTurn(t_start=0.0, t_end=2.5, anon_speaker_id="speaker_A"),
        SpeakerTurn(t_start=2.5, t_end=5.0, anon_speaker_id="speaker_B"),
    ]
    mapping = _DummyDiarizer().assign(segs, turns)
    assert mapping[0] == "speaker_A"
    assert mapping[1] == "speaker_B"


def test_speaker_store_resolve_and_rename(tmp_path):
    store = SpeakerStore(tmp_path / "speakers.db")
    s = store.resolve("session-1", "speaker_0")
    assert s.display_name is None
    again = store.resolve("session-1", "speaker_0")
    assert again.id == s.id

    store.rename(s.id, "Alice")
    named = store.resolve("session-1", "speaker_0")
    assert named.display_name == "Alice"

    assert any(k["name"] == "Alice" for k in store.known_named())
