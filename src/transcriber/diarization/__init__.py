"""Cloud speaker diarization."""

from .base import DiarizationClient, SpeakerTurn

__all__ = ["DiarizationClient", "SpeakerTurn", "AssemblyAIDiarizer"]


def __getattr__(name: str):
    # Lazy-load the AssemblyAI client so importing the package doesn't pull in
    # soundfile/requests when tests only need the base interface.
    if name == "AssemblyAIDiarizer":
        from .assemblyai_client import AssemblyAIDiarizer

        return AssemblyAIDiarizer
    raise AttributeError(name)
