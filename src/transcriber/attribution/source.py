"""Resolve a Source for an utterance from its stream-of-origin and active window."""

from __future__ import annotations

from typing import Optional

from ..models import Source, SourceKind, StreamSource, WindowSnapshot

_VIDEO_APPS = {"chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "vlc.exe", "mpv.exe"}
_CALL_APPS = {"zoom.exe", "teams.exe", "slack.exe", "discord.exe", "webex.exe"}
_MUSIC_APPS = {"spotify.exe", "applemusic.exe", "tidal.exe"}


def resolve_source(stream: StreamSource, window: Optional[WindowSnapshot]) -> Source:
    """Combine the capture stream + foreground window into a Source value."""
    if stream is StreamSource.MIC:
        # Mic captures the room. If a call app is foregrounded the mic stream
        # is *the user's* voice into a call; if not, it's just a person nearby.
        if window and window.app.lower() in _CALL_APPS:
            return Source(kind=SourceKind.CALL, app=window.app, title=window.title)
        return Source(kind=SourceKind.MIC_PERSON, app=window.app if window else None,
                      title=window.title if window else None)

    # Loopback: the system is producing the audio.
    if window is None:
        return Source(kind=SourceKind.UNKNOWN)

    app = window.app.lower()
    if app in _CALL_APPS:
        return Source(kind=SourceKind.CALL, app=window.app, title=window.title, url=window.url)
    if app in _MUSIC_APPS:
        return Source(kind=SourceKind.MUSIC, app=window.app, title=window.title, url=window.url)
    if app in _VIDEO_APPS:
        kind = SourceKind.VIDEO
        if window.url and "youtube.com" in window.url:
            kind = SourceKind.VIDEO
        return Source(kind=kind, app=window.app, title=window.title, url=window.url)
    return Source(kind=SourceKind.OTHER, app=window.app, title=window.title, url=window.url)
