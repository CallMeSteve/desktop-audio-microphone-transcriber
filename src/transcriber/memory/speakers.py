"""SQLite-backed speaker memory.

Two responsibilities:

1. Map an *anonymous* per-session diarizer ID (e.g. ``speaker_0``) to a stable
   ``Speaker`` (named or anonymous) within and across sessions.
2. Store user-confirmed names so the agentic fallback can ground its guesses.

Voice-embedding-based matching is intentionally left as a future extension —
the schema reserves a column for it but v0.1 matches purely on session aliases
and explicit user labels.
"""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
from typing import Optional

from ..models import Speaker

_SCHEMA = """
CREATE TABLE IF NOT EXISTS speaker (
    id TEXT PRIMARY KEY,
    display_name TEXT,
    notes TEXT
);
CREATE TABLE IF NOT EXISTS alias (
    session_id TEXT NOT NULL,
    anon_id    TEXT NOT NULL,
    speaker_id TEXT NOT NULL REFERENCES speaker(id),
    PRIMARY KEY (session_id, anon_id)
);
CREATE TABLE IF NOT EXISTS voiceprint (
    speaker_id TEXT NOT NULL REFERENCES speaker(id),
    embedding  BLOB NOT NULL,
    source     TEXT
);
"""


class SpeakerStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # --- session-scoped alias resolution -------------------------------------

    def resolve(self, session_id: str, anon_id: str) -> Speaker:
        """Return a Speaker for a given session+anonymous-id, creating one if needed."""
        with closing(self._conn.cursor()) as c:
            c.execute(
                "SELECT speaker.id, speaker.display_name FROM alias "
                "JOIN speaker ON speaker.id = alias.speaker_id "
                "WHERE alias.session_id = ? AND alias.anon_id = ?",
                (session_id, anon_id),
            )
            row = c.fetchone()
            if row:
                return Speaker(id=row[0], display_name=row[1], confidence=1.0)

            speaker_id = f"anon:{uuid.uuid4().hex[:8]}"
            c.execute(
                "INSERT INTO speaker (id, display_name) VALUES (?, NULL)", (speaker_id,)
            )
            c.execute(
                "INSERT INTO alias (session_id, anon_id, speaker_id) VALUES (?, ?, ?)",
                (session_id, anon_id, speaker_id),
            )
            self._conn.commit()
            return Speaker(id=speaker_id, display_name=None, confidence=0.0)

    # --- user-driven labelling -----------------------------------------------

    def rename(self, speaker_id: str, display_name: str, notes: Optional[str] = None) -> None:
        with closing(self._conn.cursor()) as c:
            c.execute(
                "UPDATE speaker SET display_name = ?, notes = COALESCE(?, notes) WHERE id = ?",
                (display_name, notes, speaker_id),
            )
            self._conn.commit()

    def merge(self, source_id: str, target_id: str) -> None:
        """Collapse ``source_id`` into ``target_id`` (used when the user says
        'this is actually the same person as X')."""
        with closing(self._conn.cursor()) as c:
            c.execute("UPDATE alias SET speaker_id = ? WHERE speaker_id = ?", (target_id, source_id))
            c.execute("DELETE FROM speaker WHERE id = ?", (source_id,))
            self._conn.commit()

    # --- read APIs -----------------------------------------------------------

    def known_named(self) -> list[dict]:
        with closing(self._conn.cursor()) as c:
            c.execute(
                "SELECT id, display_name, COALESCE(notes,'') FROM speaker "
                "WHERE display_name IS NOT NULL"
            )
            return [{"id": r[0], "name": r[1], "notes": r[2]} for r in c.fetchall()]

    def all_speakers(self) -> list[Speaker]:
        with closing(self._conn.cursor()) as c:
            c.execute("SELECT id, display_name FROM speaker")
            return [
                Speaker(id=r[0], display_name=r[1], confidence=1.0 if r[1] else 0.0)
                for r in c.fetchall()
            ]
