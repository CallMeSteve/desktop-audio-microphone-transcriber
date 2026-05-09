"""Agentic speaker-naming fallback using the Claude API.

Called only when (a) the diarizer assigns an anonymous speaker that the memory
store can't resolve, AND (b) the source metadata doesn't yield an obvious name.

The model is given:
* the unresolved utterance and the surrounding transcript context,
* the source attribution (so it knows e.g. "this is from a YouTube video titled
  ..."),
* the user's known-speakers memory.

It returns a JSON object: ``{name, confidence, reasoning}``. The pipeline only
applies the suggestion automatically when confidence is high; otherwise it
surfaces the suggestion in the UI for the user to accept or correct.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Optional

from ..models import Source, Utterance

log = logging.getLogger(__name__)


@dataclass
class AttributionGuess:
    name: Optional[str]
    confidence: float        # 0..1
    reasoning: str


class AgenticAttributor:
    def __init__(self, api_key: Optional[str], model: str = "claude-opus-4-7") -> None:
        self.api_key = api_key
        self.model = model
        self._client = None

    def _ensure_client(self):
        if self._client is not None or not self.api_key:
            return self._client
        from anthropic import Anthropic

        self._client = Anthropic(api_key=self.api_key)
        return self._client

    def guess_speaker(
        self,
        utterance: Utterance,
        recent_context: list[Utterance],
        known_speakers: list[dict],
        source: Source,
    ) -> AttributionGuess:
        client = self._ensure_client()
        if client is None:
            return AttributionGuess(None, 0.0, "no API key")

        context_lines = [
            f"[{u.t_start:7.2f}s] ({u.speaker.display_name or u.speaker.id}) {u.text}"
            for u in recent_context[-20:]
        ]
        prompt = (
            "You attribute speakers in a live transcript.\n\n"
            f"Source of the unknown line: kind={source.kind.value}, "
            f"app={source.app}, title={source.title}, url={source.url}\n\n"
            "Known speakers (from prior user-confirmed labels):\n"
            + json.dumps(known_speakers, indent=2)
            + "\n\nRecent transcript context:\n"
            + "\n".join(context_lines)
            + f"\n\nThe unknown line is:\n[{utterance.t_start:.2f}s] {utterance.text}\n\n"
            "Respond ONLY with JSON: "
            '{"name": string|null, "confidence": number 0..1, "reasoning": string}. '
            "Use null when you genuinely don't know."
        )
        try:
            resp = client.messages.create(
                model=self.model,
                max_tokens=400,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            data = json.loads(_extract_json(text))
            return AttributionGuess(
                name=data.get("name"),
                confidence=float(data.get("confidence", 0.0)),
                reasoning=str(data.get("reasoning", "")),
            )
        except Exception as e:
            log.warning("agentic attribution failed: %s", e)
            return AttributionGuess(None, 0.0, f"error: {e}")


def _extract_json(text: str) -> str:
    """Pull the first {...} block out of a model response."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return "{}"
    return text[start : end + 1]
