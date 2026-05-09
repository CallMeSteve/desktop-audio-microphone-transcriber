"""Runtime configuration loaded from environment / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_data_dir


def _load_dotenv() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


@dataclass(frozen=True)
class Config:
    assemblyai_api_key: str | None
    anthropic_api_key: str | None
    anthropic_model: str
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    sample_rate: int
    data_dir: Path

    @staticmethod
    def from_env() -> "Config":
        data_dir = Path(user_data_dir("desktop-audio-microphone-transcriber", "transcriber"))
        data_dir.mkdir(parents=True, exist_ok=True)
        return Config(
            assemblyai_api_key=os.environ.get("ASSEMBLYAI_API_KEY") or None,
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY") or None,
            anthropic_model=os.environ.get("ANTHROPIC_MODEL", "claude-opus-4-7"),
            whisper_model=os.environ.get("WHISPER_MODEL", "base"),
            whisper_device=os.environ.get("WHISPER_DEVICE", "auto"),
            whisper_compute_type=os.environ.get("WHISPER_COMPUTE_TYPE", "auto"),
            sample_rate=16_000,
            data_dir=data_dir,
        )
