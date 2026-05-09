"""Entry point: `python -m transcriber`."""

from __future__ import annotations

import sys


def main() -> int:
    from .ui.main_window import run_app

    return run_app()


if __name__ == "__main__":
    sys.exit(main())
