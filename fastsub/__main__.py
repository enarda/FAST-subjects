"""python -m fastsub ...: the same as the `fastsub` command (see cli.py)."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
