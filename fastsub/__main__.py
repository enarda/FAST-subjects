"""python -m fastsub ...  -- same as the `fastsub` command (see cli.py).

`python -m fastsub normalize <source.marcxml> [output.jsonl]` still works.
"""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
