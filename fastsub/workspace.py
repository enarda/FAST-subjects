"""Where fastsub keeps its files, so no command needs a path argument.

    <home>/
      vocabulary/            FAST download, normalized JSONL, stats, SOURCE.json
        index/               TF-IDF index (vectorizer.pkl, tfidf_matrix.npz, metadata.json)
      collections/<uuid>/    collection.json, HARVEST.json, items/<item-uuid>.json
      runs/<stamp> <name>/   one folder per comparison

<home> is $FASTSUB_HOME if set, else "~/FAST Subject Assistant" -- a
visible folder in the user's home directory, findable without a terminal.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

DEFAULT_HOME_NAME = "FAST Subject Assistant"


def default_home() -> Path:
    env = os.environ.get("FASTSUB_HOME")
    return Path(env).expanduser() if env else Path.home() / DEFAULT_HOME_NAME


def _slug(text: str, limit: int = 40) -> str:
    s = re.sub(r"[^\w\- ]+", "", text).strip()
    return re.sub(r"\s+", " ", s)[:limit].strip() or "collection"


@dataclass(frozen=True)
class Workspace:
    home: Path

    @classmethod
    def open(cls, home: str | Path | None = None) -> "Workspace":
        ws = cls(Path(home).expanduser() if home else default_home())
        ws.home.mkdir(parents=True, exist_ok=True)
        return ws

    # -- vocabulary --------------------------------------------------------
    @property
    def vocab_dir(self) -> Path:
        return self.home / "vocabulary"

    @property
    def jsonl(self) -> Path:
        return self.vocab_dir / "fast_topical.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.vocab_dir / "index"

    @property
    def source_record(self) -> Path:
        return self.vocab_dir / "SOURCE.json"

    def index_ready(self) -> bool:
        return all((self.index_dir / f).exists()
                   for f in ("vectorizer.pkl", "tfidf_matrix.npz", "metadata.json"))

    # -- collections -------------------------------------------------------
    def collection_dir(self, collection_id: str) -> Path:
        return self.home / "collections" / collection_id

    # -- runs --------------------------------------------------------------
    @property
    def runs_dir(self) -> Path:
        return self.home / "runs"

    def new_run_dir(self, collection_name: str, now: datetime | None = None) -> Path:
        stamp = (now or datetime.now()).strftime("%Y-%m-%d %H%M")
        base = self.runs_dir / f"{stamp} {_slug(collection_name)}"
        path, n = base, 2
        while path.exists():
            path, n = base.with_name(f"{base.name} ({n})"), n + 1
        path.mkdir(parents=True)
        return path

    def latest_run(self) -> Path | None:
        if not self.runs_dir.exists():
            return None
        runs = [p for p in self.runs_dir.iterdir() if p.is_dir() and any(p.glob("*/runlog.jsonl"))]
        return max(runs, key=lambda p: p.stat().st_mtime) if runs else None
