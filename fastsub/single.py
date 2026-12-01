"""One item, start to finish: the path behind the single-item page (`fastsub start`).

A submission is a run of one item. It goes through the same engine as
`fastsub compare` (retrieve_for_item, then prune_batch per model) and leaves
a run folder in the same layout:

    runs/<stamp> <title>/
      RUN.json                      "mode": "single_item", item source, retrieval, models
      items/<id>.json               the submitted item in DSpace shape (uuid + metadata),
                                    so report_html reads it like a harvested record
      <profile>/runlog.jsonl        one record, as compare writes
      <profile>/candidate_sets.jsonl

so `fastsub report <run>` and report_html.build_payload work on it unchanged,
and every suggestion traces to its inputs.

Quick runs one model; thorough runs every profile, and the vote rule
(prune_compare.suggested) applies when three judge. Models start through a
server.ModelPool, which keeps the last one running for the next submission;
a thorough run starts with whichever model is already running.
"""

from __future__ import annotations

import json
import time
import uuid as uuidlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .constants import (
    CANDIDATE_TOP_N,
    DENSE_POOL_N,
    MAX_PER_BASE_LABEL,
    RRF_K,
    __version__,
)
from .providers import PROFILES, ProfileProvider
from .workspace import Workspace

MODE = "single_item"
ITEM_PAGE = "https://drum.lib.umd.edu/items/{uuid}"

Progress = Callable[[str], None]


def new_item_id() -> str:
    return str(uuidlib.uuid4())


def retrieval_record(dense_index: Any, dense_rec: dict) -> dict:
    """RUN.json's `retrieval` block; shared with cli.cmd_compare."""
    from .retrieve import RETRIEVAL_POOL_N
    rec = {"tfidf_pool": RETRIEVAL_POOL_N, "top_n": CANDIDATE_TOP_N,
           "max_per_base_label": MAX_PER_BASE_LABEL, "dense": dense_rec}
    if dense_index is not None:
        rec.update(dense_pool=DENSE_POOL_N, fusion=f"reciprocal rank fusion, k={RRF_K}")
    return rec


@dataclass
class SearchIndex:
    """The loaded TF-IDF index and, when available, the dense index:
    loaded once when the page starts, used for every submission."""
    vectorizer: Any
    matrix: Any
    terms: list[dict]
    dense: Any = None
    dense_rec: dict = field(default_factory=lambda: {"enabled": False})

    @classmethod
    def load(cls, ws: Workspace, use_dense: bool = True) -> "SearchIndex":
        from .dense import DenseUnavailable, open_dense
        from .indexing import load_index
        vectorizer, matrix, meta = load_index(str(ws.index_dir))
        terms = meta["terms"]
        dense, rec = None, {"enabled": False}
        if not use_dense:
            rec["reason"] = "turned off with --no-dense"
        else:
            try:
                dense = open_dense(ws, len(terms))
                rec = {"enabled": True, **dense.record()}
            except DenseUnavailable as exc:
                rec["reason"] = str(exc)
        return cls(vectorizer, matrix, terms, dense, rec)

    def candidates(self, item: dict) -> list:
        from .retrieve import retrieve_for_item
        return retrieve_for_item(item, self.vectorizer, self.matrix, self.terms, dense=self.dense)


def item_record(item: dict) -> dict:
    """The item dict -> DSpace item shape, so drum.item_from_json and
    report_html read it back. The text goes in dc.description.abstract
    (that field takes text of any length)."""
    md: dict[str, list[dict]] = {}
    if item.get("title"):
        md["dc.title"] = [{"value": item["title"]}]
    if item.get("abstract"):
        md["dc.description.abstract"] = [{"value": item["abstract"]}]
    if item.get("subjects"):
        md["dc.subject"] = [{"value": s} for s in item["subjects"]]
    return {"uuid": item["uuid"], "type": "item", "metadata": md}


def order_models(models: list[str], warm: str | None) -> list[str]:
    """The model already running goes first: one fewer start."""
    return sorted(models, key=lambda k: k != warm) if warm in models else list(models)


def run_item(
    ws: Workspace,
    index: SearchIndex,
    item: dict,
    models: list[str],
    pool: Any,
    *,
    source: dict | None = None,
    progress: Progress | None = None,
    constrain: bool = True,
) -> Path:
    """Retrieve and prune one item; return its run folder.

    source: where the item came from, for RUN.json, e.g. {"kind": "form"} or
    {"kind": "drum", "item_id": ..., "edited": False}.
    pool: a server.ModelPool (or anything with .warm, .endpoint(profile, tick),
    .log_path(profile)). A model that fails to start is recorded and skipped."""
    from .prune import prune_batch
    from .server import ServerError

    say = progress or (lambda _msg: None)
    say("Finding candidate headings")
    cands = index.candidates(item)

    run_dir = ws.new_run_dir(item.get("title") or "untitled item")
    (run_dir / "items").mkdir()
    (run_dir / "items" / f"{item['uuid']}.json").write_text(
        json.dumps(item_record(item), ensure_ascii=False, indent=1), encoding="utf-8")
    fast = json.loads(ws.source_record.read_text(encoding="utf-8")) if ws.source_record.exists() else {}
    run: dict[str, Any] = {
        "fastsub_version": __version__,
        "mode": MODE,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "collection": {"id": None, "name": item.get("title"), "handle": None},
        "item": {"id": item["uuid"], "query_source": item.get("query_source"), **(source or {"kind": "form"})},
        "fast_vocabulary": fast,
        "retrieval": retrieval_record(index.dense, index.dense_rec),
        "candidates": len(cands),
        "constrained_output": constrain,
        "sampling_overrides": {},
        "models": {},
    }

    def save() -> None:
        (run_dir / "RUN.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")

    save()
    for n, key in enumerate(order_models(models, getattr(pool, "warm", None)), 1):
        profile = PROFILES[key]
        step = f"[{n}/{len(models)}] {profile.display}"
        entry: dict[str, Any] = {"gguf": profile.gguf, "sampling": dict(profile.sampling),
                                 "chat_template_kwargs": profile.chat_template_kwargs}
        out = run_dir / key
        try:
            if cands:
                cold = pool.warm != key
                if cold:
                    say(f"{step}: starting the model (the first time, this downloads "
                        f"{profile.download_gb:.1f} GB)")
                t0 = time.monotonic()
                endpoint = pool.endpoint(profile, tick=lambda s, step=step: say(
                    f"{step}: still starting ({int(s) // 60}m {int(s) % 60:02d}s)"))
                entry["start_s"] = round(time.monotonic() - t0, 1) if cold else 0.0
                entry["server_log"] = str(pool.log_path(profile))
                provider = ProfileProvider(profile, endpoint=endpoint, constrain=constrain)
            else:
                provider = ProfileProvider(profile, constrain=constrain)   # never called: no candidates
            say(f"{step}: judging the candidates")
            outcome_status: dict[str, str] = {}
            prune_batch([(item, cands)], index.terms, out, provider=provider,
                        run_log=out / "runlog.jsonl",
                        progress=lambda d, t, o: outcome_status.setdefault("s", o.status))
            entry["status"] = "completed"
            entry["result"] = outcome_status.get("s")
        except ServerError as exc:
            entry["status"] = f"failed to start: {exc}".splitlines()[0]
            pool.close()
        run["models"][key] = entry
        save()

    run["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    save()
    return run_dir


def single_runs(ws: Workspace, limit: int | None = None) -> list[tuple[Path, dict]]:
    """Single-item run folders, newest first, with their RUN.json."""
    return _runs(ws, lambda r: r.get("mode") == MODE, limit)


def collection_runs(ws: Workspace, limit: int | None = None) -> list[tuple[Path, dict]]:
    """Collection (compare) run folders, newest first, with their RUN.json."""
    return _runs(ws, lambda r: r.get("mode") != MODE, limit)


def _runs(ws: Workspace, keep: Callable[[dict], bool], limit: int | None) -> list[tuple[Path, dict]]:
    if not ws.runs_dir.exists():
        return []
    out = []
    for p in ws.runs_dir.iterdir():
        f = p / "RUN.json"
        if not p.is_dir() or not f.exists():
            continue
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if keep(rec):
            out.append((p, rec))
    out.sort(key=lambda pr: pr[1].get("started_at") or "", reverse=True)
    return out[:limit] if limit else out
