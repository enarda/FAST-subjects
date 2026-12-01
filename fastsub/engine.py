"""The run engine: items through retrieval and each model's prune, into a run folder.

Two entry points, one loop:

    run_item(...)        one item (the single-item page)
    run_collection(...)  a harvested DRUM collection (`fastsub compare` and the
                         page's Whole collection tab)

Both retrieve with SearchIndex.candidates (retrieve_for_item), then run each
chosen model over the same candidate lists with prune_batch (_run_models),
and write the same run-folder layout:

    runs/<stamp> <title or collection>/
      RUN.json                      mode, provenance, retrieval, per-model status
      items/<id>.json               single_item only: the submitted item in DSpace
                                    shape, so report_html reads it like a harvested record
      <profile>/runlog.jsonl, candidate_sets.jsonl, server.log
      summary.md, disagreements.csv, review.html      collection runs (prune_compare)

so report_html, `fastsub report` and prune_compare read either kind.

Models start through a server.ModelPool, which keeps the last one running:
the single-item page reuses it between submissions; `compare` closes it at
the end. Whichever model is already running goes first. A model that fails
to start is recorded and skipped (the caller's on_fail may stop the run);
Ctrl-C records the model as interrupted, saves RUN.json and re-raises.
"""

from __future__ import annotations

import json
import time
import uuid as uuidlib
from collections import Counter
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

ITEM_PAGE = "https://drum.lib.umd.edu/items/{uuid}"
SINGLE, COLLECTION = "single_item", "collection"

Say = Callable[[str], None]
# step ("[2/3] Qwen3.5 4B"), items done, items total
ItemProgress = Callable[[str, int, int], None]
# profile key, the error, whether models remain -> keep going?
OnFail = Callable[[str, Exception, bool], bool]


class RunInterrupted(KeyboardInterrupt):
    """Ctrl-C during a run, after RUN.json was saved; carries the run folder."""

    def __init__(self, run_dir: Path):
        super().__init__(str(run_dir))
        self.run_dir = run_dir


def new_item_id() -> str:
    return str(uuidlib.uuid4())


def _mins(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"


def retrieval_record(dense_index: Any, dense_rec: dict) -> dict:
    """RUN.json's `retrieval` block."""
    from .retrieve import RETRIEVAL_POOL_N
    rec = {"tfidf_pool": RETRIEVAL_POOL_N, "top_n": CANDIDATE_TOP_N,
           "max_per_base_label": MAX_PER_BASE_LABEL, "dense": dense_rec}
    if dense_index is not None:
        rec.update(dense_pool=DENSE_POOL_N, fusion=f"reciprocal rank fusion, k={RRF_K}")
    return rec


@dataclass
class SearchIndex:
    """The TF-IDF index and, when available, the dense index, loaded once."""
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


def _base_record(ws: Workspace, mode: str, index: SearchIndex, constrain: bool, overrides: dict) -> dict:
    fast = json.loads(ws.source_record.read_text(encoding="utf-8")) if ws.source_record.exists() else {}
    return {
        "fastsub_version": __version__,
        "mode": mode,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fast_vocabulary": fast,
        "retrieval": retrieval_record(index.dense, index.dense_rec),
        "constrained_output": constrain,
        "sampling_overrides": overrides,
        "models": {},
    }


def _save(run_dir: Path, run: dict) -> None:
    (run_dir / "RUN.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")


def _run_models(
    run_dir: Path,
    run: dict,
    batch: list[tuple[dict, list]],
    terms: list[dict],
    models: list[str],
    pool: Any,
    *,
    constrain: bool,
    overrides: dict,
    say: Say,
    item_progress: ItemProgress | None,
    on_fail: OnFail | None,
) -> None:
    """Each model in turn over the same batch; entries go into run["models"]."""
    from .prune import prune_batch
    from .server import ServerError

    any_candidates = any(c for _, c in batch)
    keys = order_models(models, getattr(pool, "warm", None))
    for n, key in enumerate(keys, 1):
        profile = PROFILES[key]
        step = f"[{n}/{len(keys)}] {profile.display}"
        out = run_dir / key
        entry: dict[str, Any] = {"gguf": profile.gguf, "sampling": {**profile.sampling, **overrides},
                                 "chat_template_kwargs": profile.chat_template_kwargs}
        counts: Counter = Counter()
        t0 = time.monotonic()
        try:
            if any_candidates:
                cold = pool.warm != key
                if cold:
                    say(f"{step}: starting the model (the first time, this downloads "
                        f"{profile.download_gb:.1f} GB and can take several minutes)")
                endpoint = pool.endpoint(profile, out / "server.log", tick=lambda s, step=step: say(
                    f"{step}: still starting ({_mins(s)})"))
                entry["start_s"] = round(time.monotonic() - t0, 1) if cold else 0.0
                entry["server_log"] = str(pool.log_path)
                provider = ProfileProvider(profile, endpoint=endpoint, constrain=constrain, overrides=overrides)
                if profile.model not in provider.served_models():
                    say(f"{step}: warning: the server does not report {profile.model}")
            else:
                provider = ProfileProvider(profile, constrain=constrain, overrides=overrides)  # never called
            say(f"{step}: judging the candidates")
            t1 = time.monotonic()

            def progress(done: int, total: int, outcome, step=step) -> None:
                counts[outcome.status] += 1
                if item_progress:
                    item_progress(step, done, total)

            prune_batch(batch, terms, out, provider=provider, run_log=out / "runlog.jsonl", progress=progress)
            entry["status"] = "completed"
            entry["results"] = dict(counts)
            entry["judge_s"] = round(time.monotonic() - t1, 1)
            if len(batch) > 1:
                say(f"{step}: done in {_mins(time.monotonic() - t0)}. Items with suggestions: {counts['ok']}; "
                    f"none fit: {counts['empty']}; answer rejected: {counts['rejected']}; "
                    f"server errors: {counts['error']}; no candidates: {counts['no_candidates']}")
        except ServerError as exc:
            entry["status"] = f"failed to start: {exc}".splitlines()[0]
            pool.close()
            run["models"][key] = entry
            _save(run_dir, run)
            if on_fail and not on_fail(key, exc, n < len(keys)):
                break
            continue
        except KeyboardInterrupt:
            entry["status"] = "interrupted"
            run["models"][key] = entry
            pool.close()
            _save(run_dir, run)
            raise RunInterrupted(run_dir) from None
        run["models"][key] = entry
        _save(run_dir, run)


def run_item(
    ws: Workspace,
    index: SearchIndex,
    item: dict,
    models: list[str],
    pool: Any,
    *,
    source: dict | None = None,
    progress: Say | None = None,
    constrain: bool = True,
) -> Path:
    """Retrieve and prune one item; return its run folder.

    source: where the item came from, for RUN.json: {"kind": "form"} or
    {"kind": "drum", "item_page": ..., "edited": bool}."""
    say = progress or (lambda _msg: None)
    say("Finding candidate headings")
    cands = index.candidates(item)
    run_dir = ws.new_run_dir(item.get("title") or "untitled item")
    (run_dir / "items").mkdir()
    (run_dir / "items" / f"{item['uuid']}.json").write_text(
        json.dumps(item_record(item), ensure_ascii=False, indent=1), encoding="utf-8")
    run = _base_record(ws, SINGLE, index, constrain, {})
    run.update(collection={"id": None, "name": item.get("title"), "handle": None},
               item={"id": item["uuid"], "query_source": item.get("query_source"), **(source or {"kind": "form"})},
               candidates=len(cands))
    _save(run_dir, run)
    _run_models(run_dir, run, [(item, cands)], index.terms, models, pool, constrain=constrain,
                overrides={}, say=say, item_progress=None, on_fail=None)
    run["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _save(run_dir, run)
    return run_dir


@dataclass
class CollectionResult:
    run_dir: Path
    summary: str | None          # None when no model finished (nothing to report)
    disagreements: int = 0
    review: Path | None = None


def run_collection(
    ws: Workspace,
    index: SearchIndex,
    coll: dict,
    coll_dir: Path,
    models: list[str],
    pool: Any,
    *,
    limit: int | None = None,
    constrain: bool = True,
    overrides: dict | None = None,
    progress: Say | None = None,
    item_progress: ItemProgress | None = None,
    on_fail: OnFail | None = None,
) -> CollectionResult:
    """Retrieve once for every harvested item, run each model, write the report."""
    from .drum import load_drum_item
    from .harvest import item_paths
    from .prune_compare import write_report

    say = progress or (lambda _msg: None)
    overrides = overrides or {}
    paths = item_paths(coll_dir)[:limit] if limit else item_paths(coll_dir)
    say(f"Finding candidate headings for {len(paths)} items")
    batch = []
    for p in paths:
        item = load_drum_item(p)
        batch.append((item, index.candidates(item)))

    run_dir = ws.new_run_dir(coll.get("name") or coll["id"])
    run = _base_record(ws, COLLECTION, index, constrain, overrides)
    run.update(collection={k: coll.get(k) for k in ("id", "name", "handle")},
               harvest=json.loads((coll_dir / "HARVEST.json").read_text(encoding="utf-8")))
    _save(run_dir, run)
    _run_models(run_dir, run, batch, index.terms, models, pool, constrain=constrain, overrides=overrides,
                say=say, item_progress=item_progress, on_fail=on_fail)
    run["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _save(run_dir, run)

    try:
        summary, n_dis = write_report(run_dir, coll.get("name") or "")
    except FileNotFoundError:
        return CollectionResult(run_dir, None)
    review = run_dir / "review.html"
    return CollectionResult(run_dir, summary, n_dis, review if review.exists() else None)


def single_runs(ws: Workspace, limit: int | None = None) -> list[tuple[Path, dict]]:
    """Single-item run folders, newest first, with their RUN.json."""
    return _runs(ws, lambda r: r.get("mode") == SINGLE, limit)


def collection_runs(ws: Workspace, limit: int | None = None) -> list[tuple[Path, dict]]:
    """Collection run folders (runs before 0.7.0 carry no mode), newest first."""
    return _runs(ws, lambda r: r.get("mode") != SINGLE, limit)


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
