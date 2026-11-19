"""Dense-retrieval comparison: a read-only proof, outside the pipeline.

Asks one question of existing run folders: what would a sentence-embedding
search (the LCGFT tool's SBERT backend, lifted) retrieve for the same DRUM
items, and how does that compare with the TF-IDF candidates the models
judged? Nothing here changes retrieval, the index, or any run folder.

For each run folder given:
  1. Reads RUN.json for the collection, loads its items from the workspace
     (collections/<id>/items/), and the per-model run logs for the votes.
  2. Retrieves with the current TF-IDF path (retrieve_for_item: top 30,
     and search_tfidf's 100-row pool), exactly as `fastsub compare` does.
  3. Encodes the item (title, keywords, abstract, no repetition) and takes
     the top --dense-n vocabulary records by cosine similarity.
  4. Compares: overlap with the TF-IDF 30, how many of the headings the
     models suggested (2+ votes) dense retrieval also finds, and every
     dense-only heading, marked by whether TF-IDF had it in its 100-row
     pool (below the cut) or never retrieved it at all.

Embedding text per vocabulary record (--text):
  label    label, plus "Also known as: <variants>"
  context  label + variants, plus "Broader: <broader labels>". Broader
           labels were left out of the TF-IDF documents because they cross
           facets; for an embedding they are the only context a bare FAST
           label has (FAST records carry no scope notes).
  both     builds and compares both (default)

The vocabulary embeddings are built once per model and text mode and cached
under <home>/vocabulary/dense/<model>-<mode>/ (float16, with DENSE.json
recording model, mode, record count and the index's FAST source checksum).
A cache that no longer matches the index is rebuilt.

Usage (needs the optional extra: pip install -e ".[dense]"). RUN_DIR is a
full path or just the run folder's name inside <home>/runs:
  python -m fastsub.compare_dense RUN_DIR [RUN_DIR ...] [--text both]
      [--model all-MiniLM-L6-v2] [--device cuda|cpu] [--dense-n 30]
      [--home PATH] [--out DIR] [--rebuild] [--sample 8]

Writes <home>/dense-compare/<stamp>/: summary.md (start here),
additions.csv (every dense-only heading, for hand reading), items.csv,
COMPARE.json (provenance).

Votes come from the run's models judging TF-IDF candidates, so the
suggested headings are TF-IDF finds by construction: TF-IDF's recall of
them is near 100% by design and says nothing. The informative numbers are
dense recall of those headings and what dense adds.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .constants import CANDIDATE_TOP_N, __version__
from .drum import load_drum_item
from .harvest import ITEM_PAGE, item_paths
from .indexing import StaleIndexError, load_index
from .prune_compare import load_run_dir, suggested
from .retrieve import RETRIEVAL_POOL_N, compose_query, retrieve_for_item, search_tfidf
from .workspace import Workspace

DEFAULT_MODEL = "all-MiniLM-L6-v2"   # the LCGFT tool's model (lcgft/config.py)
DEFAULT_DENSE_N = 30                 # same depth as the TF-IDF candidate set
MODES = ("label", "context")

Encoder = Callable[..., np.ndarray]   # (texts, progress=False) -> L2-normalized float32 rows


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def embed_text(term: dict, mode: str) -> str:
    """The string one vocabulary record is encoded as."""
    parts = [term["label"]]
    if term.get("variants"):
        parts.append("Also known as: " + ", ".join(term["variants"]))
    if mode == "context":
        broader = [b["label"] for b in term.get("broader", []) if isinstance(b, dict) and b.get("label")]
        if broader:
            parts.append("Broader: " + "; ".join(broader))
    elif mode != "label":
        raise ValueError(f"unknown text mode {mode!r}")
    return ". ".join(parts)


def query_text(item: dict) -> str:
    """Title, keywords, abstract, once each. compose_query's repetition is a
    TF-IDF weighting device; repeated text only spends the encoder's input
    limit (256 word pieces for all-MiniLM-L6-v2; the tail is cut)."""
    parts = [item.get("title") or ""]
    if item.get("subjects"):
        parts.append("; ".join(item["subjects"]))
    if item.get("abstract"):
        parts.append(item["abstract"])
    return ". ".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# Model and embeddings
# ---------------------------------------------------------------------------

def default_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sbert_encoder(model_name: str, device: str, batch_size: int) -> Encoder:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit('sentence-transformers is not installed. Run: pip install -e ".[dense]"')
    model = SentenceTransformer(model_name, device=device)

    def encode(texts: Sequence[str], progress: bool = False) -> np.ndarray:
        return model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                            show_progress_bar=progress, convert_to_numpy=True).astype(np.float32)
    return encode


def _slug(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text).strip("_")


def cache_dir(ws: Workspace, model_name: str, mode: str) -> Path:
    return ws.vocab_dir / "dense" / f"{_slug(model_name)}-{mode}"


def _source_sha(ws: Workspace) -> str | None:
    if ws.source_record.exists():
        return json.loads(ws.source_record.read_text(encoding="utf-8")).get("source_sha256")
    return None


def load_or_build_embeddings(ws: Workspace, terms: list[dict], encoder: Encoder, model_name: str,
                             mode: str, rebuild: bool = False, say=print) -> tuple[np.ndarray, dict]:
    """float32 (n_terms, dim) matrix in index row order, plus its DENSE.json."""
    d = cache_dir(ws, model_name, mode)
    meta_path, mat_path = d / "DENSE.json", d / "embeddings.npy"
    want = {"model": model_name, "text_mode": mode, "n_terms": len(terms), "fast_source_sha256": _source_sha(ws)}
    if not rebuild and meta_path.exists() and mat_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        stale = [k for k, v in want.items() if meta.get(k) != v]
        if not stale:
            say(f"  Using cached embeddings ({mode}): {d}")
            return np.load(mat_path).astype(np.float32), meta
        say(f"  Cached embeddings ({mode}) no longer match the index ({', '.join(stale)}); rebuilding.")
    say(f"  Encoding {len(terms):,} vocabulary records ({mode})...")
    t0 = time.time()
    mat = encoder([embed_text(t, mode) for t in terms], progress=True)
    secs = round(time.time() - t0, 1)
    d.mkdir(parents=True, exist_ok=True)
    # Rank with the float16 values the cache holds, so a first run and every
    # cached rerun give identical results (float32 straight from the encoder
    # reordered near-ties against the cached copy).
    mat = mat.astype(np.float16)
    np.save(mat_path, mat)
    meta = {**want, "dim": int(mat.shape[1]), "build_seconds": secs, "fastsub_version": __version__,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    say(f"  {mat.shape[0]:,} x {mat.shape[1]} in {secs}s; cached at {d}")
    return mat.astype(np.float32), meta


def dense_search(matrix: np.ndarray, qvec: np.ndarray, top_n: int) -> list[tuple[int, float]]:
    """Top-n (row, cosine) pairs, best first. Rows and qvec are L2-normalized."""
    scores = matrix @ qvec
    n = min(top_n, len(scores))
    idx = np.argpartition(-scores, n - 1)[:n]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx]


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def votes_by_item(logs: dict[str, list[dict]]) -> dict[str, dict]:
    """item_id -> {"suggested": [...] | None, "votes": {label: n}}."""
    by = {name: {r["item_id"]: r for r in recs} for name, recs in logs.items()}
    out = {}
    for iid in set().union(*[set(d) for d in by.values()]) if by else set():
        recs = [by[n].get(iid) for n in by]
        votes: dict[str, int] = {}
        for r in recs:
            if r and r["status"] in ("ok", "empty"):
                for lab in dict.fromkeys(r["included"]):
                    votes[lab] = votes.get(lab, 0) + 1
        out[iid] = {"suggested": suggested(recs), "votes": votes}
    return out


def compare_item(item: dict, tfidf30: list[str], pool100: list[str], dense: dict[str, list[tuple[dict, float]]],
                 vote: dict | None) -> dict:
    """Per-item comparison record. dense: mode -> [(term, score)] best first."""
    t30, p100 = set(tfidf30), set(pool100)
    sugg = (vote or {}).get("suggested")
    rec = {"item_id": item["uuid"], "title": item.get("title") or "", "query_source": item["query_source"],
           "n_tfidf": len(tfidf30), "suggested": sugg, "modes": {}}
    for mode, hits in dense.items():
        labels = [t["label"] for t, _ in hits]
        dset = set(labels)
        adds = []
        for rank, (t, score) in enumerate(hits, 1):
            if t["label"] in t30:
                continue
            adds.append({"rank": rank, "label": t["label"], "score": round(score, 4),
                         "usage_wc": t.get("usage_wc", 0) or 0,
                         "tfidf": "pool_below_cut" if t["label"] in p100 else "not_retrieved",
                         "broader": "; ".join(b.get("label", "") for b in t.get("broader", []) if isinstance(b, dict))})
        rec["modes"][mode] = {
            "overlap": len(t30 & dset),
            "suggested_found": None if sugg is None else sorted(set(sugg) & dset),
            "additions": adds,
        }
    return rec


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}%" if b else "–"


def summarize(records: list[dict], modes: list[str], meta: dict, sample: int, seed: int) -> str:
    lines = [f"# Dense retrieval comparison", "",
             f"fastsub {__version__} · model `{meta['model']}` · {meta['started_at']} · "
             f"dense depth {meta['dense_n']} · TF-IDF top {meta['tfidf_n']} and pool {RETRIEVAL_POOL_N}", "",
             "Runs: " + "; ".join(f"`{r}`" for r in meta["runs"]), "",
             "Suggested = kept by 2+ of 3 models in the run. Those headings came from TF-IDF candidate sets, "
             "so only dense recall of them is informative. Additions are dense top-N headings outside the "
             "TF-IDF top 30: *below cut* = TF-IDF had it in its 100-row pool; *not retrieved* = TF-IDF never found it.", ""]
    voted = [r for r in records if r["suggested"] is not None]
    n_sugg = sum(len(r["suggested"]) for r in voted)
    lines += ["| text mode | items | mean overlap with TF-IDF 30 | suggested found (of %d, %d items) | additions | below cut | not retrieved |" % (n_sugg, len(voted)),
              "|---|---:|---:|---:|---:|---:|---:|"]
    for m in modes:
        ov = [r["modes"][m]["overlap"] for r in records]
        found = sum(len(r["modes"][m]["suggested_found"]) for r in voted)
        adds = [a for r in records for a in r["modes"][m]["additions"]]
        below = sum(a["tfidf"] == "pool_below_cut" for a in adds)
        lines.append(f"| {m} | {len(records)} | {np.mean(ov):.1f} | {found} ({_pct(found, n_sugg)}) | "
                     f"{len(adds)} | {below} | {len(adds) - below} |")
    lines += ["", "By query source (first mode):", "", "| query_source | items | mean overlap | suggested found |", "|---|---:|---:|---:|"]
    m0 = modes[0]
    for qs in sorted({r["query_source"] for r in records}):
        sub = [r for r in records if r["query_source"] == qs]
        sv = [r for r in sub if r["suggested"] is not None]
        ns = sum(len(r["suggested"]) for r in sv)
        f = sum(len(r["modes"][m0]["suggested_found"]) for r in sv)
        lines.append(f"| {qs} | {len(sub)} | {np.mean([r['modes'][m0]['overlap'] for r in sub]):.1f} | {f} of {ns} |")
    rng = random.Random(seed)
    picks = rng.sample(records, min(sample, len(records)))
    lines += ["", f"## Sample items (seed {seed})", "",
              "Dense-only headings, top 10 per mode. Read these first: they are what fusion would add to the pool.", ""]
    for r in picks:
        lines += [f"### {r['title'][:120]}", "", f"`{r['query_source']}` · suggested: "
                  + (", ".join(r["suggested"]) if r["suggested"] else ("none" if r["suggested"] is not None else "not voted")), ""]
        for m in modes:
            adds = r["modes"][m]["additions"][:10]
            lines.append(f"- **{m}:** " + ("; ".join(
                f"{a['label']} ({a['score']:.2f}{', below cut' if a['tfidf'] == 'pool_below_cut' else ''})" for a in adds)
                or "none"))
        lines.append("")
    lines += ["FAST data: OCLC, ODC-By."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(run_dirs: list[Path], ws: Workspace, encoder: Encoder, model_name: str, modes: list[str],
        dense_n: int = DEFAULT_DENSE_N, out: Path | None = None, rebuild: bool = False,
        sample: int = 8, seed: int = 20261118, say=print) -> Path:
    if not ws.index_ready():
        sys.exit(f"No search index in {ws.index_dir}. Run `fastsub setup` first.")
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    say("Loading the search index...")
    try:
        vectorizer, tfidf, meta = load_index(str(ws.index_dir))
    except StaleIndexError as exc:
        sys.exit(str(exc))
    terms = meta["terms"]
    mats, dense_meta = {}, {}
    for m in modes:
        mats[m], dense_meta[m] = load_or_build_embeddings(ws, terms, encoder, model_name, m, rebuild, say)

    records: list[dict] = []
    q_secs: list[float] = []
    for rd in run_dirs:
        run_rec = json.loads((rd / "RUN.json").read_text(encoding="utf-8"))
        cid = (run_rec.get("collection") or {}).get("id") or (run_rec.get("harvest") or {}).get("collection_id")
        coll_dir = ws.collection_dir(cid)
        paths = item_paths(coll_dir)
        if not paths:
            sys.exit(f"No item records for {rd.name} in {coll_dir}. Run `fastsub compare` on that collection "
                     "once (or copy its collections/<id>/ folder into this workspace).")
        votes = votes_by_item(load_run_dir(rd))
        say(f"{rd.name}: {len(paths)} items")
        for p in paths:
            item = load_drum_item(p)
            t30 = [c.label for c in retrieve_for_item(item, vectorizer, tfidf, terms)]
            q = compose_query(item)
            pool = [t["label"] for t, _ in search_tfidf(q, vectorizer, tfidf, terms, top_n=RETRIEVAL_POOL_N)] if q.strip() else []
            t0 = time.time()
            qvec = encoder([query_text(item)])[0]
            dense = {m: [(terms[i], s) for i, s in dense_search(mats[m], qvec, dense_n)] for m in modes}
            q_secs.append(time.time() - t0)
            rec = compare_item(item, t30, pool, dense, votes.get(item["uuid"]))
            rec["collection"] = rd.name
            records.append(rec)

    out = out or ws.home / "dense-compare" / datetime.now().strftime("%Y-%m-%d %H%M")
    out.mkdir(parents=True, exist_ok=True)
    provenance = {"fastsub_version": __version__, "started_at": started, "model": model_name, "modes": modes,
                  "dense_n": dense_n, "tfidf_n": CANDIDATE_TOP_N,
                  "runs": [str(r) for r in run_dirs], "embeddings": dense_meta,
                  "items": len(records), "mean_query_seconds": round(float(np.mean(q_secs)), 4) if q_secs else None,
                  "fast_source_sha256": _source_sha(ws)}
    (out / "COMPARE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(summarize(records, modes, provenance, sample, seed), encoding="utf-8")
    with open(out / "items.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["collection", "item_title", "drum_link", "query_source", "n_suggested"]
                   + [f"{m} {k}" for m in modes for k in ("overlap", "suggested found", "additions not retrieved")])
        for r in records:
            row = [r["collection"], r["title"], ITEM_PAGE.format(uuid=r["item_id"]), r["query_source"],
                   "" if r["suggested"] is None else len(r["suggested"])]
            for m in modes:
                mm = r["modes"][m]
                row += [mm["overlap"], "" if mm["suggested_found"] is None else len(mm["suggested_found"]),
                        sum(a["tfidf"] == "not_retrieved" for a in mm["additions"])]
            w.writerow(row)
    with open(out / "additions.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["collection", "item_title", "drum_link", "query_source", "text_mode", "dense_rank",
                    "label", "dense_score", "tfidf", "usage_wc", "broader"])
        for r in records:
            for m in modes:
                for a in r["modes"][m]["additions"]:
                    w.writerow([r["collection"], r["title"], ITEM_PAGE.format(uuid=r["item_id"]), r["query_source"],
                                m, a["rank"], a["label"], a["score"], a["tfidf"], a["usage_wc"], a["broader"]])
    say(f"Wrote {out}")
    return out


def resolve_run_dir(rd: Path, ws: Workspace) -> Path:
    """A run folder given as a path, or as a bare name inside <home>/runs."""
    for cand in (rd, ws.runs_dir / rd):
        if (cand / "RUN.json").exists():
            return cand
    raise FileNotFoundError(f"no run folder with a RUN.json at {rd} or {ws.runs_dir / rd}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m fastsub.compare_dense", description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+", type=Path,
                    help="run folders from `fastsub compare`: a full path, or a folder name inside <home>/runs")
    ap.add_argument("--home", help="workspace folder (default: $FASTSUB_HOME or ~/FAST Subject Assistant)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--text", choices=("label", "context", "both"), default="both")
    ap.add_argument("--device", default=None, help="cuda, cpu or mps (default: best available)")
    ap.add_argument("--batch", type=int, default=256, help="encoding batch size")
    ap.add_argument("--dense-n", type=int, default=DEFAULT_DENSE_N)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--rebuild", action="store_true", help="re-encode the vocabulary even if cached")
    ap.add_argument("--sample", type=int, default=8, help="items shown in full in summary.md")
    ap.add_argument("--seed", type=int, default=20261118)
    args = ap.parse_args(argv)
    ws = Workspace.open(args.home)
    try:
        run_dirs = [resolve_run_dir(rd, ws) for rd in args.run_dirs]
    except FileNotFoundError as exc:
        ap.error(str(exc))
    device = args.device or default_device()
    print(f"Model {args.model} on {device}")
    enc = sbert_encoder(args.model, device, args.batch)
    modes = list(MODES) if args.text == "both" else [args.text]
    run(run_dirs, ws, enc, args.model, modes, args.dense_n, args.out, args.rebuild, args.sample, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
