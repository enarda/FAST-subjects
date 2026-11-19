"""Candidate-pool audit: a read-only check, outside the pipeline.

Answers two open questions about the TF-IDF candidate pool, on the real
index and real items, in one pass:

1. Displaced main headings. Does a plain heading (no subdivisions) that
   TF-IDF found fall out of the top 30 while subdivisions of the same base
   label stay in? Each case is classified by cause:
     cap    the heading was inside the reranked top 30 and
            cap_per_base_label (MAX_PER_BASE_LABEL) removed it
     score  it ranked below 30 on lexical score and usage alone
   Hypothesis under test: compose_text gives subdivided records base_label
   x2 on top of label x3, while the plain heading's document is diluted by
   its variants, so `X--Y` can outscore `X` itself.

2. Crowding under the Geographic veto (facet plan, open item B). Applies
   the mode-C veto (Geographic mentions; ruling of 2026-11-18) to the
   100-row pool after the usage rerank and before the cap, as the plan
   places it, and reports how many of the 30 slots survive. Then masks
   the claimed spans out of the query, retrieves again, and compares, so
   the mask-or-not decision rests on measured backfill.

Mode C, as audited on 2026-11-18 (claude/veto_audit_geographic.py): a
mention is a run of tokens matching the last path element of an active
FASTGeographic 151 or 451 (with and without a trailing qualifier), longest
match first, every token capitalized (connectors excepted). A one-token
mention counts only if it is not sentence-initial or in a title, unless the
same token is claimed mid-sentence elsewhere in the item; and only through
a record whose preferred name is top-level or whose path has an ancestor
that also occurs in the item. A candidate is vetoed when its label and
variants share at least one token with the item and every occurrence of
every shared token lies inside a mention. (Variants count from 0.5.2: the
first real run showed `Cooking, American--Western style` and similar
headings surviving the veto in unrelated "United States" items; none of
their label words occur in those items, so they matched through variants,
by inference.) When the matcher moves into the pipeline, it moves from
here.

Usage:
  python -m fastsub.audit_pool RUN_DIR [RUN_DIR ...] --geo-file PATH
      [--home PATH] [--out DIR] [--examples 25]

RUN_DIR is a full path or a run folder's name inside <home>/runs; items
come from that run's collection in the workspace. PATH is
FASTGeographic.marcxml or the OCLC .zip. Writes
<home>/pool-audit/<stamp>/: summary.md, displaced.csv, crowding.csv,
AUDIT.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from lxml import etree
from sklearn.feature_extraction.text import strip_accents_unicode

from .compare_dense import resolve_run_dir
from .constants import CANDIDATE_TOP_N, MAX_PER_BASE_LABEL, __version__
from .drum import load_drum_item
from .harvest import ITEM_PAGE, item_paths
from .indexing import _STOP_WORDS, _TFIDF_PARAMS, StaleIndexError, load_index
from .retrieve import RETRIEVAL_POOL_N, cap_per_base_label, compose_query, rerank_by_usage, search_tfidf
from .workspace import Workspace

TOKEN = re.compile(_TFIDF_PARAMS["token_pattern"])
NS = "{http://www.loc.gov/MARC21/slim}"
MAX_SPAN = 8
CONNECTORS = frozenset({"of", "the", "de", "la", "le", "du", "des", "and", "del", "da", "di",
                        "von", "van", "upon", "on", "in", "y", "al", "el"})
QUAL = re.compile(r"\s*\([^)]*\)\s*$")


def fold(t: str) -> str:
    return strip_accents_unicode(t.lower())


def toks(text: str | None) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in TOKEN.finditer(text or "")]


# ---------------------------------------------------------------------------
# Geographic mention dictionary
# ---------------------------------------------------------------------------

def _open_marcxml(path: Path):
    if zipfile.is_zipfile(path):
        zf = zipfile.ZipFile(path)
        name = next(n for n in zf.namelist() if n.lower().endswith((".marcxml", ".xml")))
        return zf.open(name)
    return open(path, "rb")


def build_geo_dict(path: Path) -> tuple[dict, int]:
    """folded token tuple -> {(fast_id, label, top_preferred, ancestor_token_tuples)}."""
    d: dict = defaultdict(set)
    n = 0
    with _open_marcxml(path) as fh:
        for _, rec in etree.iterparse(fh, events=("end",), tag=NS + "record"):
            if (rec.findtext(NS + "leader") or "")[5:6] in ("c", "n"):
                main = rec.find(f"{NS}datafield[@tag='151']")
                if main is not None:
                    n += 1
                    fid = rec.findtext(f"{NS}controlfield[@tag='001']") or ""
                    parts = [sf.text or "" for sf in main.iter(NS + "subfield") if sf.get("code") in "az"]
                    label = "--".join(parts)
                    anc = tuple(tuple(fold(t) for t, _, _ in toks(QUAL.sub("", a))) for a in parts[:-1])
                    names = {(parts[-1], True)}
                    for df in rec.findall(f"{NS}datafield[@tag='451']"):
                        vp = [sf.text or "" for sf in df.iter(NS + "subfield") if sf.get("code") in "az"]
                        if vp:
                            names.add((vp[-1], False))
                    for nm, pref in list(names):
                        names.add((QUAL.sub("", nm), pref))
                    for nm, pref in names:
                        key = tuple(fold(t) for t, _, _ in toks(nm))
                        if key and len(key) <= MAX_SPAN and not all(k in _STOP_WORDS or len(k) < 2 for k in key):
                            d[key].add((fid, label, len(parts) == 1 and pref, anc))
            rec.clear()
            while rec.getprevious() is not None:
                del rec.getparent()[0]
    return dict(d), n


# ---------------------------------------------------------------------------
# Mentions and the veto
# ---------------------------------------------------------------------------

FIELDS = ("title", "keywords", "abstract")


def item_fields(item: dict) -> dict[str, str]:
    return {"title": item.get("title") or "", "keywords": "; ".join(item.get("subjects") or []),
            "abstract": item.get("abstract") or ""}


def token_stream(fields: dict[str, str]) -> list[dict]:
    stream = []
    for f in FIELDS:
        text = fields[f]
        for i, (t, a, b) in enumerate(toks(text)):
            before = text[:a].rstrip()
            initial = i == 0 or before.endswith((".", "!", "?", ":", ";"))
            stream.append({"field": f, "i": i, "fold": fold(t), "orig": t, "start": a, "end": b, "initial": initial})
    return stream


def find_mentions(fields: dict[str, str], geo: dict) -> tuple[list[dict], list[dict]]:
    """Mode-C mentions: [{field, i0, i1, surface, headings}], plus the token stream."""
    stream = token_stream(fields)
    folded = [s["fold"] for s in stream]

    def occurs(seq: tuple) -> bool:
        n = len(seq)
        return n > 0 and any(tuple(folded[k:k + n]) == seq for k in range(len(folded) - n + 1))

    midcap = {s["fold"] for s in stream if s["field"] != "title" and s["orig"][:1].isupper() and not s["initial"]}
    by_field = defaultdict(list)
    for s in stream:
        by_field[s["field"]].append(s)

    def scan(confirmed: set) -> list[dict]:
        out = []
        for f, seq in by_field.items():
            i = 0
            while i < len(seq):
                hit = None
                for L in range(min(MAX_SPAN, len(seq) - i), 0, -1):
                    w = seq[i:i + L]
                    key = tuple(x["fold"] for x in w)
                    if key not in geo:
                        continue
                    if not all(x["orig"][:1].isupper() or x["fold"] in CONNECTORS for x in w):
                        continue
                    if not (w[0]["orig"][:1].isupper() and w[-1]["orig"][:1].isupper()):
                        continue
                    heads = geo[key]
                    if L == 1:
                        if key[0] not in confirmed and (w[0]["initial"] or (f == "title" and key[0] not in midcap)):
                            continue
                        heads = {h for h in heads if h[2] or any(occurs(a) for a in h[3])}
                        if not heads:
                            continue
                    hit = {"field": f, "i0": i, "i1": i + L, "surface": " ".join(x["orig"] for x in w),
                           "headings": sorted(h[1] for h in heads), "key": key}
                    break
                if hit:
                    out.append(hit)
                    i = hit["i1"]
                else:
                    i += 1
        return out

    first = scan(set())
    confirmed = {m["key"][0] for m in first if m["i1"] - m["i0"] == 1}
    return scan(confirmed), stream


def vetoed(term: dict | str, mentions: list[dict], stream: list[dict]) -> bool:
    """term: a vocabulary record (label and variants count, since TF-IDF
    matched on both) or a bare label."""
    texts = [term] if isinstance(term, str) else [term["label"], *(term.get("variants") or [])]
    lab = {fold(t) for x in texts for t, _, _ in toks(x)} - _STOP_WORDS
    occ = defaultdict(list)
    for s in stream:
        if s["fold"] not in _STOP_WORDS:
            occ[s["fold"]].append((s["field"], s["i"]))
    shared = lab & set(occ)
    if not shared:
        return False
    inside = {(m["field"], j) for m in mentions for j in range(m["i0"], m["i1"])}
    return all(o in inside for t in shared for o in occ[t])


def masked_item(item: dict, mentions: list[dict], stream: list[dict]) -> dict:
    """The item with every mention's characters blanked, field by field."""
    fields = item_fields(item)
    cuts = defaultdict(list)
    by_pos = {(s["field"], s["i"]): s for s in stream}
    for m in mentions:
        cuts[m["field"]].append((by_pos[(m["field"], m["i0"])]["start"], by_pos[(m["field"], m["i1"] - 1)]["end"]))
    for f, spans in cuts.items():
        text = fields[f]
        for a, b in sorted(spans, reverse=True):
            text = text[:a] + " " * (b - a) + text[b:]
        fields[f] = text
    return {**item, "title": fields["title"],
            "subjects": [s.strip() for s in fields["keywords"].split(";") if s.strip()] if fields["keywords"] else [],
            "abstract": fields["abstract"] or None}


# ---------------------------------------------------------------------------
# Per-item audit
# ---------------------------------------------------------------------------

def _pool(item: dict, vectorizer, matrix, terms) -> list[tuple[dict, float, float]]:
    q = compose_query(item)
    if not q.strip():
        return []
    return rerank_by_usage(search_tfidf(q, vectorizer, matrix, terms, top_n=RETRIEVAL_POOL_N))


def displaced(pool: list, top: list) -> list[dict]:
    """Plain headings in the pool, absent from the top 30, whose base label
    has subdivisions in the top 30."""
    top_labels = {r[0]["label"] for r in top}
    sub_bases = Counter(r[0].get("base_label") for r in top if r[0].get("subdivisions"))
    uncapped = {r[0]["label"] for r in pool[:CANDIDATE_TOP_N]}
    lex_rank = {r[0]["label"]: k for k, r in enumerate(sorted(pool, key=lambda r: -r[1]), 1)}
    out = []
    for k, (t, lex, fin) in enumerate(pool, 1):
        if t.get("subdivisions") or t["label"] in top_labels or not sub_bases.get(t["label"]):
            continue
        subs = [r for r in top if r[0].get("base_label") == t["label"] and r[0].get("subdivisions")]
        out.append({"label": t["label"], "cause": "cap" if t["label"] in uncapped else "score",
                    "rerank_rank": k, "lexical_rank": lex_rank[t["label"]], "lexical": round(lex, 4),
                    "usage_wc": t.get("usage_wc", 0) or 0, "n_variants": len(t.get("variants") or []),
                    "subdivisions_in_top": len(subs), "best_subdivision": subs[0][0]["label"],
                    "best_subdivision_lexical": round(subs[0][1], 4)})
    return out


def audit_item(item: dict, vectorizer, matrix, terms, geo: dict) -> dict:
    pool = _pool(item, vectorizer, matrix, terms)
    top = cap_per_base_label(pool, MAX_PER_BASE_LABEL, CANDIDATE_TOP_N)
    mentions, stream = find_mentions(item_fields(item), geo)
    keep = [r for r in pool if not vetoed(r[0], mentions, stream)]
    top_veto = cap_per_base_label(keep, MAX_PER_BASE_LABEL, CANDIDATE_TOP_N)
    rec = {"item_id": item["uuid"], "title": item.get("title") or "", "query_source": item["query_source"],
           "displaced": displaced(pool, top), "mentions": sorted({m["surface"] for m in mentions}),
           "pool": len(pool), "top": len(top),
           "vetoed_in_pool": len(pool) - len(keep),
           "vetoed_in_top": sum(1 for r in top if vetoed(r[0], mentions, stream)),
           "top_after_veto": len(top_veto), "mask": None}
    if mentions:
        mitem = masked_item(item, mentions, stream)
        mpool = _pool(mitem, vectorizer, matrix, terms)
        mkeep = [r for r in mpool if not vetoed(r[0], mentions, stream)]
        top_mask = cap_per_base_label(mkeep, MAX_PER_BASE_LABEL, CANDIDATE_TOP_N)
        veto_labels = [r[0]["label"] for r in top_veto]
        mask_labels = [r[0]["label"] for r in top_mask]
        rec["mask"] = {"top": len(top_mask), "overlap": len(set(veto_labels) & set(mask_labels)),
                       "mask_only": [l for l in mask_labels if l not in set(veto_labels)],
                       "veto_only": [l for l in veto_labels if l not in set(mask_labels)]}
    return rec


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def summarize(recs: list[dict], prov: dict, n_examples: int) -> str:
    n = len(recs)
    disp = [(r, d) for r in recs for d in r["displaced"]]
    by_cause = Counter(d["cause"] for _, d in disp)
    items_disp = sum(1 for r in recs if r["displaced"])
    lines = ["# Candidate-pool audit", "",
             f"fastsub {__version__} · {prov['started_at']} · {n} items · pool {RETRIEVAL_POOL_N} · top {CANDIDATE_TOP_N} · "
             f"cap {MAX_PER_BASE_LABEL} per base label", "",
             "Runs: " + "; ".join(f"`{x}`" for x in prov["runs"]), "",
             "## 1. Displaced main headings", "",
             "A plain heading in the 100-row pool, missing from the top 30, while subdivisions of the same base label are in it. "
             "*cap*: it was inside the reranked top 30 and the per-base-label cap removed it. *score*: it ranked below 30 before the cap.", "",
             "| items affected | headings displaced | by cap | by score |", "|---:|---:|---:|---:|",
             f"| {items_disp} of {n} | {len(disp)} | {by_cause['cap']} | {by_cause['score']} |", "",
             f"Examples (top {n_examples} by usage):", "",
             "| item | heading | cause | rerank rank | lexical | variants | best subdivision in top 30 | its lexical |",
             "|---|---|---|---:|---:|---:|---|---:|"]
    for r, d in sorted(disp, key=lambda x: -x[1]["usage_wc"])[:n_examples]:
        lines.append(f"| {r['title'][:50]} | {d['label']} | {d['cause']} | {d['rerank_rank']} | {d['lexical']} | "
                     f"{d['n_variants']} | {d['best_subdivision']} | {d['best_subdivision_lexical']} |")
    with_m = [r for r in recs if r["mentions"]]
    short = [r for r in recs if r["top_after_veto"] < r["top"]]
    dist = Counter(min(r["vetoed_in_top"], 10) for r in recs)
    lines += ["", "## 2. Crowding under the Geographic veto (mode C)", "",
              "Veto applied to the reranked 100-row pool before the cap; the pool backfills. *Short* = fewer than 30 "
              "candidates survive, so the pool ran out.", "",
              "| items with a mention | items with a veto in the top 30 | vetoed rows in pools | items short after veto |",
              "|---:|---:|---:|---:|",
              f"| {len(with_m)} | {sum(1 for r in recs if r['vetoed_in_top'])} | {sum(r['vetoed_in_pool'] for r in recs)} | {len(short)} |", "",
              "Vetoed rows in the original top 30, per item (10 = 10 or more): "
              + ", ".join(f"{k}: {v}" for k, v in sorted(dist.items())), ""]
    if short:
        lines += ["Items short after the veto:", "", "| item | mentions | vetoed in pool | left after veto | after mask |",
                  "|---|---|---:|---:|---:|"]
        for r in sorted(short, key=lambda r: r["top_after_veto"]):
            lines.append(f"| {r['title'][:60]} | {', '.join(r['mentions'])[:60]} | {r['vetoed_in_pool']} | "
                         f"{r['top_after_veto']} | {r['mask']['top'] if r['mask'] else '–'} |")
        lines.append("")
    masked = [r for r in with_m if r["mask"]]
    if masked:
        lines += ["### Mask compared with veto", "",
                  "Same items, query re-run with the mentions blanked (veto still applied). *Mask-only* headings are what "
                  "masking would add over veto-and-backfill.", "",
                  f"Items: {len(masked)} · mean overlap of the two top-30 sets: "
                  f"{sum(r['mask']['overlap'] for r in masked) / len(masked):.1f} · items where mask fills more slots: "
                  f"{sum(1 for r in masked if r['mask']['top'] > r['top_after_veto'])}", "",
                  "Heaviest items (most vetoed rows in the original top 30):", ""]
        for r in sorted(masked, key=lambda r: -r["vetoed_in_top"])[:10]:
            lines += [f"- **{r['title'][:90]}** (mentions: {', '.join(r['mentions'])[:80]}; vetoed in top 30: "
                      f"{r['vetoed_in_top']}; after veto {r['top_after_veto']}, after mask {r['mask']['top']})",
                      f"  - mask-only: {'; '.join(r['mask']['mask_only'][:8]) or 'none'}",
                      f"  - veto-only: {'; '.join(r['mask']['veto_only'][:8]) or 'none'}"]
        lines.append("")
    lines += ["FAST data: OCLC, ODC-By."]
    return "\n".join(lines) + "\n"


def run(run_dirs: list[Path], ws: Workspace, geo_file: Path, out: Path | None = None,
        n_examples: int = 25, say=print) -> Path:
    if not ws.index_ready():
        sys.exit(f"No search index in {ws.index_dir}. Run `fastsub setup` first.")
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    say("Loading the search index...")
    try:
        vectorizer, matrix, meta = load_index(str(ws.index_dir))
    except StaleIndexError as exc:
        sys.exit(str(exc))
    terms = meta["terms"]
    say(f"Reading Geographic names from {geo_file.name}...")
    t0 = time.time()
    geo, n_geo = build_geo_dict(geo_file)
    say(f"  {n_geo:,} active records, {len(geo):,} names ({time.time() - t0:.0f}s)")
    recs = []
    for rd in run_dirs:
        run_rec = json.loads((rd / "RUN.json").read_text(encoding="utf-8"))
        cid = (run_rec.get("collection") or {}).get("id") or (run_rec.get("harvest") or {}).get("collection_id")
        paths = item_paths(ws.collection_dir(cid))
        if not paths:
            sys.exit(f"No item records for {rd.name} in {ws.collection_dir(cid)}.")
        say(f"{rd.name}: {len(paths)} items")
        for p in paths:
            r = audit_item(load_drum_item(p), vectorizer, matrix, terms, geo)
            r["collection"] = rd.name
            recs.append(r)
    out = out or ws.home / "pool-audit" / datetime.now().strftime("%Y-%m-%d %H%M")
    out.mkdir(parents=True, exist_ok=True)
    src = json.loads(ws.source_record.read_text(encoding="utf-8")) if ws.source_record.exists() else {}
    prov = {"fastsub_version": __version__, "started_at": started, "runs": [str(r) for r in run_dirs],
            "geo_file": str(geo_file), "geo_active_records": n_geo, "geo_names": len(geo),
            "fast_source_sha256": src.get("source_sha256"), "pool": RETRIEVAL_POOL_N, "top": CANDIDATE_TOP_N,
            "max_per_base_label": MAX_PER_BASE_LABEL, "items": len(recs), "claim_rule": "mode C (2026-11-18)"}
    (out / "AUDIT.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(summarize(recs, prov, n_examples), encoding="utf-8")
    with open(out / "displaced.csv", "w", newline="", encoding="utf-8-sig") as fh:
        cols = ["label", "cause", "rerank_rank", "lexical_rank", "lexical", "usage_wc", "n_variants",
                "subdivisions_in_top", "best_subdivision", "best_subdivision_lexical"]
        w = csv.writer(fh)
        w.writerow(["collection", "item_title", "drum_link", "query_source"] + cols)
        for r in recs:
            for d in r["displaced"]:
                w.writerow([r["collection"], r["title"], ITEM_PAGE.format(uuid=r["item_id"]), r["query_source"]]
                           + [d[c] for c in cols])
    with open(out / "crowding.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["collection", "item_title", "drum_link", "query_source", "mentions", "pool", "vetoed_in_pool",
                    "vetoed_in_top30", "top_after_veto", "top_after_mask", "veto_mask_overlap", "mask_only", "veto_only"])
        for r in recs:
            m = r["mask"] or {}
            w.writerow([r["collection"], r["title"], ITEM_PAGE.format(uuid=r["item_id"]), r["query_source"],
                        "; ".join(r["mentions"]), r["pool"], r["vetoed_in_pool"], r["vetoed_in_top"],
                        r["top_after_veto"], m.get("top", ""), m.get("overlap", ""),
                        "; ".join(m.get("mask_only", [])), "; ".join(m.get("veto_only", []))])
    say(f"Wrote {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m fastsub.audit_pool", description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+", type=Path,
                    help="run folders from `fastsub compare`: a full path, or a folder name inside <home>/runs")
    ap.add_argument("--geo-file", type=Path, required=True, help="FASTGeographic.marcxml or its OCLC .zip")
    ap.add_argument("--home")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--examples", type=int, default=25)
    args = ap.parse_args(argv)
    if not args.geo_file.exists():
        ap.error(f"{args.geo_file} does not exist")
    ws = Workspace.open(args.home)
    try:
        run_dirs = [resolve_run_dir(rd, ws) for rd in args.run_dirs]
    except FileNotFoundError as exc:
        ap.error(str(exc))
    run(run_dirs, ws, args.geo_file, args.out, args.examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
