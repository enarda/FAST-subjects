"""v0.4.0 verification report (phase4-retrieval-revisions.md).

Runs the same DRUM items through retrieval twice and prints the signals the
revision doc names, side by side:

  before: an index built before v0.4.0 (no stop words), beta 0.15, no cap
  after : an index built with v0.4.0 params, beta RERANK_BETA, MAX_PER_BASE_LABEL

Usage (from the directory that contains fastsub/):
  python -m fastsub.verify_phase4_revisions \
      --before-index OLD_INDEX_DIR --after-index NEW_INDEX_DIR \
      --harvest-dir harvest/ --collection-json collection.json [--limit N]

--harvest-dir holds <handle>/*.json as in the Phase 4 test; items with no
usable text resolve against --collection-json (a DSpace collection object).
Also prints the labels left unretrievable by stop-word removal in the new
index, and a stop-word-edge table (how often each of will/can/own/over/under/
no/not occurs in labels, for the pending R1 decision).

"Function-word pair" = a label with two adjacent tokens that are both stop
words (of the, and the, in the, to the ...). This is broader than the phrase
list behind the 47.9% / 30.6% figures in the revision doc; compare before and
after on this definition, not against those two numbers.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import re
from pathlib import Path

from .constants import CANDIDATE_TOP_N, MAX_PER_BASE_LABEL, RERANK_BETA
from .drum import collection_from_json, compose_query_input, load_drum_item
from .indexing import _STOP_WORDS, load_index, unretrievable_terms
from .retrieve import retrieve_for_item

_TOK = re.compile(r"(?u)\b\w[\w'-]*\b")
EDGE_WORDS = ("will", "can", "own", "over", "under", "no", "not")
HUB_SHARE = 0.25


def has_function_word_pair(label: str) -> bool:
    t = _TOK.findall(label.lower())
    return any(a in _STOP_WORDS and b in _STOP_WORDS for a, b in zip(t, t[1:]))


def signals(sets: dict[str, list]) -> dict:
    """sets: item_id -> list[FastCandidate]."""
    n_items = len(sets)
    rows = [c for cs in sets.values() for c in cs]
    per_label_items = collections.Counter()
    for cs in sets.values():
        for lab in {c.label for c in cs}:
            per_label_items[lab] += 1
    hubs = {lab for lab, k in per_label_items.items() if k / n_items >= HUB_SHARE}
    flips = sum(
        1 for cs in sets.values()
        if cs and cs[0].label != max(cs, key=lambda c: c.lexical_score).label
    )
    base_max = [
        max(collections.Counter(c.base_label for c in cs).values()) for cs in sets.values() if cs
    ]
    return {
        "items": n_items,
        "rows": len(rows),
        "rows_per_item": len(rows) / n_items if n_items else 0,
        "function_word_pair_share": sum(has_function_word_pair(c.label) for c in rows) / max(len(rows), 1),
        "hub_row_share": sum(c.label in hubs for c in rows) / max(len(rows), 1),
        "hub_labels": sorted(hubs, key=lambda l: -per_label_items[l])[:10],
        "top1_flips_vs_lexical": flips,
        "items_one_base_ge8": sum(m >= 8 for m in base_max),
        "max_rows_one_base": max(base_max) if base_max else 0,
        "items_under_top_n": sum(len(cs) < CANDIDATE_TOP_N for cs in sets.values()),
    }


def load_items(harvest_dir: str, collection_json: str, limit: int | None) -> list[dict]:
    coll = collection_from_json(json.loads(Path(collection_json).read_text(encoding="utf-8")))
    paths = sorted(glob.glob(str(Path(harvest_dir) / "*" / "*.json")))
    if limit:
        paths = paths[:limit]
    return [compose_query_input(load_drum_item(p), coll) for p in paths]


def run(items, index_dir, **kw) -> dict[str, list]:
    vec, mat, meta = load_index(index_dir)
    return {
        it["uuid"]: retrieve_for_item(it, vec, mat, meta["terms"], **kw) for it in items
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before-index", required=True)
    ap.add_argument("--after-index", required=True)
    ap.add_argument("--harvest-dir", required=True)
    ap.add_argument("--collection-json", required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    items = load_items(a.harvest_dir, a.collection_json, a.limit)
    before = signals(run(items, a.before_index, beta=0.15, max_per_base=None))
    after = signals(run(items, a.after_index, beta=RERANK_BETA, max_per_base=MAX_PER_BASE_LABEL))

    print(f"{'signal':32}{'before':>14}{'after':>14}")
    for k in before:
        if k == "hub_labels":
            continue
        b, c = before[k], after[k]
        f = (lambda v: f"{v:.3f}") if isinstance(b, float) else str
        print(f"{k:32}{f(b):>14}{f(c):>14}")
    print("\nhub labels before:", before["hub_labels"])
    print("hub labels after :", after["hub_labels"])

    _, mat, meta = load_index(a.after_index)
    dead = unretrievable_terms(mat, meta["terms"])
    print(f"\nunretrievable after stop words: {len(dead)}")
    for t in dead[:50]:
        print(f"  {t['fast_id']}  {t['label']}")

    print("\nstop-word edge words, labels containing each (all active terms):")
    for w in EDGE_WORDS:
        hits = [t["label"] for t in meta["terms"] if w in _TOK.findall(t["label"].lower())]
        print(f"  {w:6}{len(hits):>7}   e.g. {hits[:3]}")


if __name__ == "__main__":
    main()
