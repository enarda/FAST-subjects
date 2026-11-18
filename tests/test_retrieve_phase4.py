"""Phase 4 wiring tests.

Two layers:
  1. Unit tests on compose_query / rerank_by_usage as pure functions —
     no index involved, weight arithmetic checked directly.
  2. Integration smoke test: all 99 real Archaeology in Annapolis items
     (harvest.zip) through load_drum_item ->
     retrieve_for_item, against the 20-record sample fixture index.
     Proves the plumbing, not retrieval quality — the fixture index is
     20 unrelated FAST terms, not the real vocabulary.

Repository note: the integration test reads fixtures that are not in the
repository (the harvested DRUM items and fast_topical_sample.jsonl). It is
skipped when they are absent. The skipif guard is the only change from the
project copy.
"""

from __future__ import annotations

import glob
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root -> fastsub

import pytest

from fastsub.constants import QUERY_WEIGHTS, RERANK_BETA
from fastsub.drum import load_drum_item
from fastsub.indexing import build_tfidf_index, load_normalized_jsonl
from fastsub.retrieve import compose_query, rerank_by_usage, retrieve_for_item

HARVEST_DIR = Path("/home/claude/harvest_extract/harvest")
SAMPLE_JSONL = Path("/home/claude/fast_topical_sample.jsonl")

# ---------------------------------------------------------------------------
# Unit: compose_query
# ---------------------------------------------------------------------------

def test_compose_query_weights_title_subjects_abstract():
    item = {
        "title": "T",
        "subjects": ["S1", "S2"],
        "abstract": "A",
        "query_source": "item_abstract",
    }
    q = compose_query(item)
    parts = q.split(". ")
    assert parts.count("T") == QUERY_WEIGHTS["title"] == 3
    assert parts.count("S1; S2") == QUERY_WEIGHTS["subjects"] == 2
    assert parts.count("A") == QUERY_WEIGHTS["abstract"] == 1


def test_compose_query_title_subjects_tier_uses_title_and_keywords_only():
    # v0.5.0: no collection text is substituted for an item with no abstract.
    item = {"title": "T", "subjects": ["S1"], "abstract": None, "query_source": "title_subjects"}
    assert compose_query(item).split(". ") == ["T"] * 3 + ["S1"] * 2


def test_compose_query_missing_fields_omitted():
    item = {"title": None, "subjects": [], "abstract": None, "query_source": None}
    assert compose_query(item) == ""


def test_compose_query_zero_weight_drops_slot():
    item = {"title": "T", "subjects": [], "abstract": "A", "query_source": "item_abstract"}
    q = compose_query(item, weights={"title": 3, "subjects": 2, "abstract": 0})
    assert "A" not in q.split(". ")


# ---------------------------------------------------------------------------
# Unit: rerank_by_usage
# ---------------------------------------------------------------------------

def test_rerank_formula_matches_spec():
    terms = [({"usage_wc": 100}, 0.5), ({"usage_wc": 0}, 0.5)]
    out = rerank_by_usage(terms, beta=RERANK_BETA)
    by_usage100 = next(f for t, l, f in out if t["usage_wc"] == 100)
    expected = 0.5 * (1 + RERANK_BETA * math.log1p(100))
    assert math.isclose(by_usage100, expected, rel_tol=1e-9)


def test_rerank_never_demotes_below_lexical_only_order_when_usage_zero():
    # usage_wc = 0 -> log1p(0) = 0 -> final == lexical exactly
    terms = [({"usage_wc": 0}, 0.7)]
    out = rerank_by_usage(terms)
    _, lexical, final = out[0]
    assert final == lexical


def test_rerank_sorts_descending_by_final_not_lexical():
    # Lower lexical, huge usage should be able to overtake higher lexical, zero usage
    terms = [({"usage_wc": 0}, 0.20), ({"usage_wc": 100000}, 0.19)]
    out = rerank_by_usage(terms, beta=0.2)
    assert out[0][0]["usage_wc"] == 100000  # usage boost won the reorder


def test_rerank_hard_gate_rejects_nonpositive_lexical():
    with pytest.raises(AssertionError):
        rerank_by_usage([({"usage_wc": 5}, 0.0)])


# ---------------------------------------------------------------------------
# Integration: real harvest -> real (fetched) collection fallback -> fixture index
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not (HARVEST_DIR.exists() and SAMPLE_JSONL.exists()),
    reason="needs the harvested Archaeology in Annapolis items and fast_topical_sample.jsonl",
)
def test_full_path_against_real_harvest():
    # Now sourced from the real fastsub.indexing (Phase 2), not a disposable
    # stand-in -- still only 20 sample records, so still a wiring proof,
    # not a quality one, but the code path is the real one now.
    sample_records = load_normalized_jsonl(SAMPLE_JSONL)
    vectorizer, tfidf_matrix, records = build_tfidf_index(sample_records, verbose=False)

    paths = sorted(glob.glob(str(HARVEST_DIR / "*" / "*.json")))
    assert len(paths) == 99

    source_counts = {"item_abstract": 0, "item_description": 0, "title_subjects": 0}
    total_candidates = 0
    sample_by_tier = {}

    for p in paths:
        item = load_drum_item(p)
        source_counts[item["query_source"]] = source_counts.get(item["query_source"], 0) + 1

        candidates = retrieve_for_item(item, vectorizer, tfidf_matrix, records, top_n=30)
        total_candidates += len(candidates)

        if item["query_source"] not in sample_by_tier:
            sample_by_tier[item["query_source"]] = (item, candidates)

        # Structural checks on every non-empty result
        for c in candidates:
            assert c.lexical_score > 0  # hard gate held all the way through
            assert c.final_score >= c.lexical_score  # rerank never demotes
            assert isinstance(c.label, str) and c.label

        # top_n respected
        assert len(candidates) <= 30

    # Matches the todo's recorded full-collection distribution exactly
    assert source_counts["item_abstract"] == 87
    assert source_counts["item_description"] == 1
    assert source_counts["title_subjects"] == 11

    print(f"\n99/99 items processed, {total_candidates} total candidates returned")
    for tier, (item, candidates) in sample_by_tier.items():
        top = candidates[0] if candidates else None
        print(
            f"  [{tier}] '{item['title'][:60]}...' "
            f"-> top: {top.label if top else '(none)'} "
            f"(lexical={top.lexical_score:.3f}, final={top.final_score:.3f})"
            if top else f"  [{tier}] '{item['title'][:60]}...' -> no candidates"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
