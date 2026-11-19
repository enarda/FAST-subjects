"""v0.4.0 retrieval revisions (phase4-retrieval-revisions.md): R1 stop words,
R2 rerank beta, R3 per-base_label cap. Self-contained: synthetic FAST-shaped
records, no harvest or sample fixtures."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from fastsub.constants import CANDIDATE_TOP_N, MAX_PER_BASE_LABEL, RERANK_BETA
from fastsub.indexing import (
    _STOP_WORDS,
    _TFIDF_PARAMS,
    build_tfidf_index,
    compose_text,
    unretrievable_terms,
)
from fastsub.retrieve import cap_per_base_label, lift_plain_headings, retrieve_for_item


def rec(fid, label, base=None, subs=None, usage=0, variants=None):
    return {
        "fast_id": fid, "uri": f"http://id.worldcat.org/fast/{fid}", "facet": "topical",
        "label": label, "base_label": base or label, "subdivisions": subs or [],
        "variants": variants or [], "usage_wc": usage, "status": "active",
    }


# ---------------------------------------------------------------------------
# R1
# ---------------------------------------------------------------------------

def test_stop_list_is_the_154_word_english_list():
    assert len(_STOP_WORDS) == 154
    assert {"the", "of", "and", "in", "to", "at", "that"} <= _STOP_WORDS


@pytest.mark.parametrize("word", ["sea", "sin", "son", "art", "law", "war", "oil", "tax",
                                   "literature", "information", "evidence", "work", "form", "review"])
def test_content_words_not_stopped(word):
    # Spanish list, _DOMAIN_EXTRAS and the len>=4 rule were deliberately left out
    assert word not in _STOP_WORDS


def test_analyzer_drops_function_words_and_bridges_bigrams():
    an = TfidfVectorizer(**_TFIDF_PARAMS).build_analyzer()
    assert an("Children of the mentally ill") == [
        "children", "mentally", "ill", "children mentally", "mentally ill"]
    # no function-word bigram survives
    assert not any(t.split()[0] in _STOP_WORDS or t.split()[-1] in _STOP_WORDS
                   for t in an("Slavery and the church") if " " in t)


def test_symmetric_fit_and_transform_sees_same_tokens_after_pickle(tmp_path):
    from fastsub.indexing import load_index, save_index
    recs = [rec("1", "Slavery and the church"), rec("2", "Archaeology")]
    vec, mat, meta = build_tfidf_index(recs, verbose=False)
    save_index(vec, mat, meta, str(tmp_path), verbose=False)
    vec2, _, _ = load_index(str(tmp_path))
    q = "the slavery of the church"
    assert (vec2.transform([q]) != vec.transform([q])).nnz == 0
    assert vec2.build_analyzer()(q) == vec.build_analyzer()(q)


def test_no_sklearn_stopword_consistency_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TfidfVectorizer(**_TFIDF_PARAMS).fit(["Slavery and the church", "Archaeology"])


def test_pure_function_word_query_retrieves_nothing():
    recs = [rec("1", "Slavery and the church"), rec("2", "Children of the mentally ill"),
            rec("3", "At (The English word)"), rec("4", "Archaeology")]
    vec, mat, meta = build_tfidf_index(recs, verbose=False)
    item = {"title": "of the and in to at", "subjects": [], "abstract": "", "query_source": None}
    assert retrieve_for_item(item, vec, mat, meta) == []


def test_function_words_no_longer_make_hubs():
    # Before v0.4.0 the shared "of the" / "and the" bigrams tied the query to
    # these labels; now only the content words can score.
    recs = [rec("1", "Children of the mentally ill"), rec("2", "Slavery and the church"),
            rec("3", "Pottery"), rec("4", "Archaeology")]
    vec, mat, meta = build_tfidf_index(recs, verbose=False)
    item = {"title": "Report of the excavation of the pottery", "subjects": [], "abstract": "",
            "query_source": None}
    labels = [c.label for c in retrieve_for_item(item, vec, mat, meta)]
    assert labels == ["Pottery"]


def test_unretrievable_terms_enumerates_all_stopword_labels():
    recs = [rec("1", "As if"), rec("2", "Archaeology"), rec("3", "To be or not to be")]
    vec, mat, meta = build_tfidf_index(recs, verbose=False)
    assert [t["fast_id"] for t in unretrievable_terms(mat, meta)] == ["1", "3"]


def test_compose_text_unchanged_by_stop_words():
    # stop words are an analyzer concern; composed text stays the full label
    r = rec("1", "Slavery and the church--United States", base="Slavery and the church",
            subs=["United States"])
    assert "and the" in compose_text(r)


# ---------------------------------------------------------------------------
# R2
# ---------------------------------------------------------------------------

def test_beta_lowered_and_multiplier_span():
    import math
    assert RERANK_BETA == 0.05
    assert 1 + RERANK_BETA * math.log1p(999) == pytest.approx(1.345, abs=1e-3)


def test_zero_usage_heading_survives_beta_against_moderate_usage():
    # Enslavers-style case: lexical 0.15 / usage 0 vs lexical 0.11 / usage 300.
    # At 0.15 the second overtakes (0.11 * 1.856 = 0.204 > 0.15); at 0.05 it doesn't.
    from fastsub.retrieve import rerank_by_usage
    hits = [({"usage_wc": 300, "label": "Established"}, 0.11),
            ({"usage_wc": 0, "label": "Enslavers"}, 0.15)]
    assert rerank_by_usage(hits, beta=0.15)[0][0]["label"] == "Established"
    assert rerank_by_usage(hits)[0][0]["label"] == "Enslavers"


# ---------------------------------------------------------------------------
# R3
# ---------------------------------------------------------------------------

def _row(label, base, final):
    return ({"label": label, "base_label": base}, final, final)


def test_cap_keeps_best_per_base_in_rank_order_and_backfills():
    rows = [_row(f"Indians--{i}", "Indians", 1.0 - i * 0.01) for i in range(6)]
    rows += [_row("Pottery", "Pottery", 0.5), _row("Glass", "Glass", 0.4), _row("Tobacco", "Tobacco", 0.3)]
    out = cap_per_base_label(rows, max_per_base=3, top_n=5)
    assert [r[0]["label"] for r in out] == ["Indians--0", "Indians--1", "Indians--2", "Pottery", "Glass"]


def test_cap_disabled_is_plain_truncation():
    rows = [_row(f"X--{i}", "X", 1.0 - i * 0.01) for i in range(10)]
    assert cap_per_base_label(rows, max_per_base=0, top_n=4) == rows[:4]
    assert cap_per_base_label(rows, max_per_base=None, top_n=4) == rows[:4]


def test_cap_returns_fewer_when_pool_cannot_backfill():
    rows = [_row(f"X--{i}", "X", 1.0 - i * 0.01) for i in range(10)]
    assert len(cap_per_base_label(rows, max_per_base=3, top_n=30)) == 3


def test_cap_falls_back_to_label_when_base_label_missing():
    rows = [({"label": "A"}, 1.0, 1.0), ({"label": "A"}, 0.9, 0.9), ({"label": "B"}, 0.8, 0.8)]
    assert [r[0]["label"] for r in cap_per_base_label(rows, 1, 30)] == ["A", "B"]


def _sub(label, base, final):
    return ({"label": label, "base_label": base, "subdivisions": [label.split("--", 1)[1]]}, final, final)


def test_plain_heading_rides_with_its_best_subdivision():
    rows = [_sub("Dung beetles--Ecology", "Dung beetles", 0.9), _sub("Dung beetles--Behavior", "Dung beetles", 0.8),
            _row("Decomposition", "Decomposition", 0.7), _sub("Dung beetles--Food", "Dung beetles", 0.6),
            _row("Dung beetles", "Dung beetles", 0.5)]
    out = [r[0]["label"] for r in cap_per_base_label(rows, max_per_base=3, top_n=30)]
    assert out == ["Dung beetles", "Dung beetles--Ecology", "Dung beetles--Behavior", "Decomposition"]


def test_plain_heading_lifted_from_below_the_cut():
    rows = [_sub("X--a", "X", 0.9)] + [_row(f"F{i}", f"F{i}", 0.8 - i * 0.01) for i in range(10)] + [_row("X", "X", 0.1)]
    out = [r[0]["label"] for r in cap_per_base_label(rows, max_per_base=3, top_n=5)]
    assert out == ["X", "X--a", "F0", "F1", "F2"]


def test_lift_leaves_order_alone_when_plain_is_first_or_absent():
    first = [_row("X", "X", 0.9), _sub("X--a", "X", 0.8), _row("Y", "Y", 0.7)]
    assert lift_plain_headings(first) == first
    absent = [_sub("X--a", "X", 0.9), _row("Y", "Y", 0.8)]
    assert lift_plain_headings(absent) == absent
    rows = [_sub("X--a", "X", 0.9), _row("X", "X", 0.1)]
    assert cap_per_base_label(rows, max_per_base=0, top_n=5) == rows   # cap off: plain truncation, no lift


def test_retrieve_for_item_enforces_cap_end_to_end_with_backfill():
    recs = [rec(f"w{i}", f"West Indians--topic{i}", base="West Indians", subs=[f"topic{i}"], usage=500)
            for i in range(12)]
    recs += [rec(f"o{i}", f"West pottery {i}") for i in range(5)]
    # filler keeps "west" under max_df=0.8, otherwise the index drops it
    recs += [rec(f"f{i}", f"Unrelated heading {i}") for i in range(40)]
    vec, mat, meta = build_tfidf_index(recs, verbose=False)
    item = {"title": "West", "subjects": [], "abstract": "", "query_source": None}

    uncapped = retrieve_for_item(item, vec, mat, meta, top_n=10, max_per_base=None)
    capped = retrieve_for_item(item, vec, mat, meta, top_n=10)

    assert sum(c.base_label == "West Indians" for c in uncapped) > MAX_PER_BASE_LABEL
    assert sum(c.base_label == "West Indians" for c in capped) == MAX_PER_BASE_LABEL
    assert len(capped) == 8          # 3 capped + 5 others; pool holds nothing further
    assert all(c.lexical_score > 0 for c in capped)
    assert capped == sorted(capped, key=lambda c: c.final_score, reverse=True)


def test_default_cap_and_top_n():
    assert MAX_PER_BASE_LABEL == 3 and CANDIDATE_TOP_N == 30
