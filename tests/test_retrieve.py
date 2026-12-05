"""Retrieval: query composition, word search, meaning search and its fusion
with word search, the usage rerank, the plain-heading lift and the
per-base_label cap. Synthetic records and a stand-in encoder; no fixtures
and no model download."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

from fastsub import dense
from fastsub.constants import CANDIDATE_TOP_N, MAX_PER_BASE_LABEL, QUERY_WEIGHTS, RERANK_BETA
from fastsub.index import build_tfidf_index
from fastsub.retrieve import (
    cap_per_base_label,
    compose_query,
    fuse_rrf,
    lift_plain_headings,
    rerank_by_usage,
    retrieve_for_item,
    search_tfidf,
)
from fastsub.workspace import Workspace


# ---------------------------------------------------------------------------
# compose_query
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
    # no collection text is substituted for an item with no abstract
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
# rerank_by_usage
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


# ---------------------------------------------------------------------------
# Synthetic records
# ---------------------------------------------------------------------------

def rec(fid, label, base=None, subs=None, usage=0, variants=None):
    return {
        "fast_id": fid, "uri": f"http://id.worldcat.org/fast/{fid}", "facet": "topical",
        "label": label, "base_label": base or label, "subdivisions": subs or [],
        "variants": variants or [], "usage_wc": usage, "status": "active",
    }


# ---------------------------------------------------------------------------
# Word search and stop words
# ---------------------------------------------------------------------------

def test_search_ranks_and_never_returns_nonpositive_scores():
    v, m, meta = build_tfidf_index([rec("1", "Archaeology"), rec("2", "Excavations (Archaeology)"),
                                    rec("3", "Pottery"), rec("4", "Ceramic glazes")], verbose=False)
    hits = search_tfidf("archaeology excavations", v, m, meta, top_n=10)
    assert hits and all(score > 0 for _, score in hits)
    assert [sc for _, sc in hits] == sorted((sc for _, sc in hits), reverse=True)
    assert {t["label"] for t, _ in hits} <= {"Archaeology", "Excavations (Archaeology)"}
    assert search_tfidf("zzzz", v, m, meta) == []
    assert len(search_tfidf("archaeology", v, m, meta, top_n=1)) == 1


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


# ---------------------------------------------------------------------------
# Rerank strength
# ---------------------------------------------------------------------------

def test_beta_lowered_and_multiplier_span():
    assert RERANK_BETA == 0.05
    assert 1 + RERANK_BETA * math.log1p(999) == pytest.approx(1.345, abs=1e-3)


def test_zero_usage_heading_survives_beta_against_moderate_usage():
    # Enslavers-style case: lexical 0.15 / usage 0 vs lexical 0.11 / usage 300.
    # At 0.15 the second overtakes (0.11 * 1.856 = 0.204 > 0.15); at 0.05 it doesn't.
    hits = [({"usage_wc": 300, "label": "Established"}, 0.11),
            ({"usage_wc": 0, "label": "Enslavers"}, 0.15)]
    assert rerank_by_usage(hits, beta=0.15)[0][0]["label"] == "Established"
    assert rerank_by_usage(hits)[0][0]["label"] == "Enslavers"


# ---------------------------------------------------------------------------
# The per-base_label cap and the plain-heading lift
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


# ---------------------------------------------------------------------------
# Meaning search and its fusion with word search
# ---------------------------------------------------------------------------

DIM = 16


def fake_encoder(texts, progress=False):
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().replace(".", " ").replace(";", " ").replace(",", " ").split():
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(n == 0, 1, n)


def T(label, fid=None, usage=0, base=None, subs=()):
    return {"label": label, "fast_id": fid or label, "usage_wc": usage, "base_label": base or label,
            "subdivisions": list(subs)}


def test_rrf_rewards_agreement_and_marks_sources():
    a, b, c, d = T("A"), T("B"), T("C"), T("D")
    tfidf = [(a, 0.9, 0.9), (b, 0.8, 0.8), (c, 0.7, 0.7)]
    dense_rows = [(d, 0.95), (c, 0.9)]
    rows, src = fuse_rrf(tfidf, dense_rows, k=60)
    labels = [r[0]["label"] for r in rows]
    assert labels[0] == "C"                       # rank 3 + rank 2 beats any single rank 1
    assert labels[1:] == ["A", "D", "B"]          # A and D tie at 1/61; TF-IDF rank breaks it
    assert src["C"] == {"tfidf": 3, "dense": 2, "dense_score": 0.9}
    assert src["D"] == {"dense": 1, "dense_score": 0.95}
    assert dict((r[0]["label"], r[1]) for r in rows)["D"] == 0.0   # no lexical score for dense-only
    assert rows[0][2] == pytest.approx(1 / 63 + 1 / 62)


def test_rrf_ignores_repeated_rows_and_is_deterministic():
    a = T("A")
    rows1, _ = fuse_rrf([(a, 0.5, 0.5), (a, 0.4, 0.4)], [(a, 0.9), (a, 0.8)])
    assert len(rows1) == 1 and rows1[0][2] == pytest.approx(2 / 61)
    x, y = T("X"), T("Y")
    assert [r[0]["label"] for r in fuse_rrf([], [(y, 0.5), (x, 0.5)])[0]] == ["Y", "X"]


class FakeDense:
    def __init__(self, hits):
        self.hits, self.calls = hits, 0

    def search(self, item, n):
        self.calls += 1
        return self.hits[:n]


def _index(labels):
    recs = [{"fast_id": f"fst{i}", "uri": "", "facet": "topical", "label": lab, "base_label": lab.split("--")[0],
             "subdivisions": lab.split("--")[1:], "status": "active", "variants": [], "broader": [], "related": [],
             "usage_wc": 1} for i, lab in enumerate(labels)]
    vec, mat, terms = build_tfidf_index(recs, verbose=False)
    return vec, mat, terms


def test_retrieve_fuses_and_records_sources():
    vec, mat, terms = _index(["Pottery", "Shell middens", "Quinceañera (Social custom)", "Excavations (Archaeology)",
                              "Glass", "Bees"])
    row = {t["label"]: i for i, t in enumerate(terms)}
    item = {"title": "Pottery and shell middens", "subjects": [], "abstract": None}
    fake = FakeDense([(row["Quinceañera (Social custom)"], 0.7), (row["Shell middens"], 0.6)])
    out = retrieve_for_item(item, vec, mat, terms, dense=fake, dense_n=50)
    by = {c.label: c for c in out}
    assert fake.calls == 1
    assert by["Shell middens"].sources["tfidf"] and by["Shell middens"].sources["dense"] == 2
    assert by["Quinceañera (Social custom)"].sources == {"dense": 1, "dense_score": 0.7}
    assert by["Quinceañera (Social custom)"].lexical_score == 0.0
    assert out[0].label == "Shell middens"        # found by both
    plain = retrieve_for_item(item, vec, mat, terms)
    assert "Quinceañera (Social custom)" not in {c.label for c in plain}
    assert all(set(c.sources) == {"tfidf"} for c in plain)


def test_retrieve_title_less_item_still_uses_dense():
    vec, mat, terms = _index(["Pottery", "Glass"])
    out = retrieve_for_item({"title": "", "subjects": [], "abstract": None}, vec, mat, terms, dense=FakeDense([(1, 0.5)]))
    assert [c.label for c in out] == ["Glass"]
    assert retrieve_for_item({"title": "", "subjects": [], "abstract": None}, vec, mat, terms) == []


def test_fused_pool_still_lifts_plain_heading_and_caps():
    labels = ["Dung beetles--Ecology", "Dung beetles--Behavior", "Dung beetles--Food", "Dung beetles--Larvae",
              "Dung beetles", "Decomposition"]
    vec, mat, terms = _index(labels + [f"Filler {w}" for w in "abcdefgh"])   # keeps `dung` under max_df
    row = {t["label"]: i for i, t in enumerate(terms)}
    fake = FakeDense([(row[l], 0.9 - k * 0.1) for k, l in enumerate(labels[:4])])
    out = [c.label for c in retrieve_for_item({"title": "Dung beetles ecology", "subjects": [], "abstract": None},
                                              vec, mat, terms, dense=fake)]
    group = [l for l in out if l.startswith("Dung beetles")]
    assert len(group) == 3 and group[0] == "Dung beetles"


@pytest.fixture
def ws(tmp_path):
    w = Workspace.open(tmp_path / "home")
    w.vocab_dir.mkdir(parents=True, exist_ok=True)
    w.source_record.write_text(json.dumps({"source_sha256": "abc"}), encoding="utf-8")
    return w


TERMS = [{"label": "Pottery", "variants": ["Ceramics"]}, {"label": "Glass"}, {"label": "Bees"}]


def test_open_dense_reasons(ws, monkeypatch):
    with pytest.raises(dense.DenseUnavailable, match="optional install"):
        dense.open_dense(ws, 3)
    monkeypatch.setattr(dense, "deps_available", lambda: True)
    with pytest.raises(dense.DenseUnavailable, match="has not been built"):
        dense.open_dense(ws, 3, encoder=fake_encoder)
    dense.load_or_build_embeddings(ws, TERMS, fake_encoder, say=lambda m: None)
    idx = dense.open_dense(ws, 3, encoder=fake_encoder)
    assert idx.record()["n_terms"] == 3 and idx.record()["text_mode"] == "label"
    assert idx.search({"title": "Pottery", "subjects": [], "abstract": None}, 1)[0][0] == 0
    assert idx.search({"title": "", "subjects": [], "abstract": None}, 1) == []
    ws.source_record.write_text(json.dumps({"source_sha256": "new"}), encoding="utf-8")
    with pytest.raises(dense.DenseUnavailable, match="no longer matches"):
        dense.open_dense(ws, 3, encoder=fake_encoder)


def test_embed_text_is_the_label_and_variants():
    term = {"label": "Excavations (Archaeology)", "variants": ["Archaeological excavations"],
            "broader": [{"label": "Archaeology", "facet": "topical", "id": "fst00812938"}]}
    assert dense.embed_text(term, "label") == "Excavations (Archaeology). Also known as: Archaeological excavations"
    assert dense.embed_text({"label": "Bees"}, "label") == "Bees"
    with pytest.raises(ValueError):
        dense.embed_text(term, "context")


def test_query_text_once_each_and_skips_missing():
    assert dense.query_text({"title": "T", "subjects": ["a", "b"], "abstract": "Abs."}) == "T. a; b. Abs."
    assert dense.query_text({"title": "T", "subjects": [], "abstract": None}) == "T"


def test_dense_search_order_and_depth():
    m = np.eye(4, dtype=np.float32)
    q = np.array([0.1, 0.9, 0.3, 0.0], dtype=np.float32)
    assert [i for i, _ in dense.dense_search(m, q, 3)] == [1, 2, 0]
    assert len(dense.dense_search(m, q, 10)) == 4
