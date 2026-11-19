"""0.6.0: dense retrieval fused with the TF-IDF pool by reciprocal rank
fusion, and the dense index's open/build rules. Stand-in encoder; no model
download. The real model was proven against TF-IDF by compare_dense on the
full index and the 2026-10-21 items."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from fastsub import dense
from fastsub.indexing import build_tfidf_index, save_index
from fastsub.retrieve import fuse_rrf, retrieve_for_item
from fastsub.workspace import Workspace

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
