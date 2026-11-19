"""0.5.2: the token pattern splits FAST's `--` subdivision separator, and
load_index refuses an index built with other vectorizer parameters."""

from __future__ import annotations

import pickle

import pytest

from fastsub.indexing import (StaleIndexError, _TFIDF_PARAMS, build_tfidf_index, load_index,
                              save_index, stale_params)


def _rec(fid, label, base=None, subs=()):
    return {"fast_id": fid, "uri": "", "facet": "topical", "label": label, "base_label": base or label,
            "subdivisions": list(subs), "status": "active", "variants": [], "broader": [], "related": [],
            "usage_wc": 0}


def test_double_hyphen_splits_single_hyphen_joins():
    vec, _, _ = build_tfidf_index([_rec("1", "Dung beetles--Ecology", "Dung beetles", ["Ecology"]),
                                   _rec("2", "Self-esteem in adolescence"), _rec("3", "Pottery")], verbose=False)
    an = vec.build_analyzer()
    assert an("Dung beetles--Ecology")[:3] == ["dung", "beetles", "ecology"]
    assert "self-esteem" in an("Self-esteem in adolescence")
    assert not [t for t in vec.vocabulary_ if "--" in t]


def test_subdivision_words_are_searchable():
    recs = [_rec("1", "Dung beetles--Ecology", "Dung beetles", ["Ecology"]), _rec("2", "Dung beetles"),
            _rec("3", "Forest ecology")] + [_rec(f"f{i}", f"Filler heading {i}") for i in range(10)]
    vec, mat, _ = build_tfidf_index(recs, verbose=False)
    q = vec.transform(["beetle ecology studies of dung beetles"])
    scores = (mat @ q.T).toarray().ravel()
    assert scores[0] > scores[1]          # `ecology` now reaches the subdivided heading


def test_load_index_refuses_stale_vectorizer(tmp_path):
    vec, mat, meta = build_tfidf_index([_rec("1", "Pottery"), _rec("2", "Glass")], verbose=False)
    save_index(vec, mat, meta, str(tmp_path), verbose=False)
    load_index(str(tmp_path))                                  # current parameters load
    vec.set_params(token_pattern=r"(?u)\b\w[\w'-]*\b")         # the pre-0.5.2 pattern
    assert stale_params(vec) == ["token_pattern"]
    with open(tmp_path / "vectorizer.pkl", "wb") as f:
        pickle.dump(vec, f)
    with pytest.raises(StaleIndexError, match="fastsub setup --rebuild"):
        load_index(str(tmp_path))
    assert _TFIDF_PARAMS["token_pattern"] != r"(?u)\b\w[\w'-]*\b"
