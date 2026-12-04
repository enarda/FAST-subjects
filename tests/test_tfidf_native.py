"""TF-IDF save, load and search. Synthetic records only, so these run
without the sample fixture."""

from __future__ import annotations

import json


from fastsub.index import build_tfidf_index, load_index, save_index
from fastsub.retrieve import search_tfidf

def _rec(i, label, facet="topical", usage=0):
    return {
        "fast_id": f"fst{i:08d}", "uri": f"u{i}", "facet": facet, "label": label,
        "base_label": label, "subdivisions": [], "status": "active", "variants": [],
        "broader": [], "related": [], "usage_lc": 0, "usage_wc": usage,
    }


RECS = [
    _rec(1, "Archaeology"),
    _rec(2, "Excavations (Archaeology)"),
    _rec(3, "Pottery"),
    _rec(4, "Ceramic glazes", facet="form_genre"),
]


def test_index_round_trip(tmp_path):
    v, m, meta = build_tfidf_index(RECS, verbose=False)
    save_index(v, m, meta, str(tmp_path), verbose=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["metadata.json", "tfidf_matrix.npz", "vectorizer.pkl"]
    on_disk = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert set(on_disk) == {"terms"}
    v2, m2, meta2 = load_index(str(tmp_path))
    assert (m2 != m).nnz == 0
    assert meta2["terms"] == meta
    assert (v2.transform(["Archaeology"]) != v.transform(["Archaeology"])).nnz == 0


def test_search_ranks_and_never_returns_nonpositive_scores():
    v, m, meta = build_tfidf_index(RECS, verbose=False)
    hits = search_tfidf("archaeology excavations", v, m, meta, top_n=10)
    assert hits and all(score > 0 for _, score in hits)
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)
    assert {t["label"] for t, _ in hits} <= {"Archaeology", "Excavations (Archaeology)"}
    assert search_tfidf("zzzz", v, m, meta) == []


def test_search_respects_top_n():
    v, m, meta = build_tfidf_index(RECS, verbose=False)
    assert len(search_tfidf("archaeology", v, m, meta, top_n=1)) == 1

