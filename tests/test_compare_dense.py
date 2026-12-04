"""compare_dense: text composition, search, comparison, cache, and a full
run on a tiny workspace with a stand-in encoder (no model download).

The real model path was proven separately: all-MiniLM-L6-v2 on CPU over a
6,846-record vocabulary of real FAST candidate records and the 281 items of
the 2026-10-21 runs, with a build run and a cached rerun byte-identical.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from fastsub import compare_dense as cd
from fastsub.dense import embed_text
from fastsub.index import build_tfidf_index, save_index
from fastsub.workspace import Workspace

DIM = 16


def fake_encoder(texts, progress=False):
    """Bag-of-words hashed into DIM buckets, L2-normalized: deterministic and
    shared-word-sensitive, which is all these tests need."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().replace(".", " ").replace(";", " ").split():
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


TERM = {"label": "Excavations (Archaeology)", "variants": ["Archaeological excavations"],
        "broader": [{"label": "Archaeology", "facet": "topical", "id": "fst00812938"}, {"facet": "topical"}]}


def test_embed_text_modes():
    assert embed_text(TERM, "label") == "Excavations (Archaeology). Also known as: Archaeological excavations"
    assert embed_text(TERM, "context").endswith(". Broader: Archaeology")
    assert embed_text({"label": "Bees"}, "context") == "Bees"
    with pytest.raises(ValueError):
        embed_text(TERM, "scope")


def test_query_text_once_each_and_skips_missing():
    item = {"title": "T", "subjects": ["a", "b"], "abstract": "Abs."}
    assert cd.query_text(item) == "T. a; b. Abs."
    assert cd.query_text({"title": "T", "subjects": [], "abstract": None}) == "T"


def test_dense_search_order_and_depth():
    m = np.eye(4, dtype=np.float32)
    q = np.array([0.1, 0.9, 0.3, 0.0], dtype=np.float32)
    assert [i for i, _ in cd.dense_search(m, q, 3)] == [1, 2, 0]
    assert len(cd.dense_search(m, q, 10)) == 4


def test_compare_item_marks_additions():
    item = {"uuid": "u1", "title": "X", "query_source": "item_abstract"}
    terms = {k: {"label": k, "usage_wc": 3, "broader": []} for k in "ABCDE"}
    dense = {"label": [(terms["A"], 0.9), (terms["D"], 0.8), (terms["E"], 0.7)]}
    rec = cd.compare_item(item, ["A", "B"], ["A", "B", "D"], dense, {"suggested": ["A", "B"], "votes": {}})
    m = rec["modes"]["label"]
    assert m["overlap"] == 1
    assert m["suggested_found"] == ["A"]
    assert [(a["label"], a["tfidf"], a["rank"]) for a in m["additions"]] == [
        ("D", "pool_below_cut", 2), ("E", "not_retrieved", 3)]
    unvoted = cd.compare_item(item, ["A"], ["A"], dense, None)
    assert unvoted["suggested"] is None and unvoted["modes"]["label"]["suggested_found"] is None


def _records():
    rows = [("fst1", "Excavations (Archaeology)", ["Archaeology"]), ("fst2", "Archaeology", []),
            ("fst3", "Shell middens", ["Archaeology"]), ("fst4", "Baseball fans", ["Baseball"]),
            ("fst5", "Creek Indians", ["Indians of North America"]), ("fst6", "Pottery", [])]
    return [{"fast_id": f, "uri": "", "facet": "topical", "label": lab, "base_label": lab, "subdivisions": [],
             "status": "active", "variants": [], "related": [], "usage_wc": 5,
             "broader": [{"label": b, "facet": "topical", "id": None} for b in br]} for f, lab, br in rows]


@pytest.fixture
def tiny(tmp_path):
    ws = Workspace.open(tmp_path / "home")
    vec, mat, meta = build_tfidf_index(_records(), verbose=False)
    save_index(vec, mat, meta, str(ws.index_dir), verbose=False)
    ws.source_record.write_text(json.dumps({"source_sha256": "abc"}), encoding="utf-8")
    cid = "coll-1"
    items = ws.collection_dir(cid) / "items"
    items.mkdir(parents=True)
    for uuid, title, abstract in [("i1", "Excavations at a creek site", "Shell middens and pottery from the dig."),
                                  ("i2", "Baseball fans and owners", None)]:
        md = {"dc.title": [{"value": title}], "dc.subject": [{"value": "archaeology"}]}
        if abstract:
            md["dc.description.abstract"] = [{"value": abstract}]
        (items / f"{uuid}.json").write_text(json.dumps({"uuid": uuid, "metadata": md}), encoding="utf-8")
    run = tmp_path / "run"
    (run / "m1").mkdir(parents=True)
    (run / "RUN.json").write_text(json.dumps({"collection": {"id": cid, "name": "Test"}}), encoding="utf-8")
    logs = {"m1": ["Excavations (Archaeology)", "Creek Indians"], "m2": ["Excavations (Archaeology)"], "m3": []}
    for name, kept in logs.items():
        (run / name).mkdir(exist_ok=True)
        rec = {"item_id": "i1", "provider": name, "status": "ok" if kept else "empty", "included": kept}
        (run / name / "runlog.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    return ws, run


def test_full_run_writes_outputs_and_reuses_cache(tiny, tmp_path):
    ws, run = tiny
    msgs = []
    out = cd.run([run], ws, fake_encoder, "fake-model", ["label", "context"], dense_n=3,
                 out=tmp_path / "out", say=msgs.append)
    for f in ("summary.md", "items.csv", "additions.csv", "COMPARE.json"):
        assert (out / f).exists(), f
    prov = json.loads((out / "COMPARE.json").read_text(encoding="utf-8"))
    assert prov["items"] == 2 and prov["modes"] == ["label", "context"]
    assert prov["embeddings"]["label"]["n_terms"] == 6
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "suggested found (of 1, 1 items)" in summary      # only i1 voted; 2 of 3 kept Excavations
    assert sum("Encoding" in m for m in msgs) == 2

    msgs.clear()
    out2 = cd.run([run], ws, fake_encoder, "fake-model", ["label", "context"], dense_n=3,
                  out=tmp_path / "out2", say=msgs.append)
    assert sum("Using cached" in m for m in msgs) == 2
    assert (out / "additions.csv").read_bytes() == (out2 / "additions.csv").read_bytes()


def test_stale_cache_rebuilds(tiny, tmp_path):
    ws, run = tiny
    cd.run([run], ws, fake_encoder, "fake-model", ["label"], dense_n=3, out=tmp_path / "a", say=lambda m: None)
    ws.source_record.write_text(json.dumps({"source_sha256": "new"}), encoding="utf-8")
    msgs = []
    cd.run([run], ws, fake_encoder, "fake-model", ["label"], dense_n=3, out=tmp_path / "b", say=msgs.append)
    assert any("no longer match" in m for m in msgs)


def test_missing_items_exits_with_reason(tiny, tmp_path):
    ws, run = tiny
    (run / "RUN.json").write_text(json.dumps({"collection": {"id": "elsewhere"}}), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cd.run([run], ws, fake_encoder, "fake-model", ["label"], dense_n=3, out=tmp_path / "c", say=lambda m: None)
    assert "No item records" in str(exc.value)


def test_resolve_run_dir_by_path_or_name(tiny, tmp_path):
    ws, run = tiny
    assert cd.resolve_run_dir(run, ws) == run
    named = ws.runs_dir / "2026-10-21 1633 Test"
    named.mkdir(parents=True)
    (named / "RUN.json").write_text("{}", encoding="utf-8")
    assert cd.resolve_run_dir(Path("2026-10-21 1633 Test"), ws) == named
    with pytest.raises(FileNotFoundError, match="no run folder"):
        cd.resolve_run_dir(Path("<home>/runs/nothing"), ws)
