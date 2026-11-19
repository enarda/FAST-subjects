"""audit_pool: mode-C mentions, the veto, masking, displaced-heading
classification, and a full run on a tiny workspace.

The matcher was checked separately against the 2026-11-18 mode-C audit on
the real FASTGeographic file and the 2026-10-21 runs: 378 vetoed rows,
identical row for row.
"""

from __future__ import annotations

import json
import zipfile

import pytest

from fastsub import audit_pool as ap
from fastsub.indexing import build_tfidf_index, save_index
from fastsub.workspace import Workspace

GEO_XML = """<?xml version="1.0" encoding="UTF-8"?>
<mx:collection xmlns:mx="http://www.loc.gov/MARC21/slim">
{records}
</mx:collection>"""


def _rec(fid, parts, variants=(), status="c"):
    subs = "".join(f'<mx:subfield code="{"a" if i == 0 else "z"}">{p}</mx:subfield>' for i, p in enumerate(parts))
    vs = "".join(f'<mx:datafield tag="451" ind1=" " ind2=" "><mx:subfield code="a">{v}</mx:subfield></mx:datafield>'
                 for v in variants)
    return (f'<mx:record><mx:leader>00000{status}z  a2200037n  45 0</mx:leader>'
            f'<mx:controlfield tag="001">{fid}</mx:controlfield>'
            f'<mx:datafield tag="151" ind1=" " ind2=" ">{subs}</mx:datafield>{vs}</mx:record>')


@pytest.fixture
def geo_file(tmp_path):
    recs = [_rec("fst1", ["Maryland"]), _rec("fst2", ["Maryland", "Annapolis"]),
            _rec("fst3", ["England", "Street (Somerset)"]), _rec("fst4", ["United States"]),
            _rec("fst5", ["Middle East"], variants=["East"]), _rec("fst6", ["Atlantis"], status="x")]
    xml = GEO_XML.format(records="\n".join(recs))
    p = tmp_path / "FASTGeographic.marcxml.zip"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("FASTGeographic.marcxml", xml)
    return p


def test_dictionary_reads_zip_and_skips_deleted(geo_file):
    geo, n = ap.build_geo_dict(geo_file)
    assert n == 5
    assert ("annapolis",) in geo and ("street",) in geo and ("atlantis",) not in geo


def _mentions(geo, title="", keywords=(), abstract=""):
    item = {"title": title, "subjects": list(keywords), "abstract": abstract}
    ms, st = ap.find_mentions(ap.item_fields(item), geo)
    return sorted(m["surface"] for m in ms), ms, st


def test_mode_c_rules(geo_file):
    geo, _ = ap.build_geo_dict(geo_file)
    # top-level preferred name, mid-sentence
    assert _mentions(geo, abstract="Digs in Maryland were long.")[0] == ["Maryland"]
    # leaf name claims only when an ancestor occurs in the item
    assert _mentions(geo, abstract="We walked down a Street in town.")[0] == []
    assert _mentions(geo, abstract="Old Street sits in England today.")[0] == ["Street"]   # no England record here
    # a variant one-token name of a top-level place needs corroboration too
    assert _mentions(geo, abstract="Art of the East and West.")[0] == []
    # sentence-initial single token counts once the item confirms it mid-sentence
    s, _, _ = _mentions(geo, abstract="Maryland is small. Farms in Maryland grew.")
    assert s == ["Maryland", "Maryland"]
    assert _mentions(geo, abstract="Maryland is small.")[0] == []
    # multi-token, longest match
    assert _mentions(geo, abstract="Law in the United States changed.")[0] == ["United States"]


def test_veto_and_mask(geo_file):
    geo, _ = ap.build_geo_dict(geo_file)
    item = {"uuid": "u", "title": "Excavations", "subjects": ["archaeology"],
            "abstract": "Excavations near Annapolis in Maryland found pottery."}
    _, ms, st = _mentions(geo, item["title"], item["subjects"], item["abstract"])
    assert ap.vetoed("Maryland Day", ms, st)
    assert not ap.vetoed("Excavations (Archaeology)--Maryland--Annapolis", ms, st)
    assert not ap.vetoed("Bees", ms, st)          # nothing shared: no veto
    # variants count: a heading matched only through a variant is still judged
    assert not ap.vetoed({"label": "Cooking, American--Western style"}, ms, st)
    # only the variant's `maryland` is shared, and it lies inside a mention
    assert ap.vetoed({"label": "Cooking, American--Western style", "variants": ["Cooking--Maryland"]}, ms, st)
    assert ap.vetoed({"label": "Lacrosse", "variants": ["Maryland lacrosse"]}, ms, st)
    m = ap.masked_item(item, ms, st)
    assert "Maryland" not in m["abstract"] and "Annapolis" not in m["abstract"]
    assert len(m["abstract"]) == len(item["abstract"]) and m["subjects"] == ["archaeology"]


def _term(label, base=None, subs=(), usage=0):
    return ({"label": label, "base_label": base or label, "subdivisions": list(subs), "usage_wc": usage}, 0.0, 0.0)


def test_displaced_cause(monkeypatch):
    monkeypatch.setattr(ap, "CANDIDATE_TOP_N", 4)
    pool = [(_term("X", "X", ["a"])[0] | {"label": "X--a"}, 0.9, 0.9),
            (_term("X", "X", ["b"])[0] | {"label": "X--b"}, 0.8, 0.8),
            (_term("Y", "Y", ["a"])[0] | {"label": "Y--a"}, 0.7, 0.7),
            (_term("X")[0], 0.6, 0.6),
            (_term("Z")[0], 0.5, 0.5),
            (_term("Y")[0], 0.4, 0.4)]
    top = [pool[0], pool[1], pool[2], pool[4]]       # as if the cap had removed X
    got = {d["label"]: d["cause"] for d in ap.displaced(pool, top)}
    assert got == {"X": "cap", "Y": "score"}


def _records():
    rows = [("fst1", "Excavations (Archaeology)", "Excavations (Archaeology)", []),
            ("fst2", "Excavations (Archaeology)--Maryland--Annapolis", "Excavations (Archaeology)", ["Maryland", "Annapolis"]),
            ("fst3", "Maryland Day", "Maryland Day", []), ("fst4", "Maryland Hunt Cup", "Maryland Hunt Cup", []),
            ("fst5", "Pottery", "Pottery", []), ("fst6", "Shell middens", "Shell middens", [])]
    return [{"fast_id": f, "uri": "", "facet": "topical", "label": lab, "base_label": base, "subdivisions": subs,
             "status": "active", "variants": [], "broader": [], "related": [], "usage_wc": 3} for f, lab, base, subs in rows]


def test_full_run(geo_file, tmp_path):
    ws = Workspace.open(tmp_path / "home")
    vec, mat, meta = build_tfidf_index(_records(), verbose=False)
    save_index(vec, mat, meta, str(ws.index_dir), verbose=False)
    items = ws.collection_dir("c1") / "items"
    items.mkdir(parents=True)
    md = {"dc.title": [{"value": "Excavations in Annapolis"}], "dc.subject": [{"value": "pottery"}],
          "dc.description.abstract": [{"value": "Excavations in Maryland found pottery near Annapolis."}]}
    (items / "i1.json").write_text(json.dumps({"uuid": "i1", "metadata": md}), encoding="utf-8")
    run = ws.runs_dir / "r1"
    run.mkdir(parents=True)
    (run / "RUN.json").write_text(json.dumps({"collection": {"id": "c1"}}), encoding="utf-8")
    out = ap.run([ap.resolve_run_dir(run.relative_to(ws.runs_dir), ws)], ws, geo_file, tmp_path / "out",
                 say=lambda m: None)
    for f in ("summary.md", "displaced.csv", "crowding.csv", "AUDIT.json"):
        assert (out / f).exists(), f
    row = (out / "crowding.csv").read_text(encoding="utf-8-sig").splitlines()[1]
    assert "Annapolis; Maryland" in row
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "Crowding under the Geographic veto" in summary
