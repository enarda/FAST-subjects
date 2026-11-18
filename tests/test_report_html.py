"""Tests for report_html: the run-folder reader and the page writer.

No browser is needed. The page's behavior (filters, MARC lines, escaping in
the DOM) was checked by driving it in headless Chromium when it was written;
these tests pin the data it is built from.
"""

import hashlib
import json
import re

from fastsub.report_html import PAGE_NAME, build_payload, write_html


def _cand(label, n):
    return {"label": label, "uri": f"http://id.worldcat.org/fast/{n}", "facet": "topical",
            "lexical_score": 0.3, "usage_wc": 10, "final_score": 0.4,
            "broader": [{"label": "Archaeology", "facet": "topical", "id": "x"}],
            "fast_id": f"fst{n:08d}", "base_label": label, "subdivisions": [], "related": []}


def _rec(model, iid, title, status, cands, included=(), raw=None):
    if status == "ok":
        raw = json.dumps([{"label": l, "rationale": f"why {l}"} for l in included])
    if status == "empty":
        raw = "[]"
    digest = hashlib.sha1("\n".join(c["label"] for c in cands).encode()).hexdigest()[:12]
    return {"item_id": iid, "item_title": title, "provider": model, "status": status,
            "n_candidates": len(cands), "n_included": len(included), "included": list(included),
            "candidate_digest": digest, "raw": raw, "error": None, "stats": {"latency_s": 1.0}}


def _make_run(tmp_path):
    run = tmp_path / "runs" / "2026-09-30 1200 Test"
    items = {
        "i1": ("Agreed item", [_cand("A", 1), _cand("B", 2)]),
        "i2": ("Split </script> item", [_cand("A", 1), _cand("B", 2)]),
        "i3": ("Nothing fits", [_cand("C", 3)]),
        "i4": ("Rejected item", [_cand("A", 1)]),
    }
    plan = {
        "m1": {"i1": ("ok", ["A"]), "i2": ("ok", ["A"]), "i3": ("empty", []), "i4": ("ok", ["A"])},
        "m2": {"i1": ("ok", ["A"]), "i2": ("ok", ["B"]), "i3": ("empty", []), "i4": ("rejected", [])},
    }
    for model, per in plan.items():
        d = run / model
        d.mkdir(parents=True)
        recs = [_rec(model, i, items[i][0], s, items[i][1], inc,
                     raw="not json" if s == "rejected" else None) for i, (s, inc) in per.items()]
        (d / "runlog.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        (d / "candidate_sets.jsonl").write_text(
            "\n".join(json.dumps({"item_id": i, "candidates": v[1]}) for i, v in items.items()) + "\n",
            encoding="utf-8")
    return run


def test_categories_and_rationales(tmp_path):
    p = build_payload(_make_run(tmp_path))
    by = {i["id"]: i for i in p["items"]}
    assert {k: v["cat"] for k, v in by.items()} == {"i1": "agree", "i2": "split", "i3": "none", "i4": "problem"}
    assert by["i1"]["res"]["m1"]["why"] == {"A": "why A"}
    assert by["i4"]["res"]["m2"]["raw"] == "not json"          # a rejected answer stays inspectable
    assert [m["key"] for m in p["models"]] == ["m1", "m2"]
    assert p["meta"]["context"] is False                        # no harvest folder: page still builds


def test_kept_label_missing_from_candidates_is_shown_not_dropped(tmp_path):
    run = _make_run(tmp_path)
    log = run / "m1" / "runlog.jsonl"
    recs = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    recs[0]["included"] = ["A", "Ghost"]
    log.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    item = next(i for i in build_payload(run)["items"] if i["id"] == "i1")
    assert any(c["l"] == "Ghost" and c.get("x") for c in item["cands"])


def test_page_embeds_data_safely(tmp_path):
    run = _make_run(tmp_path)
    out = write_html(run, "Test")
    assert out.name == PAGE_NAME
    html = out.read_text(encoding="utf-8")
    assert html.count("</script>") == 2                         # the page's own two; the title's is escaped
    blob = re.search(r'id="data">(.*?)</script>', html, re.S).group(1).replace("<\\/", "</")
    assert any("</script>" in i["title"] for i in json.loads(blob)["items"])
    assert 'charset="utf-8"' in html


# -- v0.5.0: the text tier shown is the tier the run used ------------------

def _harvest(tmp_path, description):
    d = tmp_path / "coll"
    (d / "items").mkdir(parents=True)
    (d / "collection.json").write_text(json.dumps({"id": "c", "name": "C", "description": description}),
                                       encoding="utf-8")
    for iid, md in {"i1": {"dc.title": [{"value": "Agreed item"}],
                           "dc.description.abstract": [{"value": "Own abstract."}]},
                    "i3": {"dc.title": [{"value": "Nothing fits"}],
                           "dc.subject": [{"value": "kw"}]}}.items():
        (d / "items" / f"{iid}.json").write_text(json.dumps({"uuid": iid, "metadata": md}), encoding="utf-8")
    return d


def _log_query_source(run, qsrc):
    for log in run.glob("*/runlog.jsonl"):
        recs = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
        for r in recs:
            r["query_source"] = qsrc.get(r["item_id"], "item_abstract")
        log.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")


def test_logged_query_source_wins_and_no_collection_text_is_shown(tmp_path):
    run = _make_run(tmp_path)
    _log_query_source(run, {"i3": "title_subjects"})
    by = {i["id"]: i for i in build_payload(run, items_dir=_harvest(tmp_path, "BOILERPLATE"))["items"]}
    assert by["i3"]["qsrc"] == "title_subjects"
    assert by["i3"]["abstract"] is None
    assert by["i1"]["abstract"] == "Own abstract."


def test_pre_050_run_shows_the_collection_text_it_used(tmp_path):
    run = _make_run(tmp_path)          # logs carry no query_source: a 0.4.0 run
    by = {i["id"]: i for i in build_payload(run, items_dir=_harvest(tmp_path, "BOILERPLATE"))["items"]}
    assert (by["i3"]["qsrc"], by["i3"]["abstract"]) == ("collection_description", "BOILERPLATE")
    assert by["i1"]["qsrc"] == "item_abstract"


def test_pre_050_run_without_collection_text_is_labeled_title_subjects(tmp_path):
    run = _make_run(tmp_path)
    by = {i["id"]: i for i in build_payload(run, items_dir=_harvest(tmp_path, None))["items"]}
    assert (by["i3"]["qsrc"], by["i3"]["abstract"]) == ("title_subjects", None)


def test_vote_result_is_in_the_payload_only_with_three_judging_models(tmp_path):
    run = _make_run(tmp_path)               # two models
    assert all(i["sug"] is None for i in build_payload(run)["items"])
    d = run / "m3"
    d.mkdir()
    items = {"i1": [_cand("A", 1), _cand("B", 2)]}
    (d / "runlog.jsonl").write_text(json.dumps(_rec("m3", "i1", "Agreed item", "ok", items["i1"], ["B"])) + "\n",
                                    encoding="utf-8")
    p = build_payload(run)
    by = {i["id"]: i for i in p["items"]}
    assert by["i1"]["sug"] == ["A"]          # A: m1 + m2; B: m3 alone
    assert by["i2"]["sug"] is None           # m3 has no record for i2
    assert p["meta"]["vote"] == {"min_models": 3, "min_votes": 2}
