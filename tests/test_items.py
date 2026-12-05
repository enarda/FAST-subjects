"""The item and its text tier, from DSpace JSON and from the form
(DECISIONS.md#item-text-tiers)."""

import json

from fastsub.items import ENTERED_TEXT, item_from_form, load_item


def _item(tmp_path, md):
    p = tmp_path / "item.json"
    p.write_text(json.dumps({"uuid": "u", "metadata": md}), encoding="utf-8")
    return load_item(p)


def test_abstract_tier(tmp_path):
    it = _item(tmp_path, {"dc.title": [{"value": "T"}], "dc.description.abstract": [{"value": "A"}]})
    assert (it["query_source"], it["abstract"]) == ("item_abstract", "A")


def test_long_description_tier(tmp_path):
    it = _item(tmp_path, {"dc.title": [{"value": "T"}], "dc.description": [{"value": "d" * 200}]})
    assert it["query_source"] == "item_description"


def test_no_usable_text_is_title_subjects_with_no_abstract(tmp_path):
    it = _item(tmp_path, {"dc.title": [{"value": "T"}], "dc.subject": [{"value": "k"}],
                          "dc.description": [{"value": "Presented at a venue."}]})
    assert (it["query_source"], it["abstract"], it["subjects"]) == ("title_subjects", None, ["k"])


def test_item_from_form_tiers():
    assert item_from_form("u", "T", "Some text", [])["query_source"] == ENTERED_TEXT
    assert item_from_form("u", "T", "  ", ["a"])["query_source"] == "title_subjects"
    assert item_from_form("u", "T", "x", [], query_source="item_abstract")["query_source"] == "item_abstract"
    it = item_from_form("u", "  ", "x", [" a ", ""])
    assert it["title"] is None and it["subjects"] == ["a"]
