"""drum.load_drum_item text tiers (v0.5.0: tier 3 is title_subjects)."""

import json

from fastsub.drum import load_drum_item


def _item(tmp_path, md):
    p = tmp_path / "item.json"
    p.write_text(json.dumps({"uuid": "u", "metadata": md}), encoding="utf-8")
    return load_drum_item(p)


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
