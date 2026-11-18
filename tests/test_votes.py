"""Vote rule (ruling 2026-11-18): filter only when 3+ models judged the
item; then a heading needs 2+ votes. Empty answers count as judgments;
rejected and error do not."""

from fastsub.prune_compare import suggested, vote_summary


def r(status, *inc, iid="x"):
    return {"item_id": iid, "status": status, "included": list(inc)}


def test_three_judged_needs_two_votes():
    assert suggested([r("ok", "A", "B"), r("ok", "A", "C"), r("ok", "B")]) == ["A", "B"]


def test_empty_answer_is_a_vote_against():
    assert suggested([r("ok", "A", "B"), r("ok", "A"), r("empty")]) == ["A"]


def test_fewer_than_three_judged_means_no_filter():
    assert suggested([r("ok", "A"), r("ok", "B")]) is None
    assert suggested([r("ok", "A"), r("ok", "B"), r("rejected")]) is None
    assert suggested([r("ok", "A"), r("ok", "B"), r("error")]) is None
    assert suggested([r("ok", "A"), None, r("ok", "A")]) is None


def test_duplicate_label_in_one_answer_counts_once():
    assert suggested([r("ok", "A", "A"), r("ok", "B"), r("ok", "C")]) == []


def test_vote_summary_counts():
    logs = {"m1": [r("ok", "A", "B"), r("ok", "Q", iid="y")],
            "m2": [r("ok", "A"), r("rejected", iid="y")],
            "m3": [r("empty"), r("ok", "Q", iid="y")]}
    assert vote_summary(logs).splitlines()[-1] == "| 1 | 1 | 2 | 1 | 1 |"
