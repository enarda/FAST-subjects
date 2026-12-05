"""Run folders: the vote rule and the report.

The vote (DECISIONS.md#vote-rule): filter only when 3+ models judged the
item; then a heading needs 2+ votes. Empty answers count as judgments;
rejected and error do not."""

from fastsub.runs import agreement, suggested, summarize, vote_summary, write_disagreements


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


def rec(item, provider, status, included, digest="d", lat=1.0):
    return {"item_id": item, "provider": provider, "status": status, "n_included": len(included),
            "included": included, "candidate_digest": digest,
            "stats": {"latency_s": lat, "completion_tokens": 10, "finish_reason": "stop"}}


def test_report_pieces(tmp_path):
    logs = {
        "A": [rec("1", "A", "ok", ["x", "y"]), rec("2", "A", "empty", []), rec("3", "A", "rejected", [])],
        "B": [rec("1", "B", "ok", ["x"]), rec("2", "B", "empty", []), rec("3", "B", "ok", ["z"], digest="OTHER")],
    }
    assert "| A | 3 | 33% | 33% | 33% |" in summarize(logs)
    table, warnings = agreement(logs)
    assert "| A vs B | 2 | 0.75 | 0 |" in table          # item 3 excluded: A rejected
    assert any("item 3" in w for w in warnings)
    n = write_disagreements(logs, tmp_path / "d.csv")
    assert n == 2                                          # item 1 (differs), item 3 (A not judged)
