"""Phase 5 (Prune) tests.

Pure unit tests against synthetic FastCandidate/term data -- no built index
needed, mirroring the compose_query/rerank_by_usage unit-test section of
test_retrieve_phase4.py. Provider calls are stubbed with a FakeProvider;
no network or local model server is touched.

A real end-to-end run against the actual 440,612-record active vocabulary
(reproducing the todo's documented "College Creek" noise case and its
"Excavations (Archaeology)" clean-hit case, plus a FakeProvider round-trip
through the real index) was run separately during development -- not
included here since it depends on the ~330MB built index, matching why
test_retrieve_phase4.py's integration test depends on harvest.zip rather
than inlining it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # build/ -> fastsub, lcgft

import pytest

from fastsub.prune import (
    PruneProvider,
    ResolvedContext,
    build_base_label_index,
    build_prune_prompt,
    get_provider,
    prune_item,
    resolve_context,
    write_candidate_sets,
)
from fastsub.retrieve import FastCandidate


def _candidate(**overrides) -> FastCandidate:
    defaults = dict(
        label="Test heading",
        uri="http://id.worldcat.org/fast/1",
        facet="topical",
        lexical_score=0.3,
        usage_wc=10,
        final_score=0.35,
        broader=[],
        fast_id="fst00000001",
        base_label="Test heading",
        subdivisions=[],
        related=[],
    )
    defaults.update(overrides)
    return FastCandidate(**defaults)


class FakeProvider(PruneProvider):
    def __init__(self, response: str):
        self.response = response
        self.last_prompt: str | None = None

    def complete(self, prompt: str) -> str:
        self.last_prompt = prompt
        return self.response


# ---------------------------------------------------------------------------
# build_base_label_index
# ---------------------------------------------------------------------------

def test_base_label_index_only_includes_active_standalone_records():
    terms = [
        {"label": "Archaeology", "status": "active", "subdivisions": [], "broader": []},
        {"label": "Archaeology--Maryland", "status": "active", "subdivisions": ["Maryland"], "broader": []},
        {"label": "Deleted term", "status": "deleted", "subdivisions": [], "broader": []},
    ]
    index = build_base_label_index(terms)
    assert "Archaeology" in index
    assert "Archaeology--Maryland" not in index  # has its own subdivisions -- not standalone
    assert "Deleted term" not in index


# ---------------------------------------------------------------------------
# resolve_context -- priority order: broader -> base_label join -> related -> none
# ---------------------------------------------------------------------------

def test_resolve_context_prefers_direct_broader():
    c = _candidate(broader=[{"label": "Parent", "facet": "topical", "id": "fst2"}])
    ctx = resolve_context(c, base_label_index={})
    assert ctx.source == "direct_broader"
    assert ctx.terms == c.broader


def test_resolve_context_falls_back_to_base_label_join():
    c = _candidate(
        label="!Kung (African people)--Economic conditions",
        base_label="!Kung (African people)",
        subdivisions=["Economic conditions"],
        broader=[],
    )
    index = {
        "!Kung (African people)": [
            {"label": "!Kung (African people)", "status": "active",
             "broader": [{"label": "San (African people)", "facet": "topical", "id": "fst3"}]}
        ]
    }
    ctx = resolve_context(c, index)
    assert ctx.source == "base_label_join"
    assert ctx.terms[0]["label"] == "San (African people)"


def test_resolve_context_join_does_not_apply_to_simple_records():
    # base_label == label, no subdivisions -- the join is meaningless here
    # even if a coincidental index entry exists for the label.
    c = _candidate(label="Archaeology", base_label="Archaeology", subdivisions=[], broader=[])
    index = {"Archaeology": [{"label": "Archaeology", "status": "active",
                               "broader": [{"label": "Should not surface", "facet": "topical", "id": "x"}]}]}
    ctx = resolve_context(c, index)
    assert ctx.source == "none"


def test_resolve_context_falls_back_to_related_when_join_fails():
    c = _candidate(
        base_label="X",
        subdivisions=["Y"],
        broader=[],
        related=[{"label": "Adjacent concept", "facet": "topical", "id": "fst4"}],
    )
    # base_label matches a standalone record, but it too has no broader term
    index = {"X": [{"label": "X", "status": "active", "broader": []}]}
    ctx = resolve_context(c, index)
    assert ctx.source == "related"
    assert ctx.terms == c.related


def test_resolve_context_none_when_everything_fails():
    c = _candidate(base_label="X", subdivisions=["Y"], broader=[], related=[])
    ctx = resolve_context(c, base_label_index={})
    assert ctx.source == "none"
    assert ctx.terms == []


# ---------------------------------------------------------------------------
# build_prune_prompt -- positive inclusion framing
# ---------------------------------------------------------------------------

def test_prompt_uses_inclusion_framing_with_no_exclusion_vocabulary():
    # v0.5.0: small models echoed the 0.4.0 exclusion wording back as
    # rejection rationales inside the kept list. The prompt names what to
    # keep, says an empty answer is correct, and names no reason to leave
    # a heading out.
    item = {"title": "T", "subjects": [], "abstract": None, "query_source": None}
    candidates = [_candidate(label="A"), _candidate(label="B")]
    prompt = build_prune_prompt(item, candidates, base_label_index={})
    assert "Choose the headings that name what this item is about." in prompt
    assert "Choosing none is a correct answer." in prompt
    assert "copy the words from the item" in prompt
    lowered = prompt.lower()
    for phrase in ("lexically", "exclusion", "genuinely", "do not", "never"):
        assert phrase not in lowered, phrase


def test_prompt_orders_item_candidates_task():
    item = {"title": "T", "subjects": ["k"], "abstract": "A.", "query_source": "item_abstract"}
    prompt = build_prune_prompt(item, [_candidate(label="A")], base_label_index={})
    assert prompt.index("ITEM") < prompt.index("CANDIDATE SUBJECT HEADINGS") < prompt.index("TASK")


def test_prompt_marks_missing_abstract():
    item = {"title": "T", "subjects": [], "abstract": None, "query_source": None}
    prompt = build_prune_prompt(item, [_candidate()], base_label_index={})
    assert "Abstract: (none)" in prompt


def test_prompt_lists_every_candidate_label_verbatim():
    item = {"title": "T", "subjects": [], "abstract": None, "query_source": None}
    candidates = [_candidate(label="Foo--Bar"), _candidate(label="Baz")]
    prompt = build_prune_prompt(item, candidates, base_label_index={})
    assert '"Foo--Bar"' in prompt
    assert '"Baz"' in prompt


def test_prompt_includes_item_context_when_present():
    item = {
        "title": "T",
        "subjects": ["slave quarters", "Annapolis, MD"],
        "abstract": "An excavation report.",
        "query_source": "item_abstract",
    }
    prompt = build_prune_prompt(item, [_candidate()], base_label_index={})
    assert "Keywords: slave quarters; Annapolis, MD" in prompt
    assert "Abstract: An excavation report." in prompt
    # v0.5.0: query_source stays in the run data (reviewer's confidence
    # flag) and out of the prompt.
    assert "item_abstract" not in prompt


# ---------------------------------------------------------------------------
# prune_item -- strict validation, fail closed
# ---------------------------------------------------------------------------

def test_prune_item_accepts_wellformed_response():
    candidates = [_candidate(label="A"), _candidate(label="B")]
    provider = FakeProvider(json.dumps([{"label": "A", "rationale": "Fits the subject matter."}]))
    result = prune_item({"title": "T"}, candidates, base_label_index={}, provider=provider)
    assert len(result) == 1
    assert result[0].label == "A"
    assert result[0].rationale == "Fits the subject matter."


def test_prune_item_rejects_whole_response_on_hallucinated_label():
    candidates = [_candidate(label="A")]
    provider = FakeProvider(json.dumps([
        {"label": "A", "rationale": "ok"},
        {"label": "Not a real candidate", "rationale": "hallucinated"},
    ]))
    result = prune_item({"title": "T"}, candidates, base_label_index={}, provider=provider)
    assert result == []


def test_prune_item_rejects_malformed_json():
    candidates = [_candidate(label="A")]
    provider = FakeProvider("not json")
    result = prune_item({"title": "T"}, candidates, base_label_index={}, provider=provider)
    assert result == []


def test_prune_item_accepts_legitimate_empty_list():
    candidates = [_candidate(label="A")]
    provider = FakeProvider("[]")
    result = prune_item({"title": "T"}, candidates, base_label_index={}, provider=provider)
    assert result == []


def test_prune_item_rejects_entry_missing_rationale():
    candidates = [_candidate(label="A")]
    provider = FakeProvider(json.dumps([{"label": "A"}]))
    result = prune_item({"title": "T"}, candidates, base_label_index={}, provider=provider)
    assert result == []


def test_prune_item_dedupes_repeated_label_without_rejecting():
    candidates = [_candidate(label="A")]
    provider = FakeProvider(json.dumps([
        {"label": "A", "rationale": "first"},
        {"label": "A", "rationale": "duplicate"},
    ]))
    result = prune_item({"title": "T"}, candidates, base_label_index={}, provider=provider)
    assert len(result) == 1


def test_prune_item_no_candidates_short_circuits_without_calling_provider():
    provider = FakeProvider("[]")
    result = prune_item({"title": "T"}, [], base_label_index={}, provider=provider)
    assert result == []
    assert provider.last_prompt is None  # never called


# ---------------------------------------------------------------------------
# Provider dispatch -- Ministral local now, API reserved not implemented
# ---------------------------------------------------------------------------

def test_get_provider_local_ministral():
    from fastsub.prune import LocalMinistralProvider
    provider = get_provider("local_ministral")
    assert isinstance(provider, LocalMinistralProvider)


def test_get_provider_api_not_implemented_yet():
    with pytest.raises(NotImplementedError):
        get_provider("api")


def test_get_provider_unknown_raises():
    with pytest.raises(ValueError):
        get_provider("something_else")


# ---------------------------------------------------------------------------
# write_candidate_sets -- persisted before any provider call
# ---------------------------------------------------------------------------

def test_write_candidate_sets_round_trip(tmp_path):
    candidates = [_candidate(label="A"), _candidate(label="B")]
    path = tmp_path / "candidate_sets.jsonl"
    write_candidate_sets({"item-1": candidates}, path)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["item_id"] == "item-1"
    assert [c["label"] for c in record["candidates"]] == ["A", "B"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


# ---------------------------------------------------------------------------
# v0.5.0: self-rejecting answers, short context line
# ---------------------------------------------------------------------------

from fastsub.prune import prune_item_detailed  # noqa: E402


def test_answer_whose_rationale_argues_against_its_heading_is_rejected_whole():
    # Shape from the 2026-10-21 Qwen run: a "fits" entry beside a self-rejection.
    candidates = [_candidate(label="Gay rights"), _candidate(label="Lavender oil")]
    raw = json.dumps([
        {"label": "Gay rights", "rationale": "The paper analyzes discrimination against gay employees."},
        {"label": "Lavender oil", "rationale": "This heading was incorrectly included as it refers to a fragrance."},
    ])
    out = prune_item_detailed({"title": "T"}, candidates, {}, FakeProvider(raw))
    assert out.status == "rejected" and out.results == []
    assert '"incorrectly included"' in out.error


def test_ordinary_rationale_passes_the_self_rejection_check():
    candidates = [_candidate(label="Deafness in children")]
    raw = json.dumps([{"label": "Deafness in children",
                       "rationale": "cochlear implants for children within the Deaf community"}])
    out = prune_item_detailed({"title": "T"}, candidates, {}, FakeProvider(raw))
    assert out.status == "ok" and out.error is None


def test_mismatched_answer_records_its_reason():
    out = prune_item_detailed({"title": "T"}, [_candidate(label="A")], {},
                              FakeProvider(json.dumps([{"label": "Z", "rationale": "r"}])))
    assert out.status == "rejected" and "candidate list" in out.error


def test_no_broader_term_context_line_is_short():
    prompt = build_prune_prompt({"title": "T"}, [_candidate(label="A", broader=[], related=[])], {})
    assert '1. "A" -- (no broader term)' in prompt
