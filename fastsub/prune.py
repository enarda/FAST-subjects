"""Phase 5 — Prune.

Context resolution (broader -> base_label join -> related -> none), a
positive-inclusion prompt over the exact candidate set, and a provider
abstraction over local models (Ministral 8B baseline; Qwen3.5-4B and
Gemma 4 E4B under test -- see providers.py). See
fast-subject-assistant-todo.md, Phase 5.

The base_label join implemented here is the fallback confirmed against the
real 486,765-record vocabulary: of 234,241 active subdivided candidates
with no broader term of their own, 211,281 (90.2%) resolve to a broader
term through their base_label's standalone record. Direct broader-term
coverage across the whole active vocabulary is 33.5%; this join brings it
to 81.4%. The remaining 18.6% falls through to `related`, then to
label-only judgment -- in that order, per the todo's contingency.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import requests

from .constants import (
    PRUNE_LOCAL_ENDPOINT,
    PRUNE_MODEL,
    PRUNE_PROVIDER,
    PRUNE_TEMPERATURE,
    PRUNE_TIMEOUT_SECONDS,
)
from .providers import PROFILES, ProfileProvider
from .retrieve import FastCandidate

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Context resolution
# ---------------------------------------------------------------------------

def build_base_label_index(terms: list[dict]) -> dict[str, list[dict]]:
    """label -> active standalone term records (no subdivisions of their
    own) sharing that label. Built once per batch from the same slim
    metadata list the index carries (indexing.slim_term_record output),
    not recomputed per candidate -- same pattern as
    indexing.build_replaced_by_map."""
    index: dict[str, list[dict]] = {}
    for t in terms:
        if t.get("status") == "active" and not t.get("subdivisions"):
            index.setdefault(t["label"], []).append(t)
    return index


@dataclass(frozen=True)
class ResolvedContext:
    """source is one of "direct_broader" | "base_label_join" | "related" |
    "none" -- carried through so the prompt can label the context
    correctly (a related term is not a broader term and the prompt must
    not imply hierarchy that isn't there)."""
    source: str
    terms: list[dict] = field(default_factory=list)


def resolve_context(
    candidate: FastCandidate, base_label_index: dict[str, list[dict]]
) -> ResolvedContext:
    """broader -> base_label join -> related -> none, in that order.

    The base_label join only applies to subdivided candidates (a simple
    record's base_label == label; joining a standalone record to itself
    would just be the direct_broader case with extra steps, and simple
    records without a broader term get no benefit from it -- confirmed on
    the real vocabulary, see the module docstring).
    """
    if candidate.broader:
        return ResolvedContext("direct_broader", candidate.broader)

    if candidate.subdivisions:
        standalone = base_label_index.get(candidate.base_label, [])
        with_broader = [s for s in standalone if s.get("broader")]
        if with_broader:
            # Ambiguous multi-match (>1 active standalone record for the
            # same base_label string) is a confirmed non-issue on the real
            # vocabulary -- 0 cases out of 234,241. Take the first rather
            # than adding merge logic for a case that doesn't occur.
            return ResolvedContext("base_label_join", with_broader[0]["broader"])

    if candidate.related:
        return ResolvedContext("related", candidate.related)

    return ResolvedContext("none", [])


_CONTEXT_LABELS = {
    "direct_broader": "Broader term",
    "base_label_join": "Broader term (via base concept)",
    "related": "Related term (non-hierarchical)",
}


def _format_context(ctx: ResolvedContext) -> str:
    if ctx.source == "none":
        return "(no broader term)"   # v0.5.0: was a 10-word line repeated on most rows
    names = ", ".join(t["label"] for t in ctx.terms)
    return f"{_CONTEXT_LABELS[ctx.source]}: {names}"


# ---------------------------------------------------------------------------
# Prompt construction -- positive inclusion framing
# ---------------------------------------------------------------------------

# v0.5.0 prompt, drafted for 4-8B models (2026-11-18). Item first,
# candidates second, task last: small models weight what they read most
# recently. Short sentences, positive instructions only. The 0.4.0 prompt
# carried exclusion wording ("lexically close", "do not list exclusions")
# that the 2026-10-21 runs echoed back as rejection rationales inside the
# kept list; nothing here names a reason to leave a heading out. No FAST
# background sentence and no query_source label: the model needs neither,
# and query_source stays in the run data as the reviewer's confidence flag.
_TASK = (
    "TASK",
    "Choose the headings that name what this item is about.",
    "Most candidates will not fit. Usually one to five fit. "
    "Choosing none is a correct answer.",
    "For each heading you choose, copy the words from the item that show "
    "it is about that subject.",
    "Use only the title, keywords, and abstract above.",
    'Answer in JSON: a list of {"label": "<heading copied exactly from the '
    'list>", "rationale": "<the words from the item>"}. If you choose none, '
    "answer [].",
)


def build_prune_prompt(
    item: dict,
    candidates: list[FastCandidate],
    base_label_index: dict[str, list[dict]],
) -> str:
    lines = [
        "ITEM",
        f"Title: {item.get('title') or '(none)'}",
    ]
    if item.get("subjects"):
        lines.append(f"Keywords: {'; '.join(item['subjects'])}")
    lines.append(f"Abstract: {item.get('abstract') or '(none)'}")

    lines.append("")
    lines.append("CANDIDATE SUBJECT HEADINGS")
    for i, c in enumerate(candidates, 1):
        ctx = resolve_context(c, base_label_index)
        lines.append(f'{i}. "{c.label}" -- {_format_context(ctx)}')

    lines.append("")
    lines.extend(_TASK)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Provider abstraction
# ---------------------------------------------------------------------------

class PruneProvider(Protocol):
    """Minimum contract: complete(prompt) -> raw completion text.

    A provider may additionally implement
    complete_for_labels(prompt, labels) -> str. When present, prune_item()
    calls it instead, passing the exact candidate label list so the
    provider can constrain decoding to those labels (providers.ProfileProvider
    does). Providers without it (LocalMinistralProvider, ManualProvider)
    behave exactly as before."""
    def complete(self, prompt: str) -> str: ...


@dataclass
class LocalMinistralProvider:
    """Legacy: OpenAI-chat-compatible local endpoint, unconstrained output,
    no model profile. Kept so existing callers and tests are undisturbed.
    For the model comparison use the "ministral-3-8b" profile instead -- it
    runs the same model with schema-constrained decoding, which is the
    like-for-like baseline against qwen3.5-4b and gemma-4-e4b."""
    endpoint: str = PRUNE_LOCAL_ENDPOINT
    model: str = PRUNE_MODEL
    temperature: float = PRUNE_TEMPERATURE
    timeout: float = PRUNE_TIMEOUT_SECONDS

    def complete(self, prompt: str) -> str:
        resp = requests.post(
            self.endpoint,
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


@dataclass
class ManualProvider:
    """Returns a pre-written response instead of calling anything. Not part
    of get_provider() dispatch -- it takes a required constructor arg
    (the response), unlike the zero-arg providers get_provider() builds.
    Meant for exactly one thing: running a real, hand-composed completion
    (from a person, or from an LLM reasoning over the prompt in a chat
    interface rather than through an API call) through the same
    prompt-building and strict-validation path a live provider would use --
    dogfooding the prompt's quality before an endpoint exists to call."""
    response: str

    def complete(self, prompt: str) -> str:
        return self.response


def get_provider(name: str = PRUNE_PROVIDER, **kwargs: Any) -> PruneProvider:
    """name is "local_ministral" (legacy), a key of providers.PROFILES
    ("ministral-3-8b" | "qwen3.5-4b" | "gemma-4-e4b"), or "api" (reserved).
    kwargs go to ProfileProvider (endpoint, constrain, overrides, ...)."""
    if name == "local_ministral":
        return LocalMinistralProvider()
    if name in PROFILES:
        return ProfileProvider(PROFILES[name], **kwargs)
    if name == "api":
        raise NotImplementedError(
            "the 'api' provider flag is reserved (todo Phase 5: 'add "
            "provider flag but do not tune against an API yet') -- not "
            "implemented, models stay local for now"
        )
    raise ValueError(f"unknown prune provider: {name!r}")


# ---------------------------------------------------------------------------
# Output validation -- exact candidate set, verbatim labels, empty fallback
# ---------------------------------------------------------------------------

def _parse_llm_output(raw: str, valid_labels: set[str]) -> list[dict] | None:
    """Strict validation, fail closed. Returns None (not []) on any
    malformation so callers can tell "the model legitimately included
    nothing" from "the response was garbage" if that distinction ever
    matters for diagnostics -- prune_item() below treats both as empty.

    A single bad entry (wrong type, label not in the exact candidate set,
    missing rationale) rejects the WHOLE response rather than salvaging
    the valid-looking entries. Partial trust of a possibly-malformed
    generation is exactly the kind of thing that ships silently wrong in
    controlled-vocabulary output; reject and fall back to empty instead.
    """
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, list):
        return None

    seen: set[str] = set()
    out: list[dict] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            return None
        label = entry.get("label")
        rationale = entry.get("rationale")
        if not isinstance(label, str) or not isinstance(rationale, str) or not rationale.strip():
            return None
        if label not in valid_labels:
            return None
        if label in seen:
            continue  # duplicate entry for the same label -- dedupe, not a rejection reason
        seen.add(label)
        out.append({"label": label, "rationale": rationale})
    return out


# Phrases with which a rationale argues against the heading it is attached
# to. Checked against all 813 kept answers of the 2026-10-21 runs: 35
# answers matched (Qwen3.5 4B 27, Ministral 3 8B 6, Gemma 4 E4B 2) and every
# match read as a self-rejection. Phrases that also occur in legitimate
# rationales ("does not mention ... explicitly", "unrelated to") are left
# out; each excluded one was fully covered by a listed phrase in that data.
SELF_REJECTION_PHRASES = (
    "incorrectly included", "incorrectly selected", "does not describe",
    "does not genuinely", "selected only because", "is excluded",
    "is not included", "not included because", "should not be included",
    "should be excluded", "irrelevant", "does not fit", "not applicable",
)


def self_rejection(included: list[dict]) -> str | None:
    """The first phrase from SELF_REJECTION_PHRASES found in any rationale,
    or None. An answer that argues against its own picks is not trusted in
    part: a model in that mode was annotating the candidate list rather
    than selecting from it, and its positive-sounding entries are no more
    reliable (2026-10-21: Qwen's "fits" entries on one such answer included
    "United States in opera")."""
    for entry in included:
        text = entry["rationale"].lower()
        for phrase in SELF_REJECTION_PHRASES:
            if phrase in text:
                return phrase
    return None


# ---------------------------------------------------------------------------
# Candidate-set persistence -- before any provider call
# ---------------------------------------------------------------------------

def write_candidate_sets(
    item_candidates: dict[str, list[FastCandidate]], path: str | Path
) -> None:
    """Persist item_id -> candidate list to JSONL before pruning starts.
    Written once per batch, before any provider is invoked, so a local
    Ministral run and a later API run are diffed against byte-identical
    input -- not regenerated per provider, which would let retrieval
    nondeterminism (there isn't any here, but don't rely on that staying
    true) contaminate the comparison."""
    path = Path(path)
    with open(path, "w", encoding="utf-8") as f:
        for item_id, candidates in item_candidates.items():
            f.write(json.dumps({
                "item_id": item_id,
                "candidates": [asdict(c) for c in candidates],
            }, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PruneResult:
    """One surviving candidate after pruning, carrying exactly what Phase
    6's CSV schema needs per row beyond item_id/vocab/decision (those are
    added at the CSV-writing stage, not here)."""
    label: str
    uri: str
    facet: str
    lexical_score: float
    usage_wc: int
    final_score: float
    rationale: str


@dataclass(frozen=True)
class PruneOutcome:
    """prune_item() result plus how it was reached.

    status:
      no_candidates -- nothing to prune, provider not called
      ok            -- >=1 heading survived
      empty         -- valid response, model included nothing
      rejected      -- response failed strict validation, or a rationale argues
                       against its own heading (whole response dropped;
                       the reason is in `error`)
      error         -- transport / response-shape failure; item was NOT judged

    "empty" and "rejected"/"error" all yield zero results, but they mean
    different things: only "empty" is a judgment. The run log keeps them
    apart so a flaky server can't masquerade as a picky model."""
    results: list[PruneResult]
    status: str
    raw: str | None = None
    error: str | None = None
    stats: dict = field(default_factory=dict)


def candidate_digest(candidates: list[FastCandidate]) -> str:
    """Short hash of the ordered candidate labels; lets compare tooling
    verify two runs saw identical input."""
    h = hashlib.sha1("\n".join(c.label for c in candidates).encode("utf-8"))
    return h.hexdigest()[:12]


def prune_item_detailed(
    item: dict,
    candidates: list[FastCandidate],
    base_label_index: dict[str, list[dict]],
    provider: PruneProvider,
) -> PruneOutcome:
    if not candidates:
        return PruneOutcome([], "no_candidates")

    prompt = build_prune_prompt(item, candidates, base_label_index)
    by_label = {c.label: c for c in candidates}

    complete_for_labels = getattr(provider, "complete_for_labels", None)
    try:
        if complete_for_labels is not None:
            raw = complete_for_labels(prompt, list(by_label))
        else:
            raw = provider.complete(prompt)
    except (requests.RequestException, KeyError, IndexError) as exc:
        log.warning("prune provider error on %r: %s", item.get("uuid"), exc)
        return PruneOutcome([], "error", error=f"{type(exc).__name__}: {exc}")

    stats = dict(getattr(provider, "last_stats", {}) or {})
    included = _parse_llm_output(raw, set(by_label))
    if included is None:
        return PruneOutcome([], "rejected", raw=raw, stats=stats,
                            error="the answer did not match the candidate list")
    phrase = self_rejection(included)
    if phrase:
        return PruneOutcome([], "rejected", raw=raw, stats=stats,
                            error=f'a rationale argues against its own heading ("{phrase}")')
    if not included:
        return PruneOutcome([], "empty", raw=raw, stats=stats)

    results = [
        PruneResult(
            label=c.label,
            uri=c.uri,
            facet=c.facet,
            lexical_score=c.lexical_score,
            usage_wc=c.usage_wc,
            final_score=c.final_score,
            rationale=entry["rationale"],
        )
        for entry in included
        for c in [by_label[entry["label"]]]
    ]
    return PruneOutcome(results, "ok", raw=raw, stats=stats)


def prune_item(
    item: dict,
    candidates: list[FastCandidate],
    base_label_index: dict[str, list[dict]],
    provider: PruneProvider,
) -> list[PruneResult]:
    return prune_item_detailed(item, candidates, base_label_index, provider).results


def prune_batch(
    items_and_candidates: list[tuple[dict, list[FastCandidate]]],
    terms: list[dict],
    output_dir: str | Path,
    provider_name: str = PRUNE_PROVIDER,
    *,
    provider: PruneProvider | None = None,
    run_log: str | Path | None = None,
    progress: Callable[[int, int, PruneOutcome], None] | None = None,
) -> dict[str, list[PruneResult]]:
    """Full Phase 5 path for a batch: persist candidate sets, then prune
    each item against the chosen provider.

    provider   -- a ready-made instance; overrides provider_name (use this
                  to pass endpoint / constrain / sampling overrides)
    run_log    -- JSONL path; one record per item with status, included
                  labels, raw completion, candidate digest, query_source
                  (v0.5.0: the text tier the run actually used) and provider
                  stats (latency, tokens, finish_reason). This is what
                  prune_compare reads.
    progress   -- called after each item as progress(done, total, outcome);
                  the CLI uses it for the running count."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    write_candidate_sets(
        {item["uuid"]: candidates for item, candidates in items_and_candidates},
        output_dir / "candidate_sets.jsonl",
    )

    base_label_index = build_base_label_index(terms)
    provider = provider or get_provider(provider_name)
    provider_id = getattr(provider, "name", type(provider).__name__)

    results: dict[str, list[PruneResult]] = {}
    log_fh = open(run_log, "w", encoding="utf-8") if run_log else None
    try:
        total = len(items_and_candidates)
        for done, (item, candidates) in enumerate(items_and_candidates, 1):
            outcome = prune_item_detailed(item, candidates, base_label_index, provider)
            results[item["uuid"]] = outcome.results
            if log_fh:
                log_fh.write(json.dumps({
                    "item_id": item["uuid"],
                    "item_title": item.get("title"),
                    "query_source": item.get("query_source"),
                    "provider": provider_id,
                    "status": outcome.status,
                    "n_candidates": len(candidates),
                    "n_included": len(outcome.results),
                    "included": [r.label for r in outcome.results],
                    "candidate_digest": candidate_digest(candidates),
                    "raw": outcome.raw,
                    "error": outcome.error,
                    "stats": outcome.stats,
                }, ensure_ascii=False) + "\n")
                log_fh.flush()
            if progress:
                progress(done, total, outcome)
    finally:
        if log_fh:
            log_fh.close()
    return results
