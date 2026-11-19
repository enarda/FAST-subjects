"""Phase 4 — Retrieve.

compose_query -> search_tfidf -> usage-weighted rerank -> per-base_label cap
-> top-N candidates.

search_tfidf was lifted from lcgft.retrieval (MIT, same author) so this
package has no external dependency. It carries the lexical_score <= 0 hard
gate and the facet-filter hook (dead path in v1, left wired). See
search_tfidf's docstring for what changed in the lift, and
fast-subject-assistant-todo.md, Phase 4.

v0.4.0: cap_per_base_label() added between rerank and truncation
(phase4-retrieval-revisions.md, R3).

v0.6.0: a second source. When a DenseIndex is passed, its top DENSE_POOL_N
(sentence-embedding search, fastsub.dense) are fused with the reranked
TF-IDF pool by reciprocal rank fusion (fuse_rrf) before the lift and cap.
One entry point, one pool; without a DenseIndex the path is as before.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .constants import (
    CANDIDATE_TOP_N,
    DENSE_POOL_N,
    MAX_PER_BASE_LABEL,
    QUERY_WEIGHTS,
    RERANK_BETA,
    RRF_K,
)

# How many candidates to pull from search_tfidf before reranking. Must be
# larger than CANDIDATE_TOP_N: the usage rerank is a monotonic >=1x boost
# (never demotes), so a lower-lexical/high-usage term outside a top-30
# lexical cut could belong in the final top-30 after rerank. Retrieving a
# wider pool first, then reranking, then truncating avoids that cutoff
# artifact. 100 is a generous multiple of 30 for a corpus this small; revisit
# if the real FAST index (Phase 2) makes this a latency concern. Since
# v0.4.0 the pool also backfills slots freed by the per-base_label cap.
RETRIEVAL_POOL_N = 100


# ---------------------------------------------------------------------------
# Lexical search
# ---------------------------------------------------------------------------

def _facet_matches(term: dict, facet_filter: list[str] | None) -> bool:
    if not facet_filter:
        return True
    return term.get("facet") in facet_filter


def search_tfidf(
    query: str,
    vectorizer: TfidfVectorizer,
    tfidf_matrix: sparse.spmatrix,
    terms: list[dict],
    top_n: int = 15,
    facet_filter: list[str] | None = None,
) -> list[tuple[dict, float]]:
    """Cosine-similarity search over the TF-IDF index. Returns up to top_n
    (term, lexical_score) pairs, best first. Terms scoring <= 0 are never
    returned: that is the hard gate the usage rerank relies on.

    Lifted from lcgft.retrieval.search_tfidf + _filter_and_rank. Two
    changes, both deliberate:
      - `discipline_filter` (matched term["disciplines"], a key FAST terms
        never carry, so any non-empty filter returned nothing) became
        `facet_filter`, matched against term["facet"], which FAST terms do
        carry. The todo's "facet filter left wired as a dead path" hook is
        now functional if ever switched on; with the default None the
        behavior is identical to before.
      - `include_deprecated` and its is_deprecated() check were dropped.
        LCGFT's default (True) made it a no-op here, and FAST deleted
        records never enter the index (excluded at build time).
    """
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    ranked = np.argsort(scores)[::-1]

    hits: list[tuple[dict, float]] = []
    for idx in ranked:
        score = float(scores[idx])
        if score <= 0:
            continue
        term = terms[int(idx)]
        if not _facet_matches(term, facet_filter):
            continue
        hits.append((term, score))
        if len(hits) >= top_n:
            break
    return hits


# ---------------------------------------------------------------------------
# Query composition
# ---------------------------------------------------------------------------

def compose_query(item: dict, weights: dict[str, int] = QUERY_WEIGHTS) -> str:
    parts: list[str] = []
    if item.get("title"):
        parts.extend([item["title"]] * weights.get("title", 1))
    if item.get("subjects"):
        parts.extend(["; ".join(item["subjects"])] * weights.get("subjects", 1))
    if item.get("abstract"):
        parts.extend([item["abstract"]] * max(weights.get("abstract", 1), 0))
    return ". ".join(parts)


# ---------------------------------------------------------------------------
# Usage-weighted rerank
# ---------------------------------------------------------------------------

def rerank_by_usage(
    hits: list[tuple[dict, float]], beta: float = RERANK_BETA
) -> list[tuple[dict, float, float]]:
    """final = lexical * (1 + beta * log1p(usage_wc)).

    Monotonic, non-decreasing in usage_wc — usage can only boost a term
    already surfaced by lexical match, never introduce one lexical match
    didn't find and never demote one below a lower-usage competitor with
    higher lexical score by more than the boost allows.

    hits are expected to already satisfy lexical_score > 0 (search_tfidf's
    _filter_and_rank drops score <= 0 before this ever runs). The assert is
    a defensive check on that invariant, not new filtering logic — the hard
    gate itself lives upstream in search_tfidf().
    """
    reranked: list[tuple[dict, float, float]] = []
    for term, lexical_score in hits:
        assert lexical_score > 0, "hard gate violated upstream in search_tfidf"
        usage_wc = term.get("usage_wc", 0) or 0
        final_score = lexical_score * (1 + beta * math.log1p(usage_wc))
        reranked.append((term, lexical_score, final_score))
    reranked.sort(key=lambda t: t[2], reverse=True)
    return reranked


# ---------------------------------------------------------------------------
# Per-base_label cap
# ---------------------------------------------------------------------------

def _base_key(term: dict) -> str:
    return term.get("base_label") or term.get("label", "")


def lift_plain_headings(reranked: list[tuple[dict, float, float]]) -> list[tuple[dict, float, float]]:
    """Move each base label's plain heading (the record whose label is the
    base label itself, no subdivisions) up to its group's best position.

    Subdivided records carry base_label x2 in their TF-IDF documents
    (compose_text), so `X--Y` routinely outscores `X`; the cap then kept
    three subdivisions and dropped `X`. On the 2026-10-21 items this removed
    312 plain headings in 187 of 281 items, among them `Dung beetles` at rank
    4 for "Dung Beetles and Microbial Decomposition" and `Human trafficking`
    at rank 9 for "Human Trafficking" (pool audit, 2026-11-18). The plain
    heading now rides with its best subdivision. Other rows keep their order;
    rank order is no longer strictly score order for a lifted row.
    """
    first: dict[str, int] = {}
    plain: dict[str, int] = {}
    for i, (term, _, _) in enumerate(reranked):
        key = _base_key(term)
        first.setdefault(key, i)
        if key not in plain and not term.get("subdivisions") and term.get("label") == key:
            plain[key] = i
    lift = {first[k]: i for k, i in plain.items() if i > first[k]}
    if not lift:
        return reranked
    moved = set(lift.values())
    out = []
    for i, row in enumerate(reranked):
        if i in lift:
            out.append(reranked[lift[i]])
        if i not in moved:
            out.append(row)
    return out


def cap_per_base_label(
    reranked: list[tuple[dict, float, float]],
    max_per_base: int | None = MAX_PER_BASE_LABEL,
    top_n: int = CANDIDATE_TOP_N,
) -> list[tuple[dict, float, float]]:
    """Walk the reranked list best-first, keep a row only while its
    base_label has fewer than max_per_base rows already kept, stop at top_n.

    Rank order is preserved; a skipped row is never revisited, so the cap
    removes the lowest-ranked surplus of each base_label and the next-best
    rows from other base_labels (pulled from the pool) fill the freed slots.
    The set returned is the best top_n rows satisfying the cap, not a
    top-N-then-delete. max_per_base of 0 or None disables the cap and
    reduces to plain truncation.

    base_label falls back to label when absent, the same default
    retrieve_for_item() uses for FastCandidate.base_label.

    Before the walk, lift_plain_headings() moves each group's plain heading
    to the group's best position, so a capped group keeps its plain heading
    and its best max_per_base - 1 subdivisions.
    """
    if not max_per_base:
        return reranked[:top_n]
    reranked = lift_plain_headings(reranked)

    kept: list[tuple[dict, float, float]] = []
    seen: dict[str, int] = {}
    for row in reranked:
        term = row[0]
        key = _base_key(term)
        if seen.get(key, 0) >= max_per_base:
            continue
        seen[key] = seen.get(key, 0) + 1
        kept.append(row)
        if len(kept) >= top_n:
            break
    return kept


# ---------------------------------------------------------------------------
# Candidate assembly
# ---------------------------------------------------------------------------

def _key(term: dict) -> str:
    return term.get("fast_id") or term.get("label", "")


def fuse_rrf(
    tfidf_rows: list[tuple[dict, float, float]],
    dense_rows: list[tuple[dict, float]],
    k: int = RRF_K,
) -> tuple[list[tuple[dict, float, float]], dict[str, dict]]:
    """Reciprocal rank fusion of the reranked TF-IDF pool and the dense hits.

    Each heading scores the sum of 1 / (k + rank) over the lists it is in
    (ranks from 1), so a heading both sources found rises above one either
    found alone at the same rank. Returns rows shaped like rerank_by_usage's
    (term, lexical_score, fused_score), best first, with lexical_score 0.0
    for a heading only dense search found; and a map from fast_id to
    {"tfidf": rank, "dense": rank, "dense_score": cosine} for whichever
    applies. Ties break by TF-IDF rank, then dense rank, then label, so the
    order is deterministic.
    """
    score: dict[str, float] = {}
    rows: dict[str, list] = {}
    src: dict[str, dict] = {}
    for rank, (term, lexical, _final) in enumerate(tfidf_rows, 1):
        key = _key(term)
        if "tfidf" in src.get(key, {}):
            continue
        score[key] = score.get(key, 0.0) + 1.0 / (k + rank)
        rows[key] = [term, lexical]
        src.setdefault(key, {})["tfidf"] = rank
    for rank, (term, cosine) in enumerate(dense_rows, 1):
        key = _key(term)
        if "dense" in src.get(key, {}):
            continue
        score[key] = score.get(key, 0.0) + 1.0 / (k + rank)
        rows.setdefault(key, [term, 0.0])
        src.setdefault(key, {}).update({"dense": rank, "dense_score": round(float(cosine), 4)})
    big = len(tfidf_rows) + len(dense_rows) + 1
    order = sorted(score, key=lambda key: (-score[key], src[key].get("tfidf", big), src[key].get("dense", big),
                                           rows[key][0].get("label", "")))
    return [(rows[key][0], rows[key][1], score[key]) for key in order], src


@dataclass(frozen=True)
class FastCandidate:
    """One suggested FAST heading for a DRUM item, carrying enough context
    for both Phase 5 pruning and Phase 6 CSV output.

    fast_id/base_label/subdivisions/related were added when Phase 5 was
    built: the docstring above already claimed this dataclass carried
    "enough context for Phase 5 pruning," but the constructor below was
    dropping exactly the fields the base_label-join contingency needs
    (base_label to do the join, related for the fallback tier after that).
    slim_term_record() already produces all four; retrieve_for_item() just
    wasn't passing them through. Caught building prune.py, not by inspection."""
    label: str
    uri: str
    facet: str
    lexical_score: float
    usage_wc: int
    final_score: float
    broader: list[dict] = field(default_factory=list)
    fast_id: str = ""
    base_label: str = ""
    subdivisions: list[str] = field(default_factory=list)
    related: list[dict] = field(default_factory=list)
    # 0.6.0: which source(s) found it and at what rank, e.g.
    # {"tfidf": 4, "dense": 12, "dense_score": 0.61}. With fusion,
    # final_score is the fused score and lexical_score is 0.0 for a heading
    # only dense search found.
    sources: dict = field(default_factory=dict)


def retrieve_for_item(
    item: dict,
    vectorizer: Any,
    tfidf_matrix: Any,
    terms: list[dict],
    top_n: int = CANDIDATE_TOP_N,
    pool_n: int = RETRIEVAL_POOL_N,
    weights: dict[str, int] = QUERY_WEIGHTS,
    beta: float = RERANK_BETA,
    max_per_base: int | None = MAX_PER_BASE_LABEL,
    dense: Any = None,
    dense_n: int = DENSE_POOL_N,
    rrf_k: int = RRF_K,
) -> list[FastCandidate]:
    """Full retrieval path for one DRUM item: TF-IDF pool and usage rerank,
    fused with dense hits when `dense` (a fastsub.dense.DenseIndex, or any
    object with search(item, n) -> [(row, cosine)] over the same term rows)
    is given; then lift_plain_headings and the cap inside cap_per_base_label;
    then the top_n."""
    query = compose_query(item, weights)
    hits = search_tfidf(
        query,
        vectorizer,
        tfidf_matrix,
        terms,
        top_n=pool_n,
        facet_filter=None,  # dead path in v1, left wired
    ) if query.strip() else []
    reranked = rerank_by_usage(hits, beta=beta)
    if dense is not None:
        dense_rows = [(terms[i], cos) for i, cos in dense.search(item, dense_n)]
        pool, src = fuse_rrf(reranked, dense_rows, rrf_k)
    else:
        pool = reranked
        src = {_key(t): {"tfidf": r} for r, (t, _, _) in enumerate(reranked, 1)}
    if not pool:
        return []

    return [
        FastCandidate(
            label=term["label"],
            uri=term.get("uri", ""),
            facet=term.get("facet", ""),
            lexical_score=lexical,
            usage_wc=term.get("usage_wc", 0) or 0,
            final_score=final,
            broader=term.get("broader", []),
            fast_id=term.get("fast_id", ""),
            base_label=term.get("base_label", term.get("label", "")),
            subdivisions=term.get("subdivisions", []),
            related=term.get("related", []),
            sources=src.get(_key(term), {}),
        )
        for term, lexical, final in cap_per_base_label(pool, max_per_base, top_n)
    ]
