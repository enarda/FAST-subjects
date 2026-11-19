"""Shared constants for FAST Subject Assistant retrieval (Phases 3-4).

Kept separate from lcgft/constants.py — FAST and LCGFT have different
retrieval shapes (no rules engine, no expansion, usage-weighted rerank
instead of LLM rerank) and nothing here is meaningful to the LCGFT side.
"""

from __future__ import annotations

__version__ = "0.6.0"

# ---------------------------------------------------------------------------
# Phase 3 — abstract-tier fallback
# ---------------------------------------------------------------------------

# Below this length, dc.description is reliably an administrative note
# (presentation venue, "part of the State Circle Site, see also...") rather
# than real content — confirmed against every item in the pilot collection
# where both dc.description and dc.description.abstract coexist.
MIN_DESCRIPTION_LEN = 200


# ---------------------------------------------------------------------------
# Phase 2 — index text composition
# ---------------------------------------------------------------------------

LABEL_WEIGHT = 3
VARIANT_WEIGHT = 2

# Extra repetition of base_label (on top of the full, possibly-subdivided
# label already getting LABEL_WEIGHT) for subdivided records only. A query
# naming the base concept with no subdivision-specific language would
# otherwise be diluted against "label--subdivision" as one string. Simple
# (non-subdivided) records don't get this — base_label == label there, so
# it would just inflate LABEL_WEIGHT arbitrarily for no reason.
BASE_LABEL_WEIGHT = 2


# ---------------------------------------------------------------------------
# Phase 4 — query composition
# ---------------------------------------------------------------------------

QUERY_WEIGHTS: dict[str, int] = {"title": 3, "subjects": 2, "abstract": 1}

# v0.5.0: COLLECTION_FALLBACK_WEIGHT removed with the collection-description
# fallback (drum.py, tier 3 is now title_subjects).


# ---------------------------------------------------------------------------
# Phase 4 — usage-weighted rerank
# ---------------------------------------------------------------------------

# final = lexical * (1 + RERANK_BETA * log1p(usage_wc))
# v0.4.0: 0.15 -> 0.05 (phase4-retrieval-revisions.md, R2). At 0.15 and
# usage_wc capped at 999 the multiplier spans 1.00x-2.04x, which outweighs
# nearly the whole lexical range of a typical candidate set (1856 Project:
# max 0.198, median 0.109) and ranks zero-usage headings -- including newly
# established / reparative ones -- below established ones on usage alone.
# At 0.05 the span is 1.00x-1.35x: usage orders near-ties instead of
# overriding lexical match. Tune here, not inline in retrieve.py.
RERANK_BETA = 0.05

# Number of candidates returned per item after rerank.
CANDIDATE_TOP_N = 30

# v0.4.0 (R3): at most this many candidates sharing one base_label survive
# into the top CANDIDATE_TOP_N. Subdivision sprawl otherwise fills the set
# (one base_label held >=8 of 30 slots in 33/99 Annapolis items). Applied
# after rerank and before truncation, so the RETRIEVAL_POOL_N pool backfills
# the freed slots. 0 or None disables the cap. A group's plain heading (the
# base label itself), when in the pool, takes one of its slots at the group's
# best position (retrieve.lift_plain_headings, 0.5.2).
MAX_PER_BASE_LABEL = 3


# ---------------------------------------------------------------------------
# Phase 5 — prune
# ---------------------------------------------------------------------------

# "local_ministral" is the legacy provider (unconstrained output, no model
# profile). "api" is reserved -- the flag exists now per the todo ("add
# provider flag but do not tune against an API yet") so prune.py's call
# sites don't change shape later; selecting it raises NotImplementedError
# until that phase is deliberately opened up. Named local profiles
# ("ministral-3-8b", "qwen3.5-4b", "gemma-4-e4b") live in providers.PROFILES;
# the default stays on the legacy name until the model comparison
# (prune_compare) settles one.
PRUNE_PROVIDER = "local_ministral"

# Placeholders -- not yet confirmed against a running local server in this
# environment (no local model runtime is reachable from the build sandbox,
# same limitation load_drum_collection() hit in Phase 3). Point these at
# the real endpoint/model before the first live prune run. 11434 is
# Ollama's default port; llama-server can be started on it too
# (providers.serve_command does), so this one constant serves both.
PRUNE_LOCAL_ENDPOINT = "http://localhost:11434/v1/chat/completions"
PRUNE_MODEL = "ministral-8b"

# 0.0: pruning is a judgment/classification task over a fixed candidate
# set, not open-ended generation -- deterministic output is the goal, not
# variety.
PRUNE_TEMPERATURE = 0.0
PRUNE_TIMEOUT_SECONDS = 120.0

# Added with the model-comparison work (providers.py):
# Non-thinking output for 30 candidates stays well under PRUNE_MAX_TOKENS;
# the cap stops a runaway generation, it does not shape output.
PRUNE_MAX_TOKENS = 1024

# Most headings one constrained response may keep (the schema's maxItems).
# v0.5.0: the 2026-10-21 runs showed small models switching from selecting
# to annotating the whole candidate list (Qwen3.5 4B kept 29 of 30, with
# 28 rationales saying "incorrectly included"). Gemma's largest legitimate
# answers ran 11-13; 10 trims those slightly and makes a whole-list answer
# impossible to generate.
PRUNE_MAX_SELECTED = 10

# Vote filter for multi-model runs (ruling 2026-11-18). Applied only when
# at least VOTE_MIN_MODELS models judged the item (status ok or empty; a
# rejected or errored answer is not a judgment and does not count). Then a
# heading is suggested when at least VOTE_MIN_VOTES of them kept it; the
# rest are listed as set aside. With fewer judging models every kept
# heading is suggested: agreement between one or two small models was
# judged too weak a signal to filter on.
VOTE_MIN_MODELS = 3
VOTE_MIN_VOTES = 2

# Prompt is ~1.5-3k tokens (30 candidate lines + abstract). 8192 leaves
# headroom and keeps KV cache small on an 8 GB card.
PRUNE_CONTEXT_TOKENS = 8192


# ---------------------------------------------------------------------------
# Dense retrieval and fusion (0.6.0; dense-retrieval plan, approved 2026-11-18)
# ---------------------------------------------------------------------------
# The sentence-embedding model and the text each vocabulary record is encoded
# as ("label": label plus variants). Proven against TF-IDF on 281 items:
# dense top-30s share about 3 headings with TF-IDF's and add on-topic
# headings TF-IDF never retrieves; "label" beat "context" (311 vs 283
# suggested headings found).
DENSE_MODEL = "all-MiniLM-L6-v2"
DENSE_TEXT_MODE = "label"
# Dense candidates entering the pool beside the TF-IDF RETRIEVAL_POOL_N.
DENSE_POOL_N = 50
# Reciprocal rank fusion: score = sum over sources of 1 / (RRF_K + rank).
# Ranks only, so TF-IDF scores and cosines never need calibrating; 60 is the
# constant from the method's original paper (Cormack, Clarke and Buettcher,
# SIGIR 2009) and the common default.
RRF_K = 60

