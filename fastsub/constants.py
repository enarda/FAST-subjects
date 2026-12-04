"""Every tunable in one place: the values that shape what the tool suggests.

Each value carries the evidence it was set on. The longer reasoning behind a
value sits in docs/DECISIONS.md under the anchor named beside it.
"""

from __future__ import annotations

__version__ = "0.8.0"

# ---------------------------------------------------------------------------
# Item text
# ---------------------------------------------------------------------------

# Below this length, dc.description is reliably an administrative note
# (presentation venue, "part of the State Circle Site, see also...") rather
# than content. Checked against every item in the Archaeology in Annapolis
# collection where dc.description and dc.description.abstract coexist.
# DECISIONS.md#item-text-tiers
MIN_DESCRIPTION_LEN = 200


# ---------------------------------------------------------------------------
# Index text
# ---------------------------------------------------------------------------

LABEL_WEIGHT = 3
VARIANT_WEIGHT = 2

# Extra repetition of base_label for subdivided records only, on top of the
# full label's LABEL_WEIGHT. A query naming the base concept with no
# subdivision language would otherwise be diluted against
# "label--subdivision" read as one string. A record with no subdivisions has
# base_label == label, so the extra weight would only inflate LABEL_WEIGHT.
BASE_LABEL_WEIGHT = 2


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

QUERY_WEIGHTS: dict[str, int] = {"title": 3, "subjects": 2, "abstract": 1}

# final = lexical * (1 + RERANK_BETA * log1p(usage_wc)). At 0.05 the
# multiplier spans 1.00x-1.35x over usage_wc 0-999: usage orders near-ties
# instead of overriding lexical match. DECISIONS.md#usage-rerank
RERANK_BETA = 0.05

# How many TF-IDF hits enter the pool before rerank, fusion and the cap.
# Larger than CANDIDATE_TOP_N so the rerank can lift a heading from below
# the final cut and the cap's freed slots can be refilled. DECISIONS.md#pool-size
RETRIEVAL_POOL_N = 100

# Candidates each model judges per item.
CANDIDATE_TOP_N = 30

# At most this many candidates sharing one base_label reach the top
# CANDIDATE_TOP_N; a group's plain heading takes one of its slots at the
# group's best position. 0 or None turns the cap off. DECISIONS.md#base-label-cap
MAX_PER_BASE_LABEL = 3

# Meaning search: the sentence-embedding model and the text each vocabulary
# record is encoded as ("label": label plus variants). DECISIONS.md#dense-retrieval
DENSE_MODEL = "all-MiniLM-L6-v2"
DENSE_TEXT_MODE = "label"
# Dense candidates entering the pool beside the TF-IDF RETRIEVAL_POOL_N.
DENSE_POOL_N = 50
# Reciprocal rank fusion: score = sum over sources of 1 / (RRF_K + rank).
# 60 is the constant from Cormack, Clarke and Buettcher (SIGIR 2009).
RRF_K = 60


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------

# A judgment over a fixed candidate set wants deterministic output. Used by
# the Ministral profile; the other profiles follow their model cards.
PRUNE_TEMPERATURE = 0.0
PRUNE_TIMEOUT_SECONDS = 120.0

# Stops a runaway generation; an answer for 30 candidates stays well under it.
PRUNE_MAX_TOKENS = 1024

# Most headings one constrained answer may keep (the schema's maxItems).
# DECISIONS.md#max-selected
PRUNE_MAX_SELECTED = 10

# The prompt is about 1.5-3k tokens. 8192 leaves headroom and keeps the KV
# cache small on an 8 GB card.
PRUNE_CONTEXT_TOKENS = 8192

# The vote: when at least VOTE_MIN_MODELS models judged an item (status ok
# or empty), a heading is suggested when at least VOTE_MIN_VOTES of them
# kept it. With fewer judging models every kept heading is suggested.
# DECISIONS.md#vote-rule
VOTE_MIN_MODELS = 3
VOTE_MIN_VOTES = 2
