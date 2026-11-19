"""Phase 2 — Build the FAST Topical TF-IDF index.

FAST-specific compose_text and slim_term_record (LCGFT's have no equivalent
shape: no scope notes, no citation notes, no deletion_note-as-prose, and a
base_label/subdivisions split LCGFT doesn't have). save_index /
load_index were lifted out of lcgft.indexing (MIT, same author) so this
package has no external dependency; see their docstrings for what was
kept and why.

Diacritic folding needs no separate call here: _TFIDF_PARAMS carries
strip_accents="unicode", and sklearn's internal implementation of that
option is NFKD-decompose-and-strip-combining-marks — verified against
fold_diacritics()'s documented behavior, including its own listed edge
cases (ø, ł, the click letters in "Ju|'hoan" and "Z̳u'/wa-si"), all exact
matches. Applied identically by the vectorizer at fit time and transform
time, so index-time and query-time folding can't drift apart. See
tests/test_indexing_phase2.py::test_diacritic_folding_matches_fold_diacritics.

v0.4.0: stop_words (see _STOP_WORDS) rides the same property. sklearn removes
stop words inside the one analyzer that fit_transform() and transform() both
call, and the fitted vectorizer is what gets pickled, so index and query
cannot disagree about the list. Any index built before v0.4.0 has no stop
words and must be rebuilt. From 0.5.2 load_index() refuses an index whose
saved vectorizer differs from _TFIDF_PARAMS (StaleIndexError).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .constants import BASE_LABEL_WEIGHT, LABEL_WEIGHT, VARIANT_WEIGHT

# English function words, 154 entries, lifted verbatim from drum_resolve.py's
# _NLTK_FALLBACK (NLTK's English list plus `also` and `among`). Embedded, with
# no NLTK lookup: an NLTK-then-fallback lookup would give different
# vocabularies on machines with and without the corpus, and an index must
# build identically everywhere.
#
# Deliberately NOT borrowed from drum_resolve.py: _NLTK_FALLBACK_ES (collides
# with English FAST content: sea, sin, son), _DOMAIN_EXTRAS (built for
# abstract topic modeling; would erase FAST label content such as literature,
# information, evidence, work, form, review), and the len>=4 content-word
# rule and _SHORT_ACRONYMS (would drop art, law, war, sea, oil, tax).
#
# Edge words that can carry FAST meaning (will, can, own, over, under, no,
# not) stay in the list for v0.4.0; the decision follows the verification
# report (phase4-retrieval-revisions.md, R1).
_STOP_WORDS = frozenset((
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her",
    "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "s", "t", "can", "will", "just", "don", "should", "now", "d", "ll", "m", "o",
    "re", "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn",
    "haven", "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn",
    "weren", "won", "wouldn", "also", "among",
))

_TFIDF_PARAMS = dict(
    analyzer="word",
    ngram_range=(1, 2),
    sublinear_tf=True,
    max_df=0.8,
    min_df=1,
    strip_accents="unicode",
    # Words may hold single hyphens and apostrophes (self-esteem, women's);
    # a double hyphen separates. Until 0.5.2 the pattern was \b\w[\w'-]*\b,
    # which read FAST's subdivision separator as part of a word: the label
    # `Dung beetles--Ecology` indexed as `dung` + `beetles--ecology`, so the
    # word before each `--` and every subdivision never matched an item's
    # words. Changing this pattern requires a rebuild (load_index checks).
    token_pattern=r"(?u)\b\w[\w']*(?:-\w[\w']*)*\b",
    stop_words=sorted(_STOP_WORDS),
)


# ---------------------------------------------------------------------------
# Text composition
# ---------------------------------------------------------------------------

def compose_text(rec: dict) -> str:
    """label x LABEL_WEIGHT, variants x VARIANT_WEIGHT, base_label x
    BASE_LABEL_WEIGHT additionally when subdivided.

    No scope notes (none exist in FAST). No broader/related labels — 5XX
    excluded per the Phase 0 decision: 551/510/555/500 cross facets and
    would smuggle geographic and name vocabulary into topical documents.
    """
    label = rec["label"]
    parts = [label] * LABEL_WEIGHT

    if rec.get("subdivisions"):
        base_label = rec.get("base_label") or label
        parts.extend([base_label] * BASE_LABEL_WEIGHT)

    if rec.get("variants"):
        variant_str = "Also known as: " + ", ".join(rec["variants"])
        parts.extend([variant_str] * VARIANT_WEIGHT)

    return ". ".join(parts)


def slim_term_record(rec: dict) -> dict:
    """Metadata stored alongside the index. FAST records are already short
    — this is closer to a passthrough with defaults than LCGFT's slim
    version, which drops verbose prose fields FAST doesn't have."""
    return {
        "fast_id": rec["fast_id"],
        "uri": rec.get("uri", ""),
        "facet": rec.get("facet", ""),
        "label": rec["label"],
        "base_label": rec.get("base_label", rec["label"]),
        "subdivisions": rec.get("subdivisions", []),
        "status": rec.get("status", "active"),
        "variants": rec.get("variants", []),
        "broader": rec.get("broader", []),
        "related": rec.get("related", []),
        "usage_lc": rec.get("usage_lc", 0),
        "usage_wc": rec.get("usage_wc", 0),
        "usage_year": rec.get("usage_year"),
        "lcsh_id": rec.get("lcsh_id"),
        "wikidata_qid": rec.get("wikidata_qid"),
        "lcc": rec.get("lcc", []),
    }


# ---------------------------------------------------------------------------
# Deleted-record side map
# ---------------------------------------------------------------------------

def build_replaced_by_map(records: list[dict]) -> dict[str, list[str]]:
    """fast_id -> replaced_by, deleted records only.

    Kept alongside the index, not inside it — deleted records never enter
    the TF-IDF matrix (excluded below), but their replaced_by redirects are
    what let a stale heading already sitting in a DRUM item's dc.subject
    resolve to a current one (Phase 3).
    """
    return {
        rec["fast_id"]: rec.get("replaced_by", [])
        for rec in records
        if rec.get("status") == "deleted"
    }


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def unretrievable_terms(
    tfidf_matrix: sparse.spmatrix, metadata: list[dict]
) -> list[dict]:
    """Terms whose document vector is empty: every token of the composed text
    was a stop word (or otherwise dropped by the analyzer). An empty row can
    never score > 0 against any query, so these headings cannot be retrieved.
    Added with stop_words in v0.4.0 (R1 verification: "enumerate labels whose
    composed text becomes empty")."""
    nnz_per_row = np.diff(tfidf_matrix.tocsr().indptr)
    return [metadata[i] for i in np.flatnonzero(nnz_per_row == 0)]


def build_tfidf_index(
    records: list[dict],
    verbose: bool = True,
) -> tuple[TfidfVectorizer, sparse.spmatrix, list[dict]]:
    """Build the FAST Topical TF-IDF index.

    Deleted records are excluded here, at index build time — not at parse
    time, where they're kept so build_replaced_by_map() can still see them.
    """
    active = [r for r in records if r.get("status") != "deleted"]

    texts = [compose_text(r) for r in active]
    metadata = [slim_term_record(r) for r in active]

    if verbose:
        print(f"  Fitting TF-IDF on {len(texts)} FAST Topical terms "
              f"({len(records) - len(active)} deleted excluded)...")

    vectorizer = TfidfVectorizer(**_TFIDF_PARAMS)
    tfidf_matrix = vectorizer.fit_transform(texts)

    if verbose:
        print(f"  Vocabulary size: {len(vectorizer.vocabulary_)}")
        print(f"  Matrix shape: {tfidf_matrix.shape}")
        dead = unretrievable_terms(tfidf_matrix, metadata)
        print(f"  Unretrievable (empty after stop words): {len(dead)}")
        for t in dead[:20]:
            print(f"    {t['fast_id']}  {t['label']}")

    return vectorizer, tfidf_matrix, metadata


def save_index(
    vectorizer: TfidfVectorizer,
    tfidf_matrix: sparse.spmatrix,
    metadata: list[dict],
    output_dir: str,
    verbose: bool = True,
) -> None:
    """Persist the FAST TF-IDF index: vectorizer.pkl, tfidf_matrix.npz,
    metadata.json.

    Lifted from lcgft.indexing.save_tfidf_index. On-disk format is kept
    byte-compatible with what that function wrote, so an index built
    before this change (the 331MB real one) loads unchanged. That includes
    the `resource_type_disciplines` key, which is LCGFT's J-sheet
    discipline mapping and always `{}` for FAST; it stays in metadata.json
    as a legacy compatibility key, not as a FAST concept."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    sparse.save_npz(str(out / "tfidf_matrix.npz"), tfidf_matrix)

    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {"resource_type_disciplines": {}, "terms": metadata},
            f,
            ensure_ascii=False,
            indent=2,
        )

    if verbose:
        total_size = sum(p.stat().st_size for p in out.iterdir())
        print(f"  Index saved to: {out}")
        print(f"  Total size: {total_size / 1024:.1f} KB")


class StaleIndexError(RuntimeError):
    """The saved index was built with different vectorizer parameters."""


def stale_params(vectorizer: TfidfVectorizer) -> list[str]:
    """Names of _TFIDF_PARAMS the saved vectorizer does not carry."""
    have = vectorizer.get_params()
    return [k for k, v in _TFIDF_PARAMS.items() if have.get(k) != v]


def load_index(index_dir: str) -> tuple[TfidfVectorizer, sparse.spmatrix, dict]:
    """Load the FAST TF-IDF index. Returns (vectorizer, tfidf_matrix,
    metadata_dict); metadata_dict["terms"] is the slim term list.
    Lifted from lcgft.indexing.load_tfidf_index.

    Raises StaleIndexError when the saved vectorizer's parameters differ from
    _TFIDF_PARAMS: a stale index otherwise loads and searches without
    complaint, with the old tokenization (P8).

    vectorizer.pkl is a pickle: load only indexes this project built."""
    d = Path(index_dir)

    with open(d / "vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    stale = stale_params(vectorizer)
    if stale:
        raise StaleIndexError(
            f"The search index in {d} was built with older settings ({', '.join(stale)}). "
            "Rebuild it: fastsub setup --rebuild --fast-file <path to FASTTopical.marcxml.zip>")

    tfidf_matrix = sparse.load_npz(str(d / "tfidf_matrix.npz"))

    with open(d / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    return vectorizer, tfidf_matrix, meta


def load_normalized_jsonl(path: str | Path) -> list[dict]:
    """Stream fast_topical.jsonl into memory. One JSON object per line,
    matching parsing.py's normalize() output."""
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
