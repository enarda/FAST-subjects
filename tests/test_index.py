"""The index: compose_text, slim_term_record and build_tfidf_index, some
against the 20-record fast_topical_sample.jsonl, plus the diacritic-folding
equivalence proof referenced in index.py's docstring.

The sample is not in the repository. Tests that read it look in
$FASTSUB_TEST_DATA (default tests/data) and are skipped when it is absent.
"""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path


import pytest
from sklearn.feature_extraction.text import TfidfVectorizer, strip_accents_unicode

from fastsub.constants import BASE_LABEL_WEIGHT, LABEL_WEIGHT, VARIANT_WEIGHT
from fastsub.index import (
    _TFIDF_PARAMS,
    build_tfidf_index,
    compose_text,
    load_index,
    load_normalized_jsonl,
    save_index,
    slim_term_record,
)

DATA = Path(os.environ.get("FASTSUB_TEST_DATA", Path(__file__).parent / "data"))
SAMPLE_JSONL = DATA / "fast_topical_sample.jsonl"
needs_sample = pytest.mark.skipif(not SAMPLE_JSONL.exists(), reason="needs fast_topical_sample.jsonl")


# ---------------------------------------------------------------------------
# compose_text
# ---------------------------------------------------------------------------

def test_compose_text_simple_record_no_base_label_slot():
    # base_label == label, no subdivisions -> no extra slot
    rec = {"label": "Archaeology", "base_label": "Archaeology", "subdivisions": [], "variants": []}
    text = compose_text(rec)
    assert text.count("Archaeology") == LABEL_WEIGHT


def test_compose_text_subdivided_record_gets_base_label_slot():
    rec = {
        "label": "Archaeology--Maryland--Annapolis",
        "base_label": "Archaeology",
        "subdivisions": ["Maryland", "Annapolis"],
        "variants": [],
    }
    parts = compose_text(rec).split(". ")
    assert parts.count("Archaeology--Maryland--Annapolis") == LABEL_WEIGHT
    assert parts.count("Archaeology") == BASE_LABEL_WEIGHT


def test_compose_text_variants_weighted():
    rec = {"label": "L", "base_label": "L", "subdivisions": [], "variants": ["V1", "V2"]}
    text = compose_text(rec)
    assert text.count("Also known as: V1, V2") == VARIANT_WEIGHT


def test_compose_text_excludes_broader_related_and_scope_notes():
    # No scope_note/broader/related keys at all -- and even if present,
    # compose_text never reads them (5XX excluded by the vocabulary survey's decision)
    rec = {
        "label": "L",
        "base_label": "L",
        "subdivisions": [],
        "variants": [],
        "broader": [{"label": "SHOULD NOT APPEAR"}],
        "related": [{"label": "SHOULD NOT APPEAR EITHER"}],
        "scope_note": "SHOULD NOT APPEAR AT ALL",
    }
    text = compose_text(rec)
    assert "SHOULD NOT APPEAR" not in text


# ---------------------------------------------------------------------------
# slim_term_record
# ---------------------------------------------------------------------------

@needs_sample
def test_slim_term_record_carries_fields_retrieve_needs():
    records = load_normalized_jsonl(SAMPLE_JSONL)
    slim = slim_term_record(records[0])
    for field in ("label", "uri", "facet", "usage_wc", "broader", "fast_id"):
        assert field in slim


# ---------------------------------------------------------------------------
# build_tfidf_index
# ---------------------------------------------------------------------------

@needs_sample
def test_build_index_excludes_deleted_records():
    records = load_normalized_jsonl(SAMPLE_JSONL)
    n_deleted = sum(1 for r in records if r.get("status") == "deleted")
    vectorizer, tfidf_matrix, metadata = build_tfidf_index(records, verbose=False)
    assert len(metadata) == len(records) - n_deleted
    assert tfidf_matrix.shape[0] == len(records) - n_deleted
    assert all(m["status"] != "deleted" for m in metadata)


def test_index_strips_accents():
    # strip_accents="unicode" is what makes fold_diacritics() redundant
    # inside compose_text -- confirm it's actually set, not just documented
    assert _TFIDF_PARAMS["strip_accents"] == "unicode"


# ---------------------------------------------------------------------------
# Diacritic folding: sklearn's strip_accents_unicode vs. fold_diacritics()
# ---------------------------------------------------------------------------

def _fold_diacritics_reference(s: str) -> str:
    """Reference implementation matching fold_diacritics()'s documented
    behavior: NFKD decompose, strip combining marks, pass through
    characters without decompositions unchanged."""
    decomposed = unicodedata.normalize("NFKD", s)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def test_diacritic_folding_matches_fold_diacritics():
    # The edge cases the vocabulary survey listed
    examples = [
        "ø", "ł", "Ju|'hoan", "Z̳u'/wa-si",
        "café", "naïve", "Kőrösi", "!Kung (African people)",
    ]
    for ex in examples:
        assert _fold_diacritics_reference(ex) == strip_accents_unicode(ex), ex


def test_diacritic_folding_identical_at_fit_and_transform_time():
    # Prove it's not just the same reference function matching sklearn's --
    # prove the vectorizer's *actual* preprocessing step (the callable used
    # identically by fit_transform() at index time and transform() at query
    # time) applies it. build_preprocessor() returns that exact callable
    # without requiring a fitted vectorizer.
    vec = TfidfVectorizer(**_TFIDF_PARAMS)
    preprocessor = vec.build_preprocessor()
    assert preprocessor("Kőrösi") == preprocessor("Korosi") == "korosi"
    assert preprocessor("café") == preprocessor("cafe") == "cafe"


# ---------------------------------------------------------------------------
# save_index / load_index round-trip
# ---------------------------------------------------------------------------

@needs_sample
def test_save_and_load_index_round_trip(tmp_path):
    records = load_normalized_jsonl(SAMPLE_JSONL)
    vectorizer, tfidf_matrix, metadata = build_tfidf_index(records, verbose=False)

    save_index(vectorizer, tfidf_matrix, metadata, str(tmp_path), verbose=False)
    loaded_vectorizer, loaded_matrix, loaded_meta = load_index(str(tmp_path))

    assert loaded_matrix.shape == tfidf_matrix.shape
    assert loaded_meta["terms"] == metadata
    # A real query vectorized identically before and after the round-trip
    assert (loaded_vectorizer.transform(["Archaeology"]) != vectorizer.transform(["Archaeology"])).nnz == 0
    assert set(loaded_meta) == {"terms"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
