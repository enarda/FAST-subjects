"""The index: the text each heading is indexed as, the analyzer (diacritic
folding, the token pattern, stop words), building, and saving and loading
the TF-IDF index. Synthetic records only."""

from __future__ import annotations

import json
import pickle
import unicodedata
import warnings

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer, strip_accents_unicode

from fastsub.constants import BASE_LABEL_WEIGHT, LABEL_WEIGHT, VARIANT_WEIGHT
from fastsub.index import (
    _STOP_WORDS,
    _TFIDF_PARAMS,
    StaleIndexError,
    build_tfidf_index,
    compose_text,
    load_index,
    save_index,
    slim_term_record,
    stale_params,
    unretrievable_terms,
)


def rec(fid, label, base=None, subs=(), variants=(), usage=0, facet="topical"):
    return {"fast_id": fid, "uri": f"u{fid}", "facet": facet, "label": label, "base_label": base or label,
            "subdivisions": list(subs), "status": "active", "variants": list(variants), "broader": [],
            "related": [], "usage_wc": usage}


# ---------------------------------------------------------------------------
# compose_text
# ---------------------------------------------------------------------------

def test_compose_text_simple_record_no_base_label_slot():
    # base_label == label, no subdivisions -> no extra slot
    r = {"label": "Archaeology", "base_label": "Archaeology", "subdivisions": [], "variants": []}
    assert compose_text(r).count("Archaeology") == LABEL_WEIGHT


def test_compose_text_subdivided_record_gets_base_label_slot():
    r = {"label": "Archaeology--Maryland--Annapolis", "base_label": "Archaeology",
         "subdivisions": ["Maryland", "Annapolis"], "variants": []}
    parts = compose_text(r).split(". ")
    assert parts.count("Archaeology--Maryland--Annapolis") == LABEL_WEIGHT
    assert parts.count("Archaeology") == BASE_LABEL_WEIGHT


def test_compose_text_variants_weighted():
    r = {"label": "L", "base_label": "L", "subdivisions": [], "variants": ["V1", "V2"]}
    assert compose_text(r).count("Also known as: V1, V2") == VARIANT_WEIGHT


def test_compose_text_excludes_broader_related_and_scope_notes():
    r = {"label": "L", "base_label": "L", "subdivisions": [], "variants": [],
         "broader": [{"label": "SHOULD NOT APPEAR"}], "related": [{"label": "SHOULD NOT APPEAR EITHER"}],
         "scope_note": "SHOULD NOT APPEAR AT ALL"}
    assert "SHOULD NOT APPEAR" not in compose_text(r)


def test_compose_text_unchanged_by_stop_words():
    # stop words are an analyzer concern; composed text stays the full label
    r = rec("1", "Slavery and the church--United States", base="Slavery and the church", subs=["United States"])
    assert "and the" in compose_text(r)


def test_slim_term_record_carries_fields_retrieve_needs():
    slim = slim_term_record({"fast_id": "fst1", "label": "Pottery", "uri": "u", "facet": "topical"})
    assert slim["base_label"] == "Pottery" and slim["usage_wc"] == 0 and slim["broader"] == []
    for field in ("label", "uri", "facet", "usage_wc", "broader", "fast_id", "status"):
        assert field in slim


# ---------------------------------------------------------------------------
# Diacritic folding: sklearn's strip_accents_unicode vs. fold_diacritics()
# ---------------------------------------------------------------------------

def test_index_strips_accents():
    # strip_accents="unicode" is what makes fold_diacritics() redundant inside compose_text
    assert _TFIDF_PARAMS["strip_accents"] == "unicode"


def _fold_diacritics_reference(s: str) -> str:
    """fold_diacritics()'s documented behavior: NFKD decompose, strip
    combining marks, pass through characters without decompositions."""
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def test_diacritic_folding_matches_fold_diacritics():
    for ex in ["ø", "ł", "Ju|'hoan", "Z̳u'/wa-si", "café", "naïve", "Kőrösi", "!Kung (African people)"]:
        assert _fold_diacritics_reference(ex) == strip_accents_unicode(ex), ex


def test_diacritic_folding_identical_at_fit_and_transform_time():
    # build_preprocessor() is the callable fit_transform() and transform() both use
    preprocessor = TfidfVectorizer(**_TFIDF_PARAMS).build_preprocessor()
    assert preprocessor("Kőrösi") == preprocessor("Korosi") == "korosi"
    assert preprocessor("café") == preprocessor("cafe") == "cafe"


# ---------------------------------------------------------------------------
# Token pattern: FAST's `--` separates words
# ---------------------------------------------------------------------------

def test_double_hyphen_splits_single_hyphen_joins():
    vec, _, _ = build_tfidf_index([rec("1", "Dung beetles--Ecology", "Dung beetles", ["Ecology"]),
                                   rec("2", "Self-esteem in adolescence"), rec("3", "Pottery")], verbose=False)
    an = vec.build_analyzer()
    assert an("Dung beetles--Ecology")[:3] == ["dung", "beetles", "ecology"]
    assert "self-esteem" in an("Self-esteem in adolescence")
    assert not [t for t in vec.vocabulary_ if "--" in t]


def test_subdivision_words_are_searchable():
    recs = [rec("1", "Dung beetles--Ecology", "Dung beetles", ["Ecology"]), rec("2", "Dung beetles"),
            rec("3", "Forest ecology")] + [rec(f"f{i}", f"Filler heading {i}") for i in range(10)]
    vec, mat, _ = build_tfidf_index(recs, verbose=False)
    scores = (mat @ vec.transform(["beetle ecology studies of dung beetles"]).T).toarray().ravel()
    assert scores[0] > scores[1]          # `ecology` reaches the subdivided heading


# ---------------------------------------------------------------------------
# Stop words
# ---------------------------------------------------------------------------

def test_stop_list_is_the_154_word_english_list():
    assert len(_STOP_WORDS) == 154
    assert {"the", "of", "and", "in", "to", "at", "that"} <= _STOP_WORDS


@pytest.mark.parametrize("word", ["sea", "sin", "son", "art", "law", "war", "oil", "tax",
                                  "literature", "information", "evidence", "work", "form", "review"])
def test_content_words_not_stopped(word):
    # the Spanish list, domain extras and a length rule were deliberately left out
    assert word not in _STOP_WORDS


def test_analyzer_drops_function_words_and_bridges_bigrams():
    an = TfidfVectorizer(**_TFIDF_PARAMS).build_analyzer()
    assert an("Children of the mentally ill") == [
        "children", "mentally", "ill", "children mentally", "mentally ill"]
    assert not any(t.split()[0] in _STOP_WORDS or t.split()[-1] in _STOP_WORDS
                   for t in an("Slavery and the church") if " " in t)


def test_no_sklearn_stopword_consistency_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TfidfVectorizer(**_TFIDF_PARAMS).fit(["Slavery and the church", "Archaeology"])


def test_unretrievable_terms_enumerates_all_stopword_labels():
    vec, mat, meta = build_tfidf_index([rec("1", "As if"), rec("2", "Archaeology"),
                                        rec("3", "To be or not to be")], verbose=False)
    assert [t["fast_id"] for t in unretrievable_terms(mat, meta)] == ["1", "3"]


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------

RECS = [rec("1", "Archaeology"), rec("2", "Excavations (Archaeology)"), rec("3", "Pottery"),
        rec("4", "Ceramic glazes", facet="form_genre")]


def test_index_round_trip(tmp_path):
    v, m, meta = build_tfidf_index(RECS, verbose=False)
    save_index(v, m, meta, str(tmp_path), verbose=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["metadata.json", "tfidf_matrix.npz", "vectorizer.pkl"]
    assert set(json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))) == {"terms"}
    v2, m2, meta2 = load_index(str(tmp_path))
    assert (m2 != m).nnz == 0 and meta2["terms"] == meta
    assert (v2.transform(["Archaeology"]) != v.transform(["Archaeology"])).nnz == 0


def test_symmetric_fit_and_transform_sees_same_tokens_after_pickle(tmp_path):
    vec, mat, meta = build_tfidf_index([rec("1", "Slavery and the church"), rec("2", "Archaeology")], verbose=False)
    save_index(vec, mat, meta, str(tmp_path), verbose=False)
    vec2, _, _ = load_index(str(tmp_path))
    q = "the slavery of the church"
    assert (vec2.transform([q]) != vec.transform([q])).nnz == 0
    assert vec2.build_analyzer()(q) == vec.build_analyzer()(q)


def test_load_index_refuses_stale_vectorizer(tmp_path):
    vec, mat, meta = build_tfidf_index([rec("1", "Pottery"), rec("2", "Glass")], verbose=False)
    save_index(vec, mat, meta, str(tmp_path), verbose=False)
    load_index(str(tmp_path))                                  # current parameters load
    vec.set_params(token_pattern=r"(?u)\b\w[\w'-]*\b")         # the pattern before `--` split words
    assert stale_params(vec) == ["token_pattern"]
    with open(tmp_path / "vectorizer.pkl", "wb") as f:
        pickle.dump(vec, f)
    with pytest.raises(StaleIndexError, match="fastsub setup --rebuild"):
        load_index(str(tmp_path))
    assert _TFIDF_PARAMS["token_pattern"] != r"(?u)\b\w[\w'-]*\b"
