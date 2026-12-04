"""MARC subject lines: tag by facet, indicators, $x subdivisions, $0."""

from __future__ import annotations

from fastsub import marc


def test_topical_heading_with_subdivision():
    assert (marc.line("Pottery--History", "topical", "fst01075059")
            == "650 #7 $a Pottery $x History $2 fast $0 (OCoLC)fst01075059")


def test_no_facet_reads_as_topical_and_facet_case_is_ignored():
    assert marc.line("Pottery", "").startswith("650 #7 ")
    assert marc.line("Maryland--Annapolis", "Geographic").startswith("651 #7 $a Maryland $x Annapolis")


def test_name_and_title_tags_leave_the_first_indicator_to_the_cataloger():
    assert marc.line("Smith, John, 1900-1980", "personal").startswith("600 _7 ")
    assert marc.line("Bible", "title").startswith("630 _7 ")
    assert marc.line("1900-1999", "chronological").startswith("648 #7 ")


def test_record_number_falls_back_to_the_uri():
    assert marc.fst("fst00000005", None) == "fst00000005"
    assert marc.fst("x", "http://id.worldcat.org/fast/1204583") == "fst01204583"
    assert marc.fst(None, None) is None
    assert marc.line("Pottery", "topical") == "650 #7 $a Pottery $2 fast"


def test_unknown_facet_has_no_line():
    assert marc.tag("meeting") is None
    assert marc.line("Thing", "meeting") is None
