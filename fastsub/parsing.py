"""Phase 1 — Normalize FASTTopical.marcxml into JSONL.

Streaming iterparse: subtree cleared after each record, so memory stays
flat regardless of file size (899MB uncompressed here).

Reimplemented directly against the real file (OCLC, 2024-10-09 dump,
486,765 records, ODC-By licensed) rather than carried over from a prior
build. Several details below were only discoverable by looking at real
records, and diverge from what the design notes assumed going in — see
the module-level flags at the bottom of normalize(), and
fast-subject-assistant-todo.md's Phase 1 section for the writeup.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

from lxml import etree

NS = {"mx": "http://www.loc.gov/MARC21/slim"}
RECORD_TAG = "{http://www.loc.gov/MARC21/slim}record"

# 4XX/5XX -> relation facet. 547 is what this file actually uses for
# chronological "see also" terms; MARC21 authority format specifies 548.
# Both honored -- discovered from real records (547: World War (1914-1918),
# 189 records, 0.04%), not documented in the original field-tag table.
FACET_MAP = {
    "500": "personal",
    "510": "corporate",
    "511": "meeting",
    "530": "uniform_title",
    "547": "chronological",
    "548": "chronological",
    "550": "topical",
    "551": "geographic",
    "555": "form_genre",
}

NAME_PART_CODES = ("a", "b", "c", "d", "n", "p", "q", "t")

_USAGE_RE = re.compile(r"(LC|WC) \((\d{4})\) Subject Usage: (\d+)")
_ID_PREFIX_RE = re.compile(r"^\([^)]*\)")


# ---------------------------------------------------------------------------
# Field helpers
# ---------------------------------------------------------------------------

def _nfc(text: str | None) -> str | None:
    """The raw MARCXML stores accented characters decomposed (combining
    marks as separate codepoints -- confirmed by diffing this parser's
    output against the existing fast_topical_sample.jsonl, which is NFC).
    Normalizing once, at extraction, means every downstream string --
    labels, variants, relation labels, deletion notes -- is NFC without
    having to remember to normalize each call site separately."""
    return unicodedata.normalize("NFC", text) if text else text


def _subfields(field):
    return field.findall("mx:subfield", namespaces=NS)


def _subfield_text(field, code: str) -> str | None:
    for sf in _subfields(field):
        if sf.get("code") == code:
            return _nfc(sf.text)
    return None


def _join_name_parts(field) -> str:
    """Join $a $b $c $d $n $p $q $t in document order, space-separated.

    Degrades to plain $a for topical/geographic terms that only carry one
    subfield (551 $a "Brazil" -> "Brazil"). Expands correctly for personal
    names and qualified terms that carry several (500 $a "Mary," $c
    "Blessed Virgin, Saint" -> "Mary, Blessed Virgin, Saint"; 447 $a
    "Afghan Wars" $c "(India :" $d "1838-1919)" -> "Afghan Wars (India :
    1838-1919)"). Used for both 4XX variant text and 5XX entry labels --
    one function, not a personal-name special case plus a plain-$a case.
    """
    parts = [_nfc(sf.text) for sf in _subfields(field) if sf.get("code") in NAME_PART_CODES and sf.text]
    return " ".join(parts)


def _strip_id_prefix(raw: str) -> str:
    """"(OCoLC)fst01023535" -> "fst01023535"; "(DLC)sh 85073441" (internal
    space, seen in real records) -> "sh85073441"."""
    stripped = _ID_PREFIX_RE.sub("", raw)
    return "".join(stripped.split())


def _leader_status(leader: str) -> str:
    """MARC21 authority leader/05. 'c' (corrected) and 'n' (new) are
    active. 'd' (deleted) and 's' (deleted, heading split into two or more
    headings -- itself a standard code, not a FAST-specific one) are
    deleted, same as the FAST-specific 'x' this file actually uses most.
    All four values confirmed present in the real file; 's' (669 records)
    wasn't in the original spec's 'x or d' note."""
    status_char = leader[5] if len(leader) > 5 else ""
    return "deleted" if status_char in ("x", "d", "s") else "active"


# ---------------------------------------------------------------------------
# Per-record parse
# ---------------------------------------------------------------------------

def parse_record(rec) -> dict | None:
    leader = rec.findtext("mx:leader", namespaces=NS) or ""
    status = _leader_status(leader)
    fields = rec.findall("mx:datafield", namespaces=NS)

    # 1XX by position, not tag -- 150 topical / 155 form-genre. This file
    # is 150-only (confirmed: zero 155 records in a full scan), but the
    # branch costs nothing and keeps this reusable if a Form/Genre file
    # is ever run through it.
    main = next((f for f in fields if f.get("tag") in ("150", "155")), None)
    if main is None:
        return None  # defensive only -- every real record has one

    facet = "topical" if main.get("tag") == "150" else "form_genre"
    base_label = _subfield_text(main, "a") or ""
    subdivisions = [
        _nfc(sf.text) for sf in _subfields(main)
        if sf.get("code") in ("v", "x", "y", "z") and sf.text
    ]
    label = "--".join([base_label] + subdivisions) if subdivisions else base_label

    fast_id = rec.findtext("mx:controlfield[@tag='001']", namespaces=NS) or ""

    # 024 $a ($2=uri) preferred; reconstruct from 001 only if absent
    # (didn't happen once in the real file, but keep the fallback --
    # cheap, and the spec calls it out explicitly).
    uri = None
    for f in fields:
        if f.get("tag") == "024" and f.get("ind1") == "7" and _subfield_text(f, "2") == "uri":
            uri = _subfield_text(f, "a")
            break
    if not uri:
        numeric = fast_id[3:].lstrip("0") or "0"
        uri = f"http://id.worldcat.org/fast/{numeric}"

    # Any 4XX, ignore $w
    variants = [
        v for f in fields
        if f.get("tag", "").startswith("4") and len(f.get("tag", "")) == 3
        for v in [_join_name_parts(f)] if v
    ]

    # 5XX: split on $w=g -> broader, else related; tag with source facet
    broader: list[dict] = []
    related: list[dict] = []
    for f in fields:
        rel_facet = FACET_MAP.get(f.get("tag"))
        if rel_facet is None:
            continue
        entry_label = _join_name_parts(f)
        if not entry_label:
            continue
        raw_id = _subfield_text(f, "0")
        entry = {
            "label": entry_label,
            "facet": rel_facet,
            "id": _strip_id_prefix(raw_id) if raw_id else None,
        }
        (broader if _subfield_text(f, "w") == "g" else related).append(entry)

    # 688: regex (LC|WC) (YYYY) Subject Usage: N. No LC/WC year mismatch
    # exists anywhere in the real file (checked) -- either entry's year is
    # authoritative when both are present.
    usage_lc = 0
    usage_wc = 0
    usage_year = None
    for f in fields:
        if f.get("tag") != "688":
            continue
        m = _USAGE_RE.search(_subfield_text(f, "a") or "")
        if not m:
            continue
        kind, year, count = m.groups()
        if kind == "LC":
            usage_lc = int(count)
        else:
            usage_wc = int(count)
        usage_year = int(year)

    # 750 ind2=0 -> lcsh_id; ind2=7 + $2=wikidata + $1 -> wikidata_qid.
    # ind2=7 alone isn't sufficient: deleted records carry a 750 ind2=7
    # with $2="fast" (a cross-reference, no $1) that would otherwise
    # false-positive.
    lcsh_id = None
    wikidata_qid = None
    for f in fields:
        if f.get("tag") != "750":
            continue
        if f.get("ind2") == "0":
            raw = _subfield_text(f, "0")
            if raw:
                lcsh_id = _strip_id_prefix(raw)
        elif f.get("ind2") == "7" and _subfield_text(f, "2") == "wikidata":
            qid_url = _subfield_text(f, "1")
            if qid_url:
                wikidata_qid = qid_url.rstrip("/").rsplit("/", 1)[-1]

    # 053 -> lcc (list; a minority of records carry more than one)
    lcc = [
        sf.text for f in fields if f.get("tag") == "053"
        for sf in _subfields(f) if sf.get("code") == "a" and sf.text
    ]

    # 682: deleted-record redirect. replaced_by collects ALL $0 occurrences
    # (the split case: $i text, $0, $i " and ", $0). deletion_note
    # interleaves $i and stripped-$0 in document order -- concatenating
    # only the $i text silently drops the IDs from the note itself, which
    # is what a first pass at this did; caught by diffing against
    # fast_topical_sample.jsonl, not by inspection. Whitespace collapsed
    # at the end (source $i text carries inconsistent double spaces).
    replaced_by: list[str] = []
    deletion_note = ""
    for f in fields:
        if f.get("tag") != "682":
            continue
        note_parts = []
        for sf in _subfields(f):
            if sf.get("code") == "0" and sf.text:
                stripped = _strip_id_prefix(sf.text)
                replaced_by.append(stripped)
                note_parts.append(stripped)
            elif sf.get("code") == "i" and sf.text:
                note_parts.append(_nfc(sf.text))
        deletion_note = " ".join("".join(note_parts).split())

    return {
        "fast_id": fast_id,
        "uri": uri,
        "facet": facet,
        "label": label,
        "base_label": base_label,
        "subdivisions": subdivisions,
        "status": status,
        "variants": variants,
        "broader": broader,
        "related": related,
        "usage_lc": usage_lc,
        "usage_wc": usage_wc,
        "usage_year": usage_year,
        "lcsh_id": lcsh_id,
        "wikidata_qid": wikidata_qid,
        "lcc": lcc,
        "replaced_by": replaced_by,
        "deletion_note": deletion_note,
    }


# ---------------------------------------------------------------------------
# Streaming driver
# ---------------------------------------------------------------------------

def _wc_bucket(wc: int) -> str:
    if wc == 0:
        return "0"
    if wc <= 2:
        return "1-2"
    if wc <= 9:
        return "3-9"
    if wc <= 99:
        return "10-99"
    if wc <= 999:
        return "100-999"
    return "1000+"


def normalize(source_path: str | Path, output_path: str | Path, verbose: bool = True) -> dict:
    """Stream FASTTopical.marcxml -> normalized JSONL, one object per line.
    Returns the same stats shape as fasttopical_stats.json."""
    source_path = Path(source_path)
    output_path = Path(output_path)

    total = 0
    skipped = 0
    by_facet: Counter = Counter()
    by_status: Counter = Counter()
    coverage: Counter = Counter()
    simple = 0
    subdivided = 0
    subdivisions_per_heading: Counter = Counter()
    prune_context_risk: Counter = Counter()
    relation_facet_distribution: Counter = Counter()
    wc_usage_distribution: Counter = Counter()

    start = time.time()
    with open(output_path, "w", encoding="utf-8") as out:
        context = etree.iterparse(str(source_path), events=("end",), tag=RECORD_TAG)
        for _, rec in context:
            total += 1
            parsed = parse_record(rec)
            rec.clear()
            while rec.getprevious() is not None:
                del rec.getparent()[0]

            if parsed is None:
                skipped += 1
                continue

            out.write(json.dumps(parsed, ensure_ascii=False) + "\n")

            by_facet[parsed["facet"]] += 1
            by_status[parsed["status"]] += 1

            if parsed["variants"]:
                coverage["any_4XX_variant"] += 1
            if parsed["broader"] or parsed["related"]:
                coverage["any_5XX_relation"] += 1
            if parsed["broader"]:
                coverage["broader_via_$w_g"] += 1
            if parsed["lcsh_id"]:
                coverage["lcsh_id_via_750_ind2_0"] += 1
            if parsed["wikidata_qid"]:
                coverage["wikidata_qid_via_750_ind2_7"] += 1
            if parsed["usage_wc"] > 0:
                coverage["nonzero_WC_usage"] += 1

            n_sub = len(parsed["subdivisions"])
            if n_sub == 0:
                simple += 1
            else:
                subdivided += 1
                subdivisions_per_heading[str(n_sub)] += 1

            # All records (active + deleted) go into the with/without
            # buckets -- their sums equal headings.simple/subdivided
            # exactly. Only "active_records_with_no_broader" (the Phase 0
            # summary line, not a bucket pair) is active-gated. A first
            # pass gated everything on status=="active", which silently
            # dropped every deleted record from these counts -- caught by
            # the bucket sums not matching headings totals, not by
            # inspection.
            has_broader = bool(parsed["broader"])
            bucket = ("subdivided" if n_sub else "simple") + ("_with_broader" if has_broader else "_without_broader")
            prune_context_risk[bucket] += 1
            if parsed["status"] == "active" and not has_broader:
                prune_context_risk["active_records_with_no_broader"] += 1

            for entry in parsed["broader"] + parsed["related"]:
                relation_facet_distribution[entry["facet"]] += 1

            wc_usage_distribution[_wc_bucket(parsed["usage_wc"])] += 1

            if verbose and total % 50000 == 0:
                print(f"  ...{total} records")

    elapsed = round(time.time() - start, 2)

    if verbose:
        rate = total / elapsed if elapsed else 0
        print(f"  {total} records, {elapsed:.1f}s, {rate:.0f} rec/s")

    return {
        "total": total,
        "skipped": skipped,
        "by_facet": dict(by_facet),
        "by_status": dict(by_status),
        "coverage": dict(coverage),
        "headings": {
            "simple": simple,
            "subdivided": subdivided,
            "subdivisions_per_heading": dict(subdivisions_per_heading),
        },
        "prune_context_risk": dict(prune_context_risk),
        "relation_facet_distribution": dict(relation_facet_distribution),
        "wc_usage_distribution": dict(wc_usage_distribution),
        "elapsed_seconds": elapsed,
        "source": str(source_path),
    }
