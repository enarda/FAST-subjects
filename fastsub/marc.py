"""MARC subject lines for FAST headings: the one place the line is built.

    650 #7 $a Dung beetles $x Ecology $2 fast $0 (OCoLC)fst<eight digits>

The tag follows the heading's facet (no facet reads as topical). The first
indicator is "_", a place left for the cataloger, on the tags where it
carries information the label lacks (600, 610, 611: type of name; 630:
nonfiling characters), and "#" on the rest. The second indicator is 7,
source in $2. Every subdivision after "--" is written as $x; period ($y),
place ($z) and form ($v) subdivisions are not yet told apart. A heading of
an unknown facet has no line. DECISIONS.md#marc-lines
"""

from __future__ import annotations

import re

TAG = {"topical": "650", "geographic": "651", "personal": "600", "corporate": "610",
       "event": "611", "chronological": "648", "form": "655", "title": "630"}
_FREE = {"600", "610", "611", "630"}


def tag(facet: str | None) -> str | None:
    """The MARC tag for a facet; None for a facet not in TAG."""
    return TAG.get((facet or "topical").lower())


def fst(fast_id: str | None, uri: str | None) -> str | None:
    """The FAST record number, "fst" and eight digits: the id when it is
    one, else the digits that end the record's URI."""
    if fast_id and re.fullmatch(r"fst\d+", fast_id):
        return fast_id
    m = re.search(r"(\d+)\s*$", uri or "")
    return f"fst{m.group(1).zfill(8)}" if m else None


def line(label: str, facet: str | None, fast_id: str | None = None, uri: str | None = None) -> str | None:
    """The MARC line for one heading, or None when its facet has no tag."""
    t = tag(facet)
    if not t:
        return None
    a, *subs = label.split("--")
    n = fst(fast_id, uri)
    return (f"{t} {'_' if t in _FREE else '#'}7 $a {a}" + "".join(f" $x {s}" for s in subs)
            + " $2 fast" + (f" $0 (OCoLC){n}" if n else ""))
