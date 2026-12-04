"""The item: what retrieval and judging read, and which text it carries.

An item is a dict:

    {"uuid", "title", "subjects": [...], "abstract", "query_source"}

`abstract` is the one block of text searched beside the title and keywords,
and `query_source` names the tier that text came from. The tier is chosen
once, when the item is made, and travels with it into the run log, so the
tier a page shows is the tier the search used. DECISIONS.md#item-text-tiers

Tiers, in order of precedence for a DRUM record:

    item_abstract      dc.description.abstract
    item_description   dc.description, when at least MIN_DESCRIPTION_LEN characters
    title_subjects     neither: the title and keywords alone, no text

and for the single-item form:

    entered_text       text a person typed or pasted (an abstract or their own
                       description; the form does not ask which)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

from .constants import MIN_DESCRIPTION_LEN

ITEM_ABSTRACT = "item_abstract"
ITEM_DESCRIPTION = "item_description"
TITLE_SUBJECTS = "title_subjects"
ENTERED_TEXT = "entered_text"


class Tier(NamedTuple):
    label: str            # the review page's tag
    searched: str | None  # the phrase in "Searched on ..." on the single-item page
    thin: bool            # the search had less to go on; the page marks it


TIERS: dict[str, Tier] = {
    ITEM_ABSTRACT: Tier("Abstract", "the item's abstract", False),
    ITEM_DESCRIPTION: Tier("Description", "the item's description", False),
    TITLE_SUBJECTS: Tier("Title and keywords only", None, True),
    ENTERED_TEXT: Tier("Entered text", "the entered text", False),
}


def join_values(md: dict, field: str) -> str | None:
    """All values of a DSpace metadata field joined with "; ". None if the
    field is absent or every value is blank."""
    entries = md.get(field, [])
    vals = [e["value"] for e in entries if e.get("value", "").strip()]
    return "; ".join(vals) if vals else None


def item_from_json(obj: dict) -> dict:
    """One DSpace item (uuid + metadata dict) -> the item, with its tier."""
    md = obj["metadata"]
    abstract = join_values(md, "dc.description.abstract")
    description = join_values(md, "dc.description")
    if abstract:
        source, text = ITEM_ABSTRACT, abstract
    elif description and len(description) >= MIN_DESCRIPTION_LEN:
        source, text = ITEM_DESCRIPTION, description
    else:
        source, text = TITLE_SUBJECTS, None
    return {
        "uuid": obj["uuid"],
        "title": join_values(md, "dc.title"),
        "subjects": [e["value"] for e in md.get("dc.subject", []) if e.get("value", "").strip()],
        "abstract": text,
        "query_source": source,
    }


def load_item(path: str | Path) -> dict:
    """A saved DSpace item JSON file -> the item."""
    return item_from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def item_from_form(uuid: str, title: str | None, text: str | None,
                   subjects: list[str], query_source: str | None = None) -> dict:
    """The single-item form's fields -> the item. The tier is ENTERED_TEXT
    when there is text and title_subjects when there is none; a caller that
    knows the text is a DRUM record's unedited field passes that record's
    tier instead."""
    text = (text or "").strip() or None
    return {
        "uuid": uuid,
        "title": (title or "").strip() or None,
        "subjects": [s.strip() for s in subjects if s and s.strip()],
        "abstract": text,
        "query_source": (query_source or ENTERED_TEXT) if text else TITLE_SUBJECTS,
    }


def item_to_json(item: dict) -> dict:
    """The item -> DSpace item shape, so item_from_json reads it back. The
    text goes in dc.description.abstract, which takes text of any length."""
    md: dict[str, list[dict]] = {}
    if item.get("title"):
        md["dc.title"] = [{"value": item["title"]}]
    if item.get("abstract"):
        md["dc.description.abstract"] = [{"value": item["abstract"]}]
    if item.get("subjects"):
        md["dc.subject"] = [{"value": s} for s in item["subjects"]]
    return {"uuid": item["uuid"], "type": "item", "metadata": md}
