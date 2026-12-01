"""Phase 3 — Load DRUM item and collection metadata for query composition.

Mirrors the DSpace REST shape drum-harvest.py already harvests against:
item['metadata'] is a dict of field -> [{"value": ..., "language": ..., ...}].

Three-tier query_source, settled against the Archaeology in Annapolis pilot
(n=99): item_abstract (87.9%), item_description (1.0%), and a third tier for
items with neither (11.1%). See fast-subject-assistant-todo.md, Phase 3.

v0.5.0: the third tier is title_subjects -- the item is searched and judged
on its title and keywords alone. Through 0.4.0 the owning collection's
description was substituted as the abstract (collection_description); the
2026-10-21 runs showed it carrying administrative text (a submission window
became the heading "December") that the models then cited as item content.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import requests

from .constants import MIN_DESCRIPTION_LEN

# Matches drum-harvest.py's default. Kept local rather than imported since
# drum-harvest.py is a standalone script, not a package module.
ENDPOINT = "https://api.drum.lib.umd.edu/server/api"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _join_values(md: dict, field: str) -> str | None:
    """Join all values for a metadata field. None if the field is absent
    or every value is blank."""
    entries = md.get(field, [])
    vals = [e["value"] for e in entries if e.get("value", "").strip()]
    return "; ".join(vals) if vals else None


# ---------------------------------------------------------------------------
# Item loading
# ---------------------------------------------------------------------------

def load_drum_item(path: str | Path) -> dict:
    """Load one harvested item JSON and resolve its query_source tier.
    See item_from_json."""
    return item_from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def item_from_json(item: dict) -> dict:
    """One DSpace item (uuid + metadata dict) -> the item dict retrieval and
    prune read, with its query_source tier.

    Tier 1: dc.description.abstract, used directly.
    Tier 2: dc.description, only if >= MIN_DESCRIPTION_LEN chars (below that
        it's reliably an administrative note, not content).
    Tier 3 (neither usable): abstract None, query_source "title_subjects".
    """
    md = item["metadata"]

    abstract = _join_values(md, "dc.description.abstract")
    description = _join_values(md, "dc.description")

    if abstract:
        source, text = "item_abstract", abstract
    elif description and len(description) >= MIN_DESCRIPTION_LEN:
        source, text = "item_description", description
    else:
        source, text = "title_subjects", None

    return {
        "uuid": item["uuid"],
        "title": _join_values(md, "dc.title"),
        "subjects": [
            e["value"] for e in md.get("dc.subject", []) if e.get("value", "").strip()
        ],
        "abstract": text,
        "query_source": source,
    }


# v0.7.0: text a person typed or pasted into the single-item form, rather
# than a field read from a DRUM record. It may be an abstract or the
# person's own description; the form does not ask which.
ENTERED_TEXT = "entered_text"


def item_from_form(uuid: str, title: str | None, text: str | None,
                   subjects: list[str], query_source: str | None = None) -> dict:
    """The single-item form's fields -> the same item dict item_from_json
    returns. query_source: ENTERED_TEXT when there is text, title_subjects
    when there is none; a caller that knows the text is a DRUM record's
    unedited field passes that record's tier instead."""
    text = (text or "").strip() or None
    return {
        "uuid": uuid,
        "title": (title or "").strip() or None,
        "subjects": [s.strip() for s in subjects if s and s.strip()],
        "abstract": text,
        "query_source": (query_source or ENTERED_TEXT) if text else "title_subjects",
    }


# ---------------------------------------------------------------------------
# Collection loading
# ---------------------------------------------------------------------------

_TAG = re.compile(r"<[^>]+>")


def _plain_text(value: str | None) -> str | None:
    """Collection descriptions are entered through DSpace's rich-text
    editor, so they arrive as HTML ("<p><a href=...>"). Tags would become
    query tokens ("href", "http", "www"); strip them, decode entities,
    collapse whitespace."""
    if not value:
        return None
    text = " ".join(html.unescape(_TAG.sub(" ", value)).split())
    return text or None


def collection_from_json(obj: dict) -> dict:
    """DSpace collection JSON -> {id, name, description, handle}.

    Description: dc.description.abstract first, then dc.description. The
    pilot collection (Archaeology in Annapolis, 1903/10991) has only
    dc.description, as HTML; the abstract-only read this replaced would
    have returned None there, leaving every tier-3 item with no text. The
    Phase 4 test never saw it because its collection text was copied from
    the public page by hand."""
    md = obj["metadata"]
    raw = _join_values(md, "dc.description.abstract") or _join_values(md, "dc.description")
    return {
        "id": obj["uuid"],
        "name": _join_values(md, "dc.title") or obj.get("name"),
        "description": _plain_text(raw),
        "handle": obj.get("handle"),
    }


def load_drum_collection(collection_id: str, endpoint: str = ENDPOINT) -> dict:
    """Fetch a collection's title/description once. Cache the result at the
    call site — this is not meant to be called per item."""
    resp = requests.get(f"{endpoint}/core/collections/{collection_id}", timeout=30)
    resp.raise_for_status()
    return collection_from_json(resp.json())

