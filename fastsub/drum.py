"""Phase 3 — Load DRUM item and collection metadata for query composition.

Mirrors the DSpace REST shape drum-harvest.py already harvests against:
item['metadata'] is a dict of field -> [{"value": ..., "language": ..., ...}].

Three-tier query_source, settled against the Archaeology in Annapolis pilot
(n=99): item_abstract (87.9%), item_description (1.0%), collection_description
(11.1%). See fast-subject-assistant-todo.md, Phase 3.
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

    Tier 1: dc.description.abstract, used directly.
    Tier 2: dc.description, only if >= MIN_DESCRIPTION_LEN chars (below that
        it's reliably an administrative note, not content).
    Tier 3 (neither usable): abstract is left None here; the caller resolves
        it against the collection description via compose_query_input().
    """
    item = json.loads(Path(path).read_text(encoding="utf-8"))
    md = item["metadata"]

    abstract = _join_values(md, "dc.description.abstract")
    description = _join_values(md, "dc.description")

    if abstract:
        source, text = "item_abstract", abstract
    elif description and len(description) >= MIN_DESCRIPTION_LEN:
        source, text = "item_description", description
    else:
        source, text = None, None

    return {
        "uuid": item["uuid"],
        "title": _join_values(md, "dc.title"),
        "subjects": [
            e["value"] for e in md.get("dc.subject", []) if e.get("value", "").strip()
        ],
        "abstract": text,
        "query_source": source,
    }


# ---------------------------------------------------------------------------
# Collection loading (Tier 3 fallback source)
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


def compose_query_input(item: dict, collection: dict) -> dict:
    """Resolve an item with no usable item-level text against its owning
    collection's description. No-op if the item already has an abstract."""
    if item["abstract"]:
        return item
    return {
        **item,
        "abstract": collection["description"],
        "query_source": "collection_description",
    }
