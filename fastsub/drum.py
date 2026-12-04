"""DRUM, the University of Maryland's DSpace 7 repository: the one place
that knows its addresses, its API and its JSON.

Reads only, through DRUM's public REST API; nothing is ever written back.

A collection or item is accepted as any of:
    https://drum.lib.umd.edu/collections/8ba7633f-3468-4118-8467-955ad2faf2db
    8ba7633f-3468-4118-8467-955ad2faf2db
    http://hdl.handle.net/1903/10991   (or drum.lib.umd.edu/handle/1903/10991, or 1903/10991)

A harvest writes one JSON file per item, in the shape items.load_item
reads (uuid + metadata). It goes to a temporary folder renamed into place
only when complete, so an interrupted fetch never leaves a half-harvest
that looks finished.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests

from .items import join_values

ENDPOINT = "https://api.drum.lib.umd.edu/server/api"
ITEM_PAGE = "https://drum.lib.umd.edu/items/{uuid}"

_TAG = re.compile(r"<[^>]+>")


def _plain_text(value: str | None) -> str | None:
    """Collection descriptions are entered through DSpace's rich-text
    editor, so they arrive as HTML ("<p><a href=...>"). Strip the tags,
    decode entities, collapse whitespace."""
    if not value:
        return None
    text = " ".join(html.unescape(_TAG.sub(" ", value)).split())
    return text or None


def collection_from_json(obj: dict) -> dict:
    """DSpace collection JSON -> {id, name, description, handle}.

    Description: dc.description.abstract first, then dc.description (the
    Archaeology in Annapolis collection, 1903/10991, has only
    dc.description, as HTML)."""
    md = obj["metadata"]
    raw = join_values(md, "dc.description.abstract") or join_values(md, "dc.description")
    return {
        "id": obj["uuid"],
        "name": join_values(md, "dc.title") or obj.get("name"),
        "description": _plain_text(raw),
        "handle": obj.get("handle"),
    }


_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
_HANDLE = re.compile(r"(?:^|[/:])(\d{4,5}/\d+)\b")
PAGE_SIZE = 100
POLITE_DELAY_S = 0.5


class CollectionRefError(ValueError):
    pass


def parse_collection_ref(text: str) -> tuple[str, str]:
    """-> ("uuid", value) or ("handle", "1903/10991"). Raises
    CollectionRefError with a readable message otherwise."""
    text = (text or "").strip()
    m = _UUID.search(text)
    if m:
        return "uuid", m.group(0).lower()
    m = _HANDLE.search(text)
    if m:
        return "handle", m.group(1)
    raise CollectionRefError(
        "That doesn't look like a DRUM collection link. Open the collection in "
        "DRUM and copy the address from the browser, e.g. "
        "https://drum.lib.umd.edu/collections/8ba7633f-3468-4118-8467-955ad2faf2db"
    )


def resolve_collection(ref: str, endpoint: str = ENDPOINT, session=requests) -> dict:
    """Pasted link -> {id, name, description, handle}. Handles go through
    DSpace's /pid/find; anything that resolves to a non-collection (an item
    or community link) is refused with a message saying so."""
    kind, value = parse_collection_ref(ref)
    if kind == "uuid":
        resp = session.get(f"{endpoint}/core/collections/{value}", timeout=30)
        if resp.status_code == 404:
            raise CollectionRefError(f"DRUM has no collection with ID {value}. "
                                     "Check that the link is to a collection, not an item.")
    else:
        resp = session.get(f"{endpoint}/pid/find", params={"id": f"hdl:{value}"}, timeout=30)
        if resp.status_code == 404:
            raise CollectionRefError(f"DRUM doesn't recognise the handle {value}.")
    resp.raise_for_status()
    obj = resp.json()
    if obj.get("type") != "collection":
        raise CollectionRefError(
            f"That link points to a DRUM {obj.get('type', 'object')}, not a collection. "
            "Paste the link of the collection that contains it.")
    return collection_from_json(obj)


def parse_item_ref(text: str) -> tuple[str, str]:
    """An item link, UUID or handle -> ("uuid" | "handle", value)."""
    try:
        return parse_collection_ref(text)
    except CollectionRefError:
        raise CollectionRefError(
            "That doesn't look like a DRUM item link. Open the item in DRUM and copy the "
            "address from the browser, e.g. https://drum.lib.umd.edu/items/<item ID>, "
            "or paste its hdl.handle.net link.") from None


def resolve_item(ref: str, endpoint: str = ENDPOINT, session=requests) -> dict:
    """Pasted item link -> the item's DSpace JSON (uuid + metadata), the shape
    items.item_from_json reads. Handles go through /pid/find, as for
    collections."""
    kind, value = parse_item_ref(ref)
    if kind == "uuid":
        resp = session.get(f"{endpoint}/core/items/{value}", timeout=30)
        if resp.status_code == 404:
            raise CollectionRefError(f"DRUM has no item with ID {value}. "
                                     "Check that the link is to an item, not a collection.")
    else:
        resp = session.get(f"{endpoint}/pid/find", params={"id": f"hdl:{value}"}, timeout=30)
        if resp.status_code == 404:
            raise CollectionRefError(f"DRUM doesn't recognise the handle {value}.")
    resp.raise_for_status()
    obj = resp.json()
    if obj.get("type") != "item":
        raise CollectionRefError(
            f"That link points to a DRUM {obj.get('type', 'object')}, not an item. "
            "To run a whole collection, use the Whole collection tab.")
    return obj


def harvest_collection(
    collection: dict,
    dest: Path,
    endpoint: str = ENDPOINT,
    session=requests,
    progress: Callable[[int, int], None] | None = None,
    delay: float = POLITE_DELAY_S,
) -> int:
    """Write collection.json, HARVEST.json and items/<uuid>.json under
    dest. Returns the number of items."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "items").mkdir(parents=True)

    page, count, total = 0, 0, None
    while True:
        resp = session.get(
            f"{endpoint}/discover/search/objects",
            params={"scope": collection["id"], "dsoType": "ITEM", "page": page, "size": PAGE_SIZE},
            timeout=60,
        )
        resp.raise_for_status()
        result = resp.json()["_embedded"]["searchResult"]
        objects = result.get("_embedded", {}).get("objects", [])
        total = result["page"]["totalElements"]
        for o in objects:
            item = o["_embedded"]["indexableObject"]
            (tmp / "items" / f"{item['uuid']}.json").write_text(
                json.dumps(item, ensure_ascii=False, indent=1), encoding="utf-8")
            count += 1
        if progress:
            progress(count, total)
        page += 1
        if not objects or page >= result["page"]["totalPages"]:
            break
        time.sleep(delay)

    (tmp / "collection.json").write_text(json.dumps(collection, ensure_ascii=False, indent=2), encoding="utf-8")
    (tmp / "HARVEST.json").write_text(json.dumps({
        "collection_id": collection["id"],
        "handle": collection.get("handle"),
        "endpoint": endpoint,
        "items": count,
        "reported_total": total,
        "harvested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")

    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    return count


def cached_harvest(dest: Path) -> dict | None:
    """HARVEST.json of a completed earlier fetch, or None."""
    f = dest / "HARVEST.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def item_paths(dest: Path) -> list[Path]:
    return sorted((dest / "items").glob("*.json"))
