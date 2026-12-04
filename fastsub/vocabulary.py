"""Setting up the vocabulary once: get the FAST Topical file, normalize it
(fast_records), and build and save the TF-IDF index (index).

The download comes from OCLC's published location. Where the vocabulary
came from is written to vocabulary/SOURCE.json, so a later reader can tell
which FAST release an index was built from. FAST is OCLC's, released under
the Open Data Commons Attribution License (ODC-By).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests

from .fast_records import normalize
from .index import build_tfidf_index, load_normalized_jsonl, save_index
from .workspace import Workspace

# https://www.oclc.org/research/areas/data-science/fast/download.html
FAST_TOPICAL_URL = "https://researchworks.oclc.org/researchdata/fast/FASTTopical.marcxml.zip"
FAST_LICENSE = "Open Data Commons Attribution License (ODC-By); attribution to OCLC required"

Say = Callable[[str], None]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_fast(dest: Path, url: str = FAST_TOPICAL_URL, say: Say = print,
                  session=requests) -> dict:
    """Stream the zip to dest (via a .part file, renamed on completion so a
    broken download never looks finished). Returns provenance fields."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    with session.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length") or 0)
        got, last = 0, -1
        with open(part, "wb") as fh:
            for chunk in resp.iter_content(1 << 20):
                fh.write(chunk)
                got += len(chunk)
                pct = int(100 * got / total) if total else -1
                if pct != last and (pct % 10 == 0 or pct < 0):
                    say(f"  downloaded {got / 1e6:.0f} MB" + (f" ({pct}%)" if total else ""))
                    last = pct
        last_modified = resp.headers.get("Last-Modified")
    part.replace(dest)
    return {"url": url, "last_modified": last_modified,
            "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def _extract_marcxml(src: Path, workdir: Path) -> Path:
    """Accept either the OCLC .zip or an already-unzipped .marcxml/.xml."""
    if zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith((".marcxml", ".xml"))]
            if not names:
                raise ValueError(f"{src.name} contains no .marcxml file")
            out = workdir / Path(names[0]).name
            with zf.open(names[0]) as fin, open(out, "wb") as fout:
                shutil.copyfileobj(fin, fout, 1 << 20)
            return out
    return src


def build_vocabulary(ws: Workspace, source: Path, provenance: dict, say: Say = print) -> dict:
    """source (zip or marcxml) -> vocabulary/fast_topical.jsonl + stats +
    index/ + SOURCE.json. The unzipped XML (~900 MB) is temporary."""
    ws.vocab_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ws.vocab_dir) as tmp:
        say("Unpacking the FAST file...")
        xml = _extract_marcxml(source, Path(tmp))
        say("Converting FAST records (about a minute)...")
        stats = normalize(xml, ws.jsonl, verbose=False)
    (ws.vocab_dir / "fast_topical_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    say(f"  {stats['total']:,} records ({stats['by_status'].get('active', 0):,} current, "
        f"{stats['by_status'].get('deleted', 0):,} retired)")

    say("Building the search index...")
    records = load_normalized_jsonl(ws.jsonl)
    vectorizer, matrix, terms = build_tfidf_index(records, verbose=False)
    save_index(vectorizer, matrix, terms, str(ws.index_dir), verbose=False)

    record = {
        **provenance,
        "source_file": source.name,
        "source_sha256": _sha256(source),
        "license": FAST_LICENSE,
        "records_total": stats["total"],
        "records_active": stats["by_status"].get("active", 0),
        "records_deleted": stats["by_status"].get("deleted", 0),
        "indexed_terms": len(terms),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    ws.source_record.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record
