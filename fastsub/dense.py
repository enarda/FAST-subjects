"""Dense (sentence-embedding) retrieval: the second source of the candidate pool.

Lifted from the LCGFT tool's SBERT backend (all-MiniLM-L6-v2, L2-normalized
embeddings, dot-product search) and proven against TF-IDF on the 2026-10-21
items before it joined the pipeline (compare_dense, dense-retrieval plan).
retrieve.retrieve_for_item fuses its ranking with the TF-IDF pool; nothing
else calls it.

Optional: needs the [dense] extra (sentence-transformers, which brings
torch) and the vocabulary embeddings, built once by `fastsub setup` and
cached under <home>/vocabulary/dense/<model>-<mode>/ with DENSE.json
(model, text mode, record count, the index's FAST source checksum). Without
either, retrieval runs on TF-IDF alone and the run record says why.

Embedding text: the label plus "Also known as: <variants>" (mode `label`,
the one the pipeline uses). Mode `context` adds broader labels; it scored
slightly lower in the comparison and is kept for compare_dense only.
Item text: title, keywords and abstract once each (query_text).
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .constants import DENSE_MODEL, DENSE_TEXT_MODE, __version__
from .workspace import Workspace

Encoder = Callable[..., np.ndarray]   # (texts, progress=False) -> L2-normalized float32 rows
MODES = ("label", "context")


class DenseUnavailable(RuntimeError):
    """Dense retrieval cannot run here; the message says why."""


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def embed_text(term: dict, mode: str) -> str:
    """The string one vocabulary record is encoded as."""
    parts = [term["label"]]
    if term.get("variants"):
        parts.append("Also known as: " + ", ".join(term["variants"]))
    if mode == "context":
        broader = [b["label"] for b in term.get("broader", []) if isinstance(b, dict) and b.get("label")]
        if broader:
            parts.append("Broader: " + "; ".join(broader))
    elif mode != "label":
        raise ValueError(f"unknown text mode {mode!r}")
    return ". ".join(parts)


def query_text(item: dict) -> str:
    """Title, keywords, abstract, once each. compose_query's repetition is a
    TF-IDF weighting device; repeated text only spends the encoder's input
    limit (256 word pieces for all-MiniLM-L6-v2; the tail is cut)."""
    parts = [item.get("title") or ""]
    if item.get("subjects"):
        parts.append("; ".join(item["subjects"]))
    if item.get("abstract"):
        parts.append(item["abstract"])
    return ". ".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def deps_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return False
    return True


def default_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sbert_encoder(model_name: str = DENSE_MODEL, device: str | None = None, batch_size: int = 256) -> Encoder:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise DenseUnavailable('meaning search needs an optional install: pip install ".[dense]"') from exc
    model = SentenceTransformer(model_name, device=device or default_device())

    def encode(texts: Sequence[str], progress: bool = False) -> np.ndarray:
        return model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                            show_progress_bar=progress, convert_to_numpy=True).astype(np.float32)
    return encode


# ---------------------------------------------------------------------------
# Vocabulary embeddings
# ---------------------------------------------------------------------------

def _slug(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text).strip("_")


def cache_dir(ws: Workspace, model_name: str = DENSE_MODEL, mode: str = DENSE_TEXT_MODE) -> Path:
    return ws.vocab_dir / "dense" / f"{_slug(model_name)}-{mode}"


def source_sha(ws: Workspace) -> str | None:
    if ws.source_record.exists():
        return json.loads(ws.source_record.read_text(encoding="utf-8")).get("source_sha256")
    return None


def cache_status(ws: Workspace, n_terms: int, model_name: str = DENSE_MODEL,
                 mode: str = DENSE_TEXT_MODE) -> tuple[bool, str, dict | None]:
    """(usable, reason, DENSE.json) for the cached embeddings."""
    d = cache_dir(ws, model_name, mode)
    meta_path, mat_path = d / "DENSE.json", d / "embeddings.npy"
    if not (meta_path.exists() and mat_path.exists()):
        return False, "the meaning-search index has not been built", None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    want = {"model": model_name, "text_mode": mode, "n_terms": n_terms, "fast_source_sha256": source_sha(ws)}
    stale = [k for k, v in want.items() if meta.get(k) != v]
    if stale:
        return False, f"the meaning-search index no longer matches the vocabulary ({', '.join(stale)})", meta
    return True, "", meta


def load_or_build_embeddings(ws: Workspace, terms: list[dict], encoder: Encoder, model_name: str = DENSE_MODEL,
                             mode: str = DENSE_TEXT_MODE, rebuild: bool = False, say=print) -> tuple[np.ndarray, dict]:
    """float32 (n_terms, dim) matrix in index row order, plus its DENSE.json."""
    d = cache_dir(ws, model_name, mode)
    ok, reason, meta = cache_status(ws, len(terms), model_name, mode)
    if ok and not rebuild:
        say(f"  Using cached embeddings ({mode}): {d}")
        return np.load(d / "embeddings.npy").astype(np.float32), meta
    if meta is not None and not rebuild:
        say(f"  Cached embeddings ({mode}): {reason}; rebuilding.")
    say(f"  Encoding {len(terms):,} vocabulary records ({mode})...")
    t0 = time.time()
    mat = encoder([embed_text(t, mode) for t in terms], progress=True)
    secs = round(time.time() - t0, 1)
    d.mkdir(parents=True, exist_ok=True)
    # Rank with the float16 values the cache holds, so a first run and every
    # cached rerun give identical results (float32 straight from the encoder
    # reordered near-ties against the cached copy).
    mat = mat.astype(np.float16)
    np.save(d / "embeddings.npy", mat)
    meta = {"model": model_name, "text_mode": mode, "n_terms": len(terms), "fast_source_sha256": source_sha(ws),
            "dim": int(mat.shape[1]), "build_seconds": secs, "fastsub_version": __version__,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (d / "DENSE.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    say(f"  {mat.shape[0]:,} x {mat.shape[1]} in {secs}s; cached at {d}")
    return mat.astype(np.float32), meta


def dense_search(matrix: np.ndarray, qvec: np.ndarray, top_n: int) -> list[tuple[int, float]]:
    """Top-n (row, cosine) pairs, best first. Rows and qvec are L2-normalized."""
    scores = matrix @ qvec
    n = min(top_n, len(scores))
    if n <= 0:
        return []
    idx = np.argpartition(-scores, n - 1)[:n]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [(int(i), float(scores[i])) for i in idx]


# ---------------------------------------------------------------------------
# The retriever retrieve_for_item uses
# ---------------------------------------------------------------------------

class DenseIndex:
    """Cached vocabulary embeddings plus the encoder for item text."""

    def __init__(self, matrix: np.ndarray, meta: dict, encoder: Encoder):
        self.matrix, self.meta, self.encoder = matrix, meta, encoder

    def search(self, item: dict, top_n: int) -> list[tuple[int, float]]:
        text = query_text(item)
        if not text.strip():
            return []
        return dense_search(self.matrix, self.encoder([text])[0], top_n)

    def record(self) -> dict:
        """What RUN.json keeps about this source."""
        return {k: self.meta.get(k) for k in ("model", "text_mode", "n_terms", "fast_source_sha256", "built_at")}


def open_dense(ws: Workspace, n_terms: int, encoder: Encoder | None = None) -> DenseIndex:
    """Load the cached embeddings for retrieval. Never builds them: that is
    `fastsub setup`'s job. Raises DenseUnavailable with the reason."""
    if encoder is None and not deps_available():
        raise DenseUnavailable('the optional install is missing (pip install ".[dense]")')
    ok, reason, meta = cache_status(ws, n_terms)
    if not ok:
        raise DenseUnavailable(f"{reason}; run fastsub setup to build it")
    matrix = np.load(cache_dir(ws) / "embeddings.npy").astype(np.float32)
    return DenseIndex(matrix, meta, encoder or sbert_encoder())
