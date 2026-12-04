"""The user-facing workflow, end to end: `fastsub setup` then `fastsub
compare` then `fastsub report`, through the real CLI code.

Stand-ins: a synthetic FAST MARCXML zip (setup), a mocked DRUM API with the
response shapes confirmed against api.drum.lib.umd.edu on 2026-09-30
(collection JSON with an HTML dc.description and no abstract; /pid/find;
/discover/search/objects paging), and fake_llama_server.py in place of
llama-server. Everything else -- normalize, index, retrieve, server
start/stop, prune, report -- is the real code path.
"""

from __future__ import annotations

import csv
import json
import sys
import zipfile
from pathlib import Path


import pytest
import requests

from fastsub import cli
from fastsub.drum import collection_from_json
from fastsub.drum import CollectionRefError, parse_collection_ref

HERE = Path(__file__).resolve().parent
COLL = "8ba7633f-3468-4118-8467-955ad2faf2db"
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="fake server wrapper is a shell script")


# ---------------------------------------------------------------------------
# fixtures: FAST file, DRUM API, llama-server
# ---------------------------------------------------------------------------

def _marc_record(fid, label, status="c", usage=10):
    return f"""<mx:record>
<mx:leader>00000{status}z  a2200037n  45 0</mx:leader>
<mx:controlfield tag="001">{fid}</mx:controlfield>
<mx:datafield tag="150" ind1=" " ind2=" "><mx:subfield code="a">{label}</mx:subfield></mx:datafield>
<mx:datafield tag="688" ind1=" " ind2=" "><mx:subfield code="a">WC (2022) Subject Usage: {usage}</mx:subfield></mx:datafield>
</mx:record>"""


@pytest.fixture()
def fast_zip(tmp_path):
    recs = [
        _marc_record("fst00000001", "Excavations (Archaeology)", usage=500),
        _marc_record("fst00000002", "Archaeology", usage=900),
        _marc_record("fst00000003", "Geophysical surveys", usage=50),
        _marc_record("fst00000004", "Creek Indians", usage=300),
        _marc_record("fst00000005", "Pottery", usage=200),
        _marc_record("fst00000006", "Annapolis surveys (Retired)", status="x"),
    ]
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n'
           '<mx:collection xmlns:mx="http://www.loc.gov/MARC21/slim">\n' + "\n".join(recs) + "\n</mx:collection>")
    z = tmp_path / "FASTTopical.marcxml.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("FASTTopical.marcxml", xml)
    return z


def _item(uuid, title, abstract=None, subjects=()):
    md = {"dc.title": [{"value": title}]}
    if abstract:
        md["dc.description.abstract"] = [{"value": abstract}]
    if subjects:
        md["dc.subject"] = [{"value": s} for s in subjects]
    return {"uuid": uuid, "type": "item", "metadata": md}


ITEMS = [
    _item("00000000-0000-0000-0000-00000000000a", "Archaeological excavations at the Carroll House",
          "Excavations in Annapolis recovered pottery and archaeology finds.", ["archaeology"]),
    _item("00000000-0000-0000-0000-00000000000b", "A geophysical survey of College Creek",
          "Geophysical surveys located buried features near College Creek."),
    # no abstract -> title_subjects (v0.5.0): searched on title and keywords only
    _item("00000000-0000-0000-0000-00000000000c", "Field notes, box 3", subjects=["pottery"]),
]

COLLECTION_JSON = {
    "uuid": COLL, "type": "collection", "name": "Archaeology in Annapolis", "handle": "1903/10991",
    "metadata": {
        "dc.title": [{"value": "Archaeology in Annapolis"}],
        # real shape: HTML, and dc.description only (no .abstract)
        "dc.description": [{"value": '<p><a href="http://www.aia.umd.edu/" target="_blank">Archaeology '
                                     'in Annapolis</a> was a city-wide excavation of Maryland&#39;s '
                                     'capital city.</p>'}],
    },
}


class FakeResp:
    def __init__(self, obj, code=200):
        self._obj, self.status_code = obj, code
        self.ok = code < 400

    def json(self):
        return self._obj

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


@pytest.fixture()
def drum(monkeypatch):
    """Route api.drum.lib.umd.edu to canned responses (page size forced to 2
    so paging is exercised); everything else (the fake model server) goes
    through real requests."""
    real_get = requests.get
    calls = []
    monkeypatch.setattr("fastsub.drum.PAGE_SIZE", 2)
    monkeypatch.setattr("fastsub.drum.POLITE_DELAY_S", 0)

    def fake_get(url, params=None, **kw):
        if "api.drum.lib.umd.edu" not in url:
            return real_get(url, params=params, **kw)
        calls.append((url, params))
        if url.endswith(f"/core/collections/{COLL}"):
            return FakeResp(COLLECTION_JSON)
        if url.endswith("/pid/find"):
            return FakeResp(COLLECTION_JSON if params["id"] == "hdl:1903/10991" else {}, 200
                            if params["id"] == "hdl:1903/10991" else 404)
        if url.endswith("/discover/search/objects"):
            page, size = params["page"], params["size"]
            chunk = ITEMS[page * size:(page + 1) * size]
            return FakeResp({"_embedded": {"searchResult": {
                "_embedded": {"objects": [{"_embedded": {"indexableObject": i}} for i in chunk]},
                "page": {"totalElements": len(ITEMS), "totalPages": -(-len(ITEMS) // size), "number": page},
            }}})
        return FakeResp({}, 404)

    monkeypatch.setattr(requests, "get", fake_get)
    return calls


@pytest.fixture()
def fake_server(tmp_path, monkeypatch):
    wrapper = tmp_path / "llama-server"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE / "fake_llama_server.py"}" "$@"\n')
    wrapper.chmod(0o755)
    monkeypatch.setenv("FASTSUB_LLAMA_SERVER", str(wrapper))
    return wrapper


@pytest.fixture()
def home(tmp_path, fast_zip):
    h = tmp_path / "ws"
    assert cli.main(["setup", "--home", str(h), "--fast-file", str(fast_zip), "--yes"]) == 0
    return h


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_setup_builds_index_and_records_provenance(home, capsys):
    src = json.loads((home / "vocabulary" / "SOURCE.json").read_text())
    assert src["records_total"] == 6 and src["records_deleted"] == 1 and src["indexed_terms"] == 5
    assert len(src["source_sha256"]) == 64 and "ODC-By" in src["license"]
    assert not list((home / "vocabulary").glob("*.marcxml"))       # unzipped XML was temporary
    assert cli.main(["setup", "--home", str(home)]) == 0             # second run: already set up
    assert "already set up" in capsys.readouterr().out


@pytest.mark.parametrize("text,expected", [
    (f"https://drum.lib.umd.edu/collections/{COLL}", ("uuid", COLL)),
    (f"  {COLL.upper()} ", ("uuid", COLL)),
    ("http://hdl.handle.net/1903/10991", ("handle", "1903/10991")),
    ("https://drum.lib.umd.edu/handle/1903/10991", ("handle", "1903/10991")),
])
def test_collection_refs(text, expected):
    assert parse_collection_ref(text) == expected


def test_bad_collection_ref_explains_itself():
    with pytest.raises(CollectionRefError, match="copy the address"):
        parse_collection_ref("Archaeology in Annapolis")


def test_collection_description_falls_back_to_dc_description_and_strips_html():
    c = collection_from_json(COLLECTION_JSON)
    assert c["description"] == ("Archaeology in Annapolis was a city-wide excavation of "
                                "Maryland's capital city.")
    assert c["handle"] == "1903/10991"


def test_handle_link_resolves(drum):
    from fastsub.drum import resolve_collection
    assert resolve_collection("http://hdl.handle.net/1903/10991")["id"] == COLL


def test_compare_end_to_end(home, drum, fake_server):
    rc = cli.main(["compare", "--home", str(home), "--collection",
                   f"https://drum.lib.umd.edu/collections/{COLL}", "--yes"])
    assert rc == 0

    # items fetched across two pages, stored atomically
    coll_dir = home / "collections" / COLL
    assert len(list((coll_dir / "items").glob("*.json"))) == 3
    assert not (coll_dir.parent / f"{COLL}.partial").exists()
    assert sum(1 for u, p in drum if u.endswith("/discover/search/objects")) == 2

    run_dir = next((home / "runs").iterdir())
    assert "Archaeology in Annapolis" in run_dir.name
    run = json.loads((run_dir / "RUN.json").read_text())
    assert {k: v["status"] for k, v in run["models"].items()} == {
        "ministral-3-8b": "completed", "qwen3.5-4b": "completed", "gemma-4-e4b": "completed"}
    assert run["fast_vocabulary"]["indexed_terms"] == 5

    logs = {k: [json.loads(l) for l in (run_dir / k / "runlog.jsonl").read_text().splitlines()]
            for k in run["models"]}
    assert all(len(v) == 3 for v in logs.values())
    assert {r["status"] for r in logs["qwen3.5-4b"]} == {"ok"}
    assert {r["status"] for r in logs["gemma-4-e4b"]} == {"empty"}
    # identical candidate input across models
    for i in range(3):
        assert len({logs[k][i]["candidate_digest"] for k in logs}) == 1

    # the no-abstract item searched on its title and keywords only; the
    # collection text ("Archaeology in Annapolis was a city-wide excavation")
    # would have pulled in Archaeology / Excavations (Archaeology)
    cands = [json.loads(l) for l in (run_dir / "qwen3.5-4b" / "candidate_sets.jsonl").read_text().splitlines()]
    c_item = next(c for c in cands if c["item_id"].endswith("c"))
    assert [c["label"] for c in c_item["candidates"]] == ["Pottery"]
    c_log = next(r for r in logs["qwen3.5-4b"] if r["item_id"].endswith("c"))
    assert c_log["query_source"] == "title_subjects"

    rows = list(csv.DictReader(open(run_dir / "disagreements.csv", encoding="utf-8-sig")))
    assert len(rows) == 3 and rows[0]["item_title"] and rows[0]["drum_link"].startswith("https://drum.lib.umd.edu/items/")
    summary = (run_dir / "summary.md").read_text()
    assert "| qwen3.5-4b | 3 | 100% |" in summary and "Result columns" in summary
    assert (run_dir / "gemma-4-e4b" / "server.log").read_text().startswith(str(fake_server))

    # the per-item review page sits next to the summary and carries the run's items
    page = (run_dir / "review.html").read_text(encoding="utf-8")
    assert "FAST Subject Review" in page
    assert "A geophysical survey of College Creek" in page


def test_compare_reuses_cached_items_and_report_reprints(home, drum, fake_server, capsys):
    args = ["compare", "--home", str(home), "--collection", COLL, "--models", "qwen3.5-4b", "--yes"]
    assert cli.main(args) == 0
    n_fetch = len(drum)
    assert cli.main(args) == 0
    assert sum(1 for u, _ in drum[n_fetch:] if "discover" in u) == 0      # second run used the cache
    capsys.readouterr()
    assert cli.main(["report", "--home", str(home)]) == 0
    assert "| qwen3.5-4b |" in capsys.readouterr().out
    assert (next((home / "runs").iterdir()) / "review.html").exists()


def test_report_says_why_when_review_page_cannot_be_built(home, drum, fake_server, monkeypatch, capsys):
    """A failure in the review page never fails the command, and the message carries the real reason."""
    assert cli.main(["compare", "--home", str(home), "--collection", COLL,
                     "--models", "qwen3.5-4b", "--yes"]) == 0
    run_dir = next((home / "runs").iterdir())
    (run_dir / "review.html").unlink()

    import fastsub.review_page as rh

    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(rh, "write_html", boom)
    capsys.readouterr()
    assert cli.main(["report", "--home", str(home)]) == 0
    out = capsys.readouterr().out
    assert "could not be written: RuntimeError: boom" in out
    assert "python -m fastsub.review_page" in out
    assert not (run_dir / "review.html").exists()


def test_model_that_fails_to_start_is_skipped(home, drum, fake_server, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", "qwen3.5-4b")
    assert cli.main(["compare", "--home", str(home), "--collection", COLL, "--yes"]) == 0
    run_dir = next((home / "runs").iterdir())
    run = json.loads((run_dir / "RUN.json").read_text())
    assert run["models"]["qwen3.5-4b"]["status"].startswith("failed to start")
    assert "out of memory" in (run_dir / "qwen3.5-4b" / "server.log").read_text()
    assert run["models"]["gemma-4-e4b"]["status"] == "completed"


def test_missing_input_without_a_terminal_names_the_flag(home, fake_server, capsys):
    assert cli.main(["compare", "--home", str(home)]) == 1
    assert "--collection" in capsys.readouterr().err


def test_missing_llama_server_prints_install_help(home, monkeypatch, capsys):
    monkeypatch.setenv("FASTSUB_LLAMA_SERVER", "/nonexistent/llama-server")
    assert cli.main(["compare", "--home", str(home), "--collection", COLL]) == 1
    assert "brew install llama.cpp" in capsys.readouterr().out


def test_compare_with_the_api_model_needs_no_llama_cpp(home, drum, monkeypatch, capsys):
    import socket
    import subprocess
    import time
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    proc = subprocess.Popen([sys.executable, str(HERE / "fake_llama_server.py"),
                             "--port", str(port), "--alias", "remote-model"])
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                if requests.get(f"{base}/health", timeout=1).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(0.1)
        monkeypatch.setenv("FASTSUB_LLAMA_SERVER", "/nonexistent/llama-server")
        monkeypatch.setenv("FASTSUB_API_ENDPOINT", f"{base}/v1/chat/completions")
        monkeypatch.setenv("FASTSUB_API_MODEL", "remote-model")
        assert cli.main(["compare", "--home", str(home), "--collection", COLL,
                         "--models", "api", "--yes"]) == 0
    finally:
        proc.terminate()
        proc.wait()
    assert f"sending item text to 127.0.0.1:{port}" in capsys.readouterr().out
    run_dir = next((home / "runs").iterdir())
    run = json.loads((run_dir / "RUN.json").read_text())
    assert list(run["models"]) == ["api"] and run["models"]["api"]["status"] == "completed"
    assert run["models"]["api"]["endpoint"] == f"{base}/v1/chat/completions"
    assert "server_log" not in run["models"]["api"]
    log = [json.loads(l) for l in (run_dir / "api" / "runlog.jsonl").read_text().splitlines()]
    assert {r["status"] for r in log} == {"ok"}


def test_api_model_without_its_settings_explains_itself(home, drum, fake_server, monkeypatch, capsys):
    monkeypatch.delenv("FASTSUB_API_ENDPOINT", raising=False)
    assert cli.main(["compare", "--home", str(home), "--collection", COLL, "--models", "api", "--yes"]) == 1
    assert "FASTSUB_API_ENDPOINT" in capsys.readouterr().err


def test_download_fast_streams_to_part_then_renames(tmp_path):
    from fastsub.vocabulary import download_fast

    class Stream:
        headers = {"Content-Length": "6", "Last-Modified": "Thu, 10 Oct 2024 00:00:00 GMT"}
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def raise_for_status(self): pass
        def iter_content(self, n): yield b"abc"; yield b"def"

    class Session:
        def get(self, url, **kw): return Stream()

    dest = tmp_path / "v" / "FASTTopical.marcxml.zip"
    prov = download_fast(dest, session=Session(), say=lambda s: None)
    assert dest.read_bytes() == b"abcdef" and not dest.with_suffix(".zip.part").exists()
    assert prov["last_modified"].startswith("Thu, 10 Oct 2024")


def test_prompts_guide_a_user_with_no_flags(home, drum, fake_server, monkeypatch, capsys):
    answers = iter([
        "Archaeology in Annapolis",                          # not a link -> explained, asked again
        f"https://drum.lib.umd.edu/collections/{COLL}",      # good link
        "",                                                  # "Is that the right collection?" -> yes
        "0",                                                 # invalid model number -> asked again
        "2",                                                 # Qwen only
        "n",                                                 # don't open the folder
    ])
    asked = []

    def fake_input(prompt=""):
        asked.append(prompt)
        return next(answers)

    monkeypatch.setattr(cli, "_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", fake_input)
    assert cli.main(["compare", "--home", str(home)]) == 0
    out = capsys.readouterr().out
    assert "copy the address" in out and "Type numbers between 1 and 3" in out
    assert asked[0].startswith("Paste the DRUM collection link")
    run_dir = next((home / "runs").iterdir())
    assert list(json.loads((run_dir / "RUN.json").read_text())["models"]) == ["qwen3.5-4b"]


def test_meaning_search_setup_compare_and_baseline(home, drum, fake_server, monkeypatch, capsys):
    """0.6.0 through the CLI: setup builds the meaning-search embeddings,
    compare fuses them and records it, --no-dense gives the baseline."""
    from fastsub import dense
    from tests.test_fusion import fake_encoder

    # without the optional install: compare runs word search only and says why
    assert cli.main(["compare", "--home", str(home), "--collection", COLL, "--models", "qwen3.5-4b", "--yes"]) == 0
    run = json.loads((sorted((home / "runs").iterdir())[-1] / "RUN.json").read_text())
    assert run["retrieval"]["dense"]["enabled"] is False and "optional install" in run["retrieval"]["dense"]["reason"]
    assert "fusion" not in run["retrieval"]

    monkeypatch.setattr(dense, "deps_available", lambda: True)
    monkeypatch.setattr(dense, "sbert_encoder", lambda *a, **k: fake_encoder)
    capsys.readouterr()
    assert cli.main(["setup", "--home", str(home), "--yes"]) == 0
    out = capsys.readouterr().out
    assert "Build it now?" not in out or "Meaning search is ready." in out
    assert (home / "vocabulary" / "dense" / "all-MiniLM-L6-v2-label" / "DENSE.json").exists()
    assert cli.main(["setup", "--home", str(home), "--yes"]) == 0
    assert capsys.readouterr().out.count("Meaning search is ready.") == 1

    assert cli.main(["compare", "--home", str(home), "--collection", COLL, "--models", "qwen3.5-4b", "--yes"]) == 0
    run_dir = sorted((home / "runs").iterdir())[-1]
    run = json.loads((run_dir / "RUN.json").read_text())
    assert run["retrieval"]["dense"]["enabled"] is True
    assert run["retrieval"]["dense"]["model"] == "all-MiniLM-L6-v2"
    assert run["retrieval"]["fusion"] == "reciprocal rank fusion, k=60"
    cands = [json.loads(l) for l in (run_dir / "qwen3.5-4b" / "candidate_sets.jsonl").read_text().splitlines()]
    srcs = [c["sources"] for s in cands for c in s["candidates"]]
    assert any("dense" in s for s in srcs) and all(s for s in srcs)
    assert '"src"' in (run_dir / "review.html").read_text(encoding="utf-8")

    assert cli.main(["compare", "--home", str(home), "--collection", COLL, "--models", "qwen3.5-4b", "--yes",
                     "--no-dense"]) == 0
    run = json.loads((sorted((home / "runs").iterdir())[-1] / "RUN.json").read_text())
    assert run["retrieval"]["dense"] == {"enabled": False, "reason": "turned off with --no-dense"}
