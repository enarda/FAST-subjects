"""The single-item page (`fastsub start`), end to end.

The real web server, worker thread, search index (built by `fastsub setup`
from the synthetic FAST zip), model pool and prune path, with
fake_llama_server.py in place of llama-server and a mocked DRUM item
endpoint. Requests go over a real socket with http.client.

fake_llama_server answers: gemma-4-e4b -> [] (none fit); every other model
-> the first candidate label.
"""

from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote, unquote, urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import requests

from fastsub.drum import ENTERED_TEXT, item_from_form
from fastsub.server import ModelPool, find_llama_server
from fastsub.engine import SearchIndex, order_models
from fastsub.web import App, item_from_post, make_server, split_keywords
from fastsub.workspace import Workspace

from test_workflow import COLL, FakeResp, drum, fake_server, fast_zip, home  # noqa: F401  (fixtures)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="fake server wrapper is a shell script")

DRUM_ITEM = "4d3e8c75-3f4f-4857-82a2-4c5474fa88fc"


# ---------------------------------------------------------------------------
# pure pieces
# ---------------------------------------------------------------------------

def test_item_from_form_tiers():
    assert item_from_form("u", "T", "Some text", [])["query_source"] == ENTERED_TEXT
    assert item_from_form("u", "T", "  ", ["a"])["query_source"] == "title_subjects"
    assert item_from_form("u", "T", "x", [], query_source="item_abstract")["query_source"] == "item_abstract"
    it = item_from_form("u", "  ", "x", [" a ", ""])
    assert it["title"] is None and it["subjects"] == ["a"]


def test_split_keywords():
    assert split_keywords("zooarchaeology; foodways;;\nslavery ") == ["zooarchaeology", "foodways", "slavery"]


def test_order_models_puts_the_running_model_first():
    assert order_models(["a", "b", "c"], "c") == ["c", "a", "b"]
    assert order_models(["a", "b"], None) == ["a", "b"]


def test_drum_filled_item_keeps_its_tier_only_when_unedited(tmp_path):
    app = App(Workspace.open(tmp_path), index=None, pool=None)
    app.drum_items[DRUM_ITEM] = {"uuid": DRUM_ITEM, "title": "T", "subjects": ["k"],
                                 "abstract": "Line one.\nLine two.", "query_source": "item_abstract"}
    base = {"drum_id": DRUM_ITEM, "title": "T", "keywords": "k"}
    item, src = item_from_post(app, {**base, "text": "Line one.\r\nLine two.\r\n"})   # browser line endings
    assert item["uuid"] == DRUM_ITEM and item["query_source"] == "item_abstract" and src["edited"] is False
    item, src = item_from_post(app, {**base, "text": "My own description."})
    assert item["query_source"] == ENTERED_TEXT and src["edited"] is True
    item, src = item_from_post(app, {"title": "T", "text": "x", "keywords": ""})
    assert item["uuid"] != DRUM_ITEM and src == {"kind": "form"}


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------

class Client:
    def __init__(self, port: int):
        self.port = port

    def req(self, method, path, form=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        body = urlencode(form, doseq=True).encode() if form is not None else None
        h = {"Host": f"127.0.0.1:{self.port}", **(headers or {})}
        if body is not None:
            h["Content-Type"] = "application/x-www-form-urlencoded"
        c.request(method, path, body=body, headers=h)
        r = c.getresponse()
        out = (r.status, r.getheader("Location"), r.read().decode("utf-8"))
        c.close()
        return out

    def get(self, path, **kw):
        return self.req("GET", path, **kw)

    def post(self, path, form, **kw):
        return self.req("POST", path, form, **kw)

    def follow(self, path, form, timeout=60):
        """Post, follow the job until it redirects; returns (final path, html)."""
        code, loc, body = self.post(path, form)
        assert code == 303 and loc.startswith("/job/"), (code, loc, body[-400:])
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            code, nxt, body = self.get(loc)
            if code == 303:
                code, _, page = self.get(nxt)
                assert code == 200
                return unquote(nxt), page
            assert "Something went wrong" not in body, body
            time.sleep(0.2)
        raise AssertionError("job did not finish")

    def suggest(self, form, timeout=60):
        """Submit an item and follow the job to its result page; returns (run name, html)."""
        where, page = self.follow("/suggest", form, timeout)
        assert where.startswith("/item/")
        return where[len("/item/"):], page


@pytest.fixture()
def site(home, fake_server):
    ws = Workspace.open(home)
    index = SearchIndex.load(ws)
    pool = ModelPool(find_llama_server(), timeout=30)
    app = App(ws, index, pool)
    server = make_server(app)
    app.start_worker()
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield app, Client(server.server_address[1])
    server.shutdown()
    server.server_close()
    app.stop_worker()


FORM = {"title": "Archaeological excavations at the Carroll House",
        "text": "Excavations in Annapolis recovered pottery and archaeology finds.",
        "keywords": "archaeology; pottery", "drum_id": ""}


def _run(app, name):
    d = app.ws.runs_dir / name
    return d, json.loads((d / "RUN.json").read_text())


def test_form_and_validation(site):
    app, c = site
    code, _, body = c.get("/")
    assert code == 200 and "Describe the item" in body and "Quick" in body and "Thorough" in body
    code, _, body = c.post("/suggest", {"title": " ", "text": "", "keywords": " ; ", "mode": "quick"})
    assert code == 200 and "Fill in at least one field" in body


def test_form_says_what_to_do_with_the_browser_draft(site):
    """The page keeps an unsubmitted draft in sessionStorage (driven in a browser
    separately); here, that each way of arriving tells the script what to do."""
    app, c = site
    assert 'data-draft="restore"' in c.get("/")[2]                     # tab switch: bring the draft back
    body = c.get("/?new=1")[2]
    assert 'data-draft="fresh"' in body and 'href="/?new=1">Clear' in body
    body = c.post("/suggest", {"title": "", "text": "", "keywords": "", "mode": "quick"})[2]
    assert 'data-draft="server"' in body                               # a re-shown form becomes the draft
    name, page = c.suggest({**FORM, "mode": "quick", "model": "qwen3.5-4b"})
    assert 'href="/?new=1"' in page                                    # Describe another item starts blank
    assert 'data-draft="server"' in c.get(f"/?from={quote(name)}")[2]  # Edit and rerun


def test_quick_search_writes_a_run_and_keeps_the_model_running(site):
    app, c = site
    name, page = c.suggest({**FORM, "mode": "quick", "model": "qwen3.5-4b"})
    assert "1 suggested heading" in page            # the MARC lines are drawn by the page's script
    assert 'data-tag="650"' in page and "fits the item" in page
    assert "title, keywords and the entered text" in page
    d, run = _run(app, name)
    assert run["mode"] == "single_item" and run["item"]["kind"] == "form"
    assert run["item"]["query_source"] == ENTERED_TEXT
    assert list(run["models"]) == ["qwen3.5-4b"] and run["models"]["qwen3.5-4b"]["status"] == "completed"
    assert run["models"]["qwen3.5-4b"]["start_s"] > 0
    item_files = list((d / "items").glob("*.json"))
    assert len(item_files) == 1
    log = [json.loads(l) for l in (d / "qwen3.5-4b" / "runlog.jsonl").read_text().splitlines()]
    assert len(log) == 1 and log[0]["status"] == "ok" and log[0]["query_source"] == ENTERED_TEXT
    assert app.pool.warm == "qwen3.5-4b"

    # the second submission reuses the running model
    name2, _ = c.suggest({**FORM, "title": "Pottery from Annapolis", "mode": "quick", "model": "qwen3.5-4b"})
    _, run2 = _run(app, name2)
    assert run2["models"]["qwen3.5-4b"]["start_s"] == 0.0

    # recent items list and refill from a run
    _, _, body = c.get("/")
    assert "Recent items" in body and "Pottery from Annapolis" in body
    _, _, body = c.get(f"/?from={quote(name)}")
    assert "Excavations in Annapolis recovered pottery" in body and "archaeology; pottery" in body


def test_thorough_search_applies_the_vote(site):
    app, c = site
    c.suggest({**FORM, "mode": "quick", "model": "ministral-3-8b"})       # ministral now running
    name, page = c.suggest({**FORM, "mode": "thorough"})
    _, run = _run(app, name)
    assert list(run["models"]) == ["ministral-3-8b", "qwen3.5-4b", "gemma-4-e4b"]   # running model first
    assert run["models"]["ministral-3-8b"]["start_s"] == 0.0
    # ministral and qwen keep the first label, gemma keeps none: 2 of 3 votes
    assert "Kept by at least 2 of the 3 models" in page
    assert "2 of 3 models" in page and "judged: none fit" in page


def test_a_model_that_fails_to_start_is_reported_and_the_vote_is_skipped(site, monkeypatch):
    app, c = site
    monkeypatch.setenv("FAKE_FAIL", "qwen3.5-4b")
    name, page = c.suggest({**FORM, "mode": "thorough"})
    _, run = _run(app, name)
    assert run["models"]["qwen3.5-4b"]["status"].startswith("failed to start")
    assert run["models"]["ministral-3-8b"]["status"] == "completed"
    assert "it was not applied" in page and "failed to start" in page


def test_none_fit_is_reported_as_a_judgment(site):
    app, c = site
    _, page = c.suggest({**FORM, "mode": "quick", "model": "gemma-4-e4b"})
    assert "No suggestions" in page and "judged that none of the" in page


def test_text_with_no_matches_gets_no_candidates_and_no_model_start(site):
    app, c = site
    name, page = c.suggest({"title": "zzqx", "text": "", "keywords": "", "mode": "quick", "model": "qwen3.5-4b"})
    _, run = _run(app, name)
    assert run["candidates"] == 0 and "start_s" not in run["models"]["qwen3.5-4b"]
    assert "found no candidate headings" in page
    assert app.pool.warm is None


def test_review_page_reads_a_single_item_run(site):
    app, c = site
    name, _ = c.suggest({**FORM, "mode": "quick", "model": "qwen3.5-4b"})
    code, _, body = c.get(f"/runs/{quote(name)}/review.html")
    assert code == 200 and "Excavations in Annapolis recovered pottery" in body and '"entered_text"' in body


def test_fill_from_a_drum_item(site, monkeypatch):
    app, c = site
    real_get = requests.get
    record = {"uuid": DRUM_ITEM, "type": "item", "metadata": {
        "dc.title": [{"value": "Fried chicken belongs to all of us"}],
        "dc.description.abstract": [{"value": "Zooarchaeology of enslaved foodways."}],
        "dc.subject": [{"value": "zooarchaeology"}, {"value": "foodways"}]}}

    def fake_get(url, params=None, **kw):
        if "api.drum.lib.umd.edu" not in url:
            return real_get(url, params=params, **kw)
        if url.endswith(f"/core/items/{DRUM_ITEM}"):
            return FakeResp(record)
        if url.endswith("/pid/find") and params["id"] == "hdl:1903/10991":
            return FakeResp({"uuid": "c", "type": "collection", "metadata": {}})
        return FakeResp({}, 404)

    monkeypatch.setattr(requests, "get", fake_get)
    code, _, body = c.post("/fill", {"drum_link": f"https://drum.lib.umd.edu/items/{DRUM_ITEM}"})
    assert code == 200 and "Filled in from DRUM" in body and "zooarchaeology; foodways" in body
    assert f'value="{DRUM_ITEM}"' in body
    _, _, body = c.post("/fill", {"drum_link": "http://hdl.handle.net/1903/10991"})
    assert "not an item" in body
    _, _, body = c.post("/fill", {"drum_link": "not a link"})
    assert "look like a DRUM item link" in body       # the apostrophe is HTML-escaped

    name, page = c.suggest({"drum_id": DRUM_ITEM, "title": "Fried chicken belongs to all of us",
                            "text": "Zooarchaeology of enslaved foodways.", "keywords": "zooarchaeology; foodways",
                            "mode": "quick", "model": "qwen3.5-4b"})
    _, run = _run(app, name)
    assert run["item"]["kind"] == "drum" and run["item"]["edited"] is False
    assert run["item"]["query_source"] == "item_abstract" and "Open in DRUM" in page


def test_requests_must_come_from_this_page(site):
    app, c = site
    # what a browser sends from the form: its own origin (the page's referrer
    # policy must allow that; under no-referrer the browser sends "null")
    code, loc, _ = c.post("/suggest", {**FORM, "mode": "quick", "model": "qwen3.5-4b"},
                          headers={"Origin": f"http://127.0.0.1:{c.port}"})
    assert code == 303 and loc.startswith("/job/")
    assert c.post("/suggest", {**FORM, "mode": "quick"}, headers={"Origin": "null"})[0] == 403
    assert c.get("/", headers={"Host": "evil.example:80"})[0] == 403
    code, _, _ = c.post("/suggest", {**FORM, "mode": "quick"}, headers={"Origin": "https://evil.example"})
    assert code == 403
    assert c.get("/item/..%2F..%2Fvocabulary")[0] == 404
    assert c.get("/job/nope")[0] == 404


def test_long_text_is_shown_once_and_expands_in_place(site):
    app, c = site
    tail = "The closing sentence names the excavation report only here."
    text = "Excavations in Annapolis recovered pottery and archaeology finds. " * 6 + tail
    _, page = c.suggest({**FORM, "text": text, "mode": "quick", "model": "qwen3.5-4b"})
    assert page.count(tail) == 1                       # one copy of the text, not a summary plus a full copy
    assert 'id="abs-more" hidden' in page and 'aria-expanded="false"' in page and "Show all of the text" in page
    _, page = c.suggest({**FORM, "mode": "quick", "model": "qwen3.5-4b"})
    assert 'id="abs-toggle"' not in page              # short text: no control


def test_run_a_collection_from_the_page(site, drum):
    app, c = site
    code, _, body = c.get("/collection")
    assert code == 200 and "DRUM collection link" in body and "fastsub compare" not in body
    _, _, body = c.post("/collection/find", {"collection": "https://drum.lib.umd.edu/items/" + COLL[:-1] + "0"})
    assert "msg err" in body
    _, _, body = c.post("/collection/find", {"collection": f"https://drum.lib.umd.edu/collections/{COLL}"})
    assert "Found:" in body and "Archaeology in Annapolis" in body and "will be downloaded from DRUM" in body
    _, _, body = c.post("/collection/run", {"coll_id": COLL})
    assert "Choose at least one model" in body
    where, page = c.follow("/collection/run", {"coll_id": COLL, "models": ["qwen3.5-4b", "gemma-4-e4b"]})
    assert where.startswith("/runs/") and where.endswith("/review.html") and "FAST Subject Review" in page
    assert '<a href="/collection"' in page and '<a href="/collection"' not in \
        (app.ws.runs_dir / where.split("/")[2] / "review.html").read_text(encoding="utf-8")   # the file stays standalone
    run_dir = app.ws.runs_dir / where.split("/")[2]
    run = json.loads((run_dir / "RUN.json").read_text())
    assert run["mode"] == "collection" and run["harvest"]["items"] == 3
    assert list(run["models"]) == ["qwen3.5-4b", "gemma-4-e4b"]
    assert (run_dir / "summary.md").exists() and (run_dir / "qwen3.5-4b" / "server.log").exists()
    assert "A geophysical survey of College Creek" in page

    # the second time, the downloaded items are reused unless asked otherwise
    n_fetch = sum(1 for u, _ in drum if "discover" in u)
    _, _, body = c.post("/collection/find", {"collection": COLL})
    assert "will be reused" in body and "Download the item records again" in body
    c.follow("/collection/run", {"coll_id": COLL, "models": ["qwen3.5-4b"]})
    assert sum(1 for u, _ in drum if "discover" in u) == n_fetch
    _, _, body = c.get("/collection")
    assert body.count("Open review page") == 2


def test_collection_tab_lists_collection_runs_only(site):
    app, c = site
    c.suggest({**FORM, "mode": "quick", "model": "qwen3.5-4b"})
    coll = app.ws.new_run_dir("Archaeology in Annapolis")
    (coll / "RUN.json").write_text(json.dumps({"collection": {"name": "Archaeology in Annapolis"},
                                               "harvest": {"items": 99}, "models": {"a": {}, "b": {}},
                                               "started_at": "2026-11-30T10:00:00+00:00"}))
    _, _, body = c.get("/collection")
    assert "Archaeology in Annapolis" in body and "99 items" in body and "Carroll House" not in body
