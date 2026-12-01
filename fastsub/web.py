"""The single-item page: `fastsub start`.

A small web page served on this computer only (127.0.0.1), using nothing
outside the standard library. A cataloger fills in a title, an abstract or
description, and the author's keywords (any one is enough), or fills them
from a DRUM item link, and gets suggested headings with reasons and MARC
lines. Each submission runs through engine.run_item, the same engine as
`fastsub compare`, and is kept as a run folder, so recent items can be
reopened and every suggestion traces to its inputs. The Whole collection
tab runs engine.run_collection (what `fastsub compare` runs) from a pasted
collection link and opens the run's review page.

Pages
    GET  /                     the form (?from=<run> refills it from an earlier item; ?new=1
                               starts blank, dropping the draft the page keeps in the browser)
    POST /fill                 DRUM item link -> the form, filled in
    POST /suggest              queue the item; redirect to /job/<id>
    GET  /job/<id>             progress (refreshes itself), then redirect to the result
    GET  /item/<run>           suggestions for one item
    GET  /collection           collection link form, and earlier collection runs
    POST /collection/find      collection link -> name, cached items, model choice
    POST /collection/run       queue the collection; redirect to /job/<id>
    GET  /runs/<run>/review.html

One worker thread runs submissions and collection runs in order and is the
only code that starts or stops a model (server.ModelPool keeps the last one running).
Requests must name this server as their host, and form posts must come
from its own pages.
"""

from __future__ import annotations

import html
import json
import queue
import re
import threading
import traceback
import uuid as uuidlib
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, quote, unquote, urlsplit

from .constants import VOTE_MIN_MODELS, VOTE_MIN_VOTES, __version__
from .drum import ENTERED_TEXT, item_from_form, item_from_json
from .providers import PROFILES
from .engine import (ITEM_PAGE, SearchIndex, collection_runs, new_item_id, run_collection, run_item,
                     single_runs)
from .workspace import Workspace

TAG = {"topical": "650", "geographic": "651", "personal": "600", "corporate": "610",
       "event": "611", "chronological": "648", "form": "655", "title": "630"}
SEARCHED = {
    "item_abstract": "the item's abstract",
    "item_description": "the item's description",
    ENTERED_TEXT: "the entered text",
}
MODEL_COLORS = ["#2b6cb0", "#c0621a", "#1b8a7a", "#7b4bb3"]
RECENT_N = 8
TEXT_LIMIT = 20_000      # characters per field; far above any abstract

esc = html.escape


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

@dataclass
class Job:
    """One queued run. fn(say) does the work and returns the page to show when
    it is done."""
    id: str
    heading: str                   # "Finding headings" / "Running the collection"
    title: str
    fn: Callable[[Callable[[str], None]], str]
    state: str = "queued"          # queued | running | done | failed
    message: str = "Waiting for the previous run to finish"
    done_url: str | None = None
    error: str | None = None


@dataclass
class App:
    ws: Workspace
    index: SearchIndex
    pool: Any
    quick_model: str = field(default_factory=lambda: next(iter(PROFILES)))
    jobs: dict[str, Job] = field(default_factory=dict)
    drum_items: dict[str, dict] = field(default_factory=dict)   # uuid -> item as fetched
    collections: dict[str, dict] = field(default_factory=dict)  # id -> collection as resolved
    _queue: "queue.Queue[Job | None]" = field(default_factory=queue.Queue)
    _thread: threading.Thread | None = None

    def start_worker(self) -> None:
        self._thread = threading.Thread(target=self._work, name="fastsub-worker", daemon=True)
        self._thread.start()

    def stop_worker(self) -> None:
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout=5)
        self.pool.close()

    def _queue_job(self, heading: str, title: str, fn) -> Job:
        job = Job(uuidlib.uuid4().hex[:12], heading, title, fn)
        self.jobs[job.id] = job
        self._queue.put(job)
        return job

    def submit(self, item: dict, models: list[str], source: dict) -> Job:
        def fn(say) -> str:
            run_dir = run_item(self.ws, self.index, item, models, self.pool, source=source, progress=say)
            return f"/item/{quote(run_dir.name)}"
        return self._queue_job("Finding headings", item.get("title") or "(no title)", fn)

    def submit_collection(self, coll: dict, models: list[str], refresh: bool) -> Job:
        def fn(say) -> str:
            import requests
            from .harvest import cached_harvest, harvest_collection
            dest = self.ws.collection_dir(coll["id"])
            if refresh or not cached_harvest(dest):
                say("Downloading item records from DRUM")
                try:
                    n = harvest_collection(coll, dest, progress=lambda d, t: say(
                        f"Downloading item records from DRUM: {d} of {t}"))
                except requests.RequestException as exc:
                    raise RuntimeError(f"Couldn't download the items from DRUM ({exc}).") from None
                if n == 0:
                    raise RuntimeError("DRUM returned no items for that collection.")
            res = run_collection(self.ws, self.index, coll, dest, models, self.pool, progress=say,
                                 item_progress=lambda step, d, t: say(f"{step}: judging items, {d} of {t}"),
                                 on_fail=lambda key, exc, more: True)
            if res.summary is None:
                raise RuntimeError(f"No model finished, so there is nothing to report. Run folder: {res.run_dir}")
            if not res.review:
                from .report_html import write_html
                write_html(res.run_dir, coll.get("name") or "")
            return f"/runs/{quote(res.run_dir.name)}/review.html"
        return self._queue_job("Running the collection", coll.get("name") or coll["id"], fn)

    def _work(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            job.state = "running"

            def progress(msg: str, job=job) -> None:
                job.message = msg
            try:
                job.done_url = job.fn(progress)
                job.state = "done"
            except Exception as exc:       # the page reports it; the server keeps running
                job.error = f"{type(exc).__name__}: {exc}"
                job.state = "failed"
                traceback.print_exc()


# ---------------------------------------------------------------------------
# Page frame
# ---------------------------------------------------------------------------

CSS = """
:root{--bg:#f6f5f2;--panel:#fff;--ink:#1d1d1b;--mute:#6b6a65;--line:#e2e0d9;--field:#d3d0c7;--accent:#2b5c8a;--accent2:#1d4366;
--soft:#f3f7fb;--chip:#eef3f8;--chipline:#c9d8e7;--ok:#2f7d4f;--some:#9a5b00;--somebg:#fbeed6;--bad:#a8433a;--badbg:#f8e8e6}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--panel:#1f1f1d;--ink:#e8e6df;--mute:#a19e95;--line:#33322e;--field:#4a4842;
--accent:#8ab6e0;--accent2:#b5d1ec;--soft:#1d2733;--chip:#1d2733;--chipline:#33465a;--ok:#6fcf97;--some:#e0a44a;--somebg:#33291a;--bad:#e58a80;--badbg:#33201e}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
a{color:var(--accent)}a:hover{color:var(--accent2)}
header{background:var(--panel);border-bottom:1px solid var(--line);padding:12px 24px;display:flex;flex-wrap:wrap;gap:8px 24px;align-items:center}
header .name{font-weight:650;font-size:16px}
header nav{display:flex;gap:4px}
header nav a{padding:8px 14px;border-radius:6px;text-decoration:none;font-size:14px;border:1px solid var(--line);color:var(--ink)}
header nav a.on{background:var(--accent);border-color:var(--accent);color:var(--panel)}
header .meta{margin-left:auto;color:var(--mute);font-size:13px}
main.narrow{max-width:820px;margin:0 auto;padding:32px 24px 60px}
h1{margin:0 0 6px;font-size:26px;line-height:1.25;font-weight:650}
.lede{margin:0 0 22px;color:var(--mute);max-width:62ch}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px}
form.main{display:flex;flex-direction:column;gap:22px;padding:24px}
.field{display:flex;flex-direction:column;gap:6px}
.field label,.field legend,.lbl{font-weight:600;font-size:14px}
.hint{color:var(--mute);font-size:13px}
input[type=text],input[type=url],textarea,select{font:inherit;padding:10px 12px;border:1px solid var(--field);border-radius:6px;background:var(--panel);color:var(--ink)}
textarea{resize:vertical;line-height:1.5}
input:focus,textarea:focus,select:focus,button:focus,a:focus{outline:2px solid var(--accent);outline-offset:1px}
.fill{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-end;padding:18px 24px;border-bottom:1px dashed var(--line)}
.fill .field{flex:1 1 360px}
.btn{font:inherit;min-height:44px;padding:0 18px;border-radius:6px;border:1px solid var(--field);background:var(--panel);color:var(--ink);cursor:pointer;display:inline-flex;align-items:center;text-decoration:none}
.btn.primary{background:var(--accent);border-color:var(--accent);color:var(--panel);font-weight:600}
.btn.link{border:0;background:none;color:var(--accent);padding:0 8px}
fieldset{border:0;padding:0;margin:0}
.modes{display:flex;flex-wrap:wrap;gap:10px}
.mode{flex:1 1 280px;display:flex;gap:10px;align-items:flex-start;border:1px solid var(--field);border-radius:8px;padding:12px;cursor:pointer;font-weight:400}
.mode:has(input:checked){border:2px solid var(--accent);padding:11px;background:var(--soft)}
.mode b{display:block}.mode select{margin-top:8px;padding:6px 8px}
.row{display:flex;flex-wrap:wrap;gap:12px;align-items:center}
.msg{border-radius:8px;padding:10px 14px;margin:0 0 18px}
.msg.err{background:var(--badbg);color:var(--bad)}.msg.ok{background:var(--soft);color:var(--ink)}
.list{list-style:none;margin:0;padding:0}
.list li{display:flex;flex-wrap:wrap;gap:6px 16px;align-items:center;padding:11px 16px;border-top:1px solid var(--line)}
.list li:first-child{border-top:0}
.list .t{flex:1 1 300px;font-weight:600}
.sec-h{margin:0;padding:10px 16px;font-size:13px;font-weight:650;background:var(--bg);border-bottom:1px solid var(--line);border-radius:10px 10px 0 0}
.wrap{max-width:1180px;margin:0 auto;padding:28px 24px 60px;display:flex;flex-wrap:wrap;gap:24px;align-items:flex-start}
aside{flex:1 1 300px;max-width:380px;padding:18px;display:flex;flex-direction:column;gap:12px}
aside h2{margin:0;font-size:13px;font-weight:650;text-transform:uppercase;letter-spacing:.04em;color:var(--mute)}
aside .it{font-weight:600;line-height:1.35}
aside p{margin:0;font-size:14px}
.sep{border-top:1px solid var(--line);padding-top:10px}
.chips{display:flex;flex-wrap:wrap;gap:5px}
.chips span{background:var(--bg);border:1px solid var(--line);border-radius:4px;padding:0 7px;font-size:13px}
.mstat{display:flex;align-items:flex-start;gap:8px;font-size:13px}
.dot{width:10px;height:10px;border-radius:50%;display:inline-block;flex:none}
.res{flex:999 1 560px;min-width:0;display:flex;flex-direction:column;gap:18px}
.res h1{font-size:24px;margin:0 0 4px}
.facet{overflow:hidden}
.facet h2{display:flex;gap:10px}.facet h2 span{font-weight:400;color:var(--mute)}
.h{display:flex;gap:12px;padding:12px 16px;border-top:1px solid var(--line);cursor:pointer;align-items:flex-start}
.facet h2+.h{border-top:0}
.h input{width:18px;height:18px;margin-top:3px;flex:none}
.h .body{flex:1;min-width:0}
.h .lab{font-weight:600;font-size:16px}.h .fst{font-size:13px;margin-left:8px}
.h .why{display:block;font-size:14px;margin-top:3px}
.h .why .dot{width:8px;height:8px;margin-right:6px;vertical-align:1px}
.h .votes{flex:none;display:flex;flex-direction:column;align-items:flex-end;gap:4px;font-size:12px;font-weight:600}
.tag{font-size:12px;border:1px solid var(--chipline);color:var(--accent);border-radius:4px;padding:0 6px;margin-left:8px;font-weight:400}
details.more{padding:10px 16px}
details.more summary{cursor:pointer;font-weight:600}
details.more .h{padding:8px 0;border-top:1px solid var(--line)}
details.more .h:first-of-type{border-top:0}
.null{padding:16px;font-size:15px}
.null.warn{background:var(--somebg);color:var(--some);border-radius:10px}
.marc{padding:14px 16px}
.marc pre{margin:12px 0 6px;padding:12px;background:var(--bg);border-radius:6px;font:13px/1.7 ui-monospace,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
.progress{padding:28px;display:flex;gap:16px;align-items:center}
.spin{width:22px;height:22px;border:3px solid var(--line);border-top-color:var(--accent);border-radius:50%;animation:s 1s linear infinite;flex:none}
@keyframes s{to{transform:rotate(360deg)}}
code{font:13px ui-monospace,Consolas,monospace;background:var(--bg);border:1px solid var(--line);border-radius:4px;padding:1px 5px}
footer{color:var(--mute);font-size:12px;padding:14px 24px;border-top:1px solid var(--line)}
"""


# Each tab returns to where it was left: an item-tab page (the form, a run in
# progress, a result) records itself in sessionStorage, and the One item link
# on the other tab's pages points there. The form itself is "/" (its draft
# carries the fields; a ?from= refill is not replayed over later edits).
NAV_SCRIPT = r"""<script>
(() => { try {
  const K = 'fastsub.itemPage', tab = document.body.dataset.tab, p = location.pathname;
  if (tab === 'item') sessionStorage.setItem(K, p === '/' ? '/' : p + location.search);
  const a = document.querySelector('header nav a[data-tab=item]'), v = sessionStorage.getItem(K);
  if (a && v && tab !== 'item' && v.startsWith('/')) a.href = v;
} catch (e) {} })();
</script>"""


def page(title: str, tab: str, body: str, *, meta: str = "", head: str = "") -> str:
    tabs = (f'<a href="/" data-tab="item" class="{"on" if tab == "item" else ""}">One item</a>'
            f'<a href="/collection" class="{"on" if tab == "collection" else ""}">Whole collection</a>')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)} · FAST Subject Assistant</title>{head}<style>{CSS}</style></head>
<body data-tab="{esc(tab)}"><header><div class="name">FAST Subject Assistant</div><nav aria-label="Mode">{tabs}</nav>
<div class="meta">{esc(meta)}</div></header>
{body}
<footer>fastsub {esc(__version__)} · runs on this computer. FAST data: OCLC, Open Data Commons Attribution License (ODC-By).</footer>
{NAV_SCRIPT}</body></html>"""


def _meta(app: App) -> str:
    fast = {}
    if app.ws.source_record.exists():
        try:
            fast = json.loads(app.ws.source_record.read_text(encoding="utf-8"))
        except ValueError:
            pass
    bits = ["Meaning search on" if app.index.dense is not None else "Word search only"]
    if fast.get("last_modified"):
        bits.append(f"FAST {str(fast['last_modified'])[:16]}")
    warm = app.pool.warm
    if warm:
        bits.append(f"{PROFILES[warm].display} ready")
    return " · ".join(bits)


# ---------------------------------------------------------------------------
# Form
# ---------------------------------------------------------------------------

# The form keeps an unsubmitted draft in the browser tab's sessionStorage, so
# switching to the Whole collection tab and back doesn't blank it. data-draft
# says what the page does with it: "server" (the page arrived filled in --
# DRUM fill, Edit and rerun, a validation message -- and that becomes the
# draft), "fresh" (Clear / Describe another item: the draft is dropped),
# "restore" (a plain visit: the draft, if any, fills the fields).
DRAFT_SCRIPT = r"""<script>
(() => {
  const KEY = 'fastsub.itemDraft', IDS = ['title', 'text', 'keywords', 'drum_link'];
  const f = document.getElementById('item-form'); if (!f) return;
  const el = id => document.getElementById(id);
  const get = () => { const d = {}; IDS.forEach(i => d[i] = el(i).value);
    d.drum_id = f.elements.drum_id.value; d.model = f.elements.model.value;
    d.mode = (f.querySelector('input[name=mode]:checked') || {}).value; return d; };
  const put = d => { IDS.forEach(i => { if (typeof d[i] === 'string') el(i).value = d[i]; });
    if (typeof d.drum_id === 'string') f.elements.drum_id.value = d.drum_id;
    const r = f.querySelector('input[name=mode][value="' + d.mode + '"]'); if (r) r.checked = true;
    if ([...f.elements.model.options].some(o => o.value === d.model)) f.elements.model.value = d.model; };
  const save = () => { try { sessionStorage.setItem(KEY, JSON.stringify(get())); } catch (e) {} };
  try {
    if (f.dataset.draft === 'fresh') sessionStorage.removeItem(KEY);
    else if (f.dataset.draft === 'restore') { const d = JSON.parse(sessionStorage.getItem(KEY) || 'null'); if (d) put(d); }
    else save();
  } catch (e) {}
  document.addEventListener('input', save);
  document.addEventListener('change', save);
})();
</script>"""


def form_page(app: App, values: dict | None = None, *, error: str = "", notice: str = "",
              fresh: bool = False) -> str:
    draft = "server" if values is not None else "fresh" if fresh else "restore"
    v = {"title": "", "text": "", "keywords": "", "drum_id": "", "drum_link": "",
         "mode": "quick", "model": app.quick_model, **(values or {})}
    opts = "".join(f'<option value="{esc(k)}" {"selected" if k == v["model"] else ""}>{esc(p.display)}</option>'
                   for k, p in PROFILES.items())
    msg = (f'<div class="msg err" role="alert">{esc(error)}</div>' if error else "") + \
          (f'<div class="msg ok" role="status">{esc(notice)}</div>' if notice else "")
    recent = single_runs(app.ws, RECENT_N)
    recent_html = ""
    if recent:
        rows = "".join(
            f'<li><span class="t">{esc(r["collection"].get("name") or "(untitled)")}</span>'
            f'<span class="hint">{esc((r.get("started_at") or "")[:10])} · {len(r.get("models") or {})} '
            f'model{"s" if len(r.get("models") or {}) != 1 else ""}</span>'
            f'<a href="/item/{quote(p.name)}">Open</a></li>' for p, r in recent)
        recent_html = f'<section class="card" style="margin-top:24px" aria-labelledby="recent"><h2 class="sec-h" id="recent">Recent items</h2><ul class="list">{rows}</ul></section>'
    n_all = len(PROFILES)
    body = f"""<main class="narrow">
<h1>Describe the item</h1>
<p class="lede">Fill in whatever you have. Any one field is enough to search; more text gives better suggestions.</p>
{msg}
<div class="card">
<form class="fill" method="post" action="/fill">
  <div class="field"><label for="drum_link">Start from a DRUM item <span class="hint">(optional)</span></label>
  <input id="drum_link" name="drum_link" type="url" value="{esc(v['drum_link'])}" placeholder="Paste a DRUM or hdl.handle.net link to fill in the fields below"></div>
  <button class="btn" type="submit">Fill in</button>
</form>
<form class="main" method="post" action="/suggest" id="item-form" data-draft="{draft}">
  <input type="hidden" name="drum_id" value="{esc(v['drum_id'])}">
  <div class="field"><label for="title">Title</label>
  <input id="title" name="title" type="text" value="{esc(v['title'])}" maxlength="{TEXT_LIMIT}"></div>
  <div class="field"><label for="text">Abstract or description</label>
  <span class="hint" id="text-h">Paste the abstract, or describe the work in your own words.</span>
  <textarea id="text" name="text" rows="7" aria-describedby="text-h" maxlength="{TEXT_LIMIT}">{esc(v['text'])}</textarea></div>
  <div class="field"><label for="keywords">Author's keywords</label>
  <input id="keywords" name="keywords" type="text" value="{esc(v['keywords'])}" aria-describedby="kw-h">
  <span class="hint" id="kw-h">Separate keywords with semicolons, as they come from the submission form.</span></div>
  <fieldset class="field"><legend>How careful?</legend>
  <div class="modes">
    <label class="mode"><input type="radio" name="mode" value="quick" {"checked" if v["mode"] != "thorough" else ""} style="margin-top:4px">
      <span><b>Quick</b><span class="hint">One model judges the candidates.</span><br>
      <select name="model" aria-label="Model for a quick search">{opts}</select></span></label>
    <label class="mode"><input type="radio" name="mode" value="thorough" {"checked" if v["mode"] == "thorough" else ""} style="margin-top:4px">
      <span><b>Thorough</b><span class="hint">All {n_all} models judge in turn; a heading needs {VOTE_MIN_VOTES} of {VOTE_MIN_MODELS} votes. Each model has to start, so this takes longer.</span></span></label>
  </div></fieldset>
  <div class="row">
    <button class="btn primary" type="submit">Suggest headings</button>
    <a class="btn link" href="/?new=1">Clear</a>
    <span class="hint" style="margin-left:auto">Title and keywords count more than the description in the word search.</span>
  </div>
</form>
</div>
{recent_html}
</main>{DRAFT_SCRIPT}"""
    return page("Describe the item", "item", body, meta=_meta(app))


def split_keywords(text: str) -> list[str]:
    return [k.strip() for k in re.split(r"[;\n]+", text or "") if k.strip()]


def _norm(text: str | None) -> str:
    return "\n".join(line.rstrip() for line in (text or "").replace("\r\n", "\n").replace("\r", "\n").strip().split("\n"))


def item_from_post(app: App, f: dict[str, str]) -> tuple[dict, dict]:
    """Form fields -> (item, source). A DRUM-filled item keeps its record's
    ID and, when its text was left as fetched, its record's text tier;
    edited text is labeled entered_text."""
    title = _norm(f.get("title"))[:TEXT_LIMIT]
    text = _norm(f.get("text"))[:TEXT_LIMIT]
    subjects = split_keywords(f.get("keywords", ""))
    drum = app.drum_items.get(f.get("drum_id", ""))
    if drum:
        unchanged = _norm(drum.get("abstract")) == text
        tier = drum.get("query_source") if unchanged and text else None
        edited = not (unchanged and _norm(drum.get("title")) == title and drum.get("subjects", []) == subjects)
        item = item_from_form(drum["uuid"], title, text, subjects, query_source=tier)
        return item, {"kind": "drum", "item_page": ITEM_PAGE.format(uuid=drum["uuid"]), "edited": edited}
    return item_from_form(new_item_id(), title, text, subjects), {"kind": "form"}


def values_from_run(run_dir: Path) -> dict:
    """Refill the form from an earlier single-item run."""
    rec = json.loads((run_dir / "RUN.json").read_text(encoding="utf-8"))
    files = sorted((run_dir / "items").glob("*.json"))
    if not files:
        return {}
    it = item_from_json(json.loads(files[0].read_text(encoding="utf-8")))
    models = list((rec.get("models") or {}).keys())
    return {"title": it["title"] or "", "text": it["abstract"] or "", "keywords": "; ".join(it["subjects"]),
            "mode": "thorough" if len(models) > 1 else "quick",
            **({"model": models[0]} if len(models) == 1 else {})}


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

def _fst(c: dict) -> str | None:
    if c.get("id") and re.fullmatch(r"fst\d+", c["id"]):
        return c["id"]
    m = re.search(r"(\d+)\s*$", c.get("u") or "")
    return f"fst{m.group(1).zfill(8)}" if m else None


def _status_line(r: dict | None, run_status: str | None) -> tuple[str, bool]:
    """(text, is_problem) for one model on this item."""
    if not r:
        return (run_status or "not run"), True
    s = r["s"]
    if s == "ok":
        return f"kept {len(r['inc'])}", False
    if s == "empty":
        return "judged: none fit", False
    if s == "rejected":
        return f"answer rejected ({r.get('err') or 'failed the word-for-word check'}); nothing kept", True
    if s == "error":
        return "no answer from the model server; not judged", True
    if s == "no_candidates":
        return "nothing to judge", False
    return s, True


def result_page(app: App, run_dir: Path) -> str:
    from .report_html import build_payload

    run = json.loads((run_dir / "RUN.json").read_text(encoding="utf-8"))
    try:
        payload = build_payload(run_dir)
    except FileNotFoundError:
        payload = None
    models = [m for m in (run.get("models") or {})]
    colors = {k: MODEL_COLORS[i % len(MODEL_COLORS)] for i, k in enumerate(models)}
    names = {k: PROFILES[k].display if k in PROFILES else k for k in models}
    files = sorted((run_dir / "items").glob("*.json"))
    item = item_from_json(json.loads(files[0].read_text(encoding="utf-8"))) if files else {}
    it = payload["items"][0] if payload and payload["items"] else None
    qsrc = (it or {}).get("qsrc") or (run.get("item") or {}).get("query_source") or item.get("query_source")

    # -- left column ------------------------------------------------------
    searched = [w for w, ok in (("title", item.get("title")), ("keywords", item.get("subjects"))) if ok]
    if qsrc in SEARCHED and item.get("abstract"):
        searched.append(SEARCHED[qsrc])
    searched_txt = ", ".join(searched[:-1]) + (" and " if len(searched) > 1 else "") + searched[-1] if searched else "nothing"
    abstract = item.get("abstract") or ""
    # Long text is shown once: the opening, and the rest revealed in place.
    cut = len(abstract) if len(abstract) <= 320 else len(abstract[:300].rsplit(" ", 1)[0])
    if cut < len(abstract):
        text_html = (f'<p><span>{esc(abstract[:cut])}</span><span id="abs-ell">…</span>'
                     f'<span id="abs-more" hidden>{esc(abstract[cut:])}</span></p>'
                     '<button type="button" class="btn link" id="abs-toggle" aria-expanded="false" aria-controls="abs-more" '
                     'style="min-height:32px;padding:0;align-self:flex-start">Show all of the text</button>')
    else:
        text_html = f'<p>{esc(abstract)}</p>' if abstract else ""
    src = run.get("item") or {}
    origin = (f'<a href="{esc(src["item_page"])}" target="_blank" rel="noopener">Open in DRUM ↗</a>'
              + (" (edited here)" if src.get("edited") else "")) if src.get("kind") == "drum" else ""
    mstat = ""
    for k in models:
        r = (it or {}).get("res", {}).get(k)
        text, bad = _status_line(r, (run["models"][k] or {}).get("status"))
        mstat += (f'<div class="mstat"><span class="dot" style="background:{colors[k]};margin-top:5px" aria-hidden="true"></span>'
                  f'<span style="flex:1">{esc(names[k])}</span>'
                  f'<span style="color:var(--{"bad" if bad else "ok"});text-align:right">{esc(text)}</span></div>')
    aside = f"""<aside class="card">
<div class="row" style="justify-content:space-between"><h2>What was searched</h2><a href="/?from={quote(run_dir.name)}">Edit and rerun</a></div>
<div class="it">{esc(item.get("title") or "(no title)")}</div>
{text_html}
{('<div class="chips">' + "".join(f"<span>{esc(s)}</span>" for s in item.get("subjects", [])) + '</div>') if item.get("subjects") else ''}
{f'<p class="hint">{origin}</p>' if origin else ''}
<div class="hint sep">Searched on <strong style="color:var(--ink);font-weight:600">{esc(searched_txt)}</strong>. {run.get("candidates", 0)} candidate headings went to the model{"s" if len(models) != 1 else ""}.</div>
<div class="sep" style="display:flex;flex-direction:column;gap:6px"><div class="lbl" style="font-size:13px">{"Thorough" if len(models) > 1 else "Quick"} · {len(models)} model{"s" if len(models) != 1 else ""}</div>{mstat}</div>
<a class="btn" href="/?new=1" style="align-self:flex-start">Describe another item</a>
</aside>"""

    # -- headings ----------------------------------------------------------
    cands = (it or {}).get("cands", [])
    res = (it or {}).get("res", {})
    judged = [k for k in models if (res.get(k) or {}).get("s") in ("ok", "empty")]
    kept_by = {c["l"]: [k for k in models if c["l"] in (res.get(k) or {}).get("inc", [])] for c in cands}
    kept = [c for c in cands if kept_by[c["l"]]]
    sug_labels = (it or {}).get("sug")
    sug = [c for c in kept if c["l"] in sug_labels] if sug_labels is not None else kept
    aside_rows = [c for c in kept if c not in sug]
    rest = [c for c in cands if not kept_by[c["l"]]]
    multi = len(models) > 1

    def row(c: dict, checked: bool, compact: bool = False) -> str:
        fst = _fst(c)
        tag = TAG.get(c.get("f") or "topical", "")
        whys = "".join(
            f'<span class="why">{f"""<span class="dot" style="background:{colors[k]}" title="{esc(names[k])}"></span>""" if multi else ""}'
            f'{esc(res[k]["why"].get(c["l"], ""))}</span>'
            for k in kept_by.get(c["l"], []) if res[k].get("why", {}).get(c["l"]))
        src_ = c.get("src") or {}
        match = ("words + meaning" if "tfidf" in src_ and "dense" in src_ else
                 "meaning match" if "dense" in src_ else "")
        votes = ""
        if multi and kept_by.get(c["l"]):
            n = len(kept_by[c["l"]])
            dots = "".join(f'<span class="dot" style="background:{colors[k] if k in kept_by[c["l"]] else "var(--line)"}"></span>'
                           for k in models)
            votes = (f'<span class="votes"><span style="color:var(--{"ok" if n == len(judged) else "some"})">{n} of {len(judged)} models</span>'
                     f'<span style="display:flex;gap:3px" aria-hidden="true">{dots}</span></span>')
        data = f'data-label="{esc(c["l"])}" data-fst="{esc(fst or "")}" data-tag="{esc(tag)}"'
        return (f'<label class="h"><input type="checkbox" {data} {"checked" if checked else ""}>'
                f'<span class="body"><span class="lab">{esc(c["l"])}</span>'
                + (f'<a class="fst" href="{esc(c["u"])}" target="_blank" rel="noopener">{esc(fst)}</a>' if fst and c.get("u") else "")
                + (f'<span class="tag">{match}</span>' if match and not compact else "")
                + (whys if not compact else "") + f'</span>{"" if compact else votes}</label>')

    if sug:
        groups: dict[str, list[dict]] = {}
        for c in sug:
            groups.setdefault(c.get("f") or "topical", []).append(c)
        heads = "".join(
            f'<section class="card facet" aria-label="{esc(f.title())} headings"><h2 class="sec-h">{esc(f.title())} '
            f'<span>{TAG.get(f, "")}</span></h2>{"".join(row(c, True) for c in cs)}</section>'
            for f, cs in groups.items())
    else:
        heads = ""
    n = len(sug)
    if sug_labels is not None:
        lede = f"Kept by at least {VOTE_MIN_VOTES} of the {len(judged)} models. Uncheck any you don't want; the MARC lines below follow your choices."
    elif multi:
        lede = (f"Kept by any model. The vote needs {VOTE_MIN_MODELS} models to judge the item and "
                f"{len(judged)} did, so it was not applied.") + " Uncheck any you don't want."
    else:
        lede = "Uncheck any you don't want; the MARC lines below follow your choices."

    # null results stay distinct: judged none fit / no usable answer / nothing to judge
    null = ""
    if not sug:
        problems = [k for k in models if k not in judged and (res.get(k) or {}).get("s") != "no_candidates"]
        if not run.get("candidates", len(cands)):
            null = '<div class="card null">The search found no candidate headings for this text. Try adding a title, keywords or more description.</div>'
        elif judged and not problems:
            null = (f'<div class="card null">{"The models" if multi else "The model"} judged that none of the '
                    f'{len(cands)} candidate headings fit this item.</div>')
        elif kept and sug_labels is not None:
            null = f'<div class="card null">No heading reached {VOTE_MIN_VOTES} votes. The headings single models kept are under Set aside.</div>'
        else:
            null = ('<div class="null warn">No usable answer came back, so this item was not judged. '
                    'The reason is beside each model on the left.</div>')
    title_line = f'{n} suggested heading{"s" if n != 1 else ""}' if sug else "No suggestions"
    more = ""
    if aside_rows:
        more += (f'<details class="card more"><summary>Set aside: {len(aside_rows)} heading{"s" if len(aside_rows) != 1 else ""} '
                 f'too few models kept</summary>{"".join(row(c, False) for c in aside_rows)}</details>')
    if rest:
        more += (f'<details class="card more"><summary>{len(rest)} candidate{"s" if len(rest) != 1 else ""} no model kept</summary>'
                 f'<p class="hint">Listed for checking; tick one to add it to the MARC lines.</p>'
                 f'{"".join(row(c, False, compact=True) for c in rest)}</details>')
    marc = """<section class="card marc" aria-labelledby="marc-h">
<div class="row" style="justify-content:space-between"><h2 id="marc-h" style="margin:0;font-size:15px;font-weight:650">MARC lines for the checked headings</h2>
<div class="row"><button class="btn primary" type="button" id="copy-marc">Copy MARC</button><button class="btn" type="button" id="copy-labels">Copy headings only</button></div></div>
<pre id="marc" aria-live="polite"></pre>
<div class="hint">Built from each heading's label and FAST record number. Subdivisions after “--” are written as $x; period ($y) and place ($z) subdivisions are not yet distinguished, so check those against the FAST record. Nothing is sent to DRUM.</div>
</section>""" if cands else ""
    script = r"""<script>
const boxes = () => [...document.querySelectorAll('input[type=checkbox][data-label]')].filter(b => b.checked);
function line(b){ const p = b.dataset.label.split('--'); const tag = b.dataset.tag || '650';
  return `${tag} _7 $a ${p[0]}${p.slice(1).map(s => ' $x ' + s).join('')} $2 fast` + (b.dataset.fst ? ` $0 (OCoLC)${b.dataset.fst}` : ''); }
function draw(){ const seen = new Set(), ls = [];
  boxes().forEach(b => { if (!seen.has(b.dataset.label)) { seen.add(b.dataset.label); ls.push(b); } });
  const pre = document.getElementById('marc'); if (pre) pre.textContent = ls.map(line).join('\n') || '(no headings checked)';
  window._labels = ls.map(b => b.dataset.label); }
async function copy(t, btn){ try { await navigator.clipboard.writeText(t); } catch(e) {
  const ta = document.createElement('textarea'); ta.value = t; document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove(); }
  const o = btn.textContent; btn.textContent = 'Copied'; setTimeout(() => btn.textContent = o, 1200); }
document.addEventListener('change', e => { if (e.target.matches('input[data-label]')) draw(); });
const at = document.getElementById('abs-toggle');
if (at) at.onclick = () => { const open = at.getAttribute('aria-expanded') !== 'true';
  document.getElementById('abs-more').hidden = !open; document.getElementById('abs-ell').hidden = open;
  at.setAttribute('aria-expanded', String(open)); at.textContent = open ? 'Show less' : 'Show all of the text'; };
const cm = document.getElementById('copy-marc'); if (cm) cm.onclick = () => copy(document.getElementById('marc').textContent, cm);
const cl = document.getElementById('copy-labels'); if (cl) cl.onclick = () => copy(window._labels.join('\n'), cl);
draw();
</script>"""
    body = f"""<div class="wrap">{aside}
<main class="res"><div><h1>{esc(title_line)}</h1>{f'<p class="hint" style="font-size:15px;margin:0">{esc(lede)}</p>' if sug else ''}</div>
{heads}{null}{more}{marc}
<p class="hint">Run folder: <code>{esc(str(run_dir))}</code></p>
</main></div>{script}"""
    return page(item.get("title") or "Suggestions", "item", body, meta=_meta(app))


# ---------------------------------------------------------------------------
# Progress, collection
# ---------------------------------------------------------------------------

def job_page(app: App, job: Job) -> str:
    if job.state == "failed":
        body = (f'<main class="narrow"><h1>Something went wrong</h1><div class="msg err" role="alert">{esc(job.error or "")}</div>'
                f'<p>The full details are in the terminal window running <code>fastsub start</code>.</p>'
                f'<a class="btn" href="/">Back to the form</a></main>')
        return page("Error", "item", body, meta=_meta(app))
    tab = "collection" if job.heading.startswith("Running the collection") else "item"
    body = (f'<main class="narrow"><h1>{esc(job.heading)}</h1><p class="lede">{esc(job.title)}</p>'
            f'<div class="card progress" role="status"><span class="spin" aria-hidden="true"></span>'
            f'<span>{esc(job.message)}…</span></div>'
            f'<p class="hint" style="margin-top:14px">This page updates by itself.</p></main>')
    return page("Working", tab, body, meta=_meta(app), head='<meta http-equiv="refresh" content="2">')


def collection_page(app: App, *, link: str = "", found: dict | None = None, error: str = "") -> str:
    """The collection link form; after Find, the collection's name, whether its
    items are already downloaded, and the model choice; then earlier runs."""
    from .harvest import cached_harvest

    msg = f'<div class="msg err" role="alert">{esc(error)}</div>' if error else ""
    run_form = ""
    if found:
        prior = cached_harvest(app.ws.collection_dir(found["id"]))
        if prior:
            have = (f'{prior["items"]} item records were downloaded on {esc(prior["harvested_at"][:10])}; '
                    'they will be reused.')
            refresh = ('<label class="row" style="gap:8px;font-weight:400"><input type="checkbox" name="refresh" value="1"> '
                       'Download the item records again</label>')
        else:
            have, refresh = "The item records will be downloaded from DRUM first.", ""
        boxes = "".join(f'<label class="row" style="gap:8px;min-height:32px;font-weight:400"><input type="checkbox" name="models" '
                        f'value="{esc(k)}" checked> {esc(p.display)}</label>' for k, p in PROFILES.items())
        run_form = f"""<form class="main" method="post" action="/collection/run" style="border-top:1px dashed var(--line)">
  <input type="hidden" name="coll_id" value="{esc(found["id"])}">
  <div><div style="font-size:16px"><span style="color:var(--ok)">Found:</span> <strong>{esc(found.get("name") or found["id"])}</strong></div>
  <div class="hint">{have}</div></div>
  {refresh}
  <fieldset class="field"><legend>Models</legend><div class="row" style="gap:6px 18px">{boxes}</div>
  <span class="hint">With all {len(PROFILES)} models, a heading is suggested when {VOTE_MIN_VOTES} of {VOTE_MIN_MODELS} keep it. Each model works through every item in turn, so a large collection can take a while.</span></fieldset>
  <div class="row"><button class="btn primary" type="submit">Run collection</button></div>
</form>"""
    runs = collection_runs(app.ws)
    rows = "".join(
        f'<li><span class="t">{esc((r.get("collection") or {}).get("name") or p.name)}</span>'
        f'<span class="hint">{(r.get("harvest") or {}).get("items", "?")} items · {len(r.get("models") or {})} '
        f'model{"s" if len(r.get("models") or {}) != 1 else ""} · {esc((r.get("started_at") or "")[:10])}</span>'
        f'<a href="/runs/{quote(p.name)}/review.html">Open review page</a></li>' for p, r in runs)
    listing = (f'<section class="card" style="margin-top:24px" aria-labelledby="past"><h2 class="sec-h" id="past">Earlier runs</h2><ul class="list">{rows}</ul></section>'
               if rows else "")
    body = f"""<main class="narrow">
<h1>Run a whole collection</h1>
<p class="lede">Suggests headings for every item in a DRUM collection and opens a review page you can read item by item.</p>
{msg}
<div class="card">
<form class="fill" method="post" action="/collection/find">
  <div class="field"><label for="coll">DRUM collection link</label>
  <input id="coll" name="collection" type="url" value="{esc(link)}" placeholder="Paste the collection's address from DRUM, or its hdl.handle.net link" required></div>
  <button class="btn" type="submit">Find</button>
</form>
{run_form}
</div>
{listing}
</main>"""
    return page("Whole collection", "collection", body, meta=_meta(app))


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    app: App
    allowed_hosts: set[str]
    server_version = f"fastsub/{__version__}"

    def log_message(self, fmt: str, *args) -> None:
        pass

    # -- plumbing ---------------------------------------------------------
    def _send(self, code: int, body: str | bytes, ctype: str = "text/html; charset=utf-8") -> None:
        raw = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        # same-origin, not no-referrer: under no-referrer browsers send
        # "Origin: null" with form posts, which _form() refuses.
        self.send_header("Referrer-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(raw)

    def _redirect(self, where: str) -> None:
        self.send_response(303)
        self.send_header("Location", where)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _not_found(self) -> None:
        self._send(404, page("Not found", "", '<main class="narrow"><h1>Not found</h1><a href="/">Back to the form</a></main>'))

    def _host_ok(self) -> bool:
        if self.headers.get("Host", "") not in self.allowed_hosts:
            self._send(403, "Forbidden", "text/plain; charset=utf-8")
            return False
        return True

    def _run_dir(self, name: str) -> Path | None:
        runs = self.app.ws.runs_dir.resolve()
        p = (runs / unquote(name)).resolve()
        return p if p.parent == runs and (p / "RUN.json").exists() else None

    def _form(self) -> dict[str, str] | None:
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc not in self.allowed_hosts:
            self._send(403, "Forbidden", "text/plain; charset=utf-8")
            return None
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1_000_000:
            self._send(413, "Too large", "text/plain; charset=utf-8")
            return None
        raw = self.rfile.read(n).decode("utf-8", errors="replace")
        self.multi = parse_qs(raw, keep_blank_values=True)     # repeated fields (model checkboxes)
        return {k: v[0] for k, v in self.multi.items()}

    # -- routes -----------------------------------------------------------
    def do_GET(self) -> None:
        if not self._host_ok():
            return
        url = urlsplit(self.path)
        path, qs = url.path, parse_qs(url.query)
        app = self.app
        if path == "/":
            values = None
            if qs.get("from"):
                d = self._run_dir(qs["from"][0])
                values = values_from_run(d) if d else None
            return self._send(200, form_page(app, values, fresh="new" in qs))
        if path.startswith("/job/"):
            job = app.jobs.get(path[5:])
            if not job:
                return self._not_found()
            if job.state == "done":
                return self._redirect(job.done_url)
            return self._send(200, job_page(app, job))
        if path.startswith("/item/"):
            d = self._run_dir(path[6:])
            if not d:
                return self._not_found()
            return self._send(200, result_page(app, d))
        if path == "/collection":
            return self._send(200, collection_page(app))
        m = re.fullmatch(r"/runs/(.+)/review\.html", path)
        if m:
            d = self._run_dir(m.group(1))
            if not d:
                return self._not_found()
            review = d / "review.html"
            if not review.exists():
                try:
                    from .report_html import write_html
                    write_html(d)
                except Exception as exc:
                    return self._send(500, page("Error", "collection",
                                      f'<main class="narrow"><h1>The review page could not be built</h1><p>{esc(str(exc))}</p></main>'))
            # the file stays standalone; served here it gets a way back to the page
            back = ('<div style="padding:8px 16px;font:13px system-ui,sans-serif;background:#2b5c8a">'
                    '<a href="/collection" style="color:#fff">&larr; FAST Subject Assistant</a></div>')
            return self._send(200, review.read_text(encoding="utf-8").replace("<body>", "<body>" + back, 1))
        return self._not_found()

    def do_POST(self) -> None:
        if not self._host_ok():
            return
        f = self._form()
        if f is None:
            return
        app = self.app
        path = urlsplit(self.path).path
        if path == "/fill":
            return self._fill(f)
        if path == "/collection/find":
            return self._find_collection(f)
        if path == "/collection/run":
            coll = app.collections.get(f.get("coll_id", ""))
            if not coll:
                return self._send(200, collection_page(app, error="Paste the collection link and press Find first."))
            models = [k for k in PROFILES if k in self.multi.get("models", [])]
            if not models:
                return self._send(200, collection_page(app, found=coll, error="Choose at least one model."))
            job = app.submit_collection(coll, models, refresh=f.get("refresh") == "1")
            return self._redirect(f"/job/{job.id}")
        if path == "/suggest":
            values = {k: f.get(k, "") for k in ("title", "text", "keywords", "drum_id", "mode", "model")}
            if not (f.get("title", "").strip() or f.get("text", "").strip() or split_keywords(f.get("keywords", ""))):
                return self._send(200, form_page(app, values, error="Fill in at least one field: a title, some text, or keywords."))
            mode = f.get("mode", "quick")
            if mode == "thorough":
                models = list(PROFILES)
            else:
                key = f.get("model") or app.quick_model
                if key not in PROFILES:
                    return self._send(200, form_page(app, values, error="Choose one of the listed models."))
                app.quick_model = key
                models = [key]
            item, source = item_from_post(app, f)
            job = app.submit(item, models, source)
            return self._redirect(f"/job/{job.id}")
        return self._not_found()

    def _find_collection(self, f: dict[str, str]) -> None:
        import requests
        from .harvest import CollectionRefError, resolve_collection

        app = self.app
        link = f.get("collection", "").strip()
        try:
            coll = resolve_collection(link)
        except CollectionRefError as exc:
            return self._send(200, collection_page(app, link=link, error=str(exc)))
        except requests.RequestException as exc:
            return self._send(200, collection_page(app, link=link,
                                                   error=f"Couldn't reach DRUM ({exc}). Check the internet connection."))
        app.collections[coll["id"]] = coll
        return self._send(200, collection_page(app, link=link, found=coll))

    def _fill(self, f: dict[str, str]) -> None:
        import requests
        from .harvest import CollectionRefError, resolve_item

        app = self.app
        link = f.get("drum_link", "").strip()
        try:
            obj = resolve_item(link)
        except CollectionRefError as exc:
            return self._send(200, form_page(app, {"drum_link": link}, error=str(exc)))
        except requests.RequestException as exc:
            return self._send(200, form_page(app, {"drum_link": link},
                                             error=f"Couldn't reach DRUM ({exc}). Check the internet connection."))
        item = item_from_json(obj)
        app.drum_items[item["uuid"]] = item
        values = {"title": item["title"] or "", "text": item["abstract"] or "",
                  "keywords": "; ".join(item["subjects"]), "drum_id": item["uuid"], "drum_link": link}
        note = "Filled in from DRUM. Edit anything before searching."
        if not item["abstract"]:
            note += " The item has no abstract, so the search will use its title and keywords unless you add a description."
        return self._send(200, form_page(app, values, notice=note))


def make_server(app: App, port: int = 0) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    real = server.server_address[1]
    handler = type("BoundHandler", (Handler,), {
        "app": app, "allowed_hosts": {f"127.0.0.1:{real}", f"localhost:{real}"}})
    server.RequestHandlerClass = handler
    return server


def serve(app: App, port: int = 0, open_browser: bool = True) -> None:
    server = make_server(app, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    app.start_worker()
    print(f"The FAST Subject Assistant is open at {url}")
    print("Leave this window open while you use it. Press Ctrl+C here to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        server.server_close()
        app.stop_worker()
        print("Stopped. Any model that was running has been shut down.")
