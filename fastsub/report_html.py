"""Phase 5 -- review page for a comparison run.

Reads what a `fastsub compare` run leaves in its run folder and writes one
self-contained page, review.html, that a cataloger can read item by item:

    <run>/RUN.json                       provenance, per-model status
    <run>/<profile>/runlog.jsonl         status, included labels, raw completion
    <run>/<profile>/candidate_sets.jsonl the candidate list every model saw
    <home>/collections/<id>/items/*.json harvested DRUM records (abstract,
                                         existing subjects, query tier)

Per item the page shows the abstract and existing subject terms, then the
candidate headings with which models kept each one and the rationale the
model gave (parsed out of the escaped `raw` string in the run log), with the
FAST record linked. The items where models differ, or where a model's
answer was rejected, are one click away. Selected headings can be copied as
MARC 650 lines.

The page needs no network access and no other file: data is embedded.
Called from prune_compare.write_report, so `compare` and `report` both
regenerate it; also runnable alone:

    python -m fastsub.report_html "<run folder>"

Version 1.1. Reads the run-log format of fastsub 0.2.0 (item_title present;
older logs fall back to the harvested record for the title). 1.1 (fastsub
0.5.0): the text tier comes from the run log's query_source; logs without it
are resolved by the pre-0.5.0 collection-description rule. Each item carries
`sug`, the vote rule's result (prune_compare.suggested; null when fewer than
VOTE_MIN_MODELS models judged it): the page lists suggested headings first,
then set-aside ones, and the MARC lines default to the suggested set.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

from .constants import VOTE_MIN_MODELS, VOTE_MIN_VOTES
from .prune_compare import ITEM_PAGE, _JUDGED, load_run_dir, suggested

VERSION = "1.1"
PAGE_NAME = "review.html"
RAW_CAP = 4000   # characters of a rejected/errored raw completion kept in the page


# ---------------------------------------------------------------------------
# Reading the run folder
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue   # a line cut off by Ctrl-C
    return out


def _display_names() -> dict[str, str]:
    try:
        from .providers import PROFILES
        return {k: p.display for k, p in PROFILES.items()}
    except Exception:
        return {}


def _harvest_dir(run_dir: Path, run: dict, items_dir: Path | None) -> Path | None:
    """<home>/runs/<run>/ -> <home>/collections/<collection id>/ (workspace.py layout)."""
    if items_dir:
        return Path(items_dir)
    if (run_dir / "items").is_dir():      # single-item run (0.7.0): the item is in the run folder
        return run_dir
    cid = (run.get("collection") or {}).get("id")
    if not cid:
        return None
    d = run_dir.resolve().parent.parent / "collections" / cid
    return d if (d / "items").is_dir() else None


def _harvested(coll_dir: Path | None, ids: list[str], legacy: bool = False) -> dict[str, dict]:
    """item_id -> {title, abstract, subjects, query_source}, resolved the same
    way the run resolved them, so the tier shown is the tier that was
    queried. Any failure leaves the page without that context rather than
    failing the report.

    legacy: the run predates v0.5.0 (its log records no query_source).
    Those runs substituted the collection description for items with no
    text of their own; the page shows that description and labels the item
    collection_description, or title_subjects when the collection had no
    description and nothing was substituted (0.4.0 mislabeled that case)."""
    if not coll_dir:
        return {}
    try:
        from .drum import load_drum_item
        coll = (_read_json(coll_dir / "collection.json") or {}) if legacy else {}
    except Exception:
        return {}
    out: dict[str, dict] = {}
    for iid in ids:
        p = coll_dir / "items" / f"{iid}.json"
        if not p.exists():
            continue
        try:
            it = load_drum_item(p)
        except Exception:
            continue
        if legacy and it.get("query_source") == "title_subjects" and coll.get("description"):
            it = {**it, "abstract": coll["description"], "query_source": "collection_description"}
        out[iid] = {"title": it.get("title"), "abstract": it.get("abstract"),
                    "subjects": it.get("subjects") or [], "qsrc": it.get("query_source")}
    return out


# ---------------------------------------------------------------------------
# Payload
# ---------------------------------------------------------------------------

def _category(res: dict[str, dict]) -> str:
    """problem: a model's answer was rejected or the server failed.
    split: models judged the item and chose different sets.
    none: every judging model found that nothing fit.
    agree: judged, identical sets, at least one heading."""
    if any(r["s"] in ("rejected", "error") for r in res.values()):
        return "problem"
    judged = [r for r in res.values() if r["s"] in _JUDGED]
    if not judged:
        return "problem" if res else "none"
    sets = {frozenset(r["inc"]) for r in judged}
    if len(sets) > 1:
        return "split"
    return "agree" if judged[0]["inc"] else "none"


def build_payload(run_dir: str | Path, title: str = "", items_dir: str | Path | None = None) -> dict:
    run_dir = Path(run_dir)
    logs = load_run_dir(run_dir)
    if not logs:
        raise FileNotFoundError(f"no run logs in {run_dir}")
    run = _read_json(run_dir / "RUN.json") or {}
    names = _display_names()

    # The candidate list is written once per model from the same retrieval;
    # the first copy is shown, and a differing digest is flagged per item.
    cands: dict[str, list[dict]] = {}
    order: list[str] = []
    for p in sorted(run_dir.glob("*/candidate_sets.jsonl")):
        for rec in _read_jsonl(p):
            if rec["item_id"] not in cands:
                cands[rec["item_id"]] = rec.get("candidates", [])
                order.append(rec["item_id"])
    by_model = {m: {r["item_id"]: r for r in recs} for m, recs in logs.items()}
    for recs in by_model.values():
        for iid in recs:
            if iid not in cands:
                cands[iid] = []
                order.append(iid)

    legacy = not any("query_source" in r for recs in logs.values() for r in recs)
    harvested = _harvested(_harvest_dir(run_dir, run, items_dir), order, legacy)
    run_models = run.get("models") or {}

    items = []
    for iid in order:
        res: dict[str, dict] = {}
        title_seen = None
        digests = set()
        for m in logs:
            r = by_model[m].get(iid)
            if not r:
                continue
            title_seen = title_seen or r.get("item_title")
            digests.add(r.get("candidate_digest"))
            why: dict[str, str] = {}
            if r["status"] == "ok" and r.get("raw"):
                try:
                    why = {e["label"]: e["rationale"] for e in json.loads(r["raw"])}
                except (ValueError, KeyError, TypeError):
                    why = {}
            entry = {"s": r["status"], "inc": r.get("included", []), "why": why,
                     "lat": (r.get("stats") or {}).get("latency_s")}
            if r["status"] in ("rejected", "error"):
                entry["raw"] = (r.get("raw") or "")[:RAW_CAP]
                entry["err"] = r.get("error")
            res[m] = entry

        rows = [{
            "l": c["label"], "u": c.get("uri", ""), "f": c.get("facet", ""),
            "lex": c.get("lexical_score"), "use": c.get("usage_wc"), "fin": c.get("final_score"),
            "br": [b.get("label") for b in c.get("broader", []) if isinstance(b, dict) and b.get("label")],
            "id": c.get("fast_id", ""),
            "src": c.get("sources") or {},
        } for c in cands[iid]]
        known = {r["l"] for r in rows}
        for r in res.values():   # a kept label missing from the list is shown, not dropped
            for lab in r["inc"]:
                if lab not in known:
                    rows.append({"l": lab, "u": "", "f": "", "lex": None, "use": None,
                                 "fin": None, "br": [], "id": "", "src": {}, "x": 1})
                    known.add(lab)

        h = harvested.get(iid, {})
        logged = next((by_model[m][iid]["query_source"] for m in logs
                       if iid in by_model[m] and "query_source" in by_model[m][iid]), None)
        items.append({
            "id": iid,
            "title": title_seen or h.get("title") or "(untitled)",
            "link": ITEM_PAGE.format(uuid=iid),
            "abstract": h.get("abstract"),
            "subjects": h.get("subjects", []),
            "qsrc": logged or h.get("qsrc"),
            "mismatch": len(digests) > 1,
            "cat": _category(res),
            "sug": suggested([by_model[m].get(iid) for m in logs]),
            "cands": rows,
            "res": res,
        })
    items.sort(key=lambda i: i["title"].lower())

    summary = run_dir / "summary.md"
    return {
        "meta": {
            "title": title or (run.get("collection") or {}).get("name") or run_dir.name,
            "run": run_dir.name,
            "started": run.get("started_at"),
            "finished": run.get("finished_at"),
            "version": run.get("fastsub_version"),
            "fast": run.get("fast_vocabulary") or {},
            "harvest": run.get("harvest") or {},
            "constrained": run.get("constrained_output"),
            "overrides": run.get("sampling_overrides") or {},
            "runmodels": {k: {"status": v.get("status"), "gguf": v.get("gguf"),
                              "sampling": v.get("sampling")} for k, v in run_models.items()},
            "generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "tool": f"report_html {VERSION}",
            "context": bool(harvested),
            "vote": {"min_models": VOTE_MIN_MODELS, "min_votes": VOTE_MIN_VOTES},
        },
        "models": [{"key": m, "name": names.get(m, m)} for m in logs],
        "summary": summary.read_text(encoding="utf-8") if summary.exists() else "",
        "items": items,
    }


def write_html(run_dir: str | Path, title: str = "", items_dir: str | Path | None = None) -> Path:
    payload = build_payload(run_dir, title, items_dir)
    blob = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/").replace("<!--", "<\\!--")
    out = Path(run_dir) / PAGE_NAME
    out.write_text(TEMPLATE.replace("__DATA__", blob), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FAST Subject Review</title>
<style>
:root{--bg:#f6f5f2;--panel:#fff;--ink:#1d1d1b;--mute:#6b6a65;--line:#e2e0d9;--accent:#2b5c8a;
--all:#2f7d4f;--allbg:#e6f3ea;--some:#b26a00;--somebg:#fbeed6;--bad:#a8433a;--badbg:#f8e8e6;--bar:#7aa3c8;
--m0:#2b6cb0;--m1:#c0621a;--m2:#1b8a7a;--m3:#7b4bb3}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--panel:#1f1f1d;--ink:#e8e6df;--mute:#9b988f;--line:#33322e;--accent:#8ab6e0;
--all:#6fcf97;--allbg:#1d2e24;--some:#e0a44a;--somebg:#33291a;--bad:#e58a80;--badbg:#33201e;--bar:#4c6f8f;
--m0:#6aa9e6;--m1:#e69a5c;--m2:#5cc7b5;--m3:#b795e6}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
header{position:sticky;top:0;z-index:5;background:var(--panel);border-bottom:1px solid var(--line);padding:9px 16px;display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center}
header h1{font-size:15px;margin:0;font-weight:650}
header .sub{color:var(--mute);font-size:12.5px}
input[type=search],select{font:inherit;padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
input[type=search]{width:220px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}
.seg button{font:inherit;border:0;background:var(--bg);color:var(--ink);padding:5px 10px;cursor:pointer;border-right:1px solid var(--line)}
.seg button:last-child{border-right:0}.seg button.on{background:var(--accent);color:var(--panel)}
label.tg{display:inline-flex;gap:5px;align-items:center;cursor:pointer;color:var(--mute)}
.wrap{display:grid;grid-template-columns:330px 1fr;min-height:calc(100vh - 50px)}
nav{border-right:1px solid var(--line);background:var(--panel);overflow:auto;max-height:calc(100vh - 50px);position:sticky;top:50px;align-self:start}
nav .filters{padding:8px 10px;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:5px}
.chip{border:1px solid var(--line);border-radius:99px;padding:1px 9px;font-size:12px;background:var(--bg);cursor:pointer;color:var(--ink)}
.chip.on{background:var(--accent);color:var(--panel);border-color:var(--accent)}
nav button.it{display:block;width:100%;text-align:left;border:0;border-bottom:1px solid var(--line);background:none;color:var(--ink);font:inherit;padding:8px 14px;cursor:pointer}
nav button.it:hover,nav button.it.on{background:var(--bg)}nav button.it.on{box-shadow:inset 3px 0 var(--accent)}
nav .t{display:block;font-weight:550;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
nav .s{display:flex;gap:10px;align-items:center;color:var(--mute);font-size:12px;margin-top:1px}
.dot{display:inline-flex;align-items:center;gap:3px}.dot i{width:8px;height:8px;border-radius:50%;display:inline-block}
.tag{font-size:11px;font-weight:600;border-radius:4px;padding:0 5px}
.tag.split{background:var(--somebg);color:var(--some)}.tag.problem{background:var(--badbg);color:var(--bad)}
main{padding:18px 24px 60px;max-width:1040px}
.ih h2{margin:0 0 3px;font-size:20px;line-height:1.25}.ih .id{color:var(--mute);font-size:12.5px}
.qs{font-size:11.5px;border:1px solid var(--line);border-radius:4px;padding:0 6px;margin-left:6px}
.qs.warn{border-color:var(--some);color:var(--some)}
details.ctx{margin:12px 0;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 12px}
details.ctx summary{cursor:pointer;font-weight:600;font-size:13px}
details.ctx p{margin:8px 0 4px;max-width:78ch}
.subs{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px}.subs span{background:var(--bg);border:1px solid var(--line);border-radius:4px;padding:0 6px;font-size:12.5px}
.mstat{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}
.mp{display:inline-block;color:#fff;border-radius:4px;padding:0 6px;font-size:11.5px;font-weight:600;white-space:nowrap}
.m0{background:var(--m0)}.m1{background:var(--m1)}.m2{background:var(--m2)}.m3{background:var(--m3)}
@media (prefers-color-scheme:dark){.mp{color:#111}}
.ms{border:1px solid var(--line);background:var(--panel);border-radius:6px;padding:3px 8px;font-size:12.5px}
.ms.bad{border-color:var(--bad);background:var(--badbg)}
.ms pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.5 ui-monospace,Consolas,monospace;margin:6px 0 2px;max-height:240px;overflow:auto}
.warn-b{background:var(--somebg);color:var(--some);border-radius:6px;padding:6px 10px;margin:10px 0;font-size:13px}
ul.cands{list-style:none;margin:14px 0 0;padding:0;background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:hidden}
.cand{display:grid;grid-template-columns:1fr 92px;gap:12px;padding:9px 12px;border-bottom:1px solid var(--line);border-left:4px solid transparent}
.cand:last-child{border-bottom:0}
.cand.all{border-left-color:var(--all)}.cand.some{border-left-color:var(--some)}.cand.solo{border-left-color:var(--accent)}
.cand.un{opacity:.6;padding:5px 12px}
.cand.aside{opacity:.8}
.lbl{font-weight:600;font-size:15px}.cand.un .lbl{font-weight:450;font-size:14px}
.kept{display:inline-flex;gap:4px;margin-left:8px;vertical-align:1px}
.br{color:var(--mute);font-size:12.5px;margin-top:1px}
.why{margin-top:4px;max-width:80ch}.why .mp{margin-right:6px}
.score{text-align:right;font-variant-numeric:tabular-nums}
.bar{height:5px;background:var(--line);border-radius:3px;margin:5px 0 0}.bar i{display:block;height:100%;background:var(--bar);border-radius:3px}
.sep{padding:6px 12px;background:var(--bg);color:var(--mute);font-size:12px;border-bottom:1px solid var(--line)}
.marc{margin-top:22px;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 14px}
.marc summary{cursor:pointer;font-weight:600}
.marc pre{margin:10px 0 6px;font:12.5px/1.6 ui-monospace,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
.marc button{font:inherit;padding:4px 10px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);cursor:pointer}
.note{color:var(--mute);font-size:12px;margin-top:6px}
.empty{color:var(--mute);padding:30px 0}
.sumv{padding:18px 24px 60px;max-width:1040px}
.sumv table{border-collapse:collapse;margin:10px 0 18px;background:var(--panel);font-size:13px}
.sumv th,.sumv td{border:1px solid var(--line);padding:4px 9px;text-align:left}.sumv table.num th,.sumv table.num td{text-align:right}.sumv table.num th:first-child,.sumv table.num td:first-child{text-align:left}
.sumv blockquote{margin:6px 0;padding:6px 10px;background:var(--somebg);color:var(--some);border-radius:6px}
.sumv p{max-width:80ch}
footer{color:var(--mute);font-size:12px;padding:14px 24px;border-top:1px solid var(--line)}
@media (max-width:780px){.wrap{grid-template-columns:1fr}nav{position:static;max-height:240px;border-right:0;border-bottom:1px solid var(--line)}.cand{grid-template-columns:1fr}.score{text-align:left}}
</style>
</head>
<body>
<header>
  <h1>FAST Subject Review</h1><span class="sub" id="sub"></span>
  <span class="seg" id="views"></span>
  <input type="search" id="q" placeholder="Search titles and headings…">
  <label class="tg"><input type="checkbox" id="unsel"> show unselected candidates</label>
  <span class="sub">j / k: next / previous item</span>
</header>
<div id="body"></div>
<footer id="foot"></footer>
<script type="application/json" id="data">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const M = D.models, ITEMS = D.items, MI = Object.fromEntries(M.map((m,i)=>[m.key,i%4]));
const JUDGED = ['ok','empty'];
const TAG = {topical:'650',geographic:'651',personal:'600',corporate:'610',event:'611',chronological:'648',form:'655',title:'630'};
const FREE = new Set(['600','610','611','630']);
const QS = {item_abstract:['Abstract',0],item_description:['Description',0],title_subjects:['Title and keywords only',1],entered_text:['Entered text',0],collection_description:['Collection text (fallback)',1]};
const S = {sel:null, cat:'all', q:'', unsel:false, view:'items', scope:'sug'};
const V = D.meta.vote || {min_models:3, min_votes:2};
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = v => v == null ? '–' : (Number.isInteger(v) ? v.toLocaleString() : v.toFixed(2));
const pill = k => `<span class="mp m${MI[k]}">${esc(M.find(m=>m.key===k).name)}</span>`;
const judged = it => M.filter(m => JUDGED.includes(it.res[m.key]?.s));
const keptBy = (it,l) => M.filter(m => (it.res[m.key]?.inc||[]).includes(l));
const multi = M.length > 1;
ITEMS.forEach(it => it._s = [it.title, it.id, ...it.cands.filter(c=>keptBy(it,c.l).length).map(c=>c.l)].join(' ').toLowerCase());

const CATLABEL = multi ? {split:'Models differ', problem:'Problems', none:'Nothing fit', agree:'Agreed'}
                       : {problem:'Problems', none:'Nothing fit', agree:'Has selections'};
function visible(){
  const q = S.q.trim().toLowerCase();
  return ITEMS.filter(it => (S.cat==='all' || it.cat===S.cat) && (!q || it._s.includes(q)));
}
function renderTop(){
  $('sub').textContent = `${D.meta.title} · ${ITEMS.length} items · ${M.length} model${M.length>1?'s':''}`;
  const v = [['items','Items']]; if (D.summary) v.push(['summary','Summary & run details']);
  $('views').innerHTML = v.map(([k,l]) => `<button data-k="${k}" class="${S.view===k?'on':''}">${l}</button>`).join('');
  $('views').querySelectorAll('button').forEach(b => b.onclick = () => { S.view=b.dataset.k; draw(); });
}
function renderNav(){
  const counts = {all: ITEMS.length};
  ITEMS.forEach(it => counts[it.cat] = (counts[it.cat]||0)+1);
  const order = ['all', ...Object.keys(CATLABEL)].filter(k => k==='all' || counts[k]);
  const vis = visible();
  $('nav').innerHTML = `<div class="filters">${order.map(k =>
      `<span class="chip ${S.cat===k?'on':''}" data-c="${k}">${k==='all'?'All':CATLABEL[k]} ${counts[k]}</span>`).join('')}</div>` +
    (vis.length ? vis.map(it => {
      const dots = M.map(m => { const r = it.res[m.key];
        const n = !r ? '·' : JUDGED.includes(r.s) ? r.inc.length : '!';
        return `<span class="dot" title="${esc(m.name)}: ${r?r.s:'not run'}"><i class="m${MI[m.key]}"></i>${n}</span>`; }).join('');
      const tag = it.cat==='split' ? '<span class="tag split">differ</span>' : it.cat==='problem' ? '<span class="tag problem">problem</span>' : '';
      return `<button class="it ${it.id===S.sel?'on':''}" data-i="${esc(it.id)}"><span class="t">${esc(it.title)}</span><span class="s">${dots}${tag}</span></button>`;
    }).join('') : '<div class="empty" style="padding:14px">No matching items.</div>');
  $('nav').querySelectorAll('.chip').forEach(c => c.onclick = () => { S.cat = c.dataset.c; const v = visible(); if (v.length && !v.some(i=>i.id===S.sel)) S.sel = v[0].id; renderNav(); renderMain(); });
  $('nav').querySelectorAll('button.it').forEach(b => b.onclick = () => select(b.dataset.i));
}
function fst(c){
  if (c.id && /^fst\d+$/.test(c.id)) return c.id;
  const m = String(c.u||'').match(/(\d+)\s*$/);
  return m ? 'fst' + m[1].padStart(8,'0') : null;
}
function marc(it){
  const j = judged(it);
  const keep = c => { const k = keptBy(it,c.l);
    if (S.scope==='sug') return it.sug ? it.sug.includes(c.l) : k.length>0;
    if (S.scope==='any') return k.length>0;
    if (S.scope==='all') return k.length>0 && k.length===j.length;
    return k.some(m=>m.key===S.scope); };
  const rows = it.cands.filter(keep), lines = []; let skipped = 0;
  rows.forEach(c => {
    const tag = TAG[(c.f||'topical').toLowerCase()] || null;
    if (!tag) { skipped++; return; }
    const [a, ...x] = c.l.split('--');
    const n = fst(c);
    lines.push(`${tag} ${FREE.has(tag)?'_':'#'}7 $a ${a}` + x.map(s=>` $x ${s}`).join('') + ' $2 fast' + (n ? ` $0 (OCoLC)${n}` : ''));
  });
  return {lines, skipped, n: rows.length};
}
function candRow(c, it){
  const k = keptBy(it, c.l), j = judged(it);
  const cls = (!k.length ? 'un' : j.length>1 ? (k.length===j.length?'all':'some') : 'solo') + (it.sug && k.length && !it.sug.includes(c.l) ? ' aside' : '');
  const lab = /^https?:\/\//i.test(c.u||'') ? `<a href="${esc(c.u)}" target="_blank" rel="noopener">${esc(c.l)}</a>` : esc(c.l);
  const w = c.fin==null ? 0 : Math.min(100, c.fin / (it._max||1) * 100);
  const why = k.map(m => `<div class="why">${pill(m.key)} ${esc(it.res[m.key].why[c.l] || '')}</div>`).join('');
  const s = c.src || {}, cue = s.dense ? (s.tfidf ? 'words + meaning' : 'meaning match') : '';
  const ranks = [s.tfidf ? `word search #${s.tfidf}` : '', s.dense ? `meaning search #${s.dense}` : ''].filter(Boolean).join(' · ');
  return `<li class="cand ${cls}"><div><span class="lbl">${lab}</span>${multi && k.length ? `<span class="kept">${k.map(m=>pill(m.key)).join('')}</span>` : ''}
    ${cue ? `<span class="qs" title="${esc(ranks)}">${cue}</span>` : ''}${c.x ? '<span class="qs warn">not in candidate list</span>' : ''}
    ${c.br.length && k.length ? `<div class="br">Broader: ${esc(c.br.join('; '))}</div>` : ''}${why}</div>
    <div class="score" title="lexical ${fmt(c.lex)} · WC usage ${fmt(c.use)} · final ${fmt(c.fin)}${ranks ? ' · ' + esc(ranks) : ''}"><b>${fmt(c.fin)}</b><div class="bar"><i style="width:${w}%"></i></div></div></li>`;
}
function renderMain(){
  const it = ITEMS.find(i => i.id === S.sel);
  if (!it) { $('main').innerHTML = '<div class="empty">No item selected.</div>'; return; }
  it._max = Math.max(...it.cands.map(c => c.fin||0), 0.0001);
  const qs = it.qsrc && QS[it.qsrc] ? `<span class="qs ${QS[it.qsrc][1]?'warn':''}" title="Text the search used: ${esc(it.qsrc)}">${QS[it.qsrc][0]}</span>` : '';
  let h = `<div class="ih"><h2>${esc(it.title)}</h2><div class="id"><a href="${esc(it.link)}" target="_blank" rel="noopener">Open in DRUM ↗</a> · ${esc(it.id)}${qs}</div></div>`;
  if (it.abstract || it.subjects.length)
    h += `<details class="ctx" open><summary>Abstract and existing subject terms</summary>${it.abstract ? `<p>${esc(it.abstract)}</p>` : '<p class="note">No abstract or description on the item; the search and the models used the title and keywords only.</p>'}
      ${it.subjects.length ? `<div class="subs">${it.subjects.map(s=>`<span>${esc(s)}</span>`).join('')}</div>` : ''}</details>`;
  if (it.mismatch) h += '<div class="warn-b">The models were shown different candidate lists for this item, so their choices are not directly comparable.</div>';
  h += '<div class="mstat">' + M.map(m => {
    const r = it.res[m.key];
    if (!r) return `<span class="ms">${pill(m.key)} not run</span>`;
    const bad = !JUDGED.includes(r.s);
    const txt = r.s==='ok' ? `${r.inc.length} kept` : r.s==='empty' ? 'judged: none fit' : r.s==='rejected' ? `answer rejected (${esc(r.err || 'failed the word-for-word check')}; nothing kept)` : r.s==='error' ? 'server error; not judged' : r.s;
    const lat = r.lat!=null ? ` · ${r.lat}s` : '';
    const raw = bad && (r.raw || r.err) ? `<details><summary class="note">show what the model returned</summary><pre>${esc(r.err && r.s==='error' ? r.err + '\n\n' : '')}${esc(r.raw||'')}</pre></details>` : '';
    return `<span class="ms ${bad?'bad':''}">${pill(m.key)} ${txt}${lat}${raw}</span>`;
  }).join('') + '</div>';
  const kept = it.cands.filter(c => keptBy(it,c.l).length), rest = it.cands.filter(c => !keptBy(it,c.l).length);
  const sug = it.sug ? kept.filter(c => it.sug.includes(c.l)) : kept, aside = it.sug ? kept.filter(c => !it.sug.includes(c.l)) : [];
  h += '<ul class="cands">' + (it.sug ? `<li class="sep">Suggested: kept by at least ${V.min_votes} of the ${judged(it).length} models that judged this item</li>` : '')
     + (sug.length ? sug.map(c => candRow(c,it)).join('') : `<li class="sep">${kept.length ? 'No heading has enough votes.' : 'No model selected a heading for this item.'}</li>`);
  if (aside.length) h += `<li class="sep">Set aside: ${aside.length} heading${aside.length>1?'s':''} kept by only one model</li>` + aside.map(c => candRow(c,it)).join('');
  if (rest.length) h += S.unsel ? `<li class="sep">${rest.length} candidate${rest.length>1?'s':''} not selected by any model</li>` + rest.map(c => candRow(c,it)).join('')
                                : `<li class="sep">${rest.length} candidate${rest.length>1?'s':''} not selected by any model (tick “show unselected candidates” above to list them)</li>`;
  h += '</ul>';
  const mc = marc(it);
  const scopes = (it.sug ? [['sug',`suggested (${V.min_votes}+ votes)`], ['any','selected by any model']] : [['sug','selected by any model']])
    .concat(multi ? [['all','selected by every model that judged']] : [], multi ? M.map(m=>[m.key, 'selected by '+m.name]) : []);
  if (!scopes.some(s=>s[0]===S.scope)) S.scope = 'sug';
  h += `<details class="marc" ${S.marcOpen?'open':''}><summary>MARC 650 lines (${mc.lines.length})</summary>
    ${scopes.length>1 ? `<div style="margin-top:8px"><select id="scope">${scopes.map(([k,l])=>`<option value="${esc(k)}" ${S.scope===k?'selected':''}>${esc(l)}</option>`).join('')}</select></div>` : ''}
    <pre>${esc(mc.lines.join('\n')) || '(none)'}</pre><button id="copy">Copy</button>
    <div class="note">Built from each heading's label and FAST record number. Subdivisions after “--” are written as $x; period ($y) and place ($z) subdivisions are not distinguished. Check against the FAST record before loading.${mc.skipped ? ` ${mc.skipped} heading(s) of an unrecognized facet omitted.` : ''}</div></details>`;
  $('main').innerHTML = h;
  const sc = $('scope'); if (sc) sc.onchange = () => { S.scope = sc.value; S.marcOpen = true; renderMain(); };
  const md = document.querySelector('details.marc'); if (md) md.ontoggle = () => S.marcOpen = md.open;
  const cb = $('copy'); if (cb) cb.onclick = async () => {
    const t = mc.lines.join('\n');
    try { await navigator.clipboard.writeText(t); } catch(e){ const ta = document.createElement('textarea'); ta.value = t; document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove(); }
    cb.textContent = 'Copied'; setTimeout(() => cb.textContent = 'Copy', 1200);
  };
}
const inl = s => esc(s).replace(/\*\*(.+?)\*\*/g,'<b>$1</b>').replace(/\*(.+?)\*/g,'<i>$1</i>');
function md(t){
  const L = t.split('\n'); let out = '', i = 0;
  while (i < L.length) {
    const s = L[i];
    if (/^\|/.test(s)) {
      const rows = []; while (i < L.length && /^\|/.test(L[i])) rows.push(L[i++]);
      const cells = r => r.replace(/^\||\|\s*$/g,'').split('|').map(x => x.trim());
      out += '<table class="num"><thead><tr>' + cells(rows[0]).map(x=>`<th>${inl(x)}</th>`).join('') + '</tr></thead><tbody>' +
             rows.slice(2).map(r => '<tr>' + cells(r).map(x=>`<td>${inl(x)}</td>`).join('') + '</tr>').join('') + '</tbody></table>';
    } else if (/^#+\s/.test(s)) { out += `<h2>${inl(s.replace(/^#+\s/,''))}</h2>`; i++; }
    else if (/^>/.test(s)) { out += `<blockquote>${inl(s.replace(/^>\s?/,''))}</blockquote>`; i++; }
    else if (!s.trim()) i++;
    else { const p = []; while (i < L.length && L[i].trim() && !/^[|>#]/.test(L[i])) p.push(L[i++]); if (!p.length) p.push(L[i++]); out += `<p>${inl(p.join(' '))}</p>`; }
  }
  return out;
}
function renderSummary(){
  const m = D.meta, f = m.fast || {}, hv = m.harvest || {};
  const rows = [['Collection', m.title], ['Run started', m.started], ['fastsub version', m.version],
    ['FAST vocabulary', [f.url || f.source_file || f.note, f.last_modified && `published ${f.last_modified}`, f.indexed_terms && `${f.indexed_terms.toLocaleString()} headings indexed`].filter(Boolean).join(' · ')],
    ['Items harvested', hv.items != null ? `${hv.items} on ${(hv.harvested_at||'').slice(0,10)}` : ''],
    ['Constrained output', m.constrained == null ? '' : m.constrained ? 'yes (labels limited to the candidate list)' : 'no (unconstrained ablation)'],
    ['Sampling overrides', Object.keys(m.overrides).length ? JSON.stringify(m.overrides) : 'none']].filter(r => r[1]);
  const mods = Object.entries(m.runmodels).map(([k,v]) => `<tr><td>${esc(k)}</td><td>${esc(v.status||'')}</td><td>${esc(v.gguf||'')}</td><td>${esc(v.sampling ? JSON.stringify(v.sampling) : '')}</td></tr>`).join('');
  $('main').innerHTML = md(D.summary) + '<h2>Run details</h2><table><tbody>' + rows.map(r => `<tr><td>${esc(r[0])}</td><td style="text-align:left">${esc(r[1])}</td></tr>`).join('') + '</tbody></table>' +
    (mods ? '<table><thead><tr><th>model</th><th>status</th><th>GGUF</th><th>sampling</th></tr></thead><tbody>' + mods + '</tbody></table>' : '');
}
function draw(){
  renderTop();
  $('body').innerHTML = S.view==='items' ? '<div class="wrap"><nav id="nav"></nav><main id="main"></main></div>' : '<div class="sumv" id="main"></div>';
  if (S.view==='items') { renderNav(); renderMain(); } else renderSummary();
}
function select(id){ S.sel = id; history.replaceState(null,'','#'+id); renderNav(); renderMain(); window.scrollTo(0,0); }
function step(d){
  const v = visible(); if (!v.length) return;
  const p = v.findIndex(i => i.id===S.sel);
  select(v[Math.max(0, Math.min(v.length-1, p<0 ? 0 : p+d))].id);
  const on = document.querySelector('nav button.it.on'); if (on) on.scrollIntoView({block:'nearest'});
}
$('q').oninput = e => { S.q = e.target.value; if (S.view!=='items') { S.view='items'; draw(); } const v = visible(); if (v.length && !v.some(i=>i.id===S.sel)) S.sel = v[0].id; renderNav(); renderMain(); };
$('unsel').onchange = e => { S.unsel = e.target.checked; if (S.view==='items') renderMain(); };
document.addEventListener('keydown', e => {
  if (S.view!=='items' || ['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)) return;
  if (e.key==='j' || e.key==='ArrowDown') { e.preventDefault(); step(1); }
  if (e.key==='k' || e.key==='ArrowUp') { e.preventDefault(); step(-1); }
});
$('foot').textContent = `Cut from ${D.meta.run}: runlog.jsonl and candidate_sets.jsonl for ${M.length} model${M.length>1?'s':''}${D.meta.context ? ', with harvested DRUM records' : ''} · generated ${D.meta.generated} by ${D.meta.tool}`;
S.sel = (location.hash && ITEMS.find(i => '#'+i.id === location.hash)) ? location.hash.slice(1) : (ITEMS[0] || {}).id || null;
if (S.sel === null && ITEMS.length) S.sel = ITEMS[0].id;
draw();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print('usage: python -m fastsub.report_html "<run folder>"', file=sys.stderr)
        return 2
    print(write_html(args[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
