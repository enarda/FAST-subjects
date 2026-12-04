"""Run folders: their layout, the status vocabulary, the vote, and the
report a comparison leaves.

    runs/<stamp> <title or collection>/
      RUN.json                       mode, provenance, retrieval, per-model status
      items/<id>.json                single-item runs: the item in DSpace shape
      <profile>/runlog.jsonl         one record per item: status, kept labels, raw answer
      <profile>/candidate_sets.jsonl the candidates that model saw
      <profile>/server.log
      summary.md, disagreements.csv, review.html      collection runs

A model's answer for an item has one status: ok (kept at least one
heading), empty (judged that none fit), rejected (failed validation; keeps
nothing), error (no answer from the server), no_candidates (nothing to
judge). Only ok and empty are judgments.

With no ground truth, the report measures behavior: how often each model
gives a usable answer, how much it keeps, how fast, and how much the models
agree. The disagreement rows are the hand-check queue.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from .constants import VOTE_MIN_MODELS, VOTE_MIN_VOTES
from .drum import ITEM_PAGE
from .workspace import Workspace

JUDGED = ("ok", "empty")   # statuses where the model made a judgment


def suggested(recs: list[dict | None]) -> list[str] | None:
    """The vote rule for one item, from each model's run-log record (None
    where a model has no record). Returns None when the rule does not
    apply -- fewer than VOTE_MIN_MODELS models judged the item -- and
    otherwise the headings kept by at least VOTE_MIN_VOTES of them, in the
    order they were first kept. An empty answer is a judgment and counts
    toward the models; rejected and error do not."""
    judged = [r for r in recs if r and r["status"] in JUDGED]
    if len(judged) < VOTE_MIN_MODELS:
        return None
    votes = Counter(lab for r in judged for lab in dict.fromkeys(r["included"]))
    order = dict.fromkeys(lab for r in judged for lab in r["included"])
    return [lab for lab in order if votes[lab] >= VOTE_MIN_VOTES]


def vote_summary(logs: dict[str, list[dict]]) -> str:
    """How the vote rule sorted this run's headings."""
    by = {name: {r["item_id"]: r for r in recs} for name, recs in logs.items()}
    ids = sorted(set().union(*[set(d) for d in by.values()]))
    voted = kept = sugg = 0
    for i in ids:
        recs = [by[n].get(i) for n in by]
        s = suggested(recs)
        if s is None:
            continue
        voted += 1
        kept += len({lab for r in recs if r and r["status"] in JUDGED for lab in r["included"]})
        sugg += len(s)
    return "\n".join([
        f"| items voted on ({VOTE_MIN_MODELS}+ models judged) | items not voted on | headings kept by any model | suggested ({VOTE_MIN_VOTES}+ votes) | set aside |",
        "|---:|---:|---:|---:|---:|",
        f"| {voted} | {len(ids) - voted} | {kept} | {sugg} | {kept - sugg} |",
    ])


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def load_run_log(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _pct(n: int, total: int) -> str:
    return f"{100 * n / total:.0f}%" if total else "-"


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def summarize(logs: dict[str, list[dict]]) -> str:
    lines = [
        "| model | items | ok | empty | rejected | error | mean kept | median s | slowest 5% s | mean out tok | truncated |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, recs in logs.items():
        n = len(recs)
        c = Counter(r["status"] for r in recs)
        judged = [r for r in recs if r["status"] in JUDGED]
        kept = statistics.mean(r["n_included"] for r in judged) if judged else float("nan")
        lat = [r["stats"]["latency_s"] for r in recs if r.get("stats", {}).get("latency_s") is not None]
        toks = [r["stats"]["completion_tokens"] for r in recs if r.get("stats", {}).get("completion_tokens") is not None]
        trunc = sum(1 for r in recs if r.get("stats", {}).get("finish_reason") == "length")
        p50, p95 = _percentile(lat, 0.5), _percentile(lat, 0.95)
        lines.append(
            f"| {name} | {n} | {_pct(c['ok'], n)} | {_pct(c['empty'], n)} | "
            f"{_pct(c['rejected'], n)} | {_pct(c['error'], n)} | {kept:.2f} | "
            f"{p50 if p50 is not None else '-'} | {p95 if p95 is not None else '-'} | "
            f"{f'{statistics.mean(toks):.0f}' if toks else '-'} | {trunc} |"
        )
    return "\n".join(lines)


def _jaccard(a: set[str], b: set[str]) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def agreement(logs: dict[str, list[dict]]) -> tuple[str, list[str]]:
    """Pairwise mean Jaccard over items both models actually judged, plus
    warnings for items whose candidate digests differ between runs (the
    comparison is only valid on identical input)."""
    by = {name: {r["item_id"]: r for r in recs} for name, recs in logs.items()}
    warnings: list[str] = []

    for item_id in set().union(*[set(d) for d in by.values()]):
        digests = {name: d[item_id]["candidate_digest"] for name, d in by.items() if item_id in d}
        if len(set(digests.values())) > 1:
            warnings.append(f"candidate sets differ across runs for item {item_id}: {digests}")

    lines = ["| pair | items both judged | agreement (mean Jaccard) | one empty, other not |", "|---|---:|---:|---:|"]
    for a, b in combinations(by, 2):
        shared = [i for i in by[a] if i in by[b]
                  and by[a][i]["status"] in JUDGED and by[b][i]["status"] in JUDGED]
        if not shared:
            lines.append(f"| {a} vs {b} | 0 | - | - |")
            continue
        js = [_jaccard(set(by[a][i]["included"]), set(by[b][i]["included"])) for i in shared]
        split = sum(1 for i in shared if bool(by[a][i]["included"]) != bool(by[b][i]["included"]))
        lines.append(f"| {a} vs {b} | {len(shared)} | {statistics.mean(js):.2f} | {split} |")
    return "\n".join(lines), warnings


def write_disagreements(logs: dict[str, list[dict]], path: str | Path) -> int:
    """One row per item where the judged models did not select identical
    sets: the hand-check queue. Title and DRUM link come first so
    the sheet is readable without looking anything up.

    Written UTF-8 with a byte-order mark: Excel on Windows otherwise reads
    FAST's diacritics as mojibake."""
    by = {name: {r["item_id"]: r for r in recs} for name, recs in logs.items()}
    names = list(by)
    ids = sorted(set().union(*[set(d) for d in by.values()]))
    rows = 0
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["item_title", "drum_link"]
                   + [f"{n} result" for n in names] + [f"{n} kept" for n in names] + ["item_id"])
        for i in ids:
            recs = [by[n].get(i) for n in names]
            sets = [frozenset(r["included"]) for r in recs if r and r["status"] in JUDGED]
            if len(set(sets)) <= 1 and all(r and r["status"] in JUDGED for r in recs):
                continue
            title = next((r.get("item_title") for r in recs if r and r.get("item_title")), "")
            w.writerow(
                [title, ITEM_PAGE.format(uuid=i)]
                + [r["status"] if r else "missing" for r in recs]
                + [" | ".join(r["included"]) if r else "" for r in recs]
                + [i]
            )
            rows += 1
    return rows


_LEGEND = """\
**Result columns.** *ok*: the model kept at least one heading. *empty*: the
model judged that none of the candidates fit. *rejected*: the model's answer
was discarded, either because it did not match the candidate list word for
word or because one of its reasons argued against the heading it was given
for. *error*: the model server didn't answer. Only *ok* and *empty* are
judgments.

**Agreement** compares the headings two models kept for the same item:
1.00 means identical choices, 0.00 means no overlap. It measures
consistency between models; correctness needs a cataloger.

**Votes.** When at least {min_models} models judged an item, a heading is
suggested if at least {min_votes} of them kept it; the others are set aside
and still listed on the review page. With fewer judging models, every kept
heading is suggested.
""".format(min_models=VOTE_MIN_MODELS, min_votes=VOTE_MIN_VOTES)


def load_run_dir(run_dir: str | Path) -> dict[str, list[dict]]:
    logs: dict[str, list[dict]] = {}
    for p in sorted(Path(run_dir).glob("*/runlog.jsonl")):
        recs = load_run_log(p)
        logs[recs[0]["provider"] if recs else p.parent.name] = recs
    return logs


def resolve_run_dir(rd: Path, ws: Workspace) -> Path:
    """A run folder given as a path, or as a bare name inside <home>/runs."""
    for cand in (rd, ws.runs_dir / rd):
        if (cand / "RUN.json").exists():
            return cand
    raise FileNotFoundError(f"no run folder with a RUN.json at {rd} or {ws.runs_dir / rd}")


@dataclass
class Report:
    summary: str
    disagreements: int
    review: Path | None          # None when the page could not be written
    review_error: str | None = None


def write_report(run_dir: str | Path, title: str = "") -> Report:
    """summary.md and disagreements.csv, then review.html, in run_dir.

    The data files come first and the page last, so a page that fails
    leaves the data written; the failure comes back in review_error for
    the caller to show."""
    run_dir = Path(run_dir)
    logs = load_run_dir(run_dir)
    if not logs:
        raise FileNotFoundError(f"no run logs in {run_dir}")
    parts = [f"# Model comparison{': ' + title if title else ''}", "", summarize(logs), ""]
    if len(logs) > 1:
        table, warnings = agreement(logs)
        parts += [table, ""]
        parts += [f"> Warning: {w}" for w in warnings]
    if len(logs) >= VOTE_MIN_MODELS:
        parts += ["", vote_summary(logs), ""]
    parts += ["", _LEGEND]
    text = "\n".join(parts)
    (run_dir / "summary.md").write_text(text, encoding="utf-8")
    n = write_disagreements(logs, run_dir / "disagreements.csv") if len(logs) > 1 else 0
    try:
        from .review_page import write_html
        return Report(text, n, write_html(run_dir, title))
    except Exception as exc:
        return Report(text, n, None, f"{type(exc).__name__}: {exc}")
