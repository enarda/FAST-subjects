"""The `fastsub` command.

    fastsub setup      one time: download FAST from OCLC, convert, build the index
    fastsub start      open the single-item page: describe one item, get headings
    fastsub compare    paste a DRUM collection link; runs each model, writes a report
    fastsub report     re-show the most recent comparison

Every input a command needs is asked for when it isn't given, with a
default the user can accept by pressing Enter. The flags exist so the same
commands can be scripted; none is required. Files live in the workspace
folder (see workspace.py), so no command takes a path.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import webbrowser
from datetime import datetime, timezone
from pathlib import Path

import requests

from .constants import __version__
from .indexing import StaleIndexError
from .providers import PROFILES, ProfileProvider, parse_overrides
from .workspace import Workspace

# ---------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------


class Abort(Exception):
    """User declined, or input was needed with nobody there to give it."""


def _interactive() -> bool:
    return sys.stdin.isatty()


def ask(question: str, default: str | None = None, *, flag: str = "", assume_default: bool = False) -> str:
    if assume_default and default is not None:
        return default
    if not _interactive():
        if default is not None:
            return default
        raise Abort(f"{question.rstrip(':? ')} is needed. Pass it with {flag}." if flag
                    else f"{question} (no terminal to ask in)")
    suffix = f" [{default}]" if default else ""
    answer = input(f"{question}{suffix} ").strip()
    return answer or (default or "")


def confirm(question: str, default: bool = True, *, assume_default: bool = False) -> bool:
    if assume_default or not _interactive():
        return default
    hint = "[Y/n]" if default else "[y/N]"
    while True:
        a = input(f"{question} {hint} ").strip().lower()
        if not a:
            return default
        if a in ("y", "yes"):
            return True
        if a in ("n", "no"):
            return False
        print("  Please answer y or n.")


def _mins(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"


def _open_folder(path: Path) -> None:
    try:
        if sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        elif sys.platform == "win32":
            os.startfile(str(path))  # type: ignore[attr-defined]
        else:
            subprocess.run(["xdg-open", str(path)], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def _ensure_review(run_dir: Path, title: str = "") -> Path | None:
    """review.html for a run. prune_compare.write_report normally writes it;
    if that didn't happen (an older prune_compare.py, or an error it swallowed)
    build it here, and when that fails say why in plain text rather than
    pointing at a log line that may never have been printed."""
    page = run_dir / "review.html"
    if page.exists():
        return page
    try:
        from .report_html import write_html
        return write_html(run_dir, title)
    except Exception as exc:
        print(f"  review.html         could not be written: {type(exc).__name__}: {exc}")
        print(f'                      full details: python -m fastsub.report_html "{run_dir}"')
        return None


# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------


def cmd_setup(args: argparse.Namespace, ws: Workspace | None = None) -> int:
    from .fastdata import FAST_TOPICAL_URL, build_vocabulary, download_fast

    ws = ws or Workspace.open(args.home)
    yes = getattr(args, "yes", False)

    if ws.index_ready() and not getattr(args, "rebuild", False):
        src = json.loads(ws.source_record.read_text(encoding="utf-8")) if ws.source_record.exists() else {}
        print(f"The FAST vocabulary is already set up in {ws.vocab_dir}")
        if src:
            print(f"  source: {src.get('url') or src.get('source_file')}"
                  f" (published {src.get('last_modified') or 'date unknown'}),"
                  f" {src.get('indexed_terms', 0):,} headings indexed")
        print("  To rebuild it from a fresh download: fastsub setup --rebuild")
        _setup_dense(ws, yes)
        return 0

    fast_file = getattr(args, "fast_file", None)
    if fast_file:
        source = Path(fast_file).expanduser()
        provenance = {"url": None, "last_modified": None, "downloaded_at": None,
                      "note": "supplied locally with --fast-file"}
    else:
        size = ""
        try:
            head = requests.head(FAST_TOPICAL_URL, timeout=20, allow_redirects=True)
            if head.ok and head.headers.get("Content-Length"):
                size = f" (about {int(head.headers['Content-Length']) / 1e6:.0f} MB)"
        except requests.RequestException:
            pass
        print("fastsub needs the FAST Topical vocabulary from OCLC, released under the")
        print("Open Data Commons Attribution License. It is downloaded once.")
        if not confirm(f"Download it now{size}?", assume_default=yes):
            path = ask("Path to a FASTTopical.marcxml.zip you already have (or Enter to stop):",
                       flag="--fast-file")
            if not path:
                raise Abort("Setup stopped. Nothing was changed.")
            source, provenance = Path(path).expanduser(), {"note": "supplied locally"}
        else:
            source = ws.vocab_dir / "FASTTopical.marcxml.zip"
            print(f"Downloading from {FAST_TOPICAL_URL}")
            try:
                provenance = download_fast(source)
            except requests.RequestException as exc:
                print(f"The download failed: {exc}")
                print("You can download the file in a browser from")
                print("  https://www.oclc.org/research/areas/data-science/fast/download.html")
                path = ask("and give its location here (or Enter to stop):", flag="--fast-file")
                if not path:
                    raise Abort("Setup stopped. Nothing was changed.")
                source, provenance = Path(path).expanduser(), {"note": "supplied locally"}

    if not source.exists():
        raise Abort(f"No file at {source}")

    t0 = time.monotonic()
    record = build_vocabulary(ws, source, provenance)
    print(f"Done in {_mins(time.monotonic() - t0)}. {record['indexed_terms']:,} headings are ready to search.")
    print(f"Files are in {ws.vocab_dir}")
    _setup_dense(ws, yes)
    print("Next: fastsub compare")
    return 0


def _setup_dense(ws: Workspace, yes: bool) -> None:
    """Build the meaning-search (dense) embeddings when the optional install
    is present and the cached ones are missing or stale."""
    from . import dense

    terms = json.loads((ws.index_dir / "metadata.json").read_text(encoding="utf-8"))["terms"]
    if not dense.deps_available():
        print("Optional: meaning search finds headings by meaning as well as by shared words. It needs one more")
        print('install, pip install ".[dense]", and then fastsub setup again.')
        return
    ok, reason, _ = dense.cache_status(ws, len(terms))
    if ok:
        print("Meaning search is ready.")
        return
    print(f"Meaning search: {reason}.")
    if not confirm(f"Build it now? It reads all {len(terms):,} headings once: about a minute with a graphics card, "
                   "around ten without. The first time, it also downloads a 90 MB model.", assume_default=yes):
        print("Skipped. Run fastsub setup again to build it; until then the tool searches by shared words only.")
        return
    try:
        enc = dense.sbert_encoder()
    except dense.DenseUnavailable as exc:
        print(f"Meaning search could not start: {exc}")
        return
    dense.load_or_build_embeddings(ws, terms, enc, rebuild=True)
    print("Meaning search is ready.")


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------


def _choose_models(arg: str | None, yes: bool) -> list[str]:
    keys = list(PROFILES)
    if arg:
        chosen = keys if arg.strip().lower() == "all" else [k.strip() for k in arg.split(",") if k.strip()]
        bad = [k for k in chosen if k not in PROFILES]
        if bad:
            raise Abort(f"Unknown model(s): {', '.join(bad)}. Choose from: {', '.join(keys)}")
        return chosen
    if yes or not _interactive():
        return keys
    print("Which models should run?")
    for i, k in enumerate(keys, 1):
        p = PROFILES[k]
        print(f"  {i}. {p.display:<16} ({p.download_gb:.1f} GB download on first use)")
    while True:
        a = input("Press Enter for all of them, or type numbers such as 1,3: ").strip()
        if not a:
            return keys
        nums = [x for x in a.replace(" ", "").split(",") if x]
        if nums and all(x.isdigit() and 1 <= int(x) <= len(keys) for x in nums):
            return list(dict.fromkeys(keys[int(x) - 1] for x in nums))
        print(f"  Type numbers between 1 and {len(keys)}, separated by commas.")


def _get_collection(args: argparse.Namespace, yes: bool) -> dict:
    from .harvest import CollectionRefError, resolve_collection

    ref = args.collection
    while True:
        if not ref:
            ref = ask("Paste the DRUM collection link (or its ID):", flag="--collection")
        try:
            coll = resolve_collection(ref)
        except CollectionRefError as exc:
            if args.collection or not _interactive():
                raise Abort(str(exc))
            print(f"  {exc}")
            ref = None
            continue
        except requests.RequestException as exc:
            raise Abort(f"Couldn't reach DRUM ({exc}). Check the internet connection and try again.")
        print(f"Collection: {coll['name']}")
        if args.collection or confirm("Is that the right collection?", assume_default=yes):
            return coll
        ref = None


def _get_items(ws: Workspace, coll: dict, refresh: bool, yes: bool) -> Path:
    from .harvest import cached_harvest, harvest_collection

    dest = ws.collection_dir(coll["id"])
    prior = cached_harvest(dest)
    if prior and not refresh:
        when = prior["harvested_at"][:10]
        if confirm(f"Use the {prior['items']} item records downloaded on {when}? "
                   "(answer n to download them again)", assume_default=yes):
            return dest
    print("Downloading item records from DRUM...")

    def progress(done: int, total: int) -> None:
        print(f"\r  {done}/{total}", end="", flush=True)

    try:
        n = harvest_collection(coll, dest, progress=progress)
    except requests.RequestException as exc:
        print()
        raise Abort(f"Couldn't download the items from DRUM ({exc}).")
    print(f"\r  {n} items downloaded.   ")
    if n == 0:
        raise Abort("DRUM returned no items for that collection.")
    return dest


def _need_setup(ws: Workspace, args: argparse.Namespace, yes: bool) -> None:
    if ws.index_ready():
        return
    print("The FAST vocabulary hasn't been set up on this computer yet.")
    if not confirm("Set it up now? This is needed once.", assume_default=yes):
        raise Abort("Run `fastsub setup` first.")
    cmd_setup(argparse.Namespace(home=args.home, yes=yes, fast_file=None, rebuild=False), ws)
    print()


def cmd_compare(args: argparse.Namespace) -> int:
    from .drum import load_drum_item
    from .harvest import item_paths
    from .indexing import load_index
    from .prune import prune_batch
    from .prune_compare import write_report
    from .dense import DenseUnavailable, open_dense
    from .retrieve import retrieve_for_item
    from .single import retrieval_record
    from .server import INSTALL_HELP, ModelServer, ServerError, find_llama_server

    ws = Workspace.open(args.home)
    yes = args.yes

    binary = find_llama_server()
    if not binary:
        print(INSTALL_HELP)
        return 1
    _need_setup(ws, args, yes)

    coll = _get_collection(args, yes)
    coll_dir = _get_items(ws, coll, args.refresh, yes)
    models = _choose_models(args.models, yes)
    print()

    print("Loading the search index...")
    vectorizer, matrix, meta = load_index(str(ws.index_dir))
    terms = meta["terms"]
    dense_index, dense_rec = None, {"enabled": False}
    if args.no_dense:
        dense_rec["reason"] = "turned off with --no-dense"
    else:
        try:
            dense_index = open_dense(ws, len(terms))
            dense_rec = {"enabled": True, **dense_index.record()}
        except DenseUnavailable as exc:
            dense_rec["reason"] = str(exc)
    print("Meaning search: on" if dense_index else f"Meaning search: off ({dense_rec['reason']})")

    paths = item_paths(coll_dir)[: args.limit] if args.limit else item_paths(coll_dir)
    print(f"Finding candidate headings for {len(paths)} items...")
    batch = []
    for p in paths:
        item = load_drum_item(p)
        batch.append((item, retrieve_for_item(item, vectorizer, matrix, terms, dense=dense_index)))

    run_dir = ws.new_run_dir(coll["name"] or coll["id"])
    source = json.loads(ws.source_record.read_text(encoding="utf-8")) if ws.source_record.exists() else {}
    harvest_rec = json.loads((coll_dir / "HARVEST.json").read_text(encoding="utf-8"))
    overrides = parse_overrides(args.set or [])
    run_record = {
        "fastsub_version": __version__,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "collection": {k: coll.get(k) for k in ("id", "name", "handle")},
        "harvest": harvest_rec,
        "fast_vocabulary": source,
        "retrieval": retrieval_record(dense_index, dense_rec),
        "constrained_output": not args.no_schema,
        "sampling_overrides": overrides,
        "models": {},
    }

    for n, key in enumerate(models, 1):
        profile = PROFILES[key]
        print(f"\n[{n}/{len(models)}] {profile.display}")
        print(f"  Starting the model. The first time, this downloads {profile.download_gb:.1f} GB "
              "and can take several minutes.")
        out = run_dir / key
        t0 = time.monotonic()
        entry = {"gguf": profile.gguf, "sampling": {**profile.sampling, **overrides},
                 "chat_template_kwargs": profile.chat_template_kwargs}
        try:
            with ModelServer(profile, binary, out / "server.log", gpu_layers=args.gpu_layers,
                             tick=lambda s: print(f"  still starting ({_mins(s)})...")) as srv:
                provider = ProfileProvider(profile, endpoint=srv.endpoint,
                                           constrain=not args.no_schema, overrides=overrides)
                served = provider.served_models()
                if profile.model not in served:
                    print(f"  Warning: the server reports {served}, expected {profile.model}.")
                print("  Ready.")
                counts: dict[str, int] = {}

                def progress(done: int, total: int, outcome) -> None:
                    counts[outcome.status] = counts.get(outcome.status, 0) + 1
                    print(f"\r  Judging items: {done}/{total}", end="", flush=True)

                prune_batch(batch, terms, out, provider=provider,
                            run_log=out / "runlog.jsonl", progress=progress)
            print(f"\r  Done in {_mins(time.monotonic() - t0)}. Items with suggestions: {counts.get('ok', 0)}; "
                  f"none fit: {counts.get('empty', 0)}; answer rejected: {counts.get('rejected', 0)}; "
                  f"server errors: {counts.get('error', 0)}; no candidates: {counts.get('no_candidates', 0)}")
            entry["status"] = "completed"
        except ServerError as exc:
            print(f"\n  {exc}")
            if "memory" in str(exc).lower():
                print("  The model didn't fit on the graphics card. Try again with part of it on the\n"
                      f"  main processor: fastsub compare --models {key} --gpu-layers 20")
            entry["status"] = f"failed to start: {exc}".splitlines()[0]
            if n < len(models) and not confirm("Skip this model and continue with the next?",
                                               assume_default=True):
                run_record["models"][key] = entry
                break
        except KeyboardInterrupt:
            print("\n  Stopped. The model has been shut down.")
            entry["status"] = "interrupted"
            run_record["models"][key] = entry
            (run_dir / "RUN.json").write_text(json.dumps(run_record, indent=2), encoding="utf-8")
            print(f"Partial results are in {run_dir}")
            return 130
        run_record["models"][key] = entry

    run_record["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (run_dir / "RUN.json").write_text(json.dumps(run_record, indent=2), encoding="utf-8")

    try:
        summary, n_dis = write_report(run_dir, coll["name"] or "")
    except FileNotFoundError:
        print("\nNo model finished, so there is nothing to report.")
        return 1
    print("\n" + summary.split("**Result columns.**")[0].strip())
    print(f"\nResults are in {run_dir}")
    print("  summary.md          the tables above, with a key to the columns")
    if n_dis:
        print(f"  disagreements.csv   {n_dis} items where the models chose differently (opens in Excel)")
    review = _ensure_review(run_dir, coll["name"] or "")
    if review:
        print("  review.html         each item with every model's headings and reasons (opens in a browser)")
    if not yes and _interactive():
        if review:
            if confirm("Open the results in your browser now?"):
                webbrowser.open(review.as_uri())
        elif confirm("Open the results folder now?"):
            _open_folder(run_dir)
    return 0


# ---------------------------------------------------------------------------
# start (the single-item page)
# ---------------------------------------------------------------------------


def cmd_start(args: argparse.Namespace) -> int:
    from .server import INSTALL_HELP, ModelPool, find_llama_server
    from .single import SearchIndex
    from .web import App, serve

    ws = Workspace.open(args.home)
    binary = find_llama_server()
    if not binary:
        print(INSTALL_HELP)
        return 1
    _need_setup(ws, args, args.yes)
    print("Loading the search index...")
    index = SearchIndex.load(ws, use_dense=not args.no_dense)
    print("Meaning search: on" if index.dense is not None
          else f"Meaning search: off ({index.dense_rec.get('reason')})")
    pool = ModelPool(binary, ws.home / "logs", gpu_layers=args.gpu_layers)
    serve(App(ws, index, pool), port=args.port, open_browser=not args.no_browser)
    return 0


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def cmd_report(args: argparse.Namespace) -> int:
    from .prune_compare import write_report

    ws = Workspace.open(args.home)
    run_dir = Path(args.run).expanduser() if args.run else ws.latest_run()
    if not run_dir:
        raise Abort("There are no comparisons yet. Run `fastsub compare` first.")
    title = ""
    if (run_dir / "RUN.json").exists():
        title = json.loads((run_dir / "RUN.json").read_text(encoding="utf-8"))["collection"].get("name") or ""
    summary, n = write_report(run_dir, title)
    print(summary)
    print(f"\nFiles: {run_dir}")
    if _ensure_review(run_dir, title):
        print("Open review.html in a browser for the per-item view with rationales and MARC lines.")
    return 0


# ---------------------------------------------------------------------------
# normalize (Phase 1 on its own; kept for existing scripts)
# ---------------------------------------------------------------------------


def cmd_normalize(args: argparse.Namespace) -> int:
    from .parsing import normalize

    source = Path(args.source)
    output = Path(args.output) if args.output else source.with_suffix(".jsonl")
    stats = normalize(source, output, verbose=True)
    output.with_name(output.stem + "_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"  Wrote {output}")
    return 0


# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="fastsub",
        description="Suggest FAST Topical subject headings for DRUM items.",
        epilog="Start with `fastsub setup`, then `fastsub start` (one item) or `fastsub compare` (a collection).",
    )
    ap.add_argument("--version", action="version", version=f"fastsub {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--home", help="workspace folder (default: ~/FAST Subject Assistant, or $FASTSUB_HOME)")
    common.add_argument("--yes", "-y", action="store_true", help="accept every default without asking")
    sub = ap.add_subparsers(dest="cmd", metavar="COMMAND")

    s = sub.add_parser("setup", parents=[common], help="one-time: download FAST and build the search index")
    s.add_argument("--fast-file", help="use a FASTTopical.marcxml(.zip) already on disk instead of downloading")
    s.add_argument("--rebuild", action="store_true", help="rebuild even if already set up")
    s.set_defaults(func=cmd_setup)

    c = sub.add_parser("compare", parents=[common], help="run the models on a DRUM collection and compare them")
    c.add_argument("--collection", help="DRUM collection link, ID or handle")
    c.add_argument("--models", help=f"comma-separated, or 'all' (choices: {', '.join(PROFILES)})")
    c.add_argument("--refresh", action="store_true", help="download the collection's items again")
    c.add_argument("--gpu-layers", type=int, default=99, help="lower this if a model doesn't fit on the graphics card")
    dev = c.add_argument_group("testing options")
    dev.add_argument("--limit", type=int, help="only the first N items")
    dev.add_argument("--no-schema", action="store_true", help="unconstrained output (ablation)")
    dev.add_argument("--no-dense", action="store_true", help="word search only, without meaning search (baseline runs)")
    dev.add_argument("--set", action="append", metavar="K=V", help="sampling override, e.g. temperature=0")
    c.set_defaults(func=cmd_compare)

    st = sub.add_parser("start", parents=[common], help="open the single-item page in your browser")
    st.add_argument("--port", type=int, default=0, help="port on this computer (default: any free port)")
    st.add_argument("--no-browser", action="store_true", help="print the address without opening a browser")
    st.add_argument("--gpu-layers", type=int, default=99, help="lower this if a model doesn't fit on the graphics card")
    st.add_argument("--no-dense", action="store_true", help="word search only, without meaning search")
    st.set_defaults(func=cmd_start)

    r = sub.add_parser("report", parents=[common], help="show the most recent comparison again")
    r.add_argument("run", nargs="?", help="a specific run folder (default: the latest)")
    r.set_defaults(func=cmd_report)

    n = sub.add_parser("normalize", help="Phase 1 only: MARCXML -> JSONL (developer use)")
    n.add_argument("source")
    n.add_argument("output", nargs="?")
    n.set_defaults(func=cmd_normalize)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        ap.print_help()
        return 0
    try:
        return args.func(args)
    except (Abort, StaleIndexError) as exc:
        print(exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
