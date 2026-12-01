# FAST Subject Assistant: developer notes

Technical companion to the top-level `README.md`, which is written for library staff. Version 0.7.1, 2026-12-01. Scope and settled decisions: `fast-subject-assistant-todo.md` in the Claude project (not bundled).

## Pipeline status

| Phase | Module | State |
|---|---|---|
| 1 Normalize | `parsing.py` | Validated against the real 486,765-record MARCXML |
| 2 Index | `indexing.py` | 440,612 active records indexed (deleted excluded); `save_index`/`load_index` native |
| 3 DRUM input | `drum.py`, `harvest.py` | Three-tier `query_source`; collections fetched from the DSpace 7 REST API |
| 4 Retrieve | `retrieve.py` | `final = lexical × (1 + β·log1p(usage_wc))`, β = 0.15; pool 100 → top 30; `search_tfidf` native |
| 5 Prune | `prune.py`, `providers.py`, `server.py`, `prune_compare.py` | Tested against a stand-in server; one live run (Qwen3.5 4B, 14 items, 2026-09-30, reported by the user) completed. Three-model comparison not run |
| 5b Review page | `report_html.py` | 0.3.0. `review.html` per run; see Changes in 0.3.0 |
| 6 Output (CSV) | — | Not built |
| 7 Evaluate | — | Not built; `disagreements.csv` is the hand-check queue |

## Layout

```
pyproject.toml      installs the `fastsub` command (fastsub.cli:main)
fastsub/
  cli.py            setup / start / compare / report / normalize; all prompting lives here
  workspace.py      the workspace folder layout (~/FAST Subject Assistant or $FASTSUB_HOME)
  fastdata.py       OCLC download, Phase 1+2 build, SOURCE.json provenance
  harvest.py        DRUM link/handle parsing, collection resolve, paged item fetch (atomic rename)
  server.py         llama-server start / health wait / stop; install help
  constants.py      all tunables (weights, rerank beta, top-N, PRUNE_*)
  parsing.py        Phase 1
  indexing.py       Phase 2 (incl. save_index / load_index)
  drum.py           Phase 3 (item tiers; collection_from_json)
  retrieve.py       Phase 4 (incl. search_tfidf)
  prune.py          Phase 5: context, prompt, validation, orchestration, run log
  providers.py      Phase 5: model profiles, constrained decoding, serve_args
  prune_compare.py  Phase 5: report (summary.md, disagreements.csv); calls report_html at the end of write_report
  report_html.py    review.html: self-contained per-item page (payload builder + HTML template); python -m fastsub.report_html <run>
  dense.py          dense (sentence-embedding) retrieval: embedding text, cache, search, DenseIndex; optional extra [dense]
  compare_dense.py  read-only proof: dense retrieval vs TF-IDF on existing runs (imports dense.py)
  audit_pool.py     read-only check: displaced main headings, and crowding under the mode-C Geographic veto (with a mask comparison)
  engine.py         the run engine: run_item / run_collection -> retrieve, prune per model (_run_models), run folder; SearchIndex; run listings
  web.py            the page (`fastsub start`): stdlib HTTP server; single-item form and result; collection tab; progress
  __main__.py       python -m fastsub == fastsub
tests/              one file per phase; test_prune_providers, test_tfidf_native, test_report_html, test_workflow, test_compare_dense, test_audit_pool, test_tokenization, test_fusion (+ conftest.py, fake_llama_server.py)
docs/               this file; phase5-local-model-comparison.md (decisions, open forks, GGUF sizes)
data/               fast_topical_stats.json (Phase 1 stats), phase4_preview.csv (Phase 4 sample output)
```

`pip install -e ".[test]"` for development. No external packages beyond lxml, numpy, requests, scikit-learn, scipy.

## Commands

Every input is prompted when absent; every prompt has a flag so the commands can be scripted. `--yes` accepts all defaults; with no terminal attached, a missing required input aborts naming the flag.

| Command | Flags |
|---|---|
| `fastsub setup` | `--fast-file PATH` (zip or marcxml, skips the download), `--rebuild`, `--home`, `--yes` |
| `fastsub compare` | `--collection LINK\|UUID\|HANDLE`, `--models all\|k1,k2`, `--refresh`, `--gpu-layers N`, `--home`, `--yes`; testing: `--limit N`, `--no-schema`, `--set K=V` |
| `fastsub start` | `--port N` (default: any free port), `--no-browser`, `--gpu-layers N`, `--no-dense`, `--home`, `--yes` |
| `fastsub report [RUN_DIR]` | defaults to the newest run with logs; rewrites summary.md and disagreements.csv, builds review.html when absent |
| `python -m fastsub.report_html RUN_DIR` | builds (or rebuilds) `review.html` and prints the full traceback on failure |
| `fastsub --version` | prints the installed version; first check when behavior differs from the source folder |
| `fastsub normalize SRC [OUT]` | Phase 1 only (the old `python -m fastsub normalize`) |
| `python -m fastsub.providers serve <profile>` | prints the llama-server command for running a server by hand |

`compare` flow (0.7.0: everything after choosing models runs in `engine.run_collection`, shared with the page's collection tab; 0.3.0 ends with `_ensure_review`, then offers to open `review.html` in the browser): check llama-server → ensure index (offers setup) → resolve collection (confirm name) → fetch or reuse items → choose models → load index, retrieve once for all items → per model: start server on a free port, check `/v1/models` reports the alias, `prune_batch` with progress, stop → `RUN.json` → `write_report`. A model that fails to start is recorded as failed in `RUN.json` and skipped; Ctrl-C stops the server and keeps partial results.

Environment: `FASTSUB_HOME` (workspace), `FASTSUB_LLAMA_SERVER` (path to llama-server when not on PATH).

## Profiles (`providers.PROFILES`)

| Profile | GGUF (`-hf`) | Sampling |
|---|---|---|
| `ministral-3-8b` | `unsloth/Ministral-3-8B-Instruct-2512-GGUF:UD-Q4_K_XL` (5.29 GB) | temperature 0.0 (card: below 0.1) |
| `qwen3.5-4b` | `unsloth/Qwen3.5-4B-GGUF:UD-Q4_K_XL` (2.91 GB) | card: 0.7 / top_p 0.8 / top_k 20 / presence_penalty 1.5; thinking off |
| `gemma-4-e4b` | `unsloth/gemma-4-E4B-it-GGUF:UD-Q4_K_XL` (5.13 GB) | card: 1.0 / 0.95 / 64; thinking off |

Server args (`serve_args`): `-hf <gguf> --jinja --no-mmproj -c 8192 -ngl <gpu_layers> --alias <profile> --host 127.0.0.1 --port <free>`. The profile key was renamed from `ministral-8b` in 0.2.0; `PRUNE_MODEL = "ministral-8b"` remains only for the legacy `local_ministral` provider.

## Run folder

```
runs/<YYYY-MM-DD HHMM> <collection>/
  RUN.json              version, collection, harvest record, FAST SOURCE.json, per-model gguf/sampling/status
  summary.md            status table, pairwise agreement, legend
  review.html           per-item view (0.3.0): abstract, candidates, each model's picks and rationales, MARC 650 generator
  disagreements.csv     UTF-8 with BOM (Excel); item_title, drum_link, <model> result, <model> kept, item_id
  <profile>/runlog.jsonl, candidate_sets.jsonl, server.log
```

Run-log records gained `item_title` in 0.2.0 (additive).

## Tests

```
python -m pytest tests
```

**100 passed, 5 failed, 1 skipped** on this tree (0.2.0 had 96 passed; 0.3.0 adds 3 in `test_report_html.py` and 1 in `test_workflow.py`). The five failures and the skip are pre-existing tests (left unmodified) that hard-code absolute fixture paths:

| Needs | Affected tests |
|---|---|
| `/home/claude/fast_topical_sample.jsonl` (20-record sample) | 4 in `test_indexing_phase2.py`; `test_retrieve_phase4.py::test_full_path_against_real_harvest` |
| `/home/claude/harvest_extract/harvest` (99-item pilot harvest) | `test_retrieve_phase4.py::test_full_path_against_real_harvest` |
| `/home/claude/data/FASTTopical.marcxml` | `test_parsing_phase1.py::test_all_sample_records_match_byte_for_byte` (skipped when absent) |

`test_report_html.py` covers the payload (categories agree/split/problem/none, rationales, a kept label missing from the candidate set) and the escaping of the embedded JSON. The page's JavaScript was checked separately in headless Chromium (filters, MARC scopes, Summary tab, a `</script>` in an abstract, phone width) and has no automated test.

`test_workflow.py` drives `fastsub setup`, `compare` (flags, prompts, cached items, a model that fails to start, missing llama-server, no terminal; `review.html` exists afterwards) and `report` (including a forced `report_html` failure: exit code 0, reason printed) through the real CLI with a synthetic MARCXML zip, a mocked DRUM API, and `fake_llama_server.py`. DRUM response shapes in the mock were confirmed against `api.drum.lib.umd.edu` on 2026-09-30 (collection JSON, `/pid/find?id=hdl:1903/10991`, `/discover/search/objects` paging: 99 items). Skipped on Windows (the fake-server wrapper is a shell script).

## Changes in 0.7.1 (2026-12-01)

The One item tab no longer comes back blank after a visit to Whole collection (reported: fill from DRUM, Thorough, review the results, switch tabs and back: an empty form).

- **The tab returns to where it was left.** Every item-tab page (form, progress, result) records itself in the browser tab's `sessionStorage` (`NAV_SCRIPT` in `web.page`); the One item link on the collection tab's pages points there. Pages carry `data-tab` on `<body>` and on the nav link.
- **The form keeps its draft.** Fields (including the hidden DRUM item ID, mode and model) are saved to `sessionStorage` on every edit (`DRAFT_SCRIPT`). The form's `data-draft` says what to do on arrival: `restore` (a plain visit), `server` (the page arrived filled in by DRUM fill, Edit and rerun or a validation message; that becomes the draft), `fresh` (`/?new=1`, now behind Clear and Describe another item: the draft is dropped). `sessionStorage` is per browser tab and ends with it.
- **Tests:** `test_web.py` +1 (the `data-draft` state for each way of arriving). The scripts were driven in headless Chrome through the reported sequence: back to the result page, then the form with the DRUM-filled item and Thorough, an unsubmitted edit surviving a tab switch and a reload, Clear staying clear. 192 passed, 6 skipped.

## Changes in 0.7.0 (2026-12-01)

Single-item entry becomes the main way in (direction of 2026-12-01: the LCGFT assistant's shape, one record at a time; collection runs stay). Mockup: the design canvas "FAST Subject Assistant — single-item form".

- **One engine, `engine.py`.** `run_item` (one item) and `run_collection` (a harvested collection) both retrieve with `SearchIndex.candidates` and run every model through one loop, `_run_models` (warm model first; a model that fails to start is recorded and the caller's `on_fail` decides whether to go on; Ctrl-C saves `RUN.json` and raises `RunInterrupted` carrying the run folder). `cmd_compare` now keeps only the prompting and printing and calls `run_collection`; the page's collection tab calls the same function. Single-item runs add `items/<id>.json` (the item in DSpace shape). `RUN.json` gains `mode` (`single_item` or `collection`; earlier runs have none and count as collection runs); single-item runs add `item` (`kind` form or drum, `query_source`, and for DRUM items `item_page` and `edited`) and `candidates`. Per model: `start_s` (0.0 when the model was already running), `server_log`, `results` (status counts), `judge_s`. `report_html._harvest_dir` reads a run's own `items/`, so `fastsub report <run>` and `review.html` work on single-item runs.
- **`entered_text`**, a fourth `query_source`: text typed or pasted into the form. A DRUM-filled item keeps its record's tier only while its text is unedited (line endings normalized); `report_html` labels it "Entered text".
- **`server.ModelPool`** keeps one llama-server running between uses and stops it before starting another model; `compare` closes it at the end, the page keeps it for the next submission. A run starts with the running model (`engine.order_models`). The server log is written to `<run>/<profile>/server.log` of the run that started the server; a run that reuses it records that path. A submission with no candidates starts no model and writes `no_candidates` records.
- **`web.py`** (`fastsub start`): `ThreadingHTTPServer` on 127.0.0.1, standard library only. One worker thread runs submissions in order and is the only code that touches the pool; the progress page refreshes every 2 s. Quick = one chosen profile; Thorough = every profile, with the vote rule (`prune_compare.suggested`) when three judge. The result page reads `report_html.build_payload` (one rationale parser for both pages), groups suggestions by facet with their MARC tag, and keeps the null results apart (judged none fit / no usable answer / no candidates). MARC lines are drawn in the page from the ticked boxes by the same rule as `review.html` ("--" → `$x`). The collection tab takes a collection link (Find: resolve, show the name and whether the items are already downloaded, with a "download again" box), the model choice, and runs `harvest_collection` when needed and then `run_collection` as a queued job; when it finishes the page opens the run's `review.html`, served with a return bar added in transit (the file itself is unchanged). Earlier collection runs are listed with their review pages. The result page shows long text once: the opening, then the rest revealed in place by a toggle (`aria-expanded`).
- **`drum.item_from_json`** (load_drum_item now wraps it), **`drum.item_from_form`**, **`harvest.resolve_item`** (item link, UUID or handle). `/core/items/<uuid>` is assumed to return the item shape the search endpoint embeds: not yet checked against the live API (api.drum.lib.umd.edu was unreachable from the build environment).
- **Requests** must carry this server's own host (127.0.0.1 or localhost with its port); posts with any other `Origin` (including `null`) are refused; run names are resolved inside `runs/` only. Pages send `Referrer-Policy: same-origin`: under `no-referrer`, Chrome sends `Origin: null` with form posts, which the first browser test of the page hit.
- **Tests:** `test_web.py` (16): form validation, quick run and warm reuse, recent items and refill, thorough vote with the running model first, a model that fails to start, none fit, no candidates, long text shown once, `review.html` on a single-item run, DRUM fill (item, collection refused, bad link, unedited tier kept), a collection run from the page (find, item link refused, no models, run, review page, cached items reused), host and origin checks, collection tab listing. Real server over a socket, real index from the synthetic FAST zip, `fake_llama_server.py`. The `test_workflow.py` compare tests pass unchanged through the engine. 191 passed, 6 skipped. The page was also driven in headless Chrome (form, thorough run, ticking an extra candidate redraws the MARC lines, the text toggle, a collection run from Find to review page, phone width).
- **Open:** MARC subfield codes. `parsing.py` keeps subdivision text and drops its code ($v/$x/$y/$z), so both pages write every subdivision as `$x`. Correct codes need the codes kept at parse time and a rebuild (P8); due with the facet registry, when Geographic (`$z`) headings arrive. The Quick default model is the first profile (Ministral 3 8B, the baseline) until the comparison settles the default. A collection run from the page and a single-item submission share one queue, so an item submitted during a collection run waits for it.

## Changes in 0.6.0 (2026-11-18)

Dense retrieval joins the pipeline, fused with TF-IDF (dense-retrieval plan, `claude/dense-retrieval-todo.md`; design approved 2026-11-18).

- **`fastsub/dense.py`.** The one home for dense code: `embed_text` (label plus variants; `context` mode kept for `compare_dense`), `query_text` (title, keywords, abstract once each), the cache (`<home>/vocabulary/dense/<model>-<mode>/embeddings.npy` float16 + `DENSE.json`), `cache_status`, `load_or_build_embeddings`, `dense_search`, `DenseIndex`, `open_dense`. `open_dense` never builds; it raises `DenseUnavailable` with the reason (optional install missing; not built; stale against the vocabulary). `compare_dense` now imports these instead of carrying its own copies.
- **Fusion** (`retrieve.fuse_rrf`, called from `retrieve_for_item` when `dense=` is given). Reciprocal rank fusion of the usage-reranked TF-IDF pool (`RETRIEVAL_POOL_N` = 100) and the dense top `DENSE_POOL_N` (50): score = Σ 1/(`RRF_K` + rank), `RRF_K` = 60. Ranks only, so TF-IDF scores and cosines are never compared. Ties break by TF-IDF rank, dense rank, label. Then `lift_plain_headings` and the cap, as before. A dense-only heading has `lexical_score` 0.0; `final_score` is the fused score. With `dense=None` the path is unchanged (all earlier retrieval tests pass untouched). An item with no title, keywords or abstract text for TF-IDF can still draw dense hits.
- **`FastCandidate.sources`**: `{"tfidf": rank, "dense": rank, "dense_score": cosine}` for whichever applies; written to `candidate_sets.jsonl`; `review.html` tags *meaning match* (dense only) and *words + meaning* (both), with both ranks in the tooltip.
- **`fastsub setup`** builds the embeddings when the `[dense]` extra is installed and the cache is missing or stale (`_setup_dense`), including on an already-set-up workspace, so existing users run `fastsub setup` once. A cache built by `compare_dense` in `label` mode is the same cache and is reused.
- **`fastsub compare`** opens the dense index unless `--no-dense` (testing option, for baseline runs); prints `Meaning search: on` or `off (<reason>)`; `RUN.json` gains `retrieval`: TF-IDF pool, top N, cap, `dense` (`enabled`, model, text mode, record count, source checksum, build time; or `enabled: false` with the reason), and, when on, `dense_pool` and `fusion`.
- **Tests:** `test_fusion.py` (6: RRF order and sources, determinism, fused retrieval, dense for text TF-IDF cannot use, lift and cap on the fused pool, `open_dense` reasons); `test_workflow.py` gains the CLI path (word search only with the reason, setup builds, fused compare records fusion and sources, `--no-dense`). `conftest.py` switches real dense off for every test (with the extra installed, `setup --yes` would otherwise download a model). 175 passed, 6 skipped.
- **First contact:** `fastsub setup` on the small candidate-record workspace built the embeddings with the real model (6,846 records, 13.9 s, CPU); fused retrieval on real items lifted headings both searches found and dropped word-only noise (`Hop flea-beetle`, `Garbage as feed` for the hip hop paper). The trial on the full index is the measurement.
- **Defaults** (`constants.py`): `DENSE_MODEL` all-MiniLM-L6-v2, `DENSE_TEXT_MODE` label, `DENSE_POOL_N` 50, `RRF_K` 60.

## Changes in 0.5.2 (2026-11-18)

Three defects found by `audit_pool`'s first real run (2026-11-18 21:53, 281 items). **The index must be rebuilt** (`fastsub setup --rebuild --fast-file …`); `load_index` now refuses the old one.

- **Tokenizer split FAST's subdivision separator wrongly.** `_TFIDF_PARAMS["token_pattern"]` was `\b\w[\w'-]*\b`, which keeps hyphens inside words and so read `--` as part of one: `Dung beetles--Ecology` indexed as `dung` + `beetles--ecology`, `Excavations (Archaeology)--Maryland--Annapolis` as `excavations`, `archaeology`, `maryland--annapolis`. The word before each `--` and every subdivision never matched an item's words (confirmed in a built vocabulary: thousands of `x--y` tokens). Now `\b\w[\w']*(?:-\w[\w']*)*\b`: single hyphens and apostrophes stay inside words (`self-esteem`, `women's`), a double hyphen separates. Applies to query text too (same vectorizer). Every retrieval number before 0.5.2 was measured with the old tokens.
- **Stale index guard.** `load_index` raises `StaleIndexError` when the saved vectorizer's parameters differ from `_TFIDF_PARAMS` (`stale_params`); the CLI and both helpers print its message. P8 was a reminder; it is now a check.
- **Plain headings displaced by their own subdivisions.** 312 plain headings in 187 of 281 items were in the 100-row pool and missing from the top 30 while their subdivisions were in it (63 removed by the cap, 249 outscored; in 247 the best subdivision's lexical score was higher). Examples: `Dung beetles` at rank 4 for "Dung Beetles and Microbial Decomposition", `Human trafficking` at rank 9 for "Human Trafficking", `Cochlear implants` at rank 4. `retrieve.lift_plain_headings` (called inside `cap_per_base_label`) moves each group's plain heading to the group's best position, so a capped group keeps its plain heading and its best two subdivisions. No index change. With the tokenizer fixed, `base_label` ×2 may no longer be needed; it stays until a rerun shows otherwise.
- **Veto reads variants.** `audit_pool.vetoed` counts the label and variants as the candidate's text, since TF-IDF matched on both. Headings such as `Cooking, American--Western style`, none of whose label words occur in an item, had survived the veto in unrelated "United States" items.
- Tests: `test_tokenization.py` (3), lift tests in `test_phase4_revisions.py` (3), variant veto in `test_audit_pool.py`. 168 passed, 6 skipped. Proven on the small candidate-record workspace: the old index is refused; after rebuilding, the audit runs clean and displacement is 0 (guaranteed by the lift; the informative rerun is on the real index).

## Changes in 0.5.1 (2026-11-18)

Dense-retrieval comparison, a read-only proof outside the pipeline. Plan and decision record: `claude/dense-retrieval-todo.md` in the Claude project.

- **`fastsub/compare_dense.py`** (`python -m fastsub.compare_dense RUN_DIR [RUN_DIR ...]`). Lifts the LCGFT tool's SBERT backend (`all-MiniLM-L6-v2`, L2-normalized embeddings, dot-product search) and asks what it retrieves for the items of existing runs. TF-IDF candidates come from `retrieve_for_item` and the 100-row pool from `search_tfidf`, exactly as `compare` produces them; votes come from `prune_compare.suggested`. Writes `<home>/dense-compare/<stamp>/`: `summary.md`, `additions.csv` (every dense-only heading, marked `pool_below_cut` or `not_retrieved`), `items.csv`, `COMPARE.json`.
- **Embedding text.** `label`: label plus variants. `context`: plus broader labels, which `compose_text` leaves out of TF-IDF documents (they cross facets) but which are the only context a FAST label has for an embedding. `--text both` (default) builds and compares both. Item text is title, keywords and abstract once each: `compose_query`'s repetition is a TF-IDF device, and the model reads at most 256 word pieces (confirmed: `max_seq_length` 256, dimension 384).
- **Cache.** `<home>/vocabulary/dense/<model>-<mode>/embeddings.npy` (float16) and `DENSE.json` (model, mode, record count, the index's FAST source SHA-256). A mismatch triggers a rebuild. Ranking always uses the float16 values, so a build run and a cached rerun are identical (an earlier draft ranked with float32 on the build run and differed from its rerun by one row; caught by diffing the two).
- **Optional dependency.** `pip install -e ".[dense]"` adds `sentence-transformers` (and torch). The pipeline does not import the module.
- **Proven on:** a workspace whose vocabulary is the 6,846 unique FAST records in the 2026-10-21 runs' candidate sets, with the 281 items rebuilt from the review payloads; real model on CPU, 8.3 s (label) and 13.2 s (context) to encode, whole run 38 s. Its numbers are not findings: a vocabulary made of TF-IDF candidates biases every comparison. The real run needs the full index.
- Run folders are accepted by name (resolved in `<home>/runs`) or by path (`resolve_run_dir`).
- Tests: `test_compare_dense.py` (8, stand-in encoder, no download).
- Real run (2026-11-18, the user's machine, full index, 281 items): GPU encode 40.6 s (label) and 43.8 s (context), 0.074 s per item. Results and reading: `claude/dense-retrieval-todo.md`.

**`fastsub/audit_pool.py`** (`python -m fastsub.audit_pool RUN_DIR ... --geo-file FASTGeographic.marcxml[.zip]`), read-only. Two checks on the real pool, one pass:
- *Displaced main headings:* a plain heading in the 100-row pool, missing from the top 30, while subdivisions of its base label are in it; classified `cap` (removed by `cap_per_base_label`) or `score` (ranked below 30 before the cap). Tests the hypothesis that `compose_text`'s `base_label` ×2 for subdivided records, against variant dilution of the plain heading, lets `X--Y` outscore `X`.
- *Crowding:* the mode-C Geographic veto (ruling of 2026-11-18) applied to the reranked pool before the cap, as the facet plan places it; counts surviving slots, then re-queries with the mentions blanked and compares (open item B of the facet plan).
- The matcher reproduces the 2026-11-18 mode-C audit exactly (378 vetoed rows, row for row) reading the OCLC zip directly. Proven end to end on the small candidate-record workspace (20 s, 17 s of it reading the Geographic file). Its matcher is the one the pipeline will take when the facet registry is built.
- Writes `<home>/pool-audit/<stamp>/`: `summary.md`, `displaced.csv`, `crowding.csv`, `AUDIT.json`. No new dependencies.
- Tests: `test_audit_pool.py` (5). Suite: 162 passed, 6 skipped.
- Delivery note: PR #4 was merged with its first commit only; the run-name fix and `audit_pool` were pushed to its branch afterward and reached `main` through PR #5. Rule: before pushing to an existing PR's branch, check the PR is still open (`GET /pulls/N`, `state`); if it is merged or closed, open a new PR.

## Changes in 0.5.0 (2026-11-18)

Prune prompt redrafted for 4–8B models, from the 2026-10-21 three-model runs (Library Award for Undergraduate Research, UMD General Research Works, History Research Works; 281 items).

- **`prune.build_prune_prompt`** order is item → candidates → task. Item fields are labeled `Title`, `Keywords`, `Abstract` (`(none)` when empty). Instructions are short and positive only: most candidates will not fit, one to five usually fit, choosing none is correct, and the rationale copies the item's own words. Removed: the FAST background sentence, the exclusion wording ("lexically close", "do not list exclusions"), and the `query_source` label. Qwen echoed the exclusion wording back as rejection rationales inside its kept list (64 of 823 kept headings; 52 of them in 4 answers that annotated nearly the whole list). `query_source` stays in the run data as the reviewer's confidence flag.
- **`PRUNE_MAX_SELECTED = 10`** caps the constrained schema's `maxItems` (`providers.selection_schema`), so a whole-list answer cannot be generated. Gemma's largest answers ran 11–13. The cap applies to constrained decoding only; `_parse_llm_output` does not enforce it on `--no-schema` or legacy responses.
- The response key stays `rationale`, so `report_html` and `prune_compare` read runs unchanged.
- Tests: the three prompt tests now check the new contract (no exclusion vocabulary, section order, `Abstract: (none)`, no `query_source`); one schema test covers the cap. 133 passed, 6 skipped (0.4.0 tree: 130 passed, 6 skipped).
- Not yet verified on a live `llama-server`. Compare it against the 2026-10-21 baseline (whole-list answers, self-exclusion rationales, boilerplate-only headings, empty rate) before deciding anything that depends on it.

**No-abstract items (rulings of 2026-11-18).**

- Tier 3 is now `title_subjects`. An item with no abstract and no description of at least `MIN_DESCRIPTION_LEN` characters is searched and judged on its title and keywords only, and the prompt shows `Abstract: (none)`. `drum.load_drum_item` sets the tier itself. `compose_query_input` and `COLLECTION_FALLBACK_WEIGHT` are removed. Reason: in the 2026-10-21 Library Award run, 20–33% of the headings each model kept on its 40 fallback items traced only to the collection's submission notice. Examples are `December`, `Library directors` and `Undergraduate libraries`, and the models cited that notice as item content.
- `query_source` labels no longer misreport. In 0.4.0, every no-text item was labeled `collection_description`, even when the collection had no description.
- The run log records each item's `query_source`, and `review.html` (`report_html` 1.1) reads it from there. Logs from before 0.5.0 have no `query_source`. For those runs the page applies the old rule: an item with no text of its own shows the collection description it was searched with, labeled `collection_description`, or `title_subjects` when the collection had none.
- Collections are still fetched and stored (`collection.json`) for their name and for pre-0.5.0 pages. `verify_phase4_revisions --collection-json` is accepted and ignored.
- Tests: 139 passed, 6 skipped. New `test_drum_tiers.py`, three `report_html` tier tests, and the end-to-end test's no-abstract item now carries a keyword and is checked for title-and-keyword retrieval.
- Not run against the real index from this environment. The next `fastsub compare` is the first real-data test.

**Prune and report (rulings of 2026-11-18).**

- **Self-rejecting answers are `rejected`.** `prune.self_rejection` looks in each rationale for a phrase from `SELF_REJECTION_PHRASES` ("incorrectly included", "does not describe", "is excluded", …). If one appears, the model's whole answer for the item is dropped, and the phrase is recorded in `PruneOutcome.error`. A mismatched answer now also records its reason. The phrase list was checked against all 813 kept answers in the 2026-10-21 runs: it matches 35 (Qwen 27, Ministral 6, Gemma 2), and every match read as a self-rejection.
- **Vote rule.** `prune_compare.suggested(recs)` applies only when at least `VOTE_MIN_MODELS` (3) models judged the item. A judgment is `ok` or `empty`; `rejected` and `error` don't count. A heading is then suggested at `VOTE_MIN_VOTES` (2) or more votes, and the rest are set aside. With fewer judging models, every kept heading stands. On the 2026-10-21 answers, before self-rejection: 2,259 kept headings, 1,175 suggested, 1,084 set aside.
  - `summary.md` gains a vote table when three or more models ran.
  - `review.html` lists suggested headings, then set-aside ones (dimmed), and the MARC lines default to "suggested (2+ votes)".
- **Context line.** A candidate with no broader or related term now reads `(no broader term)`.
- **Review text.** The page and the summary legend describe `rejected` by its recorded reason.
- Tests: 149 passed, 6 skipped. New `test_votes.py`, four prune tests, and one `report_html` vote test. The page was driven in headless Chrome on the rebuilt 2026-10-21 Library Award page with no script errors.

## Changes in 0.3.0

- **`report_html.py`** writes `review.html` into the run folder. `build_payload(run_dir, title, items_dir)` reads `RUN.json`, each model's `runlog.jsonl` and `candidate_sets.jsonl`, and the item records (abstract, subjects, DRUM link); `write_html` embeds that payload as JSON (`</` escaped as `<\\/`) in one HTML file with inline CSS and JS, no network calls, light and dark themes. Item categories: agree / split / problem / none, computed from the per-model `PruneOutcome.status` and kept labels. Model display names come from `providers.PROFILES` and abstract and tier context from `drum`; both lookups are wrapped so a missing piece degrades the page and never stops it.
- **Two entry points build the page, so a stale or partly replaced install still reports a reason.** `prune_compare.write_report` calls `write_html` inside try/except and logs a warning on failure. `cli._ensure_review` runs after it in `compare` and `report`: it returns the existing page, or builds one and prints `review.html could not be written: <ExceptionType>: <message>` with the `python -m fastsub.report_html` command for the full traceback. With an older `prune_compare.py` (no hook), `_ensure_review` alone produces the page.
- `compare` offers to open the page in the default browser (`webbrowser`), or the results folder when the page could not be built.
- Version bumped to 0.3.0 so `fastsub --version` identifies the running install.
- **Install pitfall.** `pip install .` copies the package into site-packages. Edits in the source folder reach the `fastsub` command only after a reinstall; `python -m fastsub` from the source folder runs the source copy. Development installs use `pip install -e ".[test]"`.
- The page records no decisions. The planned step 4 (accept/reject per heading, exported as the Phase 6 `decision` column and the Phase 7 ground-truth set) builds on `build_payload`.

## Changes in 0.2.0

- **Collection description bug fixed** (`drum.collection_from_json`). The pilot collection has no `dc.description.abstract`; its description is `dc.description`, stored as HTML. The old abstract-only read would have returned `None` against live DRUM, leaving all 11 tier-3 items with no text. The Phase 4 test missed it because its collection text was copied from the public page by hand. Now: abstract, else description, tags stripped and entities decoded.
- LCGFT dependency removed: `save_index`/`load_index` and `search_tfidf` lifted from `lcgft` (MIT, same author). On-disk index format unchanged. `search_tfidf` differences: `facet_filter` matches `term["facet"]` (the old `discipline_filter` matched a key FAST terms lack); no-op `include_deprecated` dropped. Checked identical to the originals (ids and scores) on synthetic queries.
- `prune_batch(progress=...)` callback (additive).
- `prune_compare` lost its `run`/`report` argparse CLI (superseded by `cli.py`); gained `write_report`, `load_run_dir`, a legend, and title/link columns in the disagreement CSV.
- `requirements.txt` removed; `pyproject.toml` is the single dependency list.

## Open, not decided

- **Sampling defaults.** Project rule is temperature 0.0; the Qwen and Gemma profiles carry their cards' values. `--set temperature=0` tests the alternative.
- **Qwen `presence_penalty=1.5`** inside an enum-constrained array may bias sibling choice among long shared-prefix labels. A/B at 0.
- **`__init__.py` exports** for the Phase 5 names (`PruneOutcome`, `prune_item_detailed`, `ProfileProvider`, `PROFILES`).
- **Default provider.** `PRUNE_PROVIDER` stays `local_ministral` until the comparison settles one.

## Not verified

- No real llama.cpp build has run these profiles. Confirm on a live server: `-hf` downloads for all three GGUFs, `--no-mmproj`, `--jinja`, `--alias`, `/health` readiness, per-request `chat_template_kwargs`, and `response_format` json_schema with an array root.
- The OCLC download (`fastsub setup` without `--fast-file`) and the live DRUM fetch have not executed from this build environment (both hosts blocked here); both are tested against mocks of the confirmed shapes.
- Windows: `os.startfile`, process-group termination and `winget` install are untested.
- The comparison itself (3 models × 99 items, plus a `--no-schema` ablation) has not been run.

## Provenance

Assembled from the project files as reconciled on 2026-09-30; 0.3.0 adds `report_html.py`, `tests/test_report_html.py`, the hook in `prune_compare.py`, `_ensure_review` and the browser prompt in `cli.py`, two assertions and one test in `test_workflow.py`, and the version string. `retrieve.py`, `__init__.py` and `test_prune_phase5.py` originate in the FAST-branch chat; `constants.py`, `prune.py`, `drum.py`, `indexing.py`, `retrieve.py` carry this session's additive or noted changes; `providers.py`, `prune_compare.py`, `cli.py`, `workspace.py`, `fastdata.py`, `harvest.py`, `server.py`, the new tests and both docs are new this session.

FAST data: OCLC, ODC-By; attribution required in any writeup.
