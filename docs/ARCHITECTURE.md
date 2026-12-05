# Architecture

How the code is laid out, how an item moves through it, and where new parts go. The reasoning behind values and rules is in `DECISIONS.md`.

## The path of one item

```
FASTTopical.marcxml ──fast_records──> fast_topical.jsonl ──index──> TF-IDF index  (once: vocabulary)
                                                          └─dense─> embeddings     (optional)

DRUM record or form ──items──> item ──retrieve──> 30 candidates ──prune × each model──> outcomes ──runs──> run folder
                                        (word search, meaning search,          (models: one        (summary, CSV,
                                         usage rerank, fusion, lift, cap)       llama-server)        review page)
```

`engine.py` is the one engine. `run_item` (the single-item page) and `run_collection` (`fastsub compare` and the page's collection tab) both retrieve with `SearchIndex.candidates` and judge through one loop over the chosen models. Every run, of one item or a collection, leaves the same kind of run folder.

## Modules

| Module | Holds |
|---|---|
| `constants.py` | Every tunable and the version |
| `workspace.py` | The workspace folder layout (`~/FAST Subject Assistant` or `$FASTSUB_HOME`) |
| `fast_records.py` | Reading FAST MARCXML into normalized records |
| `index.py` | The text each heading is indexed as; building, saving and loading the TF-IDF index |
| `vocabulary.py` | Setup: download the FAST file, normalize, index, record its provenance (`SOURCE.json`) |
| `dense.py` | Meaning search: embedding text, cache, search |
| `items.py` | The item and its text tier; reading items from DSpace JSON or the form |
| `drum.py` | DRUM's addresses, API and JSON: resolving links, fetching collections and items |
| `retrieve.py` | The candidate headings for one item |
| `models.py` | The three local model profiles and the remote `api` profile, the request to a model, and the `llama-server` process |
| `prune.py` | Judging: context, prompt, validation, the run log |
| `runs.py` | Run folders: layout, status vocabulary, the vote, the report |
| `marc.py` | MARC subject lines |
| `review_page.py` | `review.html` for a run folder |
| `engine.py` | The run engine |
| `cli.py` | The `fastsub` command; all terminal prompting |
| `web.py` | The page (`fastsub start`): standard-library HTTP server on 127.0.0.1 |
| `audit_pool.py` | A read-only study over existing runs, outside the pipeline. It measured the plain-heading lift (DECISIONS.md) and is the instrument for two open items: the base-label weight and the Geographic veto (ROADMAP.md) |

## Where things live

Each piece of knowledge has one home:

- **Tunables:** `constants.py`.
- **Text tiers** (names, labels, the "searched on" wording): `items.TIERS`.
- **Model profiles** (GGUF, sampling, display name, size): `models.PROFILES`; the remote one, `models.api_profile`.
- **Statuses** (`ok`, `empty`, `rejected`, `error`, `no_candidates`) and which count as judgments: `runs.JUDGED`.
- **The vote:** `runs.suggested`.
- **MARC tags, indicators and subfields:** `marc.py`. Pages receive finished lines; neither page builds one.
- **DRUM endpoints and item links:** `drum.py`.
- **Run folder layout:** `runs.py` docstring.

## Run folder

```
runs/<YYYY-MM-DD HHMM> <collection or item>/
  RUN.json              version, mode, source, FAST provenance, retrieval settings, per-model status
  summary.md            status table, pairwise agreement, vote table, legend
  disagreements.csv     items where models differ (UTF-8 with BOM, for Excel)
  review.html           self-contained review page
  items/                single-item runs: the item, in DSpace shape
  <profile>/runlog.jsonl, candidate_sets.jsonl, server.log
```

`runs.write_report` writes `summary.md` and `disagreements.csv`, then the review page, and returns the page's error, if any, to the caller to show. A failure to build the page never loses the data files.

## Where new parts go

The shape has slots; most growth fills one.

| To add | Fill |
|---|---|
| A local model | An entry in `models.PROFILES` |
| A remote model | The `api` profile: `FASTSUB_API_ENDPOINT`, `FASTSUB_API_MODEL`, `FASTSUB_API_KEY` (DECISIONS.md: remote models) |
| A request shape other than OpenAI chat | A provider beside `models.ProfileProvider`, with the same `complete` and `complete_for_labels` |
| A text tier | A constant and an entry in `items.TIERS`, set where the item is made |
| An item source | A function in `items.py` returning the item dict with its tier |
| A facet | The facet in `fast_records.py`, its tag in `marc.TAG`, its file in `vocabulary.py` |
| A retrieval source | A ranked list fused in `retrieve.fuse_rrf` |
| A run artifact | A writer called from `runs.write_report` |
| A tunable | `constants.py`, with a pointer to its reasoning in `DECISIONS.md` |

## Development

```
pip install -e ".[test]"
python -m pytest
```

Tests run without network, GPU or a model: DRUM is mocked, `tests/fake_llama_server.py` stands in for `llama-server`, and meaning search is switched off unless a test turns it on (`tests/conftest.py`). One test reads files too large to ship: the full FAST MARCXML and a 20-record hand-checked sample of it. It checks the record reader against real data and is worth running when OCLC releases a new FAST file. It looks in `$FASTSUB_TEST_DATA` (default `tests/data/`) and is skipped when the files are absent.

Each test file covers one module or one path: `test_fast_records`, `test_index`, `test_items`, `test_retrieve` (word search, meaning search, fusion, rerank, lift, cap), `test_models`, `test_prune`, `test_runs`, `test_marc`, `test_review_page`, `test_audit_pool`, and end to end, `test_workflow` (the command line) and `test_web` (the page).

The page's JavaScript is checked by driving it in a headless browser; it has no automated test.

Environment: `FASTSUB_HOME` (workspace), `FASTSUB_LLAMA_SERVER` (path to `llama-server` when it is not on `PATH`), `FASTSUB_API_ENDPOINT`, `FASTSUB_API_MODEL` and `FASTSUB_API_KEY` (the remote model).

A run with the remote model alone needs no llama.cpp:

```
fastsub compare --models api
```

Developer entry points:

| Command | Does |
|---|---|
| `fastsub normalize SRC [OUT]` | FAST MARCXML to JSONL only |
| `python -m fastsub.review_page RUN_DIR` | Rebuild `review.html`, printing the full traceback on failure |
| `python -m fastsub.models serve PROFILE` | Print the `llama-server` command for running a model by hand |
| `python -m fastsub.audit_pool RUN_DIR ...` | Displaced plain headings and Geographic crowding in the candidate pool |
