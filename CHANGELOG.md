# Changelog

## 0.8.0 (2026-12-04)

Prepared for open-source release: the code rebuilt around what it does, with behavior unchanged except where noted.

**Changed**

- The single-item page writes MARC lines by the same rule as the review page: first indicator `#` on 648/650/651/655 and `_` (left for the cataloger) on 600/610/611/630. It previously wrote `_7` on every tag. Both pages now receive finished lines from one function (`marc.py`).
- A saved index no longer carries the empty `resource_type_disciplines` key. Indexes built by earlier versions load unchanged.
- The review page no longer reconstructs the collection-description tier for runs made before 0.5.0; those items show as title and keywords only.
- `review.html` names the tool as `fastsub 0.8.0` and carries the tier labels in its data.

**Renamed** (modules named for what they hold)

| Was | Now |
|---|---|
| `parsing` | `fast_records` |
| `indexing` | `index` |
| `fastdata` | `vocabulary` |
| `providers`, `server` | `models` |
| `prune_compare` | `runs` |
| `report_html` | `review_page` |
| `harvest` | `drum` |

New: `items.py` (the item and its tiers, moved out of `drum`), `marc.py`.

**Removed**

- The `local_ministral` provider and its settings (`PRUNE_PROVIDER`, `PRUNE_LOCAL_ENDPOINT`, `PRUNE_MODEL`). Every model runs through a profile.
- `facet_filter` on word search (unused), `build_replaced_by_map` (unused; `replaced_by` stays in the records), the rerank's internal assert, `verify_phase4_revisions.py` (a one-time check for 0.4.0), `load_drum_collection`, the legacy model-name aliases.
- `compare_dense`, the study that compared meaning search with word search (its result is in `docs/DECISIONS.md`), and the `context` text mode only it used.
- `data/` (a stats file and a 0.3.0 preview CSV) and the phase documents. Their reasoning is in `docs/DECISIONS.md`; their history is in git.

**Added**

- The `api` model, which replaces the reserved `api` provider flag: a remote OpenAI-compatible endpoint set by `FASTSUB_API_ENDPOINT`, `FASTSUB_API_MODEL` and `FASTSUB_API_KEY`, chosen with `fastsub compare --models api`. It needs no llama.cpp, is never part of "all", and is not yet offered on the single-item page.
- `LICENSE` (MIT), `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`, `ROADMAP.md`.
- Tests grouped by module (`test_index`, `test_retrieve`, `test_items`, `test_models`, `test_runs`, `test_marc` new). Only the record reader's check against the real FAST file needs files outside the repository; it reads them from `$FASTSUB_TEST_DATA` (default `tests/data/`).

## 0.7.1 (2026-12-01)

- The One item tab returns to where it was left after a visit to Whole collection, and the form keeps an unsubmitted draft (per browser tab, `sessionStorage`). Clear and Describe another item start blank.

## 0.7.0 (2026-12-01)

Single-item entry becomes the main way in.

- `fastsub start` opens a page on this computer: describe one item (or fill it from a DRUM link), choose Quick (one model) or Thorough (all three, with the vote), and get headings with reasons and MARC lines. A Whole collection tab runs collections from the same page.
- One run engine (`engine.py`) for single items and collections. `RUN.json` gains `mode`; single-item runs keep the item in `items/`.
- A fourth tier, `entered_text`, for text typed into the form.
- One model server stays running between uses and is stopped before another starts.
- The page answers only requests for its own host and refuses cross-origin posts.

## 0.6.0 (2026-11-18)

- Meaning search (optional extra `[dense]`), fused with word search by reciprocal rank fusion. `fastsub setup` builds the embeddings; `compare --no-dense` runs word search alone. Candidates record which search found them, and the review page tags them.

## 0.5.2 (2026-11-18)

The index must be rebuilt (`fastsub setup --rebuild`).

- Token pattern: FAST's `--` now separates words. Before, the word before each `--` and every subdivision could never match.
- `load_index` refuses an index built with other analyzer settings.
- A base label's plain heading moves up to its group's best position before the cap, so it is no longer displaced by its own subdivisions.

## 0.5.1 (2026-11-18)

- `compare_dense` and `audit_pool`: read-only studies over existing runs.

## 0.5.0 (2026-11-18)

- Prompt rewritten for 4-8B models: item first, task last, positive instructions only.
- At most 10 headings per constrained answer.
- Items without an abstract or a long description are searched on title and keywords only (the collection-description tier is removed). The run log records each item's tier.
- Answers whose rationales argue against their own headings are rejected.
- The vote: with three judging models, a heading needs two votes to be suggested.

## 0.4.0 (2026-10-01)

The index must be rebuilt.

- Stop words in the index and queries.
- Usage rerank β lowered from 0.15 to 0.05.
- At most three candidates per base label in the top 30.

## 0.3.0 (2026-09-30)

- `review.html`: one self-contained page per run, item by item, with a MARC line generator.

## 0.2.0 (2026-09-30)

- `fastsub compare` and `fastsub report` start and stop `llama-server` per model and write the comparison.
- The collection description is read from `dc.description` when there is no abstract, with HTML stripped.
- Word search and index storage adapted from the LCGFT Cataloging Assistant (MIT, same author); the dependency on it removed.
- `pyproject.toml` is the single dependency list.
