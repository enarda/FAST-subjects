# Phase 4 addendum — retrieval revisions (v0.4.0: code and unit tests done; real-index verification pending)

*Cut from `phase4_preview.csv` (99 items, Archaeology in Annapolis) and `candidate_sets.jsonl` (14 items, The 1856 Project Research; byte-identical across the three model runs, md5 `1cb09450…`), both retrieved against the 440,612-record index built with `_TFIDF_PARAMS` as of v0.3.0. Addendum to `fast-subject-assistant-todo.md` Phase 4 (the todo itself is untouched, as with the Phase 5 addendum). Approved order: R1 → R2 → R3, then rerun the model comparison.*

*2026-10-01 status: R1–R3 implemented in `claude/constants.py`, `claude/indexing.py`, `claude/retrieve.py` (package root: `fastsub/`), 30 new tests in `claude/test_phase4_revisions.py` pass. The raw `fast_topical.jsonl` and the built index are not in the build sandbox (the todo's Phase 5 note says the index "wasn't saved anywhere"), so the rebuild and the 99 + 14 rerun are **not yet done**. `claude/verify_phase4_revisions.py` produces the before/after report in one command once an old index, a new index and the harvest are available.*

## Why retrieval comes before the model comparison

Most 1856 Project candidate sets contain little a cataloger would keep, so the comparison's *ok* rate rewards permissiveness. Qwen's 43% empty may be the most accurate behavior on this input. The comparison is not readable until candidates improve.

| Signal (v0.3.0 baseline) | 1856 Project (n=14) | Annapolis (n=99) |
|---|---:|---:|
| Rows whose label contains *of the / and the / in the / to the …* (phrase list) | 47.9% | 30.6% |
| Same, as "two adjacent stop-word tokens" (the definition `verify_phase4_revisions.py` uses) | 51.0% | 35.8% |
| Rows whose label recurs in ≥25% of items (query-independent hubs) | 15.0% | 13.9% |
| Items whose #1 candidate changes under usage rerank | 9 | 56 |
| Items where one base_label fills ≥8 of 30 slots | 4 | 33 |

## R1 — Stop words in `_TFIDF_PARAMS` (Phase 2 index + query) — **implemented; verification and edge-word decision pending**

Cause: `_TFIDF_PARAMS` set no `stop_words`, and `max_df=0.8` never fires against 440K short label documents. Short labels built from function words score high against long queries full of the same words. Hubs: `At (The English word)` 43/99 items, `This is the Place Monument (Utah)` 31/99, `Children of the mentally ill` 28/99, `Slavery and the church--*` 7/14, `That (The English word)` 4/14.

- [x] `stop_words=sorted(_STOP_WORDS)` added to `_TFIDF_PARAMS`. Symmetric by construction: sklearn applies it inside the same analyzer at `fit_transform()` and `transform()`, and the pickled vectorizer carries it. Tested: analyzer output, fit/transform symmetry after a pickle round trip, no sklearn stop-word consistency warning.
- [x] List: the 154-word English set from `drum_resolve.py` (`_NLTK_FALLBACK`), embedded in `indexing.py`.
  - **Correction to the earlier draft of this doc**, which said to keep the "NLTK-then-fallback pattern" and keep the list identical to NLTK's. The embedded list is NLTK's English list plus `also` and `among`, so the two are not identical, and an NLTK lookup would build different vocabularies on machines with and without the corpus. v0.4.0 embeds the list and does no NLTK lookup, so a build is the same everywhere.
  - Left out, with reasons: `_NLTK_FALLBACK_ES` (collides with English FAST content: `sea`, `sin`, `son`), `_DOMAIN_EXTRAS` (erases FAST label content: `literature`, `information`, `evidence`, `work`, `form`, `review`), the `len ≥ 4` rule and `_SHORT_ACRONYMS` (would drop `art`, `law`, `war`, `sea`, `oil`, `tax`). Tested.
- Consequence to know: sklearn removes stop words before it forms bigrams, so a bigram can bridge a removed word. `Children of the mentally ill` indexes as `children`, `mentally`, `ill`, `children mentally`, `mentally ill`.
- [x] `unretrievable_terms(matrix, metadata)` added to `indexing.py`; `build_tfidf_index(verbose=True)` prints the count and the first 20. A label made only of stop words has an empty row and can never be retrieved. Synthetic check: `As if` and `To be or not to be` are caught.
- [ ] *Pending, decided from the report:* the list carries `will`, `can`, `own`, `over`, `under`, `no`, `not`. Kept whole for v0.4.0. `verify_phase4_revisions.py` prints how many active labels contain each, with examples.
- [ ] Rebuild the index (an index built before v0.4.0 has no stop words; `load_index()` loads it without complaint, so the old one would silently keep running). Rerun all 99 + 14 items.
- [ ] Verify: hub share falls from 13.9% / 15.0%; the named hubs leave the top 30; the unretrievable list is read; function-word-pair share falls from 51.0% / 35.8%.
- Optional, novel (Claude's proposal, not approved): a query-side-only filter for DRUM report boilerplate (`phase`, `report`, `preliminary`, `interim`, `draft`, `final`, `testing`). Asymmetric, index untouched. Hold until R1–R3 are measured.

## R2 — Usage rerank strength — **implemented: `RERANK_BETA` 0.15 → 0.05 (approved: "Lower beta is fine")**

`final = lexical × (1 + beta × log1p(usage_wc))`. At 0.15 the multiplier spans 1.00× to 2.04× (usage capped at 999); at 0.05 it spans 1.00× to 1.35×. Fork (b), usage as a tiebreak only, was not taken: it changes `rerank_by_usage()` semantics and tests, and (a) keeps one constant and the same monotonic contract.

Offline re-score of the stored candidate sets (the 30 rows each set holds; the 100-row pool was not saved, so which rows enter the top 30 can differ on a real rerun):

| | 1856 (n=14) | Annapolis (n=99) |
|---|---:|---:|
| #1 flips vs lexical order, beta 0.15 (reproduces the 9 and 56 above) | 9 | 56 |
| #1 flips, beta 0.05 | 5 | 30 |
| #1 flips, beta 0.02 | 3 | 15 |
| Lexical top-5 still in final top-5, beta 0.15 → 0.05 (mean of 5) | 2.36 → 3.86 | 2.93 → 3.94 |

Item `b8f7527a`: `Enslavers` finishes 20th at 0.15 and 5th (its lexical rank) at 0.05.

- Observation, not acted on: 30/99 Annapolis items still change #1 at 0.05. Within one set the lexical scores often sit within a few percent of each other, so a modest boost reorders near-ties, which is what a usage prior is for. Whether those reorderings help is a question for the review report; if they hurt, 0.02 or fork (b) are the next steps.
- [ ] Verify on the real rerun with the pool intact.

## R3 — Per-base_label cap in the top 30 — **implemented as approved; one finding for you**

`MAX_PER_BASE_LABEL = 3` in `constants.py`; `cap_per_base_label()` in `retrieve.py` runs after rerank and before truncation to `CANDIDATE_TOP_N`, so the 100-row pool backfills. Rank order is preserved. `max_per_base=0` or `None` disables it. Tested: cap, backfill, fewer-than-30 when the pool can't backfill, `label` fallback when `base_label` is missing, end to end through `retrieve_for_item()`.

Offline, on the stored top-30 sets (no backfill possible here): cap 3 would cut rows in 9/14 and 52/99 items, mean 4.1 and 4.7 rows; the largest single base_label in a set is 19 (1856) and 26 (Annapolis).

- **Finding, Claude's, and it bears on what you approved.** The cap keeps the three best-scoring rows of a base_label by final score. The bare base heading (`Excavations (Archaeology)`) is often not among them, because subdivided records carry the base label in their text three times over (`LABEL_WEIGHT` plus `BASE_LABEL_WEIGHT`) and tend to outscore it. In the stored sets, 44 base groups have more than 3 rows and contain the bare heading; in 14 of those (32%) the bare heading ranks below the third and would be cut while three subdivisions survive.
  - Fork: (a) as implemented, or (b) the bare heading always takes the first slot of its group when it is in the pool and counts toward the 3. **Lead: (b)**, a few lines in `cap_per_base_label()`, same constant. The bare heading is the one a cataloger can apply most widely, and Phase 5's `base_label` join resolves context from it.
  - Not implemented: it departs from the approved spec, so it waits on you.
- [ ] Verify on the real rerun: no item exceeds 3 rows per base_label; 30 rows per item wherever the pool allows (`items_under_top_n` in the report counts the rest).

## Verification state

- 30 new tests in `claude/test_phase4_revisions.py`: pass.
- Existing unit assertions that touch the changed code (the four `rerank_by_usage` tests, `compose_query` weights, `_TFIDF_PARAMS["strip_accents"]`, the diacritic preprocessor test) were re-run against v0.4.0 and hold. Not run: `test_full_path_against_real_harvest` and the sample-based Phase 2 tests, whose fixtures (`fast_topical_sample.jsonl`, `harvest_extract/`) are not in this sandbox.
- `verify_phase4_revisions.py` smoke-tested end to end on synthetic indexes (old vs new params, harvest dir, collection JSON). It has not touched real data.

## Then — rerun the model comparison on the new candidates

- [ ] One combined `fastsub report` across the three run folders, so the agreement table and disagreement CSV populate. The current `summary.md` files are three single-model reports.
- [x] **Sampling — closed (2026-10-01): each model runs at its model card's recommended values** (Qwen `temperature=0.7, presence_penalty=1.5`; Gemma `temperature=1.0`; Ministral `0.0`). Reasoning: the comparison picks a default, so each model is measured as it is meant to be run. Consequence: run-to-run variance is part of each model's measured behavior. Claude's suggestion, not decided: 2–3 repeats per non-zero-temperature model to size that variance.
- [ ] Per-item outputs (`review.html` or the run folders) are needed to judge picks; the summaries show only how much each model kept.
- [ ] Check Ministral's 1 rejected + 1 truncated item against the run log; likely the same item hitting `PRUNE_MAX_TOKENS` mid-JSON.
