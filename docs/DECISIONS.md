# Decisions

Why the tool is shaped the way it is. Code carries a short pointer (`DECISIONS.md#anchor`) where a value or rule depends on reasoning that would not fit in a comment. Each entry gives the decision, the evidence it rests on, and what would reopen it. Dates are when the decision was made; version numbers are the release that shipped it. History of how the code got here is in git and `CHANGELOG.md`.

Unless an entry says otherwise, the evidence comes from:

- the FAST Topical file, OCLC release of 2024-10-09: 486,765 records, 440,612 current and 46,153 retired;
- the pilot collection *Archaeology in Annapolis* in DRUM (99 items, handle `1903/10991`);
- the 2026-10-21 three-model runs (Library Award for Undergraduate Research, UMD General Research Works, History Research Works; 281 items).

## Scope

| Decision | Reason |
|---|---|
| Topical facet only | Form/Genre was examined and cut: its records carry a `155` and a `688` and nothing else. Name, place and date facets are string matching rather than subject judgment. See ROADMAP.md for the order in which other facets would come in. |
| No LCSH merge, no query expansion, no rules engine | An item's abstract closes most of the vocabulary gap that expansion would have covered. FAST is post-coordinated across facets, so there is nothing to assemble when suggesting. Inside Topical, subdivided headings (`!Kung (African people)--Economic conditions`) are pre-coordinated strings; the tool retrieves them whole. |
| WorldCat usage, not LC usage | LC counts are near zero across most of the vocabulary. |
| DSpace REST, not OAI-PMH | `oai_dc` flattens `dc.description.abstract` into a generic `description`, which loses the tier distinction below. |
| The tool never writes to DRUM | Suggestions go to a person. The review page and the CSV are the output. |
| Everything runs on the user's computer | Item text, the vocabulary and the models stay local. |

## Reading FAST records

`fast_records.py` was written against the real file. These details were found by reading records and differ from what the design assumed:

- **Chronological 5XX is `547`.** MARC 21 specifies `548`; the file never uses it. Both are mapped.
- **Three deleted leader codes:** `x` (45,241), `d` (243) and `s` (669, "heading split"). `c` and `n` are current.
- **Any `4XX` is a variant.** `447` occurs (19 records) though no facet table lists it; the rule is "tag starts with 4".
- **Name parts join with spaces** (`$a $b $c $d $n $p $q $t`), which keeps qualifiers such as `Afghan Wars (India : 1838-1919)`.
- **Text is stored NFC.** The MARCXML stores accented characters decomposed. Folding for search is a separate step at index time (#one-analyzer).
- **Wikidata ids need `$2 wikidata`.** A deleted record's `750` can carry `ind2="7"` with `$2 fast` and no `$1`.
- **`024 $a` is on every record**, so the canonical URI is read from it; rebuilding it from `001` is a fallback that has never fired.
- **`682` redirects** fill `replaced_by` (one or several targets) and a `deletion_note` that interleaves the note text and the target ids in document order.
- **`5XX` is split on `$w g`**: present is broader, absent is related. Each entry keeps its source facet.

Not read, and why it is safe to leave: `680` scope notes (811 records, 0.17%), `053` class numbers (17.7%), `780`-`785` subdivision cross-references, GND links (`700`-`751` with `$2 gnd`). The full parse was checked byte for byte against a 20-record hand-checked sample.

Retired records are kept in the normalized file and left out of the index, so `replaced_by` remains available to redirect a retired heading found on an item. That redirect is not built yet (ROADMAP.md).

## Item text tiers

An item is searched on its title, its keywords and one block of text. The text comes from the first tier that applies:

1. `item_abstract`: `dc.description.abstract`.
2. `item_description`: `dc.description`, when it is at least `MIN_DESCRIPTION_LEN` (200) characters. Shorter descriptions in the pilot collection were always administrative notes (presentation venue, "part of the State Circle Site, see also..."), checked against every item where both fields exist.
3. `title_subjects`: neither. The item is searched and judged on its title and keywords alone, and the prompt shows `Abstract: (none)`.

The single-item form adds `entered_text`, for text a person typed. A DRUM item loaded into the form keeps its record's tier while its text is unedited.

The tier is chosen once, when the item is made (`items.py`), and is written to the run log, so the tier a page shows is the tier the search used. Pilot distribution: 87 abstract, 1 description, 11 neither.

**Removed, 0.5.0 (E'Narda's ruling, 2026-11-18):** a fourth tier that searched items without text on their collection's description. In the 2026-10-21 Library Award run, 20-33% of the headings each model kept for those 40 items traced only to the collection's submission notice (`December`, `Library directors`, `Undergraduate libraries`), and the models cited that notice as if it were item content. The review page no longer reconstructs that tier for runs made before 0.5.0; such items show as `title_subjects`.

## Index text and the analyzer

### One analyzer

Each heading is indexed as its label three times (`LABEL_WEIGHT`), each variant twice (`VARIANT_WEIGHT`) and, for a subdivided heading only, its base label twice more (`BASE_LABEL_WEIGHT`). Subdivided headings are 59.2% of the vocabulary; a query naming the base concept would otherwise be diluted against `label--subdivision` read as one string. A heading with no subdivisions has `base_label == label`, so the extra weight would only inflate the label weight.

Broader and related terms are left out of index text: they cross facets and would bring place and name vocabulary into topical documents.

The fitted vectorizer is saved with the index and used for queries, so index time and query time share one analyzer by construction. Accent folding is scikit-learn's `strip_accents="unicode"` (NFKD, drop combining marks), checked character for character against the folding the design called for, including `ø`, `ł`, `Ju|'hoan` and `Z̳u'/wa-si`. `load_index` refuses an index whose saved parameters differ from the code's (`StaleIndexError`), so a changed analyzer cannot run silently against an old index.

### Stop words

154 English function words: NLTK's list plus `also` and `among`, embedded in the code so the index builds the same with or without NLTK installed. Before 0.4.0 the index had none, and short labels made of function words became hubs that matched long queries: `At (The English word)` in 43 of 99 pilot items, `This is the Place Monument (Utah)` in 31.

Left out on purpose: a Spanish list (collides with English content: `sea`, `sin`, `son`), domain words such as `literature`, `information`, `evidence`, `work` (they are FAST content), and a minimum word length (it would drop `art`, `law`, `war`, `oil`, `tax`). scikit-learn removes stop words before forming bigrams, so `Children of the mentally ill` indexes `children mentally`. A label made only of stop words can never be retrieved; `unretrievable_terms` lists them at build time.

### Token pattern

`\b\w[\w']*(?:-\w[\w']*)*\b`: single hyphens and apostrophes stay inside a word (`self-esteem`, `women's`), and FAST's `--` separates. Before 0.5.2 the pattern kept `--` inside a token, so `Dung beetles--Ecology` indexed as `dung` + `beetles--ecology`, and the word before each `--` and every subdivision could never match an item. Retrieval numbers before 0.5.2 were measured with the old tokens.

## Retrieval

### Pool size

Word search returns `RETRIEVAL_POOL_N` (100) hits before rerank, fusion and the cap; `CANDIDATE_TOP_N` (30) go to the models. The rerank only raises scores, so a heading ranked 31-100 can overtake one inside 30, and the cap frees slots that the pool refills.

### Usage rerank

`final = lexical × (1 + RERANK_BETA × log1p(usage_wc))`. WorldCat usage in this file tops out at 999. At β 0.15 the multiplier spanned 1.00-2.04 and changed the top heading in 56 of 99 pilot items; at 0.05 (E'Narda's choice, 0.4.0) it spans 1.00-1.35 and orders near-ties: 30 of 99. Usage scales a word-match score, so a heading with no word match gains nothing from it. Next step if reorderings hurt: β 0.02, or usage as a tiebreak only.

### Dense retrieval

Optional (`pip install ".[dense]"`). `all-MiniLM-L6-v2` encodes each heading as its label and variants (`DENSE_TEXT_MODE` "label") and the item as title, keywords and abstract once each, since the model reads at most 256 word pieces and TF-IDF's repetition is meaningless to it. Its top `DENSE_POOL_N` (50) join the word-search pool by reciprocal rank fusion, score = Σ 1/(`RRF_K` + rank) with `RRF_K` 60 (Cormack, Clarke and Buettcher, SIGIR 2009). Fusion uses ranks only, so TF-IDF scores and cosines are never compared. Ties break by word rank, then meaning rank, then label.

Evidence: a comparison of meaning search with word search (the study `compare_dense`, retired in 0.8.0 and kept in git history) on the full index and the 281 items of 2026-11-18 (GPU, 0.07 s per item). Meaning search found headings worded unlike the item (`Collective bargaining--Baseball` for a paper on baseball strikes) and pushed out word-only noise (`Hop flea-beetle`, `Garbage as feed` for a paper on hip hop). The embeddings are cached as float16 and ranked as float16, so a build run and a cached run give identical results. A "context" encoding (adding broader terms) was compared and not adopted.

### Base-label cap

At most `MAX_PER_BASE_LABEL` (3) candidates sharing a base label reach the top 30. Before 0.4.0 one base label filled 8 or more of 30 slots in 33 of 99 pilot items (up to 26): one item about African American archaeology got 21 `Excavations (Archaeology)--*` subdivisions and nothing about its own subject.

### Plain-heading lift

Before the cap, each base label's plain heading moves up to its group's best position. Subdivided headings carry the base label in their text five times (#one-analyzer), so `X--Y` routinely outscored `X`; with the cap, `X` was then cut while three subdivisions stayed. `audit_pool` on 281 items (2026-11-18) found 312 plain headings displaced this way in 187 items: `Dung beetles` at rank 4 for "Dung Beetles and Microbial Decomposition", `Human trafficking` at rank 9 for "Human Trafficking". The plain heading is the one a cataloger can apply most widely, and judging resolves context through it (#context-resolution). With the token pattern fixed (0.5.2), the extra base-label weight may no longer be needed; it stays until a run on the real index shows otherwise.

## Judging

### Context resolution

Each candidate's line in the prompt carries one context term, in this order: its own broader term; the broader term of its base label's plain record; a related term (labeled non-hierarchical); none. The prompt never implies a hierarchy that is not there.

The broader term alone was meant to be the context, and it is missing for most of what the models see: 94.3% of subdivided records and 66.5% of all current records have none. The base-label step brings coverage of the current vocabulary from 33.5% to 81.4% (no ambiguous matches). E'Narda accepted 81.4% as enough to proceed; the remaining 18.6% fall to a related term or none.

### Prompt

Item first (title, keywords, abstract, each labeled, `(none)` when empty), candidates second, task last: small models weight what they read most recently. Instructions are short and positive: most candidates will not fit, one to five usually do, choosing none is correct, and the reason should use the item's own words.

Removed in 0.5.0: a background sentence about FAST, the tier label, and every instruction about exclusions. Qwen3.5 4B echoed the exclusion wording back as rationales for headings it kept (64 of 823 kept headings; 52 of them in 4 answers that annotated nearly the whole list).

### Constrained output

The request carries a JSON schema whose `label` is an enum of the exact candidate labels, so a model cannot write a near miss (`Geophysical Survey` for `Geophysical surveys`). Before this, a near miss lost the whole answer under strict validation. `--no-schema` runs without it, as a baseline. Thinking is switched off for the models that think by default.

### Max selected

The schema allows at most `PRUNE_MAX_SELECTED` (10) headings, so a whole-list answer cannot be generated. Gemma 4 E4B's largest answers ran 11-13 headings. The limit applies to constrained output only.

### Strict validation

Every answer is checked on its own, constrained or not: a JSON list of `{label, rationale}`, every label a candidate word for word, every rationale present. Any failure rejects the whole answer and the item gets nothing from that model. Partial trust of a malformed generation is how wrong controlled-vocabulary output ships unnoticed; a blank is the intended failure.

The outcome keeps the reason apart: `ok` (kept headings), `empty` (judged that none fit), `rejected` (answer failed a check, with the reason recorded), `error` (no answer), `no_candidates` (the model was not asked). Only `ok` and `empty` are judgments.

### Self-rejection

A patch over model behavior, kept until the prompt or the models make it unneeded. Some answers keep a heading and then argue against it in its rationale ("is excluded", "does not describe"). If any rationale holds one of `SELF_REJECTION_PHRASES`, the whole answer is `rejected` with the phrase recorded. On the 813 kept answers of the 2026-10-21 runs the list matched 35 (Qwen 27, Ministral 6, Gemma 2), and every match was a self-rejection. Phrases that also occur in honest rationales ("unrelated to") are left out. Reopen when a prompt or model change brings matches to zero.

### Vote rule

When at least `VOTE_MIN_MODELS` (3) models judged an item, a heading is suggested when at least `VOTE_MIN_VOTES` (2) kept it; the rest are set aside, shown dimmed. With fewer judging models every kept heading is suggested. On the 2026-10-21 answers: 2,259 kept, 1,175 suggested, 1,084 set aside (E'Narda's ruling, 2026-11-18).

### Sampling

Each model runs at its model card's values (E'Narda, 2026-10-01): Ministral 3 8B at temperature 0.0, Qwen3.5 4B at 0.7 with presence penalty 1.5, Gemma 4 E4B at 1.0. The comparison picks a default, so each model is measured as it is meant to run, and run-to-run variance counts as part of its behavior. `--set temperature=0` runs the alternative.

## MARC lines

One function writes every MARC line, for the review page and the single-item page alike:

```
650 #7 $a Dung beetles $x Ecology $2 fast $0 (OCoLC)fst00000000
```

The tag follows the heading's facet (no facet reads as topical). The second indicator is 7, source in `$2`. The first indicator is blank (`#`) on 648, 650, 651 and 655, where MARC defines none; on 600, 610, 611 and 630 it carries information the FAST label does not (type of name; nonfiling characters), so the line leaves `_` for the cataloger. A heading of a facet with no tag gets no line, and the page counts it.

Every subdivision after `--` is written as `$x`. `fast_records.py` keeps subdivision text and drops its code, so `$v`, `$y` and `$z` cannot be told apart yet (ROADMAP.md). For the Topical file most subdivisions are `$x`, and the line is correct for them.

Before 0.8.0 the single-item page wrote `_7` on every tag; it now writes the same lines as the review page.

## Model choice

Three local models fit an 8 GB graphics card at 4-bit quantization (unsloth `UD-Q4_K_XL`): Ministral 3 8B (5.29 GB, the baseline), Qwen3.5 4B (2.91 GB), Gemma 4 E4B (5.13 GB; "4B effective" is compute, the file holds about 8B parameters). Each runs in its own `llama-server`, started on a free port so it does not collide with another local server; one model is loaded at a time, and the last one used stays running for the next single-item search. Retrieval runs once per comparison so every model judges the same candidates; a digest of each candidate set is logged and checked.

## Remote models

Some institutions do not allow AI models to run on their own computers, so the judging step has to be able to call a model elsewhere (2026-12-04). The tool keeps one slot for that, the `api` profile, built from three environment variables: `FASTSUB_API_ENDPOINT` (an OpenAI-compatible chat-completions URL), `FASTSUB_API_MODEL` (the model to run there) and `FASTSUB_API_KEY` (sent as a bearer token, never written to a run folder). The request is the one the local models get, with the same constrained-output schema, and the answer goes through the same strict validation, so a remote model can suggest only what the candidate list holds.

Item text leaves the computer, so the remote model is never part of "all" or the default and is chosen only by name (`--models api`); setting the variables and naming the model is the switch. The run says where it is sending item text, and `RUN.json` records the endpoint. Thorough search and the vote are unchanged.

Sampling is temperature 0.0, as for the baseline, and no template settings are sent; both are llama-server conventions a hosted service may not share. The slot is untuned: no remote model has been compared with the local three.

Reopen when the hosted service is chosen. A service that does not accept the OpenAI chat request, or rejects `response_format` (`--no-schema` sends without it), needs a second request shape beside `ProfileProvider`. Offering the remote model on the single-item page needs its own wording about where the text goes.

## Measurement

What a run measures is behavior: how often a model gives a usable answer, how many headings it keeps, how fast it is, how often models agree. Accuracy needs a cataloger. The existing `dc.subject` values in the pilot collection are local keywords (`slave quarters`, `Annapolis, MD`), outside FAST and LCSH, so they cannot serve as ground truth. Whether to measure per-suggestion acceptance or coverage of the whole set is open (ROADMAP.md); they produce different numbers.
