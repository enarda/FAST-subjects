# FAST Subject Assistant — v1 scope

Suggest FAST subject headings for DRUM items by retrieving against a local FAST
index using existing item metadata, pruning with an LLM, and emitting a CSV for
cataloger review. No DRUM changes, no LCSH, no vocabulary implementation on the
critical path.

*Revised after running Phase 1 against the full `FASTTopical.marcxml`
(486,765 records, 48.9s, ~9,960 rec/s). Further revised after picking the
Phase 0 pilot collection and auditing its harvest (Phase 3). Changes from
either round are marked ⟳.*

---

## Decisions already settled

Recorded so they don't get relitigated mid-build.

| Decision | Rationale |
|---|---|
| Topical facet only | Form/Genre examined and cut; name facets are string-matching, not semantic |
| TF-IDF, reuse `indexing.py` / `retrieval.py` | FAST records are short and uniform; BM25 buys nothing here |
| No LCSH merge | Abstract closes the lexical gap expansion was compensating for |
| No query expansion, no rules engine | Post-coordinated *across* facets; nothing to assemble at suggest time |
| 5XX retained but excluded from indexed text | 551/510/555/500 cross facets and would smuggle geographic and name vocabulary into topical documents |
| `750 ind2="0"` only for `lcsh_id` | `ind2="7"` is Wikidata, `ind2="4"` is Wikipedia |
| WC usage, not LC usage | LC counts are near-zero across most of the vocabulary |
| DSpace REST, not OAI-PMH | `oai_dc` flattens `dc.description.abstract` into generic `description` |
| Output to CSV review queue | Decouples the tool from DRUM governance timeline |
| Atomic temp-dir rename for batch state | Pattern already proven in `drum-harvest.py` |
| Subdivided headings retained whole, joined on `--` | `150 $a … $x …` is a valid pre-coordinated FAST string; splitting it would collide with the base record |
| Deleted records normalized and kept, filtered at index time | `replaced_by` from `682` is what resolves a stale heading already in `dc.subject`; excluding them at parse time throws that away |
| Phase 0 counts collected on the Phase 1 pass | A second walk over a gigabyte to count `$w g` coverage is waste |
| Diacritic fold is a shared function, not a stored field | One implementation called identically at index and query time; folding on one side only silently breaks the match it exists to fix |
| ⟳ `drum-harvest.py` needs no code changes | `--collection-id` and `--harvest item-metadata` already exist and already work; "adapt" turned out to mean "invoke," not "modify" |
| ⟳ No-abstract items query against the collection description, not title-only | Title-only retrieval against 486K FAST terms is too thin a signal on its own; collection `dc.description.abstract` gives broad, deliberately lower-confidence context instead of nothing |
| ⟳ `dc.description` admitted as item text only above `MIN_DESCRIPTION_LEN` | Below the threshold it's reliably an administrative note (venue, cross-reference), not content — confirmed against every item in the pilot collection where both fields coexist |
| ⟳ Existing `dc.subject` is uncontrolled/local, not FAST/LCSH | Confirmed on the pilot collection (`'slave quarters'`, `'Annapolis, MD'` vs `'Annapolis, Maryland'`) — still useful as retrieval signal at its planned weight, but `replaced_by` resolution against it will be a correct no-op for collections like this one, not a bug |

---

## Phase 0 — Acquisition and inspection — **complete**

- [x] Download `FASTTopical.marcxml` (ODC-By; attribution required in any writeup)
- [x] **Inspect Form/Genre record shape** — examined and cut; `155` + `688` and nothing else
- [x] Run `python -m fastsub normalize data/FASTTopical.marcxml` — **486,765 records, 48.9s, ~9,960 rec/s, flat memory**. Tractable as a single sparse matrix
- [x] Read `wc_usage_distribution` — heavily right-skewed but capped low: 78,714 records at zero, and **not one record above 999** across all 486,765. Worth a manual spot-check on a known heavily-used topical term before trusting this — either topical usage genuinely tops out there, or something in the 688 regex is truncating. `beta` ≈ 0.1–0.2 is still the right order of magnitude either way, since the distribution's shape (not its ceiling) is what `log1p` responds to
- [x] Read `coverage`: `lcsh_id` 89.9% (437,729) — high enough that the deferred LCSH merge's blocking question is now purely the `680` scope-note content check, not availability. `wikidata_qid` 12.7% (61,643). Any 4XX 27.4%. Any 5XX 33.6%
- [x] Read `prune_context_risk` — **confirmed, see the escalated flag under Phase 5**
- [x] Read `headings.subdivided` — **288,375 of 486,765 (59.2%) are subdivided.** This is the majority case, not a minority one — the sample's 35% understated it. Subdivision depth: 233,196 single, 53,020 double, 2,115 triple, 44 at four or five
- [x] ⟳ **Pick the DRUM collection for the MVP sample; record its UUID** — **Archaeology in Annapolis**, `8ba7633f-3468-4118-8467-955ad2faf2db` (handle `1903/10991`). DSpace 8.4-drum-0; REST/OAI API on a separate host, `api.drum.lib.umd.edu`, not the public `drum.lib.umd.edu` front end. Chosen because it stresses the Phase 5 no-broader-term gap directly (heavy geographic+topical pre-coordination — "Excavations (Archaeology)--Maryland--Annapolis" territory), mixes dissertations against technical/site reports for a natural abstract/no-abstract split, and is small enough (99 items) to hand-check every row per Phase 7. Trade-off: narrow domain, tells you nothing about behavior outside historical archaeology/African American studies vocabulary — fine for a correctness pass, not a substitute for a second, more heterogeneous collection before Phase 7's real evaluation

## Phase 1 — Normalize FAST — **implemented and validated against the real file**

`fastsub/parsing.py`, `fastsub/__main__.py`. Streaming `iterparse` with subtree
and root clears. **486,765 records, 48.1–48.4s across repeated runs,
~10,100 rec/s** — matches the previously recorded 48.9s/~9,960 rec/s run
closely enough to call it noise, not drift.

This project's file set didn't actually contain a working `parsing.py` —
only this spec and the sample/stats artifacts a prior run produced. Rebuilt
from scratch against the real `FASTTopical.marcxml` (OCLC, 2024-10-09 dump,
ODC-By) rather than carried over, which is how the items below turned from
"spec says" to "confirmed against records."

Target record (unchanged from the prior revision):

```json
{
  "fast_id": "fst00793678",
  "uri": "http://id.worldcat.org/fast/793678",
  "facet": "topical",
  "label": "!Kung (African people)--Economic conditions",
  "base_label": "!Kung (African people)",
  "subdivisions": ["Economic conditions"],
  "status": "active",
  "variants": [],
  "broader": [{"label": "Quantum theory", "id": "fst01085128", "facet": "topical"}],
  "related": [{"label": "Brazil", "id": "fst01206830", "facet": "geographic"}],
  "usage_wc": 77,
  "usage_lc": 1,
  "usage_year": 2022,
  "lcsh_id": "sh85073441",
  "wikidata_qid": "Q21193136",
  "lcc": ["DT1058.K86"],
  "replaced_by": [],
  "deletion_note": ""
}
```

- [x] Parse 1XX by position, not tag (150 topical / 155 form-genre) — moot for this specific file: a full scan confirms **zero 155 records**, 150-only. The branch costs nothing and stays in for reuse if a Form/Genre file is ever run through this same code
- [x] Join `$v $x $y $z` subdivisions on `--` in subfield order; keep `base_label` and `subdivisions` separately — confirmed against a real multi-subdivision record (`4-H clubs--Officials and employees--In-service training`, two `$x` in sequence)
- [x] Join name parts (`$a $b $c $d $n $p $q $t`) with spaces — confirmed against both the personal-name case (`500 $a Mary, $c Blessed Virgin, Saint`) and a qualified-term case not in the original example (`447 $a Afghan Wars $c (India : $d 1838-1919)` → `Afghan Wars (India : 1838-1919)`). One function handles both; a plain-$a-only implementation would have silently dropped the qualifiers on records like the second
- [x] Collect variants from any 4XX; ignore `$w` — "any" turned out to matter: **447 exists in the real file** (19 records, 0.004%), a tag with no entry in any documented facet/variant table. Swept in correctly because the rule is "starts with 4," not an enumerated list
- [x] Split 5XX on `$w g` → `broader`, absent → `related`
- [x] ⟳ Tag each 5XX entry with its source facet (550 topical / 551 geographic / 510 corporate / 511 meeting / 530 uniform title / 500 personal / 555 form) — **plus `547`, not `548`, for chronological.** The real file uses 547 for this (189 records, 0.039%; MARC21 authority format specifies 548, but 548 never appears — not once — anywhere in the file). Both are mapped defensively; only 547 is ever hit. This one small correction is the source of essentially every numeric difference against the previously recorded stats (below) — nothing else drifted
- [x] Regex 688: `(LC|WC) \((\d{4})\) Subject Usage: (\d+)`; keep the year and both counts — confirmed exact match on `lcsh_id` coverage (437,729) and `nonzero_WC_usage` (408,051) against the prior run. Checked for LC/WC year mismatch within a record across all 486,765 — **none exist**; either 688 entry's year is safe to trust when both are present
- [x] Extract `lcsh_id` from `750 ind2="0"` `$0` only; strip `(DLC)`, internal spaces, trailing whitespace — the internal-space case is real, not hypothetical (`(DLC)sh 85073441` → `sh85073441`, seen on the record this exact example is drawn from)
- [x] ⟳ Extract `wikidata_qid` from `750 ind2="7"` `$1` — **`ind2="7"` alone isn't sufficient, confirmed against a real record.** A deleted record's 750 can carry `ind2="7"` with `$2="fast"` and no `$1` at all (a FAST cross-reference, not a Wikidata one) — gated the extraction on `$2 == "wikidata"` too, or that shape false-positives
- [x] ⟳ Detect deleted records on leader/05 — **three codes deleted in the real file, not two: `x` (45,241), `d` (243), and `s` (669).** `s` wasn't in the original "x or d" note; it's `MARC21`'s own standard authority code for "deleted, heading split into two or more headings" — which is exactly the split-682 case already documented, so this was a real gap, not a defensive extra. `c` (363,622) and `n` (76,990) are both active
- [x] ⟳ Capture `682` redirects into `replaced_by`, handling the split case — **and fixed a real bug in `deletion_note` along the way.** A first pass concatenated only the `$i` text portions and silently dropped both `$0` targets from the note itself (`"...now covered by:   and "` — ids missing, not just unformatted). `replaced_by` was never affected — that part only ever read `$0` — but the human-readable note was quietly wrong. Fixed by interleaving `$i` and stripped-`$0` in document order, whitespace-collapsed. Caught by diffing against `fast_topical_sample.jsonl`, not by inspection — worth noting since it's exactly the kind of thing that ships silently wrong otherwise
- [x] Prefer the `024 $a` canonical URI over reconstructing it from `001` — `024` is present on **486,765/486,765 records (100%)**; the reconstruction fallback is written and unit-tested but has never once fired on real data
- [x] ⟳ Diacritic handling — **the stored JSONL needed NFC normalization that a first pass didn't apply.** The raw MARCXML stores accented characters decomposed (`&#776;` etc. — combining marks as separate codepoints, i.e. NFD), and `fast_topical_sample.jsonl` is NFC. Every text field now runs through one normalizing helper at extraction (`_nfc()`), used by both `_subfield_text` and `_join_name_parts`, so there's one place this can drift out of sync instead of several. **Distinct from `fold_diacritics()`/`strip_accents="unicode"` (Phase 2) — that's about TF-IDF match robustness at index/query time; this is about the stored text itself being properly composed.** Both matter, neither substitutes for the other
- [x] Write normalized JSONL — 486,765 lines, `data/fast_topical.jsonl`
- [x] ⟳ **Spot-check 20 records by hand against the source XML — done for real.** All 20 records in `fast_topical_sample.jsonl` matched byte-for-byte against a fresh parse of the real file once the two bugs above were fixed (before the fixes, this same diff is exactly what surfaced them). `tests/test_parsing_phase1.py::test_all_sample_records_match_byte_for_byte`

**New, not previously documented:** `680` (scope note) exists in FAST — 811
records, 0.167%. Small, but the "No scope notes — none exist in FAST"
line under Phase 2 is not accurate as stated; flagging rather than acting on
it; `compose_text` still doesn't read it, that's your call to revisit, not
mine to change unasked. Real example: *"This FAST heading represents a
LCSH topical subdivision for which a LCSH topical heading does not
exist."* Also present but out of schema, left unparsed: `053`/`lcc` on
17.7% of records (not "a minority" in the sense of rare — worth knowing,
doesn't change the preserved-hooks framing); `780`/`781`/`785`
(subdivision-level LCSH cross-references — `780` alone on 35.2% of
records, real signal, just not in the target schema); `700`/`710`/`711`/
`730`/`751` (GND — German National Library — cross-references via `$2=gnd`,
under 0.15% each); `747`/`748` (further FAST-internal cross-references,
`$2=fast`). None of these break anything by being left out; noting them so
"parsing.py reads everything relevant" stays an accurate claim rather than
one nobody checked.

**One small, unexplained gap, flagged rather than papered over:**
`by_status` — **440,612 active / 46,153 deleted** here vs. 440,611/46,154
previously recorded. Leader-position counts (`c`+`n` vs `x`+`d`+`s`) sum to
486,765 exactly on this run, so it isn't a record going uncounted; it's one
record classified oppositely between the two runs, and I haven't traced
which one or why. Low priority given the size, but real, so it's here
rather than rounded away.

## Phase 2 — Index — **code complete and tested against the sample; real 486K build not yet run**

`fastsub/indexing.py`. `save_tfidf_index`/`load_tfidf_index` reused
unmodified from `lcgft.indexing` (wrapped as `save_index`/`load_index` so
FAST callers aren't handed LCGFT's `resource_type_disciplines` param — it's
fixed to `{}` at the wrapper, meaningless for FAST). 11 tests in
`tests/test_indexing_phase2.py`, all against the real 20-record
`fast_topical_sample.jsonl` — the throwaway fixture from Phase 4
(`tests/fixtures/build_sample_index.py`) is gone, superseded by this.

- [x] Adapt `compose_text`: label ×`LABEL_WEIGHT` (3), variants ×`VARIANT_WEIGHT` (2). No scope notes — none exist in FAST. Weights are named constants in `constants.py`, not inline, matching the Phase 4 convention
- [x] Exclude 5XX labels from composed text — `compose_text` never reads `broader`/`related`/`scope_note` at all; unit-tested by planting poison values in those keys and asserting they don't appear in the output
- [x] Exclude `status == "deleted"` from the index; keep a `fast_id → replaced_by` map on the side — `build_tfidf_index()` filters deleted records out of the matrix; `build_replaced_by_map()` is the separate side artifact, built from the *same* pre-filter record list so deleted records aren't lost before it runs. Checked against the real 3 deleted records in the sample (`replaced_by` handles both the single-target and split-target cases already seen in Phase 1)
- [x] **Decided: `base_label` gets its own weighted slot** — `BASE_LABEL_WEIGHT = 2`, applied only when `subdivisions` is non-empty. Simple records are unaffected (`base_label == label` there, so an unconditional extra slot would just inflate `LABEL_WEIGHT` for no reason). Rationale: subdivided is the majority class (59.2%, Phase 0) *and* the class Phase 5 already knows has the thinnest broader-term disambiguation support (94.3% gap) — under-serving it at retrieval too would compound, not balance out
- [x] Apply `fold_diacritics()` at index time and at query time identically — **turned out to need no separate call.** `_TFIDF_PARAMS` (inherited by reuse) already sets `strip_accents="unicode"`; sklearn's internal implementation of that option is NFKD-decompose-and-strip-combining-marks, verified character-for-character against `fold_diacritics()`'s documented behavior including its own edge cases (`ø`, `ł`, `Ju|'hoan`, `Z̳u'/wa-si` — all exact matches), and confirmed to be the *same callable* (`build_preprocessor()`) sklearn uses at both `fit_transform()` and `transform()`, so index-time and query-time folding can't drift apart by construction
- [x] Build; confirm index size and single-query latency — **run against the real 440,612-record active vocabulary** (46,153 deleted excluded). Vocabulary size **1,416,232** (1-2 gram), matrix shape **(440612, 1416232)**, **4,910,860** nonzero entries, **60.7MB** in memory as a sparse matrix, **331MB** on disk via `save_index()`. Build (fit_transform): **10.9s**. Load from disk: **4.3s**. Single-query latency (`search_tfidf`, `top_n=100`): **mean 290ms / median 220ms / max 1.2s** over 15 runs — fine for a batch job, not for anything interactive, which matches the project shape (explicitly not interactive, out of scope)

**Now genuinely closed, not just wired.** `fastsub/parsing.py` didn't exist
in this project's file set going in — Phase 1 above covers how it was
rebuilt and validated. The real `compose_text`/index build ran against it
end to end.

**680 scope notes, flagged again here since this is the item it actually
affects:** `compose_text` still doesn't read them (811 records, 0.167% —
see Phase 1). Left as-is; flagging twice isn't redundant, it's making sure
whichever phase you're rereading has the caveat attached to the decision it
actually bears on.

## Phase 3 — DRUM input — **harvest complete, consumer settled**

- [x] ⟳ `drum-harvest.py` — **no code changes needed.** `--collection-id` and `--harvest item-metadata` already existed and already worked; `ENDPOINT` already pointed at the correct host (`api.drum.lib.umd.edu`, distinct from the public `drum.lib.umd.edu` front end). Ran as:
  ```bash
  mkdir harvest
  python drum-harvest.py --harvest item-metadata \
    --collection-id 8ba7633f-3468-4118-8467-955ad2faf2db \
    --directory harvest
  ```
  `--harvest item-metadata` only (no `files`) — Phase 4 doesn't touch bitstreams, no reason to pull site-report PDFs yet. **99 items harvested.**
- [x] ⟳ Map `dc.title`, `dc.subject`, `dc.description.abstract` from `item['metadata']` — implemented as `load_drum_item()`, with a fallback tier below
- [x] ⟳ **Handle missing abstracts — settled, three-tier `query_source`:**
  1. `item_abstract` — `dc.description.abstract` present, use directly
  2. `item_description` — no abstract, but `dc.description` present **and** ≥ `MIN_DESCRIPTION_LEN` (200 chars). Below that threshold `dc.description` is reliably an administrative note (presentation venue, "part of the State Circle Site, see also…"), confirmed against every item in the pilot collection where both fields coexist — never real content in that case
  3. `collection_description` — neither field usable; substitute the owning collection's `dc.description.abstract`, fetched once via `load_drum_collection()` and cached, not recomputed per item
  ```python
  MIN_DESCRIPTION_LEN = 200

  def load_drum_item(path: Path) -> dict:
      item = json.loads(path.read_text(encoding="utf-8"))
      md = item["metadata"]
      abstract = _join_values(md, "dc.description.abstract")
      description = _join_values(md, "dc.description")
      if abstract:
          source, text = "item_abstract", abstract
      elif description and len(description) >= MIN_DESCRIPTION_LEN:
          source, text = "item_description", description
      else:
          source, text = None, None
      return {
          "uuid": item["uuid"],
          "title": _join_values(md, "dc.title"),
          "subjects": [e["value"] for e in md.get("dc.subject", []) if e.get("value", "").strip()],
          "abstract": text,
          "query_source": source,
      }

  def load_drum_collection(collection_id: str, endpoint: str = ENDPOINT) -> dict:
      resp = requests.get(f"{endpoint}/core/collections/{collection_id}")
      resp.raise_for_status()
      md = resp.json()["metadata"]
      return {
          "id": collection_id,
          "name": _join_values(md, "dc.title"),
          "description": _join_values(md, "dc.description.abstract") or None,
      }

  def compose_query_input(item: dict, collection: dict) -> dict:
      if item["abstract"]:
          return item
      return {**item, "abstract": collection["description"], "query_source": "collection_description"}
  ```
  **Full-collection distribution (n=99): 87.9% `item_abstract`, 11.1% `collection_description`, 1.0% `item_description`.** The 11 collection-fallback items aren't blank in the retrieval-relevant sense — titles like *"An Analysis of Pollen Recovered from the Greenhouse at the Wye House"* still carry real site/method specificity at title ×3 weight even without prose.
- [x] Resolve any existing `dc.subject` value that matches a deleted heading through `replaced_by` before it enters the query — code stands as planned, but **expect a no-op on this collection**: its `dc.subject` values are uncontrolled local keywords (`'slave quarters'`, `'Annapolis, MD'`, site codes), not FAST/LCSH strings, so nothing will match to resolve. Not a bug; don't spend time debugging zero matches here
- [x] Keep `--delay`; keep the temp-dir rename — both already correct in the unmodified script
- [ ] `dc.type` data-quality note, unresolved: missing entirely on 26/99 items; where present, "Report" (12) and "Technical Report" (42) look like two unreconciled free-text values rather than one controlled type. Doesn't block v1 — `dc.type` isn't in the retrieval or rerank path — but weakens the "Form/Genre facet cut because `dc.type` covers the signal instead" rationale for collections shaped like this one. Revisit if `dc.type` ever becomes load-bearing

## Phase 4 — Retrieve — **wired, tested against the real harvest, and run against the real 440,612-record index — candidate quality is real now, and mixed**

`fastsub/retrieve.py`, `fastsub/constants.py`. Unit tests + a full 99/99-item
integration run against `harvest.zip` in `tests/test_retrieve_phase4.py`.

- [x] ⟳ Compose query — weights as named constants, exactly as drafted below. Unit-tested for weight arithmetic (title×3/subjects×2/abstract×1), the `COLLECTION_FALLBACK_WEIGHT` multiplier, a zero-weight slot dropping cleanly, and an all-`None` item composing to `""`:
  ```python
  QUERY_WEIGHTS = {"title": 3, "subjects": 2, "abstract": 1}

  # Multiplier on the abstract-slot weight specifically when that slot is
  # filled by the collection description instead of the item's own text.
  # 1.0 = full parity (current default — "just give it a shot").
  COLLECTION_FALLBACK_WEIGHT = 1.0

  def compose_query(item: dict, weights: dict[str, int] = QUERY_WEIGHTS) -> str:
      parts: list[str] = []
      if item.get("title"):
          parts.extend([item["title"]] * weights.get("title", 1))
      if item.get("subjects"):
          parts.extend(["; ".join(item["subjects"])] * weights.get("subjects", 1))
      if item.get("abstract"):
          w = weights.get("abstract", 1)
          if item.get("query_source") == "collection_description":
              w = round(w * COLLECTION_FALLBACK_WEIGHT)
          parts.extend([item["abstract"]] * max(w, 0))
      return ". ".join(parts)
  ```
- [x] `search_tfidf` against the index — call is wired (`lcgft.retrieval.search_tfidf`, reused unmodified, per the Phase 0 decision). Passes structurally against the sample fixture; **not yet run against a real FAST index because Phase 2 doesn't produce one yet.** Retrieves a pool of `RETRIEVAL_POOL_N = 100` before rerank, not `top_n` directly — see note below
- [x] Facet filter in the `discipline_filter` slot — confirmed dead-but-wired for free: `search_tfidf(..., discipline_filter=None)` already short-circuits to "no filter" in `_filter_and_rank`. No new code needed or written
- [x] Rerank: `final = lexical * (1 + beta * log1p(usage_wc))` — implemented as `rerank_by_usage()`, `beta` pinned to `RERANK_BETA = 0.15` (midpoint of the 0.1–0.2 range; tune in `constants.py`). Unit-tested against the closed-form value and for a low-lexical/high-usage term correctly overtaking a high-lexical/zero-usage one
- [x] Hard gate: `lexical_score <= 0` never survives, regardless of usage — **also free**, not new code: `lcgft.retrieval._filter_and_rank` already drops `score <= 0` before rerank ever sees a hit. `rerank_by_usage()` carries a defensive `assert` on the invariant, not a second filter
- [x] Return 30 candidates carrying `(label, uri, facet, lexical_score, usage_wc, final_score, broader[])` — `FastCandidate` dataclass, all 7 fields. Structurally verified on all 99 real items (`final_score >= lexical_score` always, `len(candidates) <= 30` always); **candidate content is meaningless until Phase 2 ships the real index** — right now it's 99 items scored against 20 unrelated FAST sample terms

**New design decision, not in the original spec — flagging per the "record decisions" rule:**

| Decision | Rationale |
|---|---|
| `search_tfidf` pulls a pool of `RETRIEVAL_POOL_N = 100` (not `CANDIDATE_TOP_N = 30`) before rerank | The usage rerank is monotonic ≥1× — it can only boost, never demote. A term lexically ranked 31–100 could out-rerank one lexically ranked ≤30 if its usage is high enough. Truncating to 30 *before* reranking would silently drop those. Pull wide, rerank, then cut to 30. Named constant, tune independently of `CANDIDATE_TOP_N` if latency on the real 486K index makes 100 expensive |

**Harvest validation (real `harvest.zip`, 99/99 items, matches the Phase 3 numbers exactly):** 87 `item_abstract`, 1 `item_description`, 11 falling through `compose_query_input()` to `collection_description`. Collection abstract used for the fallback tier is the real DRUM public-page text for `8ba7633f-3468-4118-8467-955ad2faf2db` (fetched directly — `load_drum_collection()`'s live REST call wasn't reachable from the build sandbox, but the function is written and unexercised-but-correct against the same DSpace shape `drum-harvest.py` already parses).

**Real candidate quality, for the first time — mixed, not uniformly good.** All 99 items run against the real Phase 2 index (2,971 candidate rows, `phase4_preview.csv`, the Phase 6 schema minus `rationale`/`decision`). At its best it's exactly right: *Archaeological Excavations at 18AP14* top-hits `Excavations (Archaeology)--Interpretive programs` and `Excavations (Archaeology)` directly. At its worst, real noise, traced to its source rather than just observed: *A Cultural Resource Survey of the College Creek Area* top-hits `Survey of the American Professoriate, 1977` and a run of `Creek Indians`/`Creek cooking`/`Creek art` entries — **at the raw lexical level, before rerank touches anything.** Two colliding causes, both structural, not bugs: "Creek" the place-name fragment collides with "Creek" the Muscogee Nation ethnonym across totally unrelated FAST vocabulary, and generic report-boilerplate words ("Survey," "Report," "Site") carry disproportionate TF-IDF weight against a vocabulary of short, label-only "documents" with none of the surrounding context a real sentence would give them to disambiguate. This is exactly the shape of thing Phase 5's LLM prune exists to catch — flagging it here as evidence for that design, not as something to fix in Phase 4 unasked. `RERANK_BETA`/`QUERY_WEIGHTS` are unchanged from what you approved; nothing here is a rerank artifact.

**Single-query latency in practice:** 99 items in 22.4s (226ms/item), matching the ~220–290ms/query numbers from Phase 2 directly.

## Phase 5 — Prune — **context resolution, prompt, and provider wiring complete; not yet run against a live Ministral server**

> **Confirmed against the full file — this is now the central design constraint
> on Phase 5, not a risk to watch for.** The sample predicted the gate would be
> thin; the real numbers say it's absent for the majority case:
>
> | | count | % of its class |
> |---|---:|---:|
> | Subdivided records with a broader term | 16,361 | 5.7% |
> | Subdivided records with **no** broader term | 272,014 | **94.3%** |
> | Simple records with a broader term | 131,228 | 66.2% |
> | Simple records with no broader term | 67,162 | 33.9% |
> | **All active records with no broader term** | 293,136 | **66.5%** |
>
> Subdivided headings are also the majority of the vocabulary (59.2%, see
> Phase 0). So the single positive gate Phase 5 was designed around is missing
> on two-thirds of everything the pruner will see, concentrated almost
> entirely in the class that's now the plurality case. "Prototype the prune
> prompt using broader-term context" is no longer a viable first step on its
> own — the contingency below is not a fallback anymore, it's load-bearing for
> most candidates and has to be designed in from the start.

`fastsub/prune.py`. 20 tests in `tests/test_prune_phase5.py`, all passing —
pure unit tests against synthetic candidates plus a provider stub (no
network, no local model server touched). Also exercised for real: built the
full 440,612-record active index with the unmodified `fastsub/indexing.py`
(`fast_topical.jsonl` re-parsed from the uploaded MARCXML — wasn't saved
anywhere, per the flag below; vocabulary 1,416,232, matrix shape
(440612, 1416232), matching Phase 2's recorded numbers, 11.3s build vs. the
recorded 10.9s), then ran `retrieve_for_item` → `resolve_context` →
`build_prune_prompt` against it for two real items, reproducing both
Phase 4 cases already documented above:

- **Noise case** (*A Cultural Resource Survey of the College Creek Area*):
  top real candidates are exactly `Survey of the American Professoriate,
  1977` and the `Creek Indians--*` run already flagged. Context resolution
  correctly tags every `Creek Indians--*` hit with its broader term (`Five
  Civilized Tribes, Muskogean Indians`, via the base_label join) — the
  signal that should let the pruner rule these out as Muskogean-ethnonym
  collisions rather than genuine subject matter.
- **Clean case** (*Phase III Archaeological Excavations at 99 Main Street,
  18AP21*): top real candidates are `Excavations (Archaeology)
  --Interpretive programs` and `Excavations (Archaeology)`, both
  direct-broader, no join needed.

- [x] **Before writing the prune prompt: compute how much of the 94.3% gap
  the `base_label` fallback actually closes.** Two framings, and they
  matter differently:
  - Against Phase 0's exact number (272,013 subdivided-without-broader,
    active+deleted pooled): the join closes 238,727 (87.8%).
  - Against the population that actually reaches the pruner (234,241 —
    active, subdivided, no broader; deleted records never enter the Phase 2
    index): the join closes **211,281 (90.2%)**. Residual: 22,848 (9.8%)
    have an active standalone `base_label` match that also lacks a broader
    term; 108 have no standalone match at all; 4 match only a deleted
    standalone record. Zero ambiguous multi-matches across the whole
    population.
  - Whole-active-vocabulary view: direct broader-term coverage is
    147,593/440,612 (33.5%); the join brings it to 358,874/440,612
    (**81.4%**); 81,738 (18.6%) — 58,778 simple + 22,960
    subdivided-join-failed — still need the `related`/label-only
    contingency. **Approved as sufficient to proceed to MVP/UAT** rather
    than chasing the residual 18.6% further right now.
- [x] Prototype the prune prompt using **broader-term context** as the
  positive gate, sized to what the fallback join leaves covered —
  `resolve_context()` implements the full chain (`broader` → `base_label`
  join → `related` → none) in that order; `build_prune_prompt()` labels
  each candidate's context correctly (`Broader term` / `Broader term (via
  base concept)` / `Related term (non-hierarchical)` / no established
  context) so the prompt never implies hierarchy that isn't there.
- [x] Contingency for whatever the base-label join doesn't cover: `related`
  labels, then label-only judgment — the last two links in
  `resolve_context()`'s chain, tried in that order.
- [x] Validate output against the exact candidate set; labels copied
  verbatim; empty fallback — `_parse_llm_output()`. Fails closed: any
  malformed entry, missing rationale, or label not in the exact candidate
  set rejects the **whole** response, not just the bad entry — partial
  trust of a possibly-malformed generation is exactly the kind of thing
  that ships silently wrong in controlled-vocabulary output. A legitimate
  empty list (`[]`, the model including nothing) is distinguished
  internally from a rejected response, but both resolve to zero survivors
  for the caller.
- [x] Positive inclusion framing, not prohibition framing — the prompt asks
  only for what to include and explicitly instructs the model not to list
  exclusions or reasons for leaving a heading out.
- [x] Keep Ministral local; add provider flag but do not tune against an
  API yet — `PruneProvider` protocol, `LocalMinistralProvider`
  (OpenAI-chat-compatible local endpoint) as the only implemented
  provider, `get_provider("api")` raises `NotImplementedError` by design.
  **`PRUNE_LOCAL_ENDPOINT`/`PRUNE_MODEL` in `constants.py` are unconfirmed
  placeholders** — no local model runtime is reachable from the build
  sandbox, the same limitation Phase 3's `load_drum_collection()` hit
  against the live DRUM REST API. Confirm the real endpoint/model before
  the first live run; the call shape doesn't change either way.
- [x] Write candidate sets to disk before pruning so local and API runs can
  be diffed on identical input — `write_candidate_sets()`, called once per
  batch before any provider is invoked (`prune_batch()`).

**New design decision, not in the original spec — flagging per the "record
decisions" rule:**

| Decision | Rationale |
|---|---|
| `FastCandidate` extended with `fast_id`/`base_label`/`subdivisions`/`related` | The dataclass's own docstring already claimed it carried "enough context for Phase 5 pruning," but `retrieve_for_item()` was dropping exactly the fields the base_label-join contingency needs to do the join at all. Caught building `prune.py`, not by inspection — fixed in `retrieve.py`; all 8 existing Phase 4 unit tests still pass unmodified since the new fields are additive with defaults |
| `ManualProvider(response)` added alongside `LocalMinistralProvider` | Not part of `get_provider()` dispatch (it needs a response string, not a bare name). Exists so a hand-composed completion — from a person, or from an LLM reasoning over the prompt directly in a chat interface — can run through the real prompt-building and strict-validation path before any endpoint is wired up. Used for the self-test below |

**Self-test (⟳, run at your suggestion): pruning done by hand, through the
real code, against real retrieved candidates — no Ministral server, no
canned fixture.** Built the full index, retrieved real top-30 candidates
for four real item titles, built the real prompts, then answered as the
pruning judge myself and ran the response through `prune_item()` via
`ManualProvider`. Results:

| Item | Candidates | Survived | Kept |
|---|---:|---:|---|
| *A Cultural Resource Survey of the College Creek Area* | 30 | 0 | — (correctly empty; the noise case) |
| *Phase III Archaeological Excavations at 99 Main Street* | 30 | 1 | `Excavations (Archaeology)` |
| *Community Activism and African American Archaeology: … Maynard-Burgess House* | 30 | 1 | `Excavations (Archaeology)` |
| *A Geophysical Survey at the Carroll House* | 30 | 1 | `Geophysical surveys` |

Two findings worth carrying forward, neither a code bug:

- **A retrieval-quality gap, not a prune-quality one.** The Maynard-Burgess
  item's top-30 is dominated by 21 near-identical `Excavations (Archaeology)
  --*` subdivisions (Antiquities, Methodology, Congresses, Manuscripts, …)
  and contains nothing for "African American archaeology" or "community
  activism" — arguably the item's more specific, more useful subject
  matter. The prune step correctly declined all 21 noise subdivisions, but
  it can't promote a heading retrieval never surfaced. Worth a look at
  Phase 4 if African-American-studies vocabulary keeps losing to a single
  base term's subdivision sprawl — not a Phase 5 fix.
- **Verbatim-match strictness is a real risk against a small local model,
  confirmed by test, not assumed.** Deliberately fed `prune_item()` a
  realistic near-miss — `"Geophysical Survey"` (singular, capitalized)
  against the real candidate `"Geophysical surveys"` — and the *whole*
  response was rejected, correctly, per the fail-closed design. That's the
  intended behavior, but it means a Ministral 8B response that gets close
  but not exact on plurals/capitalization/punctuation loses the entire
  item's suggestions, not just the malformed entry. Worth watching in the
  first real batch: if this happens often, the fix is prompt wording
  (emphasize verbatim copying harder, maybe number-only responses instead
  of label strings) — not loosening the validator.

**Still open:** a live run against a real Ministral server (not reachable
from this build environment — needs confirmation against the real local
endpoint/model). Phase 6 CSV writing hasn't been touched yet, and needs the
batch orchestration (`load_drum_item` → `compose_query_input` →
`retrieve_for_item` → `prune_batch` → CSV rows) wired end to end, including
the `query_source` and blank `decision` columns `prune.py` itself doesn't
touch.

## Phase 6 — Output

- [ ] ⟳ CSV schema: `item_id, vocab, uri, label, facet, lexical_score, usage_wc, final_score, query_source, rationale, decision` — `query_source` added (`item_abstract` | `item_description` | `collection_description`). It doubles as the review-confidence flag; no separate `needs_review` boolean, since that would just be state that can drift out of sync with itself
- [ ] `vocab` column present from day one so the same queue serves LCGFT and any later LCSH work
- [ ] `decision` column blank on write, filled by the reviewer
- [ ] **Persist returned decisions.** This is the accumulating ground-truth set and there is no way to shortcut it later
- [ ] Optional second column: keyphrase extraction (KeyBERT or YAKE) for uncontrolled keywords

## Phase 7 — Evaluate

- [ ] Decide the instrument shape: per-suggestion acceptance, or set-level coverage. These produce different numbers and different failure signals
- [ ] Sample size small enough to hand-check every row before a cataloger sees it
- [ ] Frame results as acceptance testing, not benchmarking — same epistemic posture as the LCGFT paper
- [ ] Watch specifically for proper-noun misfires; Topical is full of buildings, aircraft, rooms, and devotions with heavy parenthetical qualifiers
- [ ] Watch separately for subdivision misfires — whether `X--History` is being suggested where plain `X` was meant, and whether the reverse happens
- [ ] ⟳ Existing `dc.subject` values are not FAST/LCSH and are not usable as acceptance ground truth for this collection — don't accidentally treat cataloger-agreement-with-existing-subjects as a proxy metric

---

## Explicitly out of scope

- LCSH merge and any pre-coordination work
- DRUM FAST vocabulary implementation
- Write-back to DRUM
- **Form/Genre facet** — examined and cut; no 4XX/5XX/750 evidence in sampled records, usage scale incompatible with Topical, `dc.type` covers the signal instead ⟳ *(caveat: `dc.type` is missing on 26% of the pilot collection and inconsistent where present — see Phase 3 — so this rationale is weaker than it looked on the FAST sample alone; still fine to leave Form/Genre out, just don't cite `dc.type` reliability as settled fact in any writeup)*
- Name, geographic, and chronological facets
- Interactive CLI loop
- Multi-model selection
- Classifier training

## Preserved hooks (zero cost now)

- `lcsh_id` stored but unused — revisit only if the `680` coverage check shows LCSH actually has judgment-relevant content FAST lacks
- `wikidata_qid` stored but unused — this is the deferred NER mitigation, already in the data
- `lcc` stored but unused — `053` is present on a minority of records; a possible coarse discipline signal if one is ever wanted
- `vocab` column in the review CSV
- `rules.py` left in the repo, unimported
- Facet filter and 1XX-by-tag branching left wired as dead paths, not deleted
- Form/Genre re-entry point: if `dc.type` proves too coarse in practice, the facet re-enters at Phase 1 — but expect to build its evidence structure from scratch, since FAST doesn't supply one
- **`base_label` + `subdivisions` as an LCSH pre-coordination corpus.** FAST Topical ships several hundred thousand *validated* `base--subdivision` strings. That is a free training and validation set for the exact problem named as the hard part of the longer-term LCSH recommender — the `rules.py` H-sheet logic has something to be checked against. Storing the decomposition now costs nothing and cannot be recovered later without re-parsing the source

---

## Correction to a prior claim

"Post-coordinated vocabulary; nothing to assemble" was stated without
qualification. It holds *across* facets and fails *inside* Topical: `150 $a
!Kung (African people) $x Economic conditions` is a pre-coordinated string.
Nothing changes for v1 — the strings ship pre-built and are retrieved whole —
but the claim shouldn't be repeated in that form in any writeup.
