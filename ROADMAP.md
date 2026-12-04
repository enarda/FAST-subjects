# Roadmap

Work that is planned or open, roughly in the order it would come. Each item names the slot it fills (`docs/ARCHITECTURE.md`, "Where new parts go") or says that it needs a new one.

## Next

1. **Run the three-model comparison** on the pilot collection with the current retrieval, and choose the default model for Quick. The Quick default is Ministral 3 8B, the baseline, until then.
2. **Decide the measure.** Per-suggestion acceptance or coverage of the whole set; they give different numbers, so the choice comes before any result is reported. Then a small, fully hand-checked evaluation framed as acceptance testing. Watch for proper-noun misfires and for `X--History` suggested where `X` was meant, and the reverse.
3. **A hosted model.** The `api` slot exists for the command line. Once the service is chosen: confirm it accepts the OpenAI chat request and `response_format`, or add a second request shape; tune the sampling; compare it with the local three; offer it on the single-item page, with wording about where item text goes.
4. **MARC subfield codes.** Keep each subdivision's code (`$v`, `$x`, `$y`, `$z`) in `fast_records.py` and write it in `marc.line`. Needs an index rebuild. Due before any facet with `$z` or `$y` subdivisions.

## Later

- **Other facets** (Geographic first, then names, events, chronological, titles). Fills the facet slot. Geographic brings the veto that `audit_pool` measured (mode C, 2026-11-18): a candidate vetoed when every word it shares with the item lies inside a place name.
- **Retired headings in keywords.** Redirect a retired FAST heading found in an item's keywords through `replaced_by`. Expect no matches on collections whose keywords are local terms.
- **`dc.type`** as a signal for genre and context. It is missing on 26 of 99 pilot items and inconsistent where present ("Report", "Technical Report").
- **Text-file input** (PDF, CSV) as an item source.
- **Recording decisions.** Accept or reject per heading on the review page, exported as a review CSV with a blank `decision` column; returned decisions become the ground-truth set.
- **Continuous integration** running the test suite on each pull request.

## Open questions

- Qwen3.5 4B's presence penalty of 1.5 inside an enum-constrained list may bias the choice among siblings with long shared prefixes. Compare at 0.
- Two or three repeats per model that samples above temperature 0, to size run-to-run variance.
- Whether the extra base-label weight is still needed now that `--` separates words.
- `680` scope notes (811 records) are not indexed.

## Not verified

- The OCLC download (`fastsub setup` without `--fast-file`) and DRUM's single-item endpoint (`/core/items/<uuid>`, used by Fill in) have been tested against mocks of their documented shapes only.
- Windows: opening files, stopping a process group, and the `winget` install.
- The `api` model against a real hosted service; it has been tested against a local stand-in only.
