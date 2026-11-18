# Phase 5 addendum — local model comparison (Ministral 3 8B / Qwen3.5-4B / Gemma 4 E4B)

*v0.3.0 (2026-09-30): `report_html.py` adds `review.html`, a per-item view of the same run data; no change to decisions below.*

*Revised for v0.2.0 (2026-09-30): Ministral moved to `ministral-3-8b` with a downloadable GGUF; the flag-driven `prune_compare run/report` CLI was replaced by `fastsub compare` / `fastsub report` (cli.py), which starts and stops llama-server itself. The provenance table below records the state before that revision; `DEVELOPER-NOTES.md` has the current module map.*

*2026-10-01: sampling fork closed (see Decisions). Comparison rerun is sequenced after the retrieval revisions in `phase4-retrieval-revisions.md`.*

Addendum to `fast-subject-assistant-todo.md` Phase 5. Scope is **testing to pick a default**, not shipping multi-model selection: the "Multi-model selection" out-of-scope line still stands for the end product.

## Provenance (state of the project after the 2026-09-30 reconciliation)

Canonical sources are the outputs of the FAST-branch chat (`claude.ai/chat/8a4b8dbb-…`) plus the 09-23 todo. This session's changes sit on top of them:

| File | Source | This session's change |
|---|---|---|
| `retrieve.py` | Branch chat (adds `fast_id`/`base_label`/`subdivisions`/`related` to `FastCandidate`) | none; an earlier overwrite of it was superseded by the branch-chat copy |
| `__init__.py` | Branch chat | none. Does **not** yet export `PruneOutcome`, `prune_item_detailed`, `ProfileProvider`, `PROFILES` |
| `test_prune_phase5.py` | Branch chat (20 tests) | none; passes unmodified against the changed `prune.py` |
| `constants.py` | Branch chat `PRUNE_*` block restored verbatim (`local_ministral`, `localhost:11434`, `ministral-8b`, temp `0.0`, timeout `120`) | adds `PRUNE_MAX_TOKENS`, `PRUNE_CONTEXT_TOKENS` |
| `prune.py` | Branch chat (includes `ManualProvider`) | additive: profile dispatch, label-constrained call path, `PruneOutcome`/`prune_item_detailed`, run log. `prune_item` signature and return type unchanged |
| `providers.py`, `prune_compare.py`, `test_prune_providers.py` | new | live under `claude/` in the project; they belong at the package root (`fastsub/`, `tests/`) — `prune.py` imports `.providers` |
| `fast-subject-assistant-todo.md` | Branch chat, 09-23 | untouched |

Verification: 37 tests pass (20 `test_prune_phase5.py` + 17 `test_prune_providers.py`), with `lcgft` stubbed. Every name `__init__.py` imports from `constants`, `prune`, `retrieve` resolves.

## Code

| File | Role |
|---|---|
| `providers.py` | `ModelProfile` per model; `ProfileProvider` (OpenAI-compatible, schema-constrained); `sanitize_completion`; `serve_command` |
| `prune.py` | `get_provider` accepts profile names; `prune_item_detailed` → `PruneOutcome`; `prune_batch(..., provider=, run_log=)` |
| `prune_compare.py` | Report only: summary, pairwise agreement, disagreement CSV (`write_report`) |
| `report_html.py` | v0.3.0: `review.html` for a run folder (items, each model's headings and rationales, MARC 650 lines); called from `write_report` and from `cli.py` |
| `server.py`, `cli.py` | v0.2.0: managed llama-server per profile on a free port; `fastsub compare` retrieves once, then serves and prunes each model in turn |

## Decisions

| Decision | Rationale |
|---|---|
| Decode constrained to a JSON schema whose `label` is an enum of the exact candidate labels | Removes the whole-response rejection on near-miss labels ("Geophysical Survey" vs "Geophysical surveys") without loosening `_parse_llm_output`, which still validates every response. `--no-schema` gives the unconstrained baseline |
| `PruneOutcome.status` distinguishes `ok` / `empty` / `rejected` / `error` / `no_candidates` | Only `empty` is a judgment. A dead server or a truncated generation must not read as "nothing fit" in the comparison |
| Legacy `local_ministral` provider and `PRUNE_PROVIDER` default unchanged | Existing behavior undisturbed; default moves only after the comparison |
| Managed runs use a free local port per model; `PRUNE_LOCAL_ENDPOINT` (11434) remains the default for hand-started servers and `serve_command` | A fixed port collides with a running Ollama; the managed server's endpoint is passed to the provider directly |
| Retrieval runs once per comparison; every model gets the same candidate list | Removes any chance of per-model input drift; digests still logged and checked |
| Thinking disabled via `chat_template_kwargs={"enable_thinking": False}` + think-block stripping | Qwen3.5 thinks by default; Gemma 4 thinks only when `<\|think\|>` opens the system prompt |
| Candidate digest logged per item | Comparison is only valid on identical candidate sets; `report` warns on mismatch |
| **Sampling follows each model card (closed 2026-10-01)**: Qwen `temperature=0.7, presence_penalty=1.5`; Gemma `temperature=1.0`; `ministral-3-8b` `0.0` (card asks for below 0.1) | The comparison picks a default, so each model is measured as it is meant to be run. Run-to-run variance therefore counts as part of each model's measured behavior. `PRUNE_TEMPERATURE = 0.0` remains the project default for the legacy provider; `--set temperature=0` stays available as an ablation |

## Open (pending, not decided)

- Qwen `presence_penalty=1.5` inside an enum-constrained array may bias sibling selection among labels that share long prefixes; A/B at 0.
- Repeats per non-zero-temperature model (2–3) to size the run-to-run variance the sampling decision accepts. Claude's suggestion, not decided.
- Ollama needs `model` to match the pulled tag; profile `model` values are placeholders (llama-server ignores them).

## Sizes (unsloth GGUFs, from the model pages)

| Model | Q4_K_M | UD-Q4_K_XL | Q5_K_M | Q6_K | Q8_0 |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-4B | 2.74 GB | 2.91 GB | 3.14 GB | 3.53 GB | 4.48 GB |
| Gemma 4 E4B | 4.98 GB | 5.13 GB | 5.48 GB | 7.07 GB | 8.19 GB |
| Ministral 3 8B | 5.2 GB | 5.29 GB | | | |

Ministral 3 8B row from the unsloth page (Q4 entries only checked). Its card: 8.4B language model + 0.4B vision encoder; `--no-mmproj` keeps the encoder off the card.

Gemma's "4B effective" is compute, not file size: per-layer embeddings put the file at ~8B parameters.

## Not yet done

- No live server run: verified against a mock HTTP endpoint only. `--no-mmproj`, `--jinja`, per-request `chat_template_kwargs` and `response_format` json_schema with an array root need confirming on the installed server build.
- Managed start/stop (`server.py`) verified with a stand-in server only; `/health`, `--alias` and `-hf` downloads need confirming on a real llama.cpp build.
- Comparison itself (3 runs × 99 items, plus `--no-schema` ablation) not run. A first live pass ran on 14 items (The 1856 Project Research, 2026-10-01); its candidate sets were too noisy to rank the models, which is what sequenced `phase4-retrieval-revisions.md` ahead of the full run.
