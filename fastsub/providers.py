"""Phase 5 — local model providers for the prune step.

Model profiles for the three candidates under test (Ministral 3 8B
baseline, Qwen3.5-4B, Gemma 4 E4B), one OpenAI-compatible provider that
speaks to whichever llama-server (or Ollama / vLLM) is running, and the
llama-server argument list per profile (server.py launches it; the
`serve` CLI below prints it for running by hand).

Two things here matter more than the per-model sampling values:

1. Schema-constrained decoding. complete_for_labels() sends a JSON schema
   whose `label` field is an enum of the exact candidate labels. The server
   compiles that to a grammar, so the model *cannot* emit "Geophysical
   Survey" when the candidate is "Geophysical surveys". That removes the
   whole-response rejection failure mode the todo flags for small models
   (Phase 5, verbatim-match strictness) without loosening
   prune._parse_llm_output, which still validates every response
   independently. Constrain is on by default; constrain=False gives the
   unconstrained baseline for an ablation.

2. Thinking off. Both new models can emit reasoning before the answer.
   Qwen3.5 thinks by default; Gemma 4 thinks only when `<|think|>` sits at
   the start of the system prompt. The profile sends
   chat_template_kwargs={"enable_thinking": False} (needs `--jinja` on
   llama-server) and sanitize_completion() strips any think block that
   leaks through, so a stray block cannot turn into a whole-item rejection.

Sampling values are the model cards' own recommendations (Ministral 3:
temperature below 0.1; Qwen3.5-4B non-thinking/general; Gemma 4
"standardized" set). They are starting points, not tuned for this task --
see PROFILE NOTES on presence_penalty.

All three load as unsloth UD-Q4_K_XL GGUFs via llama-server -hf, sized for
an 8 GB card (one model at a time).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import requests

from .constants import (
    PRUNE_CONTEXT_TOKENS,
    PRUNE_LOCAL_ENDPOINT,
    PRUNE_MAX_SELECTED,
    PRUNE_MAX_TOKENS,
    PRUNE_TEMPERATURE,
    PRUNE_TIMEOUT_SECONDS,
)


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelProfile:
    name: str
    model: str                      # value sent as "model"; llama-server ignores it, Ollama/vLLM do not
    sampling: dict[str, Any]        # top-level request fields (top_k etc. are llama-server/vLLM extensions)
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    gguf: str = ""                  # llama-server -hf spec; empty = supply -m yourself
    notes: str = ""
    display: str = ""               # human-facing name for prompts and reports
    download_gb: float = 0.0        # GGUF size at the chosen quant, for the first-run notice


PROFILES: dict[str, ModelProfile] = {
    "ministral-3-8b": ModelProfile(
        name="ministral-3-8b",
        model="ministral-3-8b",
        # mistralai/Ministral-3-8B-Instruct-2512 card: "Use a temperature
        # below 0.1 for daily-driver and production environments."
        # PRUNE_TEMPERATURE (0.0) satisfies that and is the project's
        # settled choice for a judgment task over a fixed candidate set.
        # Instruct variant: no thinking mode, so no chat_template_kwargs.
        sampling={"temperature": PRUNE_TEMPERATURE},
        gguf="unsloth/Ministral-3-8B-Instruct-2512-GGUF:UD-Q4_K_XL",  # 5.29 GB
        notes=(
            "Baseline. Multimodal (0.4B vision encoder); --no-mmproj keeps "
            "the projector off the card. Text model is 8.4B."
        ),
        display="Ministral 3 8B",
        download_gb=5.29,
    ),
    "qwen3.5-4b": ModelProfile(
        name="qwen3.5-4b",
        model="qwen3.5-4b",
        # Model card, "Instruct (or non-thinking) mode for general tasks".
        sampling={
            "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
            "presence_penalty": 1.5,
        },
        chat_template_kwargs={"enable_thinking": False},
        gguf="unsloth/Qwen3.5-4B-GGUF:UD-Q4_K_XL",   # 2.91 GB
        notes=(
            "PROFILE NOTE: presence_penalty=1.5 is the card's anti-repetition "
            "setting for free text. Inside an enum-constrained array it "
            "penalizes tokens already emitted, and FAST labels share long "
            "prefixes ('Excavations (Archaeology)--...'), so it can bias which "
            "sibling gets picked second. Worth an A/B at 0.0 (--set "
            "presence_penalty=0)."
        ),
        display="Qwen3.5 4B",
        download_gb=2.91,
    ),
    "gemma-4-e4b": ModelProfile(
        name="gemma-4-e4b",
        model="gemma-4-e4b",
        # Model card: "standardized sampling configuration across all use cases".
        sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 64},
        # Thinking is off unless <|think|> opens the system prompt; the prune
        # prompt has no system message, so this is belt-and-braces for
        # templates that honor the kwarg.
        chat_template_kwargs={"enable_thinking": False},
        gguf="unsloth/gemma-4-E4B-it-GGUF:UD-Q4_K_XL",  # 5.13 GB (8B params incl. per-layer embeddings)
        notes=(
            "Weights are ~5 GB at Q4 despite '4B effective' (per-layer "
            "embeddings ship in the file). temperature=1.0 makes runs "
            "non-reproducible; use --set temperature=0 for candidate diffing."
        ),
        display="Gemma 4 E4B",
        download_gb=5.13,
    ),
}

# Legacy provider name from before profiles existed -> handled in prune.get_provider().
LEGACY_ALIASES = {"local_ministral"}


# ---------------------------------------------------------------------------
# Constrained-output schema
# ---------------------------------------------------------------------------

def selection_schema(
    labels: list[str],
    max_rationale_chars: int = 300,
    max_items: int = PRUNE_MAX_SELECTED,
) -> dict:
    """JSON schema for the prune response: an array of {label, rationale}
    where label is an enum over the exact candidate labels.

    Top-level array on purpose: it matches the prompt's "list of objects"
    contract and prune._parse_llm_output() unchanged. llama-server,
    Ollama and vLLM all accept array roots. uniqueItems is omitted (not
    supported by llama.cpp's grammar converter); _parse_llm_output()
    already dedupes. maxItems is capped at max_items (PRUNE_MAX_SELECTED)
    so the grammar cannot produce a whole-list answer."""
    unique = list(dict.fromkeys(labels))
    return {
        "type": "array",
        "maxItems": min(len(unique), max_items),
        "items": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": unique},
                "rationale": {"type": "string", "minLength": 1, "maxLength": max_rationale_chars},
            },
            "required": ["label", "rationale"],
            "additionalProperties": False,
        },
    }


# ---------------------------------------------------------------------------
# Output sanitizing
# ---------------------------------------------------------------------------

_THINK_BLOCKS = (
    re.compile(r"<think>.*?</think>", re.DOTALL),                  # Qwen
    re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL),    # Gemma 4
)
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def sanitize_completion(raw: str) -> str:
    """Remove wrappers only: think blocks and a surrounding code fence.
    The payload is never edited; prune._parse_llm_output() still validates
    it exactly. An *unterminated* think block (truncated generation) is
    left in place on purpose so it fails validation instead of being
    guessed at."""
    text = raw
    for pat in _THINK_BLOCKS:
        text = pat.sub("", text)
    text = text.strip()
    m = _FENCE.match(text)
    return m.group(1) if m else text


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------

class ProfileProvider:
    """OpenAI-chat-compatible provider driven by a ModelProfile.

    complete()            -- unconstrained (prompt only)
    complete_for_labels() -- constrained to the candidate label enum when
                             self.constrain is True

    last_stats holds latency / token counts / finish_reason from the most
    recent call, for the run log."""

    def __init__(
        self,
        profile: ModelProfile,
        endpoint: str = PRUNE_LOCAL_ENDPOINT,
        constrain: bool = True,
        timeout: float = PRUNE_TIMEOUT_SECONDS,
        max_tokens: int = PRUNE_MAX_TOKENS,
        overrides: dict[str, Any] | None = None,
        session: Any = None,
    ):
        self.profile = profile
        self.name = profile.name + ("" if constrain else "+unconstrained")
        self.endpoint = endpoint
        self.constrain = constrain
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.sampling = {**profile.sampling, **(overrides or {})}
        self._http = session or requests
        self.last_stats: dict[str, Any] = {}

    # -- request construction (pure; unit-tested without a server) ---------

    def build_body(self, prompt: str, labels: list[str] | None = None) -> dict:
        body: dict[str, Any] = {
            "model": self.profile.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "stream": False,
            **self.sampling,
        }
        if self.profile.chat_template_kwargs:
            body["chat_template_kwargs"] = dict(self.profile.chat_template_kwargs)
        if labels and self.constrain:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "fast_heading_selection",
                    "strict": True,
                    "schema": selection_schema(labels),
                },
            }
        return body

    # -- calls -------------------------------------------------------------

    def complete(self, prompt: str) -> str:
        return self._post(self.build_body(prompt))

    def complete_for_labels(self, prompt: str, labels: list[str]) -> str:
        return self._post(self.build_body(prompt, labels))

    def _post(self, body: dict) -> str:
        t0 = time.perf_counter()
        resp = self._http.post(self.endpoint, json=body, timeout=self.timeout)
        elapsed = time.perf_counter() - t0
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        self.last_stats = {
            "latency_s": round(elapsed, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "finish_reason": choice.get("finish_reason"),
            "constrained": "response_format" in body,
        }
        return sanitize_completion(choice["message"]["content"] or "")

    def served_models(self) -> list[str]:
        """Ask the server what it has loaded (GET /v1/models). Cheap sanity
        check that the port you think is Qwen is not still Ministral."""
        url = self.endpoint.replace("/chat/completions", "/models")
        resp = self._http.get(url, timeout=10)
        resp.raise_for_status()
        return [m.get("id", "?") for m in resp.json().get("data", [])]


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    """['temperature=0', 'presence_penalty=0.5'] -> {'temperature': 0, ...}"""
    out: dict[str, Any] = {}
    for p in pairs:
        k, _, v = p.partition("=")
        out[k.strip()] = json.loads(v)
    return out


# ---------------------------------------------------------------------------
# Serving helper
# ---------------------------------------------------------------------------

def serve_args(
    profile: ModelProfile,
    port: int | None = None,
    ctx: int = PRUNE_CONTEXT_TOKENS,
    binary: str = "llama-server",
    gpu_layers: int = 99,
) -> list[str]:
    """llama-server argument list for a profile. One source for both the
    managed launch (server.ModelServer) and the printed command.

    --jinja          required for chat_template_kwargs to reach the template
    --no-mmproj      -hf otherwise fetches the vision/audio projector too;
                     the prune step is text-only and 8 GB is tight
    -c ctx           prompt is ~1.5-3k tokens; 8192 is ample
    -ngl N           GPU layers; 99 = full offload. Lower it to spill
                     layers to CPU if the model doesn't fit
    --alias          makes /v1/models report the profile name, so a run
                     can confirm it is talking to the model it started
    """
    if port is None:   # match PRUNE_LOCAL_ENDPOINT so no --endpoint flag is needed
        port = urlsplit(PRUNE_LOCAL_ENDPOINT).port or 8080
    src = ["-hf", profile.gguf] if profile.gguf else ["-m", "/path/to/model.gguf"]
    return [
        binary, *src, "--jinja", "--no-mmproj", "-c", str(ctx),
        "-ngl", str(gpu_layers), "--alias", profile.model,
        "--host", "127.0.0.1", "--port", str(port),
    ]


def serve_command(profile: ModelProfile, port: int | None = None, ctx: int = PRUNE_CONTEXT_TOKENS) -> str:
    """serve_args() as a single printable line, for running by hand."""
    return " ".join(serve_args(profile, port, ctx))


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3 and sys.argv[1] == "serve" and sys.argv[2] in PROFILES:
        print(serve_command(PROFILES[sys.argv[2]]))
    else:
        print("usage: python -m fastsub.providers serve <" + "|".join(PROFILES) + ">", file=sys.stderr)
        raise SystemExit(2)
