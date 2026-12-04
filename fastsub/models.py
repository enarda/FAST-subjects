"""The judges: the three local models, the remote `api` model, how a
request to one is built, and starting and stopping the llama-server that
runs a local one.

Profiles (Ministral 3 8B, Qwen3.5 4B, Gemma 4 E4B) carry each model's
GGUF, sampling values from its model card, and display name. One
OpenAI-compatible provider speaks to whichever server is running.

The `api` profile is a remote model, built from FASTSUB_API_ENDPOINT,
FASTSUB_API_MODEL and FASTSUB_API_KEY when the first is set. Nothing is
started for it; requests go to its endpoint, so item text leaves the
computer. It is chosen only by name, never as part of "all".
DECISIONS.md#remote-models

Two things matter more than the sampling values:

1. Schema-constrained decoding. complete_for_labels() sends a JSON schema
   whose `label` field is an enum of the exact candidate labels, so the
   model cannot write a label that is not on its list. prune still
   validates every answer on its own. constrain=False gives the
   unconstrained baseline. DECISIONS.md#constrained-output

2. Thinking off. Qwen3.5 thinks by default; Gemma 4 thinks when <|think|>
   opens the system prompt. The profile sends
   chat_template_kwargs={"enable_thinking": False} (needs --jinja) and
   sanitize_completion() strips a think block that leaks through.

An 8 GB card holds one model, so models run in turn: start, wait until
/health answers, judge the batch, stop. ModelPool keeps the last one
running between uses. The first start of each model downloads its GGUF
through llama-server's -hf, which can take many minutes; the server's own
output goes to a log in the run folder.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import requests

from .constants import (
    PRUNE_CONTEXT_TOKENS,
    PRUNE_MAX_SELECTED,
    PRUNE_MAX_TOKENS,
    PRUNE_TEMPERATURE,
    PRUNE_TIMEOUT_SECONDS,
)

# Where a server started by hand (serve_command) listens, and where a
# provider made without an endpoint sends its requests. 11434 is also
# Ollama's default port.
LOCAL_PORT = 11434
LOCAL_ENDPOINT = f"http://localhost:{LOCAL_PORT}/v1/chat/completions"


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
    endpoint: str = ""              # set for a remote model: its chat-completions URL
    api_key_env: str = ""           # environment variable holding its key, sent as a bearer token

    @property
    def remote(self) -> bool:
        return bool(self.endpoint)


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

# The remote model. DECISIONS.md#remote-models
API = "api"
API_ENDPOINT_ENV = "FASTSUB_API_ENDPOINT"
API_MODEL_ENV = "FASTSUB_API_MODEL"
API_KEY_ENV = "FASTSUB_API_KEY"


def api_profile(env: Any = None) -> ModelProfile | None:
    """The `api` profile from the environment, or None when
    FASTSUB_API_ENDPOINT is not set. The endpoint is an OpenAI-compatible
    chat-completions URL; FASTSUB_API_MODEL is the model it should run."""
    env = os.environ if env is None else env
    endpoint = env.get(API_ENDPOINT_ENV, "").strip()
    if not endpoint:
        return None
    model = env.get(API_MODEL_ENV, "").strip()
    if not model:
        raise ValueError(f"{API_ENDPOINT_ENV} is set, so {API_MODEL_ENV} must name the model to run there.")
    return ModelProfile(
        name=API, model=model, sampling={"temperature": PRUNE_TEMPERATURE},
        display=f"API: {model}", endpoint=endpoint, api_key_env=API_KEY_ENV,
    )


def get_profile(key: str) -> ModelProfile:
    """A key of PROFILES, or "api" when it is set up."""
    if key in PROFILES:
        return PROFILES[key]
    if key == API:
        profile = api_profile()
        if profile is None:
            raise ValueError(f"The api model needs {API_ENDPOINT_ENV} and {API_MODEL_ENV} set.")
        return profile
    raise ValueError(f"unknown model: {key!r}")


# ---------------------------------------------------------------------------
# Constrained-output schema
# ---------------------------------------------------------------------------

def selection_schema(
    labels: list[str],
    max_rationale_chars: int = 300,
    max_items: int = PRUNE_MAX_SELECTED,
) -> dict:
    """JSON schema for the answer: an array of {label, rationale} where
    label is an enum over the exact candidate labels.

    A top-level array matches the prompt's "list of objects" and
    prune._parse_llm_output(); llama-server, Ollama and vLLM all accept
    array roots. uniqueItems is left out (llama.cpp's grammar converter
    does not support it); _parse_llm_output() dedupes. maxItems is capped
    at max_items so the grammar cannot produce a whole-list answer."""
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
        endpoint: str = "",
        constrain: bool = True,
        timeout: float = PRUNE_TIMEOUT_SECONDS,
        max_tokens: int = PRUNE_MAX_TOKENS,
        overrides: dict[str, Any] | None = None,
        session: Any = None,
    ):
        self.profile = profile
        self.name = profile.name + ("" if constrain else "+unconstrained")
        self.endpoint = endpoint or profile.endpoint or LOCAL_ENDPOINT
        self.constrain = constrain
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.sampling = {**profile.sampling, **(overrides or {})}
        self._http = session or requests
        key = os.environ.get(profile.api_key_env, "") if profile.api_key_env else ""
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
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
        resp = self._http.post(self.endpoint, json=body, headers=self.headers, timeout=self.timeout)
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
        resp = self._http.get(url, headers=self.headers, timeout=10)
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
    managed launch (ModelServer) and the printed command.

    --jinja          required for chat_template_kwargs to reach the template
    --no-mmproj      -hf otherwise fetches the vision/audio projector too;
                     the prune step is text-only and 8 GB is tight
    -c ctx           prompt is ~1.5-3k tokens; 8192 is ample
    -ngl N           GPU layers; 99 = full offload. Lower it to spill
                     layers to CPU if the model doesn't fit
    --alias          makes /v1/models report the profile name, so a run
                     can confirm it is talking to the model it started
    """
    if port is None:
        port = LOCAL_PORT
    src = ["-hf", profile.gguf] if profile.gguf else ["-m", "/path/to/model.gguf"]
    return [
        binary, *src, "--jinja", "--no-mmproj", "-c", str(ctx),
        "-ngl", str(gpu_layers), "--alias", profile.model,
        "--host", "127.0.0.1", "--port", str(port),
    ]


def serve_command(profile: ModelProfile, port: int | None = None, ctx: int = PRUNE_CONTEXT_TOKENS) -> str:
    """serve_args() as a single printable line, for running by hand."""
    return " ".join(serve_args(profile, port, ctx))


# ---------------------------------------------------------------------------
# Running a model
# ---------------------------------------------------------------------------

STARTUP_TIMEOUT_S = 60 * 60     # first run includes a multi-GB download
POLL_S = 1.0

INSTALL_HELP = """\
The AI model runs through llama.cpp, which isn't installed (or isn't on
this computer's search path). Install it once:

  Mac:      brew install llama.cpp
  Windows:  winget install llama.cpp
  Linux:    brew install llama.cpp   (or: conda install -c conda-forge llama.cpp)

Then open a new terminal window and run this command again. If llama.cpp
is installed somewhere unusual, set FASTSUB_LLAMA_SERVER to the full path
of the llama-server program."""


class ServerError(RuntimeError):
    pass


def find_llama_server() -> str | None:
    env = os.environ.get("FASTSUB_LLAMA_SERVER")
    if env:
        return env if Path(env).exists() else None
    return shutil.which("llama-server")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _tail(path: Path, n: int = 15) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return ""


class ModelServer:
    """Context manager: `with ModelServer(profile, binary, log) as srv:`
    then point a ProfileProvider at srv.endpoint."""

    def __init__(
        self,
        profile: ModelProfile,
        binary: str,
        log_path: Path,
        ctx: int = PRUNE_CONTEXT_TOKENS,
        gpu_layers: int = 99,
        timeout: float = STARTUP_TIMEOUT_S,
        tick: Callable[[float], None] | None = None,
    ):
        self.profile = profile
        self.port = free_port()
        self.args = serve_args(profile, self.port, ctx, binary=binary, gpu_layers=gpu_layers)
        self.log_path = log_path
        self.timeout = timeout
        self.tick = tick
        self.proc: subprocess.Popen | None = None

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def endpoint(self) -> str:
        return f"{self.base}/v1/chat/completions"

    def __enter__(self) -> "ModelServer":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8")
        self._log.write(" ".join(self.args) + "\n\n")
        self._log.flush()
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        self.proc = subprocess.Popen(self.args, stdout=self._log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, creationflags=flags)
        try:
            self._wait_ready()
        except BaseException:
            self.stop()
            raise
        return self

    def _wait_ready(self) -> None:
        t0 = time.monotonic()
        next_tick = 15.0
        while True:
            if self.proc.poll() is not None:
                raise ServerError(
                    f"{self.profile.display} stopped before it was ready "
                    f"(exit code {self.proc.returncode}). Last lines of {self.log_path.name}:\n"
                    + _tail(self.log_path))
            try:
                if requests.get(f"{self.base}/health", timeout=2).status_code == 200:
                    return
            except requests.RequestException:
                pass
            elapsed = time.monotonic() - t0
            if elapsed > self.timeout:
                raise ServerError(f"{self.profile.display} did not become ready within "
                                  f"{self.timeout / 60:.0f} minutes. See {self.log_path}")
            if self.tick and elapsed >= next_tick:
                self.tick(elapsed)
                next_tick += 15.0
            time.sleep(POLL_S)

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if getattr(self, "_log", None):
            self._log.close()

    def __exit__(self, *exc) -> None:
        self.stop()


class ModelPool:
    """Keeps one model server running between uses. Asking for the
    model already running returns its endpoint at once; asking for another
    stops the running one first, since an 8 GB card holds one. The server's
    output goes to the log path given when it starts. close() stops whatever
    is running. A remote model starts nothing: its endpoint comes back as
    it is and the running local model, if any, stays up."""

    def __init__(self, binary: str | None, gpu_layers: int = 99, timeout: float = STARTUP_TIMEOUT_S):
        self.binary = binary
        self.gpu_layers = gpu_layers
        self.timeout = timeout
        self._key: str | None = None
        self._srv: ModelServer | None = None

    @property
    def warm(self) -> str | None:
        """Profile name of the model currently running, if its process is alive."""
        if self._srv and self._srv.proc and self._srv.proc.poll() is None:
            return self._key
        return None

    @property
    def log_path(self) -> Path | None:
        """Log of the running server (written from where it was started)."""
        return self._srv.log_path if self._srv else None

    def endpoint(self, profile: ModelProfile, log_path: Path,
                 tick: Callable[[float], None] | None = None) -> str:
        if profile.remote:
            return profile.endpoint
        if self.warm == profile.name:
            return self._srv.endpoint
        if not self.binary:
            raise ServerError(INSTALL_HELP)
        self.close()
        srv = ModelServer(profile, self.binary, Path(log_path), gpu_layers=self.gpu_layers,
                          timeout=self.timeout, tick=tick)
        srv.__enter__()          # stops itself and raises ServerError if it never gets ready
        self._key, self._srv = profile.name, srv
        return srv.endpoint

    def close(self) -> None:
        if self._srv:
            self._srv.stop()
        self._key, self._srv = None, None


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "serve" and sys.argv[2] in PROFILES:
        print(serve_command(PROFILES[sys.argv[2]]))
    else:
        print("usage: python -m fastsub.models serve <" + "|".join(PROFILES) + ">", file=sys.stderr)
        raise SystemExit(2)
