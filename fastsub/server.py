"""Start and stop llama-server for one model profile at a time.

An 8 GB card holds one of the three models, so a comparison runs them in
sequence: start, wait until /health answers, prune the batch, stop. The
first start of each model downloads its GGUF through llama-server's -hf
(cached by llama.cpp afterwards), which can take many minutes; the wait
reports progress and the server's own output goes to a log file in the
run folder.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import requests

from .constants import PRUNE_CONTEXT_TOKENS
from .providers import ModelProfile, serve_args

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
    """Keeps one model server running between uses (v0.7.0). Asking for the
    model already running returns its endpoint at once; asking for another
    stops the running one first, since an 8 GB card holds one. The server's
    output goes to the log path given when it starts. close() stops whatever
    is running."""

    def __init__(self, binary: str, gpu_layers: int = 99, timeout: float = STARTUP_TIMEOUT_S):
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
        if self.warm == profile.name:
            return self._srv.endpoint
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
