"""Provider layer + run-log + compare tests. Mock HTTP server, no real model."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


import pytest

from fastsub.prune import (
    ManualProvider, get_provider, prune_batch,
    prune_item, prune_item_detailed,
)
from fastsub.runs import agreement, summarize, write_disagreements
from fastsub.models import (
    PROFILES, ModelPool, ProfileProvider, ServerError, api_profile, sanitize_completion,
    selection_schema, serve_command,
)
from fastsub.retrieve import FastCandidate


def cand(label, **kw):
    return FastCandidate(label=label, uri=f"u/{label}", facet="topical",
                         lexical_score=0.5, usage_wc=3, final_score=0.6, **kw)


CANDS = [cand("Geophysical surveys"), cand("Excavations (Archaeology)"),
         cand("Creek Indians--Art", subdivisions=["Art"], base_label="Creek Indians")]
ITEM = {"uuid": "i1", "title": "A Geophysical Survey", "subjects": [], "abstract": "x",
        "query_source": "item_abstract"}


class Handler(BaseHTTPRequestHandler):
    requests: list = []
    auth: list = []
    reply = staticmethod(lambda body: (200, {"choices": [{"message": {"content": "[]"},
                                                         "finish_reason": "stop"}]}))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.requests.append(body)
        Handler.auth.append(self.headers.get("Authorization"))
        code, payload = Handler.reply(body)
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        raw = json.dumps({"data": [{"id": "qwen"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *a):
        pass


@pytest.fixture()
def server():
    Handler.requests = []
    Handler.auth = []
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1/chat/completions"
    srv.shutdown()


def reply_with(content, **extra):
    Handler.reply = staticmethod(lambda body: (200, {
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20}, **extra}))


# -- pure ------------------------------------------------------------------

def test_schema_enum_and_maxitems_dedupes():
    s = selection_schema(["a", "b", "a"])
    assert s["items"]["properties"]["label"]["enum"] == ["a", "b"]
    assert s["maxItems"] == 2 and s["type"] == "array"


def test_schema_maxitems_capped_at_prune_max_selected():
    from fastsub.constants import PRUNE_MAX_SELECTED
    labels = [f"h{i}" for i in range(30)]
    assert selection_schema(labels)["maxItems"] == PRUNE_MAX_SELECTED == 10
    assert len(selection_schema(labels)["items"]["properties"]["label"]["enum"]) == 30


def test_qwen_body_matches_card():
    p = ProfileProvider(PROFILES["qwen3.5-4b"])
    b = p.build_body("hi", ["a"])
    assert b["chat_template_kwargs"] == {"enable_thinking": False}
    assert (b["temperature"], b["top_p"], b["top_k"], b["presence_penalty"]) == (0.7, 0.8, 20, 1.5)
    assert b["response_format"]["json_schema"]["schema"]["items"]["properties"]["label"]["enum"] == ["a"]


def test_gemma_body_matches_card():
    b = ProfileProvider(PROFILES["gemma-4-e4b"]).build_body("hi", ["a"])
    assert (b["temperature"], b["top_p"], b["top_k"]) == (1.0, 0.95, 64)
    assert "presence_penalty" not in b


def test_unconstrained_and_overrides():
    p = ProfileProvider(PROFILES["qwen3.5-4b"], constrain=False, overrides={"presence_penalty": 0})
    b = p.build_body("hi", ["a"])
    assert "response_format" not in b and b["presence_penalty"] == 0
    assert p.name == "qwen3.5-4b+unconstrained"


def test_ministral_body_has_no_template_kwargs():
    b = ProfileProvider(PROFILES["ministral-3-8b"]).build_body("x")
    assert "chat_template_kwargs" not in b and b["temperature"] == 0.0


@pytest.mark.parametrize("raw,expected", [
    ('<think>hmm</think>\n[{"a":1}]', '[{"a":1}]'),
    ('<|channel>thought\nhmm<channel|>[]', '[]'),
    ('```json\n[]\n```', '[]'),
    ('<think>never closed [ ]', '<think>never closed [ ]'),
])
def test_sanitize(raw, expected):
    assert sanitize_completion(raw) == expected


def test_serve_command_flags():
    c = serve_command(PROFILES["qwen3.5-4b"])
    for f in ("--jinja", "--no-mmproj", "-hf unsloth/Qwen3.5-4B-GGUF:UD-Q4_K_XL", "-c 8192"):
        assert f in c
    assert "-hf unsloth/Ministral-3-8B-Instruct-2512-GGUF:UD-Q4_K_XL" in serve_command(PROFILES["ministral-3-8b"])
    assert all(p.gguf and p.display and p.download_gb for p in PROFILES.values())
    assert "--port 11434" in c


def test_get_provider_dispatch(monkeypatch):
    assert isinstance(get_provider("qwen3.5-4b"), ProfileProvider)
    with pytest.raises(ValueError):
        get_provider("nope")
    monkeypatch.delenv("FASTSUB_API_ENDPOINT", raising=False)
    with pytest.raises(ValueError, match="FASTSUB_API_ENDPOINT"):
        get_provider("api")


def test_api_profile_from_environment():
    assert api_profile({}) is None
    with pytest.raises(ValueError, match="FASTSUB_API_MODEL"):
        api_profile({"FASTSUB_API_ENDPOINT": "https://example.org/v1/chat/completions"})
    p = api_profile({"FASTSUB_API_ENDPOINT": "https://example.org/v1/chat/completions",
                     "FASTSUB_API_MODEL": "some-model"})
    assert p.name == "api" and p.remote and p.model == "some-model" and not p.gguf
    assert p.sampling == PROFILES["ministral-3-8b"].sampling and not p.chat_template_kwargs
    assert not any(q.remote for q in PROFILES.values())


def test_pool_starts_nothing_for_a_remote_model(tmp_path):
    p = api_profile({"FASTSUB_API_ENDPOINT": "https://example.org/v1/chat/completions",
                     "FASTSUB_API_MODEL": "some-model"})
    pool = ModelPool(None)
    assert pool.endpoint(p, tmp_path / "server.log") == "https://example.org/v1/chat/completions"
    assert pool.warm is None and not (tmp_path / "server.log").exists()
    with pytest.raises(ServerError, match="llama.cpp"):
        pool.endpoint(PROFILES["qwen3.5-4b"], tmp_path / "server.log")


# -- over HTTP ---------------------------------------------------------------

def test_constrained_roundtrip_and_stats(server):
    reply_with('<think>x</think>[{"label":"Geophysical surveys","rationale":"fits"}]')
    p = ProfileProvider(PROFILES["qwen3.5-4b"], endpoint=server)
    out = prune_item_detailed(ITEM, CANDS, {}, p)
    assert out.status == "ok" and [r.label for r in out.results] == ["Geophysical surveys"]
    sent = Handler.requests[0]
    assert sent["response_format"]["json_schema"]["schema"]["items"]["properties"]["label"]["enum"] == [
        "Geophysical surveys", "Excavations (Archaeology)", "Creek Indians--Art"]
    assert out.stats["prompt_tokens"] == 100 and out.stats["constrained"] is True
    assert p.served_models() == ["qwen"]


def test_api_provider_goes_to_its_endpoint_with_its_key(server, monkeypatch):
    monkeypatch.setenv("FASTSUB_API_ENDPOINT", server)
    monkeypatch.setenv("FASTSUB_API_MODEL", "some-model")
    monkeypatch.setenv("FASTSUB_API_KEY", "k-123")
    reply_with('[{"label":"Geophysical surveys","rationale":"fits"}]')
    p = get_provider("api")
    assert prune_item_detailed(ITEM, CANDS, {}, p).status == "ok"
    sent = Handler.requests[0]
    assert sent["model"] == "some-model" and "chat_template_kwargs" not in sent
    assert "response_format" in sent and Handler.auth == ["Bearer k-123"]
    monkeypatch.delenv("FASTSUB_API_KEY")
    get_provider("api").complete("x")
    assert Handler.auth[-1] is None


def test_empty_vs_rejected_vs_error(server):
    p = ProfileProvider(PROFILES["gemma-4-e4b"], endpoint=server)
    reply_with("[]")
    assert prune_item_detailed(ITEM, CANDS, {}, p).status == "empty"
    reply_with('[{"label":"Geophysical Survey","rationale":"near miss"}]')
    assert prune_item_detailed(ITEM, CANDS, {}, p).status == "rejected"
    reply_with("not json")
    assert prune_item_detailed(ITEM, CANDS, {}, p).status == "rejected"
    Handler.reply = staticmethod(lambda body: (500, {"error": "boom"}))
    out = prune_item_detailed(ITEM, CANDS, {}, p)
    assert out.status == "error" and out.results == [] and "500" in out.error


def test_no_candidates_skips_provider(server):
    p = ProfileProvider(PROFILES["qwen3.5-4b"], endpoint=server)
    Handler.requests = []
    assert prune_item_detailed(ITEM, [], {}, p).status == "no_candidates"
    assert Handler.requests == []


def test_manual_provider():
    good = '[{"label":"Geophysical surveys","rationale":"r"}]'
    assert [r.label for r in prune_item(ITEM, CANDS, {}, ManualProvider(good))] == ["Geophysical surveys"]
    assert prune_item(ITEM, CANDS, {}, ManualProvider("[]")) == []


def test_batch_run_log(server, tmp_path):
    reply_with('[{"label":"Excavations (Archaeology)","rationale":"r"}]')
    p = ProfileProvider(PROFILES["qwen3.5-4b"], endpoint=server)
    log = tmp_path / "runlog.jsonl"
    res = prune_batch([(ITEM, CANDS)], [], tmp_path, provider=p, run_log=log)
    assert [r.label for r in res["i1"]] == ["Excavations (Archaeology)"]
    rec = json.loads(log.read_text().splitlines()[0])
    assert rec["provider"] == "qwen3.5-4b" and rec["status"] == "ok"
    assert rec["included"] == ["Excavations (Archaeology)"] and len(rec["candidate_digest"]) == 12
    assert (tmp_path / "candidate_sets.jsonl").exists()


# -- compare -----------------------------------------------------------------

def rec(item, provider, status, included, digest="d", lat=1.0):
    return {"item_id": item, "provider": provider, "status": status, "n_included": len(included),
            "included": included, "candidate_digest": digest,
            "stats": {"latency_s": lat, "completion_tokens": 10, "finish_reason": "stop"}}


def test_report_pieces(tmp_path):
    logs = {
        "A": [rec("1", "A", "ok", ["x", "y"]), rec("2", "A", "empty", []), rec("3", "A", "rejected", [])],
        "B": [rec("1", "B", "ok", ["x"]), rec("2", "B", "empty", []), rec("3", "B", "ok", ["z"], digest="OTHER")],
    }
    assert "| A | 3 | 33% | 33% | 33% |" in summarize(logs)
    table, warnings = agreement(logs)
    assert "| A vs B | 2 | 0.75 | 0 |" in table          # item 3 excluded: A rejected
    assert any("item 3" in w for w in warnings)
    n = write_disagreements(logs, tmp_path / "d.csv")
    assert n == 2                                          # item 1 (differs), item 3 (A not judged)
