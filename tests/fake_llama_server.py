"""Stand-in for llama-server, used by test_workflow.py.

Accepts the same arguments fastsub passes (only --port and --alias are
read), answers /health (503 briefly, then 200 -- like a model loading),
/v1/models, and /v1/chat/completions. Answer policy by alias:

    gemma-4-e4b   -> []            (judges that nothing fits)
    anything else -> first label in the response_format enum

FAKE_FAIL=<alias> makes that alias exit at startup, like an out-of-memory
crash.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
alias = args[args.index("--alias") + 1]
if os.environ.get("FAKE_FAIL") == alias:
    print("ggml_backend: failed to allocate buffer (out of memory)", flush=True)
    sys.exit(1)
READY_AT = time.monotonic() + 0.3


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self._send(200 if time.monotonic() >= READY_AT else 503, {"status": "ok"})
        elif self.path == "/v1/models":
            self._send(200, {"data": [{"id": alias}]})
        else:
            self._send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if alias == "gemma-4-e4b":
            content = "[]"
        else:
            enum = body["response_format"]["json_schema"]["schema"]["items"]["properties"]["label"]["enum"]
            content = json.dumps([{"label": enum[0], "rationale": "fits the item"}])
        self._send(200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 100, "completion_tokens": 12}})

    def log_message(self, *a):
        pass


HTTPServer(("127.0.0.1", port), H).serve_forever()
