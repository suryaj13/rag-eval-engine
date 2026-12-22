"""A real HTTP server on loopback that plays an OpenAI-compatible model, for the LLM tests."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest


class FakeLLM:
    """Pops scripted replies: a str is a completion, (status, headers) an error, bytes a raw body.
    A callable gets the prompt and returns the completion, and is never used up."""

    def __init__(self):
        self.script, self.requests = [], []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append((self.path, dict(self.headers), body))
                step = fake.script[0] if callable(fake.script[0]) else fake.script.pop(0)
                if callable(step):
                    step = step(body["messages"][0]["content"])
                status, headers = step if isinstance(step, tuple) else (200, {})
                if isinstance(step, str):
                    step = json.dumps({"choices": [{"message": {"content": step}}],
                                       "usage": {"prompt_tokens": 100, "completion_tokens": 10}})
                    step = step.encode()
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(step if isinstance(step, bytes) else b"nope")

            def log_message(self, *_):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def prompt(self, i):
        return self.requests[i][2]["messages"][0]["content"]


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    llm = FakeLLM()
    yield llm
    llm.server.shutdown()
    llm.server.server_close()
