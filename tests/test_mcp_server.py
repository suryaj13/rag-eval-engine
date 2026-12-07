"""MCP server: tools in-process, CLI/env parsing, and a real Streamable HTTP round trip."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
from pathlib import Path

import anyio
import pytest
import uvicorn
from mcp.client import Client

from rageval.mcp_server import MAX_K, build_server, is_loopback, parse_args

CORPUS = str(Path(__file__).resolve().parents[1] / "data" / "sample" / "corpus.jsonl")


def _payload(result):
    """Decode a tool result: list returns come back as structured {"result": [...]},
    plain dicts as one JSON text block."""
    assert not result.is_error, result.content
    data = result.structured_content
    if data is None:
        return json.loads(result.content[0].text)
    return data["result"] if set(data) == {"result"} else data


async def _call(target, tool: str, args: dict | None = None):
    async with Client(target) as client:
        return await client.call_tool(tool, args or {})


@pytest.fixture(scope="module")
def server():
    return build_server(CORPUS, "bm25", chunk_size=50, overlap=10)


def test_lists_both_tools(server):
    async def go():
        async with Client(server) as client:
            return {t.name for t in (await client.list_tools()).tools}

    assert anyio.run(go) == {"search", "stats"}


def test_search_finds_the_right_doc(server):
    result = anyio.run(_call, server, "search", {"query": "paged KV cache blocks", "k": 3})
    hits = _payload(result)
    assert 1 <= len(hits) <= 3
    assert hits[0]["doc_id"] == "kv-cache"
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)


def test_stats_reports_retriever(server):
    stats = _payload(anyio.run(_call, server, "stats"))
    assert stats["retriever"] == "bm25"
    assert stats["chunks"] >= 8  # at least one chunk per sample doc


@pytest.mark.parametrize("args", [{"query": "kv", "k": 0}, {"query": "kv", "k": MAX_K + 1},
                                  {"query": "   ", "k": 3}, {"query": "x" * 5000}])
def test_bad_search_args_are_tool_errors(server, args):
    result = anyio.run(_call, server, "search", args)
    assert result.is_error


def test_parse_args_defaults_and_env():
    args = parse_args([], env={})
    assert (args.transport, args.host, args.port) == ("stdio", "127.0.0.1", 8000)
    args = parse_args([], env={"RAGEVAL_TRANSPORT": "http", "RAGEVAL_PORT": "9100",
                               "RAGEVAL_EMBEDDER": "bm25"})
    assert (args.transport, args.port, args.retriever) == ("http", 9100, "bm25")
    assert parse_args(["--port", "9200"], env={"RAGEVAL_PORT": "9100"}).port == 9200


@pytest.mark.parametrize("argv,env", [
    (["--host", "0.0.0.0"], {}),          # exposed with no auth
    (["--port", "0"], {}),
    (["--transport", "carrier-pigeon"], {}),
    ([], {"RAGEVAL_TRANSPORT": "sse2"}),  # env value skips argparse choices; still rejected
])
def test_parse_args_rejects(argv, env):
    with pytest.raises(SystemExit):
        parse_args(argv, env=env)


def test_allow_remote_opt_in():
    assert parse_args(["--host", "0.0.0.0", "--allow-remote"], env={}).host == "0.0.0.0"
    assert is_loopback("localhost") and is_loopback("::1") and not is_loopback("10.0.0.5")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def http_url(server):
    """Serve the app with uvicorn on a free loopback port in a background thread."""
    port = _free_port()
    app = server.streamable_http_app(streamable_http_path="/mcp", host="127.0.0.1")
    http = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=http.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not http.started:
        if time.monotonic() > deadline or not thread.is_alive():
            pytest.fail("uvicorn did not start")
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    http.should_exit = True
    thread.join(timeout=5)


def test_http_healthz(http_url):
    with urllib.request.urlopen(f"{http_url}/healthz", timeout=5) as resp:
        body = json.loads(resp.read())
    assert body["status"] == "ok" and body["chunks"] >= 8


def test_http_search_round_trip(http_url):
    result = anyio.run(_call, f"{http_url}/mcp", "search",
                       {"query": "continuous batching decode iteration", "k": 2})
    hits = _payload(result)
    assert hits[0]["doc_id"] == "continuous-batching"


def test_http_tool_error_does_not_kill_server(http_url):
    assert anyio.run(_call, f"{http_url}/mcp", "search", {"query": "kv", "k": 0}).is_error
    assert _payload(anyio.run(_call, f"{http_url}/mcp", "stats"))["retriever"] == "bm25"
