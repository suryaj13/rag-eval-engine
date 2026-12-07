"""How much does MCP add on top of retrieval? Times one `search` three ways:

  direct     index.search() in Python, no protocol
  in-process MCP client talking to the server object in memory (JSON-RPC, no network)
  http       MCP client over Streamable HTTP to uvicorn on loopback, one reused session

Usage: python scripts/bench_mcp.py [--corpus data/sample/corpus.jsonl] [--calls 500]
       [--chunk-size 200 --overlap 40] [--retriever bm25]
"""

from __future__ import annotations

import argparse
import socket
import statistics
import threading
import time

import anyio
import uvicorn
from mcp.client import Client

from rageval.evaluate import build_index, load_jsonl
from rageval.mcp_server import build_server

QUERIES = ["paged KV cache blocks", "continuous batching", "reciprocal rank fusion",
           "what does a reranker do", "speculative decoding draft model"]


def pct(ms: list[float]) -> str:
    q = statistics.quantiles(ms, n=100)
    return f"p50 {statistics.median(ms):.2f} ms | p95 {q[94]:.2f} ms"


async def time_client(target, calls: int, k: int) -> list[float]:
    out = []
    async with Client(target) as client:
        for i in range(calls + 20):  # first 20 are warmup
            t0 = time.perf_counter()
            await client.call_tool("search", {"query": QUERIES[i % len(QUERIES)], "k": k})
            if i >= 20:
                out.append((time.perf_counter() - t0) * 1000)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="data/sample/corpus.jsonl")
    p.add_argument("--retriever", default="bm25")
    p.add_argument("--calls", type=int, default=500)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--chunk-size", type=int, default=200)
    p.add_argument("--overlap", type=int, default=40)
    args = p.parse_args()

    index = build_index(load_jsonl(args.corpus), args.retriever, size=args.chunk_size,
                        overlap=args.overlap)
    direct = []
    for i in range(args.calls):
        t0 = time.perf_counter()
        index.search(QUERIES[i % len(QUERIES)], k=args.k)
        direct.append((time.perf_counter() - t0) * 1000)

    server = build_server(args.corpus, args.retriever, args.chunk_size, args.overlap)
    in_proc = anyio.run(time_client, server, args.calls, args.k)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = server.streamable_http_app(host="127.0.0.1")
    http = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=http.run, daemon=True).start()
    while not http.started:
        time.sleep(0.05)
    over_http = anyio.run(time_client, f"http://127.0.0.1:{port}/mcp", args.calls, args.k)
    http.should_exit = True

    print(f"corpus={args.corpus} chunks={len(index)} retriever={args.retriever} "
          f"k={args.k} calls={args.calls}")
    print(f"direct     {pct(direct)}")
    print(f"in-process {pct(in_proc)}")
    print(f"http       {pct(over_http)}")


if __name__ == "__main__":
    main()
