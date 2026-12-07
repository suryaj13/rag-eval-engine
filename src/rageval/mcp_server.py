"""Expose the index as MCP tools so Claude, Cursor, etc. can search it.

Two transports:

    # stdio: the client launches this process and talks over stdin/stdout
    RAGEVAL_CORPUS=data/sample/corpus.jsonl python -m rageval.mcp_server

    # Streamable HTTP: one long-lived server, many clients, at http://127.0.0.1:8000/mcp
    python -m rageval.mcp_server --transport http --port 8000 --retriever bm25

Every flag also reads an env var (RAGEVAL_CORPUS, RAGEVAL_EMBEDDER, RAGEVAL_CHUNK_SIZE,
RAGEVAL_OVERLAP, RAGEVAL_TRANSPORT, RAGEVAL_HOST, RAGEVAL_PORT), so an MCP client config
can set them without changing the command.
"""

from __future__ import annotations

import argparse
import ipaddress
import os
from collections.abc import Mapping, Sequence

from mcp.server.mcpserver import MCPServer
from starlette.requests import Request
from starlette.responses import JSONResponse

from .evaluate import build_index, load_jsonl

MAX_K = 50
MAX_QUERY_CHARS = 2_000
TRANSPORTS = {"stdio": "stdio", "http": "streamable-http", "streamable-http": "streamable-http"}


def build_server(
    corpus_path: str = "data/sample/corpus.jsonl",
    retriever: str = "hashing-512",
    chunk_size: int = 200,
    overlap: int = 40,
) -> MCPServer:
    """Index `corpus_path` once and return an MCP server with `search` and `stats` tools.

    `retriever` is anything `make_index` accepts: an embedder name, `bm25`, or
    `hybrid:<a>+<b>`. The index is built here rather than at import time, so importing
    this module is cheap and tests can build servers over their own corpora.
    """
    index = build_index(load_jsonl(corpus_path), retriever, size=chunk_size, overlap=overlap)
    server = MCPServer("rag-eval-engine")

    @server.tool()
    def search(query: str, k: int = 5) -> list[dict]:
        """Search the indexed corpus and return the top-k chunks with scores."""
        if not query.strip():
            raise ValueError("query must be non-empty")
        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"query is longer than {MAX_QUERY_CHARS} characters")
        if not 1 <= k <= MAX_K:
            raise ValueError(f"k must be between 1 and {MAX_K}, got {k}")
        return [
            {"chunk_id": h.chunk.id, "doc_id": h.chunk.doc_id, "score": round(h.score, 4),
             "text": h.chunk.text}
            for h in index.search(query, k=k)
        ]

    @server.tool()
    def stats() -> dict:
        """Index size and the retriever in use."""
        return {"chunks": len(index), "retriever": index.name}

    @server.custom_route("/healthz", methods=["GET"])
    async def healthz(request: Request) -> JSONResponse:
        """Liveness probe for the HTTP transport (not part of MCP, needs no session)."""
        return JSONResponse({"status": "ok", "chunks": len(index)})

    return server


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def parse_args(
    argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None
) -> argparse.Namespace:
    """CLI flags, with env vars as defaults. Refuses non-loopback hosts without --allow-remote."""
    env = os.environ if env is None else env
    p = argparse.ArgumentParser(prog="python -m rageval.mcp_server")
    p.add_argument("--corpus", default=env.get("RAGEVAL_CORPUS", "data/sample/corpus.jsonl"))
    p.add_argument("--retriever", default=env.get("RAGEVAL_EMBEDDER", "hashing-512"),
                   help="embedder name, bm25, or hybrid:<a>+<b>")
    p.add_argument("--chunk-size", type=int, default=int(env.get("RAGEVAL_CHUNK_SIZE", "200")))
    p.add_argument("--overlap", type=int, default=int(env.get("RAGEVAL_OVERLAP", "40")))
    p.add_argument("--transport", choices=sorted(TRANSPORTS),
                   default=env.get("RAGEVAL_TRANSPORT", "stdio"))
    p.add_argument("--host", default=env.get("RAGEVAL_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(env.get("RAGEVAL_PORT", "8000")))
    p.add_argument("--path", default="/mcp", help="URL path of the MCP endpoint")
    p.add_argument("--stateless", action="store_true",
                   help="no per-client sessions; each request stands alone (easier to scale out)")
    p.add_argument("--allow-remote", action="store_true",
                   help="allow binding a non-loopback host (the server has no auth)")
    args = p.parse_args(argv)
    if args.transport not in TRANSPORTS:  # an env var bypasses argparse's choices check
        p.error(f"unknown transport {args.transport!r}; choose from {sorted(TRANSPORTS)}")
    if not 0 < args.port < 65536:
        p.error(f"port must be 1-65535, got {args.port}")
    if not is_loopback(args.host) and not args.allow_remote:
        p.error(f"refusing to bind {args.host}: this server has no auth. "
                "Pass --allow-remote if you really mean to expose it.")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    server = build_server(args.corpus, args.retriever, args.chunk_size, args.overlap)
    transport = TRANSPORTS[args.transport]
    if transport == "stdio":
        server.run("stdio")
    else:
        server.run(transport, host=args.host, port=args.port,
                   streamable_http_path=args.path, stateless_http=args.stateless)


if __name__ == "__main__":
    main()
