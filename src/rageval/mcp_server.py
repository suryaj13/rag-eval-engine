"""Expose the index as MCP tools so Claude, Cursor, etc. can search it.

Run:  RAGEVAL_CORPUS=data/sample/corpus.jsonl python -m rageval.mcp_server
"""

from __future__ import annotations

import os

from mcp.server.mcpserver import MCPServer

from .embed import get_embedder
from .evaluate import build_index, load_jsonl

mcp = MCPServer("rag-eval-engine")

_index = build_index(
    load_jsonl(os.environ.get("RAGEVAL_CORPUS", "data/sample/corpus.jsonl")),
    get_embedder(os.environ.get("RAGEVAL_EMBEDDER", "hashing-512")),
    size=int(os.environ.get("RAGEVAL_CHUNK_SIZE", "200")),
    overlap=int(os.environ.get("RAGEVAL_OVERLAP", "40")),
)


@mcp.tool()
def search(query: str, k: int = 5) -> list[dict]:
    """Search the indexed corpus and return the top-k chunks with scores."""
    return [
        {"chunk_id": h.chunk.id, "doc_id": h.chunk.doc_id, "score": round(h.score, 4),
         "text": h.chunk.text}
        for h in _index.search(query, k=k)
    ]


@mcp.tool()
def stats() -> dict:
    """Index size and embedder in use."""
    return {"chunks": len(_index), "embedder": _index.embedder.name}


if __name__ == "__main__":
    mcp.run()
