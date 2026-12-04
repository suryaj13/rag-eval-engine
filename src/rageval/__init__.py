"""rag-eval-engine: retrieval you can measure."""

from .chunking import Chunk, chunk_text
from .index import InMemoryIndex
from .metrics import mrr, ndcg_at_k, recall_at_k

__all__ = ["Chunk", "InMemoryIndex", "chunk_text", "mrr", "ndcg_at_k", "recall_at_k"]
__version__ = "0.1.0"
