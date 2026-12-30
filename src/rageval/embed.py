"""Embedders. `HashingEmbedder` needs no model download, so tests and CI stay fast;
`SentenceTransformerEmbedder` is the real baseline."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:  # (n, dim), L2-normalized
        ...


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


class HashingEmbedder:
    """Bag-of-words hashed into a fixed-size vector. A lexical baseline, not a semantic one."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _bucket(self, token: str) -> int:
        return int.from_bytes(hashlib.md5(token.encode()).digest()[:4], "little") % self.dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in _TOKEN.findall(text.lower()):
                out[i, self._bucket(tok)] += 1.0
        return _normalize(out)


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dep

        self._model = SentenceTransformer(model)
        self.name = model.split("/")[-1]

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return vecs.astype(np.float32)


class GloveEmbedder:
    """Mean of GloVe word vectors (gensim-data `glove-wiki-gigaword-*` format). A cheap dense
    baseline that runs on CPU with no model server: semantic-ish, but blind to word order."""

    def __init__(self, path: str | None = None, dim: int = 100):
        import gzip
        import os
        from pathlib import Path

        default = Path.home() / ".cache" / "rageval" / f"glove-wiki-gigaword-{dim}.gz"
        path = path or os.environ.get("RAGEVAL_GLOVE", str(default))
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} missing; run scripts/download_glove.sh")
        self.name, self.dim = f"glove-{dim}", dim
        self.vocab: dict[str, int] = {}
        rows = []
        with gzip.open(path, "rt", encoding="utf8") as f:
            first = f.readline().split()
            if len(first) != 2:  # no word2vec header: first line is already a vector
                f.seek(0)
            for line in f:
                word, *vals = line.rstrip().split(" ")
                if len(vals) != dim:
                    continue
                self.vocab[word] = len(rows)
                rows.append(np.asarray(vals, dtype=np.float32))
        self._vecs = np.vstack(rows)

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            ids = [self.vocab[t] for t in _TOKEN.findall(text.lower()) if t in self.vocab]
            if ids:
                out[i] = self._vecs[ids].mean(axis=0)
        return _normalize(out)


# Loaded models and word-vector tables, so `--retrievers glove-100 hybrid:bm25+glove-100`
# reads the GloVe file once, not twice. Keyed on the GloVe path too, since that comes from
# the environment. Embedders hold no per-index state, so sharing one is safe.
_LOADED: dict[tuple[str, str | None], Embedder] = {}


def get_embedder(name: str) -> Embedder:
    """An embedder by name: `hashing-<dim>`, `glove-<dim>`, or a sentence-transformers model.

    GloVe and sentence-transformers embedders are loaded once per process and reused.
    """
    if name.startswith("hashing"):
        dim = int(name.split("-")[1]) if "-" in name else 512
        return HashingEmbedder(dim)
    import os

    key = (name, os.environ.get("RAGEVAL_GLOVE") if name.startswith("glove") else None)
    if key not in _LOADED:
        if name.startswith("glove"):
            _LOADED[key] = GloveEmbedder(dim=int(name.split("-")[1]) if "-" in name else 100)
        else:
            _LOADED[key] = SentenceTransformerEmbedder(name)
    return _LOADED[key]
