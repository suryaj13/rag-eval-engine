"""Split documents into overlapping word-window chunks."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str
    meta: dict = field(default_factory=dict)


def chunk_text(doc_id: str, text: str, size: int = 200, overlap: int = 40) -> list[Chunk]:
    """Chunk `text` into windows of `size` words that overlap by `overlap` words.

    Chunk ids are `<doc_id>#<n>` so eval labels can point at either a doc or a chunk.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be in [0, size)")

    words = text.split()
    if not words:
        return []

    step = size - overlap
    chunks: list[Chunk] = []
    for n, start in enumerate(range(0, len(words), step)):
        window = words[start : start + size]
        chunks.append(Chunk(id=f"{doc_id}#{n}", doc_id=doc_id, text=" ".join(window)))
        if start + size >= len(words):
            break
    return chunks
