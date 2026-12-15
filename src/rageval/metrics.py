"""Retrieval metrics over ranked id lists. All take `retrieved` in rank order."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def mrr(retrieved: Sequence[str], relevant: set[str]) -> float:
    for rank, rid in enumerate(retrieved, start=1):
        if rid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved: Sequence[str], relevant: set[str] | Mapping[str, float], k: int
) -> float:
    """`relevant` is a set of ids (every label worth 1) or {id: grade}. Gain is linear in the
    grade, as in trec_eval (and so BEIR); grades <= 0 count as not relevant."""
    grades = relevant if isinstance(relevant, Mapping) else dict.fromkeys(relevant, 1.0)
    gains = [max(grades.get(rid, 0.0), 0.0) for rid in retrieved[:k]]
    best = sorted((g for g in grades.values() if g > 0), reverse=True)[:k]
    dcg = sum(g / math.log2(r + 1) for r, g in enumerate(gains, 1))
    ideal = sum(g / math.log2(r + 1) for r, g in enumerate(best, 1))
    return dcg / ideal if ideal else 0.0


def dedupe(ids: Sequence[str]) -> list[str]:
    """Keep first occurrence; used when several chunks of one doc are retrieved."""
    seen: set[str] = set()
    out = []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out
