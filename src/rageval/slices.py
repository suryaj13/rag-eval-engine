"""Where does each retriever win? Metrics sliced by how many query words the answer shares.

A single mean hides the thing that decides retriever choice: BM25 is strong when the query
repeats the answer's words and weak when it paraphrases. `lexical_overlap` measures that per
query (share of the query's distinct content words that appear in its relevant documents),
`overlap_slices` cuts the query set into low / mid / high terciles of that score, and
`slice_metric` averages any per-query metric within each slice, per config. The same split is
used for every config, so the slices are paired and comparable down a column.

`per_query_rows` is the raw material for error analysis: one row per query with its overlap,
slice, and each config's scores and rank of the first relevant document.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .bm25 import tokenize

SLICE_NAMES = ("low", "mid", "high")


def lexical_overlap(query: str, relevant_texts: Sequence[str]) -> float:
    """Share of the query's distinct content words (BM25's tokenizer: lowercased, stopwords
    dropped) found anywhere in the relevant documents. 0.0 for a query with no content words."""
    q = set(tokenize(query))
    if not q:
        return 0.0
    doc = set()
    for t in relevant_texts:
        doc.update(tokenize(t))
    return len(q & doc) / len(q)


@dataclass(frozen=True)
class Slices:
    """One label per query (in query order) and the overlap range each slice covers."""

    overlap: list[float]
    labels: list[str]
    cuts: tuple[float, float]  # low: <= cuts[0]; mid: <= cuts[1]; high: above

    def indices(self, name: str) -> list[int]:
        return [i for i, lab in enumerate(self.labels) if lab == name]

    def range(self, name: str) -> tuple[float, float] | None:
        vals = [self.overlap[i] for i in self.indices(name)]
        return (min(vals), max(vals)) if vals else None


def overlap_slices(queries: list[dict], corpus: list[dict]) -> Slices:
    """Terciles of lexical overlap. Cut points are the values at the 1/3 and 2/3 positions of
    the sorted scores, so tied queries always land in the same slice (slices may then be
    uneven, or empty when most queries tie). Raises if a relevant id is not in the corpus."""
    if not queries:
        raise ValueError("no queries to slice")
    texts = {d["id"]: d["text"] for d in corpus}
    overlap = []
    for i, q in enumerate(queries):
        missing = [r for r in q["relevant"] if r not in texts]
        if missing:
            raise ValueError(f"query {i}: relevant doc {missing[0]!r} is not in the corpus")
        overlap.append(lexical_overlap(q["query"], [texts[r] for r in q["relevant"]]))
    ordered = sorted(overlap)
    n = len(ordered)
    cuts = (ordered[(n - 1) // 3], ordered[(2 * n - 1) // 3])
    labels = ["low" if v <= cuts[0] else "mid" if v <= cuts[1] else "high" for v in overlap]
    return Slices(overlap, labels, cuts)


def slice_metric(per_query: Sequence[float], slices: Slices) -> dict[str, float | None]:
    """Mean of a per-query metric within each slice (None for an empty slice)."""
    if len(per_query) != len(slices.labels):
        raise ValueError(f"{len(per_query)} scores for {len(slices.labels)} queries")
    out: dict[str, float | None] = {}
    for name in SLICE_NAMES:
        idx = slices.indices(name)
        out[name] = sum(per_query[i] for i in idx) / len(idx) if idx else None
    return out


def slice_table(results: list, slices: Slices, metric: str) -> str:
    """Markdown table: one row per config, one column per slice, header with n and range."""
    heads = []
    for name in SLICE_NAMES:
        rng = slices.range(name)
        span = f"{rng[0]:.2f}-{rng[1]:.2f}" if rng else "empty"
        heads.append(f"{name} overlap (n={len(slices.indices(name))}, {span})")
    lines = [f"| config ({metric}) | " + " | ".join(heads) + " |",
             "|---|" + "---|" * len(SLICE_NAMES)]
    for r in results:
        vals = slice_metric(r.per_query[metric], slices)
        cells = ["-" if vals[s] is None else f"{vals[s]:.3f}" for s in SLICE_NAMES]
        lines.append(f"| {r.config} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def per_query_rows(queries: list[dict], results: list, slices: Slices | None) -> list[dict]:
    """One dict per query: text, relevant ids, overlap and slice (if computed), and per config
    every metric plus `rank`, the rank of the first relevant doc among the retrieved
    candidates (None if none was retrieved)."""
    rows = []
    for i, q in enumerate(queries):
        row = {"query": q["query"], "relevant": list(q["relevant"])}
        if slices is not None:
            row["overlap"] = round(slices.overlap[i], 4)
            row["slice"] = slices.labels[i]
        row["configs"] = {}
        for r in results:
            scores = {m: v[i] for m, v in r.per_query.items()}
            rr = scores.get("mrr", 0.0)
            scores["rank"] = round(1 / rr) if rr > 0 else None
            row["configs"][r.config] = scores
        rows.append(row)
    return rows


__all__ = ["SLICE_NAMES", "Slices", "lexical_overlap", "overlap_slices", "per_query_rows",
           "slice_metric", "slice_table"]
