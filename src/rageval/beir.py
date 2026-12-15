"""Load any dataset in the BEIR folder layout, so published retrieval benchmarks run through
the same harness as SQuAD.

    <dir>/corpus.jsonl       {"_id": ..., "title": ..., "text": ...}
    <dir>/queries.jsonl      {"_id": ..., "text": ...}        (queries for every split)
    <dir>/qrels/<split>.tsv  query-id <tab> corpus-id <tab> score   (header row, graded labels)

Two BEIR conventions are kept because scores are not comparable without them: the title is
prepended to the passage text, and a document whose id equals the query id is never counted as
a hit (in ArguAna and Quora the query is itself a corpus document).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class BeirDataset:
    """`corpus` and `queries` are in the row format `build_index` and `evaluate` take."""

    corpus: list[dict]
    queries: list[dict]
    # positive judgments whose document is not in the corpus; they stay in the denominator
    missing_docs: list[tuple[str, str]] = field(default_factory=list)
    # judged queries with no positive label, which no ranking can score on; they are skipped
    unlabeled: list[str] = field(default_factory=list)


def _rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf8") as f:
        for n, line in enumerate(f, start=1):
            if line.strip():
                row = json.loads(line)
                if "_id" not in row:
                    raise ValueError(f"{path}:{n}: no `_id` field, is this a BEIR dataset?")
                yield row


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    """Read a qrels tsv into {query_id: {doc_id: grade}}, keeping zero grades."""
    qrels: dict[str, dict[str, int]] = {}
    with Path(path).open(encoding="utf8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 3:
                raise ValueError(f"{path}:{n}: expected 3 tab-separated columns, got {len(parts)}")
            qid, doc_id, grade = parts
            if n == 1 and grade.strip() == "score":
                continue
            try:
                qrels.setdefault(qid, {})[doc_id] = int(grade)
            except ValueError:
                raise ValueError(f"{path}:{n}: grade {grade!r} is not an integer") from None
    return qrels


def load_beir(root: str | Path, split: str = "test") -> BeirDataset:
    """Load one split. Only queries judged in that split are returned, in queries.jsonl order."""
    root = Path(root)
    qrels_path = root / "qrels" / f"{split}.tsv"
    if not qrels_path.exists():
        have = sorted(p.stem for p in (root / "qrels").glob("*.tsv"))
        raise FileNotFoundError(f"no split {split!r} in {root}, found: {', '.join(have) or 'none'}")
    qrels = load_qrels(qrels_path)

    corpus = [
        {"id": d["_id"], "text": f"{d.get('title') or ''} {d.get('text') or ''}".strip()}
        for d in _rows(root / "corpus.jsonl")
    ]
    doc_ids = {d["id"] for d in corpus}
    texts = {q["_id"]: q["text"] for q in _rows(root / "queries.jsonl") if q["_id"] in qrels}
    if absent := [qid for qid in qrels if qid not in texts]:
        raise ValueError(f"{len(absent)} judged queries are not in queries.jsonl, e.g. {absent[0]}")

    data = BeirDataset(corpus, [])
    for qid, text in texts.items():
        grades = {d: g for d, g in qrels[qid].items() if g > 0}
        if not grades:
            data.unlabeled.append(qid)
            continue
        data.missing_docs += [(qid, d) for d in grades if d not in doc_ids]
        row = {"id": qid, "query": text, "relevant": list(grades), "grades": grades}
        if qid in doc_ids:
            row["exclude"] = [qid]
        data.queries.append(row)
    return data
