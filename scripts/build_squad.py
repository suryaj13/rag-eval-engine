"""Build a passage-retrieval benchmark from SQuAD v1.1 dev.

Corpus = every paragraph in the dev set (2,067 passages across 48 Wikipedia articles).
Queries = SQuAD questions; the relevant doc is the paragraph the question was written about,
so labels are human-made, not generated. Each query also keeps its gold answer strings.

    python scripts/build_squad.py --n-queries 1000

The same data is also written in the BEIR layout under data/squad-dev/beir, so the BEIR loader
can be checked on real data: both paths must give the same table.
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v1.1.json"
OUT = Path(__file__).resolve().parents[1] / "data" / "squad-dev"


def write_beir(root: Path, corpus: list[dict], splits: dict[str, list[dict]]) -> None:
    """Write corpus.jsonl, queries.jsonl and one qrels/<split>.tsv per split."""
    (root / "qrels").mkdir(parents=True, exist_ok=True)
    docs = [{"_id": d["id"], "title": "", "text": d["text"]} for d in corpus]
    texts = []
    for split, queries in splits.items():
        tsv = ["query-id\tcorpus-id\tscore"]
        for i, q in enumerate(queries):
            texts.append({"_id": f"{split}-{i}", "text": q["query"]})
            tsv += [f"{split}-{i}\t{doc_id}\t1" for doc_id in q["relevant"]]
        (root / "qrels" / f"{split}.tsv").write_text("\n".join(tsv) + "\n")
    (root / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in docs) + "\n")
    (root / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in texts) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-queries", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    raw = OUT / "dev-v1.1.json"
    OUT.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        urllib.request.urlretrieve(URL, raw)
    data = json.loads(raw.read_text())["data"]

    corpus, questions = [], []
    for article in data:
        for p, para in enumerate(article["paragraphs"]):
            doc_id = f"{article['title']}#{p}"
            corpus.append({"id": doc_id, "text": para["context"]})
            questions += [
                {
                    "query": qa["question"],
                    "relevant": [doc_id],
                    # gold answer strings, for the answer-level evals (`rageval answers`)
                    "answers": sorted({a["text"] for a in qa["answers"]}),
                }
                for qa in para["qas"]
            ]

    random.Random(a.seed).shuffle(questions)
    queries = questions[: a.n_queries]
    dev = questions[a.n_queries: 2 * a.n_queries]  # disjoint held-out set for tuning knobs
    (OUT / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in corpus) + "\n")
    (OUT / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries) + "\n")
    (OUT / "queries_dev.jsonl").write_text("\n".join(json.dumps(q) for q in dev) + "\n")
    write_beir(OUT / "beir", corpus, {"test": queries, "dev": dev})
    print(f"{len(corpus)} passages, {len(questions)} questions, wrote {len(queries)} test + "
          f"{len(dev)} dev queries")


if __name__ == "__main__":
    main()
