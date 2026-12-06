"""Export the SQuAD benchmark + GloVe vectors in compact form for the browser playground.

    python scripts/build_squad.py && bash scripts/download_glove.sh
    python scripts/build_web_data.py      # writes web/public/data/

GloVe is cut down to the words that appear in the corpus or in any SQuAD dev question
(~24K words) and stored as float16, so the page loads ~5 MB instead of 128 MB.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rageval.embed import GloveEmbedder
from rageval.evaluate import load_jsonl

DATA, OUT = ROOT / "data" / "squad-dev", ROOT / "web" / "public" / "data"
_TOKEN = re.compile(r"[a-z0-9]+")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    corpus, queries = load_jsonl(DATA / "corpus.jsonl"), load_jsonl(DATA / "queries.jsonl")
    raw = json.loads((DATA / "dev-v1.1.json").read_text())["data"]
    all_questions = [qa["question"] for a in raw for p in a["paragraphs"] for qa in p["qas"]]

    (OUT / "corpus.json").write_text(json.dumps(
        [[d["id"], d["text"]] for d in corpus], separators=(",", ":")))
    (OUT / "queries.json").write_text(json.dumps(
        [[q["query"], q["relevant"][0]] for q in queries], separators=(",", ":")))

    glove = GloveEmbedder()
    words = set()
    for text in [d["text"] for d in corpus] + all_questions:
        words.update(_TOKEN.findall(text.lower()))
    vocab = sorted(w for w in words if w in glove.vocab)
    vecs = glove._vecs[[glove.vocab[w] for w in vocab]].astype(np.float16)
    (OUT / "glove_vocab.json").write_text(json.dumps(vocab, separators=(",", ":")))
    (OUT / "glove_vecs.f16").write_bytes(vecs.tobytes())
    print(f"{len(corpus)} passages, {len(queries)} queries, {len(vocab)} glove words, "
          f"{vecs.nbytes / 1e6:.1f} MB vectors")


if __name__ == "__main__":
    main()
