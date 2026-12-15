import json
import random

import pytest
import pytrec_eval

from rageval.beir import load_beir, load_qrels
from rageval.cli import main
from rageval.evaluate import build_index, evaluate, load_jsonl
from rageval.metrics import mrr, ndcg_at_k, recall_at_k

DOCS = [
    {"_id": "d1", "title": "Paged memory", "text": "blocks are handed out on demand"},
    {"_id": "d2", "title": "", "text": "a scheduler fills the batch every step"},
    {"_id": "d3", "title": "Scheduler", "text": "requests wait in a queue"},
    {"_id": "q3", "title": "", "text": "the scheduler queue argument"},
]
QUERIES = [
    {"_id": "q1", "text": "paged memory"},
    {"_id": "q2", "text": "scheduler batch"},
    {"_id": "q3", "text": "the scheduler queue argument"},
    {"_id": "q-train", "text": "only judged in train"},
]
QRELS = [("q1", "d1", 1), ("q2", "d2", 2), ("q2", "d3", 1), ("q2", "d1", 0), ("q3", "d3", 1)]


def write_beir(root, docs=DOCS, queries=QUERIES, qrels=QRELS, split="test"):
    (root / "qrels").mkdir(exist_ok=True)
    for name, rows in (("corpus", docs), ("queries", queries)):
        lines = [json.dumps(r, ensure_ascii=False) for r in rows]
        (root / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf8")
    tsv = ["query-id\tcorpus-id\tscore", *("\t".join(map(str, r)) for r in qrels)]
    (root / "qrels" / f"{split}.tsv").write_text("\n".join(tsv) + "\n", encoding="utf8")
    return root


def test_loads_split_with_titles_and_grades(tmp_path):
    data = load_beir(write_beir(tmp_path))
    assert data.corpus[0] == {"id": "d1", "text": "Paged memory blocks are handed out on demand"}
    assert data.corpus[1]["text"] == "a scheduler fills the batch every step"
    by_id = {q["id"]: q for q in data.queries}
    assert list(by_id) == ["q1", "q2", "q3"]  # q-train has no judgment in this split
    assert by_id["q2"]["grades"] == {"d2": 2, "d3": 1}  # the 0 is not a relevant doc
    assert not data.missing_docs and not data.unlabeled


def test_query_that_is_also_a_document_does_not_retrieve_itself(tmp_path):
    data = load_beir(write_beir(tmp_path))
    q3 = next(q for q in data.queries if q["id"] == "q3")
    index = build_index(data.corpus, "bm25", size=50, overlap=0)
    assert index.search(q3["query"], k=1)[0].chunk.doc_id == "q3"  # the trap is real
    assert evaluate(index, [q3]).mrr == 1.0
    assert evaluate(index, [{**q3, "exclude": []}]).mrr == 0.5


def test_problem_labels_are_reported(tmp_path, capsys):
    qrels = [("q1", "d1", 1), ("q1", "gone", 1), ("q2", "d2", 0)]
    data = load_beir(write_beir(tmp_path, qrels=qrels))
    assert data.missing_docs == [("q1", "gone")]
    assert data.unlabeled == ["q2"]
    result = evaluate(build_index(data.corpus, "bm25", size=50, overlap=0), data.queries)
    assert result.n_queries == 1 and result.recall_at_5 == 0.5  # the missing doc is a miss

    main(["eval", "--beir", str(tmp_path), "--retrievers", "bm25"])
    captured = capsys.readouterr()
    assert "| bm25 + none | 0.500 |" in captured.out
    assert "1 relevant docs are not in the corpus" in captured.err
    assert "skipped 1 queries" in captured.err


def test_bad_input_fails_with_the_reason(tmp_path):
    write_beir(tmp_path, split="dev")
    with pytest.raises(FileNotFoundError, match="no split 'test'.*found: dev"):
        load_beir(tmp_path)
    write_beir(tmp_path, qrels=[("nope", "d1", 1)])
    with pytest.raises(ValueError, match="not in queries.jsonl, e.g. nope"):
        load_beir(tmp_path)
    write_beir(tmp_path, docs=[{"id": "d1", "text": "this repo's format, not BEIR's"}])
    with pytest.raises(ValueError, match="corpus.jsonl:1: no `_id`"):
        load_beir(tmp_path)

    tsv = tmp_path / "bad.tsv"
    tsv.write_text("q1 d1 1\n")
    with pytest.raises(ValueError, match="bad.tsv:1: expected 3"):
        load_qrels(tsv)
    tsv.write_text("query-id\tcorpus-id\tscore\nq1\td1\thigh\n")
    with pytest.raises(ValueError, match="bad.tsv:2: grade 'high'"):
        load_qrels(tsv)


def test_unicode_line_separators_stay_inside_a_row(tmp_path):
    docs = [{"_id": "d1", "id": "d1", "title": "", "text": "one two\u0085three"}]
    write_beir(tmp_path, docs=docs, qrels=[("q1", "d1", 1)])
    assert load_beir(tmp_path).corpus[0]["text"] == "one two\u0085three"
    assert len(load_jsonl(tmp_path / "corpus.jsonl")) == 1


def test_metrics_match_trec_eval_on_graded_labels():
    """Random graded rankings, scored by us and by the trec_eval code BEIR itself reports."""
    rng = random.Random(0)
    docs = [f"d{i}" for i in range(60)]
    qrels, rankings = {}, {}
    for q in range(200):
        judged = rng.sample(docs, rng.randint(1, 25))
        qrels[f"q{q}"] = {d: rng.randint(0, 3) for d in judged} | {judged[0]: 1}
        rankings[f"q{q}"] = rng.sample(docs, rng.randint(1, 50))
    run = {q: {d: float(-r) for r, d in enumerate(ds)} for q, ds in rankings.items()}
    measures = {"ndcg_cut.10", "recall.5,10", "recip_rank"}
    theirs = pytrec_eval.RelevanceEvaluator(qrels, measures).evaluate(run)
    for q, ranked in rankings.items():
        relevant = {d for d, g in qrels[q].items() if g > 0}
        assert ndcg_at_k(ranked, qrels[q], 10) == pytest.approx(theirs[q]["ndcg_cut_10"])
        assert recall_at_k(ranked, relevant, 5) == pytest.approx(theirs[q]["recall_5"])
        assert recall_at_k(ranked, relevant, 10) == pytest.approx(theirs[q]["recall_10"])
        assert mrr(ranked, relevant) == pytest.approx(theirs[q]["recip_rank"])
