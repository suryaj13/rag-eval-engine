from pathlib import Path

import pytest

from rageval.answers import (
    answer_recall,
    best_sentence,
    contains_answer,
    evaluate_answers,
    exact_match,
    faithfulness,
    normalize_answer,
    split_sentences,
    token_f1,
)
from rageval.cli import main
from rageval.evaluate import build_index, load_jsonl

DATA = Path(__file__).parent.parent / "data" / "sample"
CTX = [
    "Nikola Tesla was born in Smiljan in 1856. His older brother Dane died in a riding accident.",
    "The Eiffel Tower is in Paris and was finished in 1889.",
]


def test_normalize_matches_squad_rules():
    assert normalize_answer("The  Eiffel-Tower!") == "eiffeltower"
    assert normalize_answer("An apple, a pear") == "apple pear"


def test_exact_match_and_f1_take_the_best_gold():
    assert exact_match("the Dane", ["Dane"]) == 1.0
    assert exact_match("Dane Tesla", ["Dane"]) == 0.0
    assert token_f1("Dane Tesla", ["Dane", "Nikola"]) == pytest.approx(2 / 3)
    assert token_f1("Milutin", ["Dane"]) == 0.0
    assert token_f1("", ["Dane"]) == 0.0


def test_empty_gold_is_an_error():
    with pytest.raises(ValueError):
        exact_match("x", [])
    with pytest.raises(ValueError):
        token_f1("x", [])


def test_contains_answer_needs_whole_tokens():
    assert contains_answer("His brother Dane died.", ["dane"])
    assert not contains_answer("He was Danish.", ["Dan"])  # no substring-of-a-word matches
    assert not contains_answer("anything", [""])  # an empty gold never matches


def test_answer_recall_is_any_chunk():
    assert answer_recall(CTX, ["1889"]) == 1.0
    assert answer_recall(CTX, ["Edison"]) == 0.0
    assert answer_recall([], ["Dane"]) == 0.0


def test_split_sentences_keeps_decimals_together():
    assert split_sentences("It costs 3.5 dollars. Then it rose! Why? ok") == [
        "It costs 3.5 dollars.", "Then it rose!", "Why? ok"
    ]


def test_faithfulness_grounded_answer_scores_one():
    f = faithfulness("Tesla's brother Dane died in a riding accident.", CTX)
    assert f.score == 1.0 and f.unsupported == []


def test_faithfulness_flags_the_invented_sentence_only():
    answer = "Tesla was born in Smiljan. He later won the Nobel Prize in physics."
    f = faithfulness(answer, CTX)
    assert f.score == 0.5
    assert f.unsupported == ["He later won the Nobel Prize in physics."]


def test_faithfulness_support_must_come_from_one_chunk():
    # every word is somewhere in CTX, but split across both chunks
    f = faithfulness("Tesla Smiljan Paris Eiffel.", CTX)
    assert f.claims[0].support == pytest.approx(0.5)
    assert f.score == 0.0
    assert faithfulness("Tesla Smiljan Paris Eiffel.", CTX, threshold=0.5).score == 1.0


def test_faithfulness_edge_cases():
    assert faithfulness("", CTX).score == 1.0  # nothing asserted
    assert faithfulness("It is what it is.", CTX).claims == []  # stopword-only sentences are not claims
    assert faithfulness("Dane died.", []).score == 0.0  # no context supports nothing
    for bad in (0.0, 1.5):
        with pytest.raises(ValueError):
            faithfulness("Dane died.", CTX, threshold=bad)


def test_best_sentence_picks_question_overlap_and_prefers_higher_rank():
    assert best_sentence("Which brother died?", CTX).startswith("His older brother Dane")
    tie = ["Paris is big.", "Paris is old."]
    assert best_sentence("Paris", tie) == "Paris is big."
    assert best_sentence("anything", []) == ""


@pytest.fixture(scope="module")
def sample():
    corpus = load_jsonl(DATA / "corpus.jsonl")
    queries = load_jsonl(DATA / "queries.jsonl")
    return corpus, queries, build_index(corpus, "bm25", size=50, overlap=10)


def test_grounded_reader_beats_ungrounded_control(sample):
    corpus, queries, index = sample
    grounded = evaluate_answers(index, queries, corpus, reader="best-sentence", k=3)
    control = evaluate_answers(index, queries, corpus, reader="random-sentence", k=3)
    assert grounded.n_queries == len(queries)
    assert grounded.faithfulness == 1.0 and grounded.unsupported_rate == 0.0
    assert control.faithfulness < 0.5 < control.unsupported_rate
    assert grounded.contains_gold > control.contains_gold
    assert grounded.answer_recall == control.answer_recall  # same retrieval either way


def test_random_control_is_seeded(sample):
    corpus, queries, index = sample
    a = evaluate_answers(index, queries, corpus, reader="random-sentence", seed=7)
    b = evaluate_answers(index, queries, corpus, reader="random-sentence", seed=7)
    assert a == b


def test_evaluate_answers_rejects_bad_input(sample):
    corpus, queries, index = sample
    with pytest.raises(ValueError, match="unknown reader"):
        evaluate_answers(index, queries, corpus, reader="llm")
    with pytest.raises(ValueError, match="k must be"):
        evaluate_answers(index, queries, corpus, k=0)
    with pytest.raises(ValueError, match="no gold answers"):
        evaluate_answers(index, [{"query": "kv cache", "relevant": ["kv-cache"]}], corpus)


def test_cli_answers_prints_table(capsys):
    main(["answers", "--corpus", str(DATA / "corpus.jsonl"),
          "--queries", str(DATA / "queries.jsonl"), "--readers", "best-sentence"])
    out = capsys.readouterr().out
    assert "faithfulness" in out and "bm25 top-5 + best-sentence" in out
