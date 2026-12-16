import json
import random
from pathlib import Path

import pytest

from rageval.answers import split_sentences
from rageval.cli import main
from rageval.judges import (
    KINDS,
    Pair,
    bigram_judge,
    build_pairs,
    lexical_judge,
    pick_threshold,
    score_pairs,
    spans,
    summarize,
)

CORPUS = [
    {"id": "tesla", "text": "The inventor Nikola Tesla was born in Smiljan in 1856. He moved to "
                            "Prague in 1880 and worked with Thomas Edison after that."},
    {"id": "tower", "text": "The tower in Paris was finished in 1889. Its designer Gustave Eiffel "
                            "had an office in Levallois."},
]
QUERIES = [
    {"query": "Where was the inventor born?", "relevant": ["tesla"], "answers": ["Smiljan"]},
    {"query": "When was the Paris tower completed?", "relevant": ["tower"], "answers": ["1889"]},
]


def pairs_of(kind, seeds=range(30)):
    return [p for s in seeds for p in build_pairs(QUERIES, CORPUS, s) if p.kind == kind]


def test_spans_skips_sentence_starts_and_common_words():
    found = spans("Later There came Gustave Eiffel with 1,200 men in 1889.", frozenset({"there"}))
    assert found == {"number": ["1,200", "1889"], "name": ["Gustave Eiffel"]}


def test_clean_side_is_copied_from_the_passage_and_corrupt_side_differs():
    for kind in ("swap-foreign", "swap-local", "negation"):
        made = pairs_of(kind)
        assert made
        for p in made:
            assert p.clean in split_sentences(p.context)
            assert p.corrupt != p.clean and p.corrupt not in p.context


def test_foreign_swaps_bring_in_new_words_and_local_swaps_never_do():
    for p in pairs_of("swap-foreign"):
        assert lexical_judge(p.corrupt, [p.context]) < 1.0
    for p in pairs_of("swap-local"):
        assert lexical_judge(p.corrupt, [p.context]) == 1.0


def test_hyphenated_mention_counts_as_being_in_the_passage():
    # "French" only occurs as "French-speaking" here, so it must not be used as a foreign name.
    corpus = [{"id": "a", "text": "It is a French-speaking town near Geneva."},
              {"id": "b", "text": "She wrote to French friends."}]
    q = [{"query": "Where?", "relevant": ["a"], "answers": ["town"]}]
    for seed in range(20):
        assert all(p.kind != "swap-foreign" for p in build_pairs(q, corpus, seed))


def test_every_copy_of_a_swapped_span_is_replaced():
    corpus = [{"id": "a", "text": "In May 5 of 10 ran and 5 of 10 sat. Then 7 left."}]
    q = [{"query": "How many?", "relevant": ["a"], "answers": ["many"]}]
    swaps = [p.corrupt for s in range(40) for p in build_pairs(q, corpus, s)
             if p.kind == "swap-local" and p.clean.startswith("In May")]
    assert set(swaps) == {"In May 7 of 10 ran and 7 of 10 sat.", "In May 5 of 7 ran and 5 of 7 sat."}


def test_negation_skips_sentences_that_are_already_negative():
    corpus = [{"id": "a", "text": "It was never built. Nobody can't see it. It is tall."}]
    q = [{"query": "?", "relevant": ["a"], "answers": ["tall"]}]
    made = [p for s in range(10) for p in build_pairs(q, corpus, s) if p.kind == "negation"]
    assert {p.corrupt for p in made} == {"It is not tall."}


def test_qa_pairs_use_a_wrong_answer_of_the_same_type():
    made = pairs_of("qa-wrong")
    tesla = {p.corrupt for p in made if p.context == CORPUS[0]["text"]}
    assert tesla == {f"Where was the inventor born: {x}"
                     for x in ("Nikola Tesla", "Prague", "Thomas Edison")}
    # 1889 is the only number in the tower passage, so there is no wrong answer to offer.
    assert all(p.context == CORPUS[0]["text"] for p in made)


def test_build_pairs_is_seeded_and_needs_gold_answers():
    assert build_pairs(QUERIES, CORPUS, 3) == build_pairs(QUERIES, CORPUS, 3)
    with pytest.raises(ValueError, match="no gold answers"):
        build_pairs([{"query": "q", "relevant": ["tesla"]}], CORPUS)


def test_bigram_judge_sees_word_order_and_negation():
    ctx = ["The dog bit the man. It was late."]
    assert bigram_judge("The dog bit the man.", ctx) == 1.0
    assert lexical_judge("The man bit the dog.", ctx) == 1.0
    assert bigram_judge("The man bit the dog.", ctx) < 1.0
    assert bigram_judge("It was not late.", ctx) == pytest.approx(1 / 3)
    assert bigram_judge("The dog bit.", []) == 0.0
    assert bigram_judge("Yes", ctx) == 1.0  # a single word has no pairs to check


def test_lexical_judge_is_set_by_the_weakest_sentence():
    ctx = ["Tesla moved to Prague."]
    assert lexical_judge("Tesla moved to Prague. Edison stayed.", ctx) == 0.0


def test_summarize_by_hand():
    scored = [("negation", 0.9, 0.2), ("negation", 0.5, 0.5), ("negation", 0.3, 0.6),
              ("qa-wrong", 1.0, 0.0)]
    neg, qa = summarize("j", scored, 0.5)
    assert (neg.kind, neg.n) == ("negation", 3)
    assert neg.caught == pytest.approx(1 / 3)  # a score equal to the threshold passes
    assert neg.false_alarms == pytest.approx(1 / 3)
    assert neg.pair_accuracy == pytest.approx(0.5)  # win, tie, loss
    assert (qa.caught, qa.false_alarms, qa.pair_accuracy) == (1.0, 0.0, 1.0)


def test_pick_threshold_separates_and_weights_kinds_equally():
    assert pick_threshold([("negation", 0.9, 0.4)]) == 0.41
    # 10 pairs want a cut above 0.8 and two kinds with one pair each want it at or below 0.5.
    scored = [("negation", 1.0, 0.8)] * 10 + [("qa-wrong", 0.5, 0.2), ("swap-local", 0.5, 0.2)]
    assert 0.2 < pick_threshold(scored) <= 0.5
    with pytest.raises(ValueError):
        pick_threshold([])


def test_any_callable_is_a_judge():
    rng = random.Random(0)
    pairs = build_pairs(QUERIES, CORPUS)
    oracle = {p.clean: 1.0 for p in pairs}
    for r in summarize("oracle", score_pairs(lambda a, _: oracle.get(a, 0.0), pairs), 0.5):
        assert (r.caught, r.false_alarms, r.pair_accuracy) == (1.0, 0.0, 1.0)
    coin = [Pair("negation", "a", "b", "c")] * 2000
    (r,) = summarize("coin", score_pairs(lambda *_: rng.random(), coin), 0.5)
    assert r.pair_accuracy == pytest.approx(0.5, abs=0.05)


def test_judges_cli(tmp_path: Path, capsys):
    corpus, queries = tmp_path / "c.jsonl", tmp_path / "q.jsonl"
    corpus.write_text("\n".join(map(json.dumps, CORPUS)))
    queries.write_text("\n".join(map(json.dumps, QUERIES)))
    args = ["judges", "--corpus", str(corpus), "--queries", str(queries)]
    main([*args, "--judges", "lexical"])
    out = capsys.readouterr().out
    assert "| lexical | negation |" in out and "| 0.80 |" in out
    assert "bigram" not in out
    main([*args, "--dev-queries", str(queries)])
    rows = capsys.readouterr().out.splitlines()[2:]
    assert {r.split(" | ")[1] for r in rows} <= set(KINDS)
    assert "| bigram |" in "\n".join(rows)
