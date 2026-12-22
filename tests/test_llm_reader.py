"""The LLM reader against the loopback fake model (see conftest.py), and how `evaluate_answers`
scores its abstentions and failed replies."""

import json
import re
from pathlib import Path

import pytest

from rageval.answers import answer_recall, evaluate_answers, normalize_answer
from rageval.cli import main
from rageval.evaluate import build_index, load_jsonl
from rageval.llm import EndpointError, UnparseableReply
from rageval.llm_reader import LLMReader, parse_answer

DATA = Path(__file__).parent.parent / "data" / "sample"
CTX = ["Tesla moved to Prague in 1880.", "The Eiffel Tower was finished in 1889."]


def reply(answer):
    return json.dumps({"answer": answer})


def reader(fake, **kwargs):
    return LLMReader("m", fake.url, sleep=lambda _: None, **kwargs)


@pytest.fixture(scope="module")
def sample():
    corpus = load_jsonl(DATA / "corpus.jsonl")
    queries = load_jsonl(DATA / "queries.jsonl")
    return corpus, queries, build_index(corpus, "bm25", size=50, overlap=10)


def oracle(queries):
    """A fake model that answers with the gold span when it is in the passages, else abstains,
    so its scores are known in advance: EM equals answer recall@k."""
    golds = {q["query"]: q["answers"] for q in queries}

    def answer(prompt):
        passages = prompt.split("<passages>")[1].split("</passages>")[0]
        question = prompt.split("<question>\n")[1].split("\n</question>")[0]
        hay = f" {normalize_answer(passages)} "
        found = [g for g in golds[question] if f" {normalize_answer(g)} " in hay]
        return reply(found[0] if found else None)

    return answer


@pytest.mark.parametrize("text, want", [
    (reply("Prague"), "Prague"),
    ("```json\n" + reply("  1880 ") + "\n```", "1880"),
    ('{"answer": "draft"} no wait ' + reply("Paris"), "Paris"),
    (reply(None), None),
    ('{"answer": "a { brace"}', "a { brace"),
])
def test_parse_answer(text, want):
    assert parse_answer(text) == want


@pytest.mark.parametrize("text", [
    "", "Prague", '{"span": "Prague"}', reply(""), reply("   "), reply(1880), reply(["Prague"]),
    '{"answer": "Pra',
])
def test_parse_answer_rejects_instead_of_guessing(text):
    with pytest.raises(UnparseableReply):
        parse_answer(text)


def test_prompt_numbers_passages_in_rank_order(fake):
    fake.script = [reply("Prague")]
    r = reader(fake, max_tokens=64)
    assert r("Where did Tesla move?", CTX) == "Prague"
    prompt = fake.prompt(0)
    assert prompt.index("[1] Tesla moved") < prompt.index("[2] The Eiffel")
    assert "<question>\nWhere did Tesla move?\n</question>" in prompt
    assert fake.requests[0][2]["max_tokens"] == 64


def test_abstentions_are_cached_and_a_judge_cache_is_not_read(fake, tmp_path):
    cache = tmp_path / "c.jsonl"
    cache.write_text('{"key": "x", "model": "m", "score": 0.5, "reply": "{}"}')  # a judge's row
    fake.script = [reply(None), reply("1889")]
    r = reader(fake, cache=cache)
    assert [r("q1", CTX), r("q2", CTX)] == [None, "1889"]
    r = reader(fake, cache=cache)
    assert [r("q1", CTX), r("q2", CTX)] == [None, "1889"]
    assert (r.usage.calls, r.usage.cache_hits) == (0, 2)
    rows = [json.loads(line) for line in cache.read_text().splitlines()[1:]]
    assert [row["answer"] for row in rows] == [None, "1889"]


def test_empty_answer_is_retried_then_raised(fake):
    fake.script = [reply(""), reply("Prague")]
    r = reader(fake)
    assert r("q", CTX) == "Prague"
    assert "use null to abstain" in fake.prompt(1)
    fake.script = ["sure!", "sure!"]
    with pytest.raises(UnparseableReply, match="reply was 'sure!'"):
        r("other q", CTX)


def test_oracle_reader_scores_match_retrieval(fake, sample):
    corpus, queries, index = sample
    queries = [*queries, {"query": "who won the 1998 world cup", "answers": ["France"]}]
    fake.script = [oracle(queries)]
    result = evaluate_answers(index, queries, corpus, reader=reader(fake), k=1)
    recall = sum(answer_recall([h.chunk.text for h in index.search(q["query"], k=1)],
                               q["answers"]) for q in queries) / len(queries)
    assert 0 < recall < 1  # the off-corpus question has no answer, so both branches run
    assert result.config == "bm25 top-1 + m"
    assert result.exact_match == result.contains_gold == result.answer_recall == recall
    assert result.abstained == pytest.approx(1 - recall)
    assert (result.faithfulness, result.unsupported_rate, result.unparseable) == (1.0, 0.0, 0)


def test_abstaining_is_faithful_but_never_correct(sample):
    corpus, queries, index = sample
    result = evaluate_answers(index, queries, corpus, reader=lambda q, c: None)
    assert (result.exact_match, result.f1, result.contains_gold) == (0.0, 0.0, 0.0)
    assert (result.faithfulness, result.abstained) == (1.0, 1.0)


def test_unparseable_replies_score_wrong_and_skip_faithfulness(sample):
    corpus, queries, index = sample

    def flaky(question, contexts):
        if question == queries[0]["query"]:
            raise UnparseableReply("x")
        return "something nobody wrote anywhere"

    result = evaluate_answers(index, queries, corpus, reader=flaky)
    assert result.unparseable == 1 and result.exact_match == 0.0
    assert result.faithfulness == 0.0 and result.unsupported_rate == 1.0  # not lifted by the skip


def test_endpoint_errors_propagate(fake, sample):
    corpus, queries, index = sample
    fake.script = [(401, {})]
    with pytest.raises(EndpointError, match="HTTP 401"):
        evaluate_answers(index, queries, corpus, reader=reader(fake))


def cli_args(fake, tmp_path, *extra):
    return ["answers", "--corpus", str(DATA / "corpus.jsonl"),
            "--queries", str(DATA / "queries.jsonl"), "--readers", "best-sentence", "llm",
            "--llm-model", "m", "--llm-base-url", fake.url,
            "--llm-cache", str(tmp_path / "c.jsonl"), *extra]


def test_cli_llm_reader_row_cost_and_resume(fake, tmp_path, capsys):
    fake.script = [oracle(load_jsonl(DATA / "queries.jsonl"))]
    args = cli_args(fake, tmp_path, "--llm-price", "1", "10")
    main(args)
    out, err = capsys.readouterr()
    assert "| bm25 top-5 + best-sentence |" in out and "| bm25 top-5 + m |" in out
    assert re.search(r"bm25 top-5 \+ m: abstained on \d\.\d{3} of 8 queries", err)
    assert "8 calls, 0 cache hits" in err and f"${8 * 200 / 1e6:.4f}" in err
    main(args)
    assert len(fake.requests) == 8 and "0 calls, 8 cache hits" in capsys.readouterr().err


def test_cli_answers_failure_paths(fake, tmp_path, capsys):
    fake.script = [lambda _: "no idea"]
    main(cli_args(fake, tmp_path, "--max-queries", "2"))
    assert len(fake.requests) == 4  # 2 queries, each retried once
    assert "2 replies never parsed" in capsys.readouterr().err
    fake.script = [(401, {})]
    with pytest.raises(SystemExit, match="HTTP 401.*resume from the cache"):
        main(cli_args(fake, tmp_path))
    for bad in (["--readers", "llm"], ["--max-queries", "0"]):
        with pytest.raises(SystemExit):
            main(["answers", *bad])
    err = capsys.readouterr().err
    assert "needs --llm-model" in err and "--max-queries must be at least 1" in err
