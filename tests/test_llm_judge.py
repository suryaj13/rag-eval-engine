"""The LLM judge against a real HTTP server on loopback that plays the model."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from rageval.cli import main
from rageval.judges import KINDS, Pair, sample_pairs, score_pairs, summarize
from rageval.llm_judge import EndpointError, LLMJudge, UnparseableReply, Usage, parse_score

CTX = ["Tesla moved to Prague in 1880."]


def score(n):
    return f'{{"weakest": "x", "score": {n}}}'


class FakeLLM:
    """Pops scripted replies: a str is a completion, (status, headers) an error, bytes a raw body.
    A callable gets the prompt and returns the completion, and is never used up."""

    def __init__(self):
        self.script, self.requests = [], []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append((self.path, dict(self.headers), body))
                step = fake.script[0] if callable(fake.script[0]) else fake.script.pop(0)
                if callable(step):
                    step = step(body["messages"][0]["content"])
                status, headers = step if isinstance(step, tuple) else (200, {})
                if isinstance(step, str):
                    step = json.dumps({"choices": [{"message": {"content": step}}],
                                       "usage": {"prompt_tokens": 100, "completion_tokens": 10}})
                    step = step.encode()
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(step if isinstance(step, bytes) else b"nope")

            def log_message(self, *_):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def prompt(self, i):
        return self.requests[i][2]["messages"][0]["content"]


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    llm = FakeLLM()
    yield llm
    llm.server.shutdown()
    llm.server.server_close()


def judge(fake, **kwargs):
    waits = []
    j = LLMJudge("m", fake.url, sleep=waits.append, **kwargs)
    return j, waits


@pytest.mark.parametrize("reply, want", [
    (score(85), 0.85),
    ("```json\n" + score(100) + "\n```", 1.0),
    ("{draft} " + score(90) + " wait, no. " + score(10), 0.1),
    ('{"score": 0.0, "weakest": "a { brace"}', 0.0),
])
def test_parse_score(reply, want):
    assert parse_score(reply) == want


@pytest.mark.parametrize("reply", [
    "", "Score: 85", '{"weakest": "x"}', '{"weakest": "x", "sco', score(101), score(-1),
    score(0.9), score("true"), score('"85"'), score("null"), score("NaN"),
])
def test_parse_score_rejects_instead_of_guessing(reply):
    with pytest.raises(UnparseableReply):
        parse_score(reply)


def test_request_and_usage(fake):
    fake.script = [score(70)]
    j, _ = judge(fake, api_key="k", max_tokens=99)
    assert j("Tesla stayed {here}.", CTX) == 0.7
    path, headers, body = fake.requests[0]
    assert path == "/v1/chat/completions" and headers["Authorization"] == "Bearer k"
    assert (body["model"], body["temperature"], body["max_tokens"]) == ("m", 0, 99)
    assert CTX[0] in fake.prompt(0) and "Tesla stayed {here}." in fake.prompt(0)
    assert (j.usage.calls, j.usage.prompt_tokens, j.usage.completion_tokens) == (1, 100, 10)
    assert len(j.usage.latencies_ms) == 1


def test_cost():
    assert Usage(prompt_tokens=2_000_000, completion_tokens=500_000).cost(0.5, 4) == 3.0


def test_bad_reply_is_retried_with_the_reason_and_still_billed(fake):
    fake.script = ["I think it is fine", score(40)]
    j, _ = judge(fake)
    assert j("a", CTX) == 0.4
    assert "no JSON object" in fake.prompt(1) and "no JSON object" not in fake.prompt(0)
    assert j.usage.calls == 2 and j.usage.prompt_tokens == 200


def test_two_bad_replies_raise_and_are_not_cached(fake, tmp_path):
    fake.script = ["no", "no", score(40)]
    j, _ = judge(fake, cache=tmp_path / "c.jsonl")
    with pytest.raises(UnparseableReply, match="reply was 'no'"):
        j("a", CTX)
    assert j("a", CTX) == 0.4


def test_transient_errors_back_off(fake):
    fake.script = [(429, {"Retry-After": "7"}), (503, {"Retry-After": "Fri, 18 Dec 2026 00:00:00"}),
                   b'{"error": "overloaded"}', b"<html>", score(50)]
    j, waits = judge(fake)
    assert j("a", CTX) == 0.5
    assert waits == [7.0, 2.0, 4.0, 8.0]
    assert j.usage.calls == 1


def test_refused_key_fails_at_once_and_outage_gives_up(fake):
    fake.script = [(401, {})]
    j, waits = judge(fake)
    with pytest.raises(EndpointError, match="HTTP 401: nope"):
        j("a", CTX)
    assert waits == []
    fake.script = [(500, {})] * 3
    j, waits = judge(fake, http_retries=2)
    with pytest.raises(EndpointError, match="gave up after 3 tries"):
        j("a", CTX)
    assert waits == [1.0, 2.0]


def test_cache_survives_a_killed_run_and_is_keyed_on_model_and_input(fake, tmp_path):
    cache = tmp_path / "new" / "c.jsonl"
    fake.script = [score(10), score(20)]
    j, _ = judge(fake, cache=cache)
    assert [j("a", CTX), j("b", CTX), j("a", CTX)] == [0.1, 0.2, 0.1]
    assert (j.usage.calls, j.usage.cache_hits) == (2, 1)
    cache.write_text(cache.read_text()[:-5])  # the last row was cut off mid-write

    fake.script = [score(30), score(40)]
    j, _ = judge(fake, cache=cache)
    assert [j("a", CTX), j("b", CTX)] == [0.1, 0.3]
    j, _ = judge(fake, cache=cache)
    assert j("b", CTX) == 0.3  # the row written after the broken one is readable
    other = LLMJudge("m2", fake.url, cache=cache)
    assert other("a", CTX) == 0.4


def test_a_pair_with_one_unparseable_side_is_dropped_whole():
    def flaky(answer, _):
        if answer == "bad":
            raise UnparseableReply("x")
        return float(answer == "clean")

    pairs = [Pair("negation", "clean", "corrupt", "c"), Pair("negation", "clean", "bad", "c")]
    skipped = []
    (r,) = summarize("j", score_pairs(flaky, pairs, skipped), 0.5)
    assert (r.n, r.caught, r.false_alarms) == (1, 1.0, 0.0) and skipped == [pairs[1]]
    with pytest.raises(UnparseableReply):
        score_pairs(flaky, pairs)


def test_sample_pairs_caps_each_kind():
    pairs = [Pair(k, str(i), "x", "c") for k in KINDS[:2] for i in range(20)][:25]
    got = sample_pairs(pairs, 8, seed=1)
    assert [p.kind for p in got] == [KINDS[0]] * 8 + [KINDS[1]] * 5
    assert len(set(got)) == 13 and got == sample_pairs(pairs, 8, seed=1)


def cli_args(fake, tmp_path):
    return ["judges", "--judges", "lexical", "llm", "--llm-model", "m", "--llm-base-url", fake.url,
            "--llm-cache", str(tmp_path / "c.jsonl"), "--max-pairs", "2"]


def test_cli_reports_rows_cost_and_resumes(fake, tmp_path, capsys):
    fake.script = [lambda prompt: score(0 if " not " in prompt.split("<answer>")[1] else 100)]
    args = [*cli_args(fake, tmp_path), "--llm-price", "1", "10"]
    main(args)
    out, err = capsys.readouterr()
    assert "| lexical |" in out and "| m | negation | 2 |" in out
    n = len(fake.requests)
    assert n > 0 and f"{n} calls, 0 cache hits" in err and f"${n * 200 / 1e6:.4f}" in err
    main(args)
    assert len(fake.requests) == n and f"0 calls, {n} cache hits" in capsys.readouterr().err


def test_cli_failure_paths(fake, tmp_path, capsys):
    args = cli_args(fake, tmp_path)
    fake.script = [lambda _: "no idea"]
    main(args)
    out, err = capsys.readouterr()
    assert "| m |" not in out and "gave no valid score on" in err
    with pytest.raises(SystemExit, match="no threshold from --dev-queries"):
        main([*args, "--dev-queries", "data/sample/queries.jsonl"])
    fake.script = [(401, {})]
    with pytest.raises(SystemExit, match="HTTP 401.*resume from the cache"):
        main(args)
    with pytest.raises(SystemExit):
        main(["judges", "--judges", "llm"])
    assert "needs --llm-model" in capsys.readouterr().err
