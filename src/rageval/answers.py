"""Answer-level evals on top of retrieval: answer correctness and faithfulness, no LLM needed.

Retrieval metrics say whether the right passage came back. These say what happens next:

- `exact_match` / `token_f1`: SQuAD's official answer scoring (normalize, then compare tokens),
  max over the gold answers.
- `answer_recall`: does any gold answer string appear in the retrieved context at all? That is
  the ceiling for any reader working from those chunks; a reader can't be right about text it
  never saw.
- `faithfulness`: is every sentence of the answer backed by the retrieved context? Each sentence
  is a claim; a claim is supported when at least `threshold` of its content words occur in one
  single context chunk (support has to come from one place, not be stitched from scattered
  words). The score is the share of supported claims.

The faithfulness check is lexical, so it is a cheap, deterministic floor, not a judge: it catches
answers that bring in words the context never had (the usual shape of a hallucination), and it
misses paraphrases and claims built from context words with the meaning flipped. An LLM judge can
replace `faithfulness` later; this one is the baseline it has to beat on the same eval.
"""

from __future__ import annotations

import random
import re
import string
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from .bm25 import tokenize
from .llm import UnparseableReply

# A model reader: (question, contexts) -> answer, or None to abstain. May raise UnparseableReply.
Reader = Callable[[str, list[str]], "str | None"]

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    """SQuAD v1.1 normalization: lowercase, drop punctuation and articles, squash whitespace."""
    text = _ARTICLES.sub(" ", text.lower().translate(_PUNCT))
    return " ".join(text.split())


def exact_match(prediction: str, golds: list[str]) -> float:
    """1.0 if the normalized prediction equals any normalized gold answer."""
    if not golds:
        raise ValueError("need at least one gold answer")
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(g) for g in golds))


def _f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    common = Counter(pred_tokens) & Counter(gold_tokens)
    same = sum(common.values())
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    if same == 0:
        return 0.0
    precision, recall = same / len(pred_tokens), same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, golds: list[str]) -> float:
    """SQuAD token-overlap F1, max over gold answers."""
    if not golds:
        raise ValueError("need at least one gold answer")
    pred = normalize_answer(prediction).split()
    return max(_f1(pred, normalize_answer(g).split()) for g in golds)


def contains_answer(text: str, golds: list[str]) -> bool:
    """True if any non-empty normalized gold answer appears in `text` as a whole-token span."""
    hay = f" {normalize_answer(text)} "
    return any(n and f" {n} " in hay for n in (normalize_answer(g) for g in golds))


def answer_recall(contexts: list[str], golds: list[str]) -> float:
    """1.0 if a gold answer appears in any of the retrieved `contexts`."""
    return float(any(contains_answer(c, golds) for c in contexts))


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]


@dataclass
class Claim:
    sentence: str
    support: float  # best share of the sentence's content words found in one context chunk
    supported: bool


@dataclass
class Faithfulness:
    score: float  # share of claims supported; 1.0 when the answer asserts nothing
    claims: list[Claim] = field(default_factory=list)

    @property
    def unsupported(self) -> list[str]:
        return [c.sentence for c in self.claims if not c.supported]


def faithfulness(answer: str, contexts: list[str], threshold: float = 0.8) -> Faithfulness:
    """Score how much of `answer` is backed by `contexts` (see the module docstring).

    Sentences with no content words (e.g. "It is what it is.") are not claims and are skipped. With no
    context at all, every claim is unsupported.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    context_vocab = [set(tokenize(c)) for c in contexts]
    claims = []
    for sentence in split_sentences(answer):
        words = set(tokenize(sentence))
        if not words:
            continue
        support = max((len(words & v) / len(words) for v in context_vocab), default=0.0)
        claims.append(Claim(sentence, support, support >= threshold))
    if not claims:
        return Faithfulness(score=1.0)
    return Faithfulness(score=sum(c.supported for c in claims) / len(claims), claims=claims)


def best_sentence(question: str, contexts: list[str]) -> str:
    """Extractive baseline reader: the context sentence sharing the most content words with the
    question (ties go to the earlier context, i.e. the higher-ranked chunk)."""
    q = set(tokenize(question))
    best, best_overlap = "", -1
    for ctx in contexts:
        for s in split_sentences(ctx):
            overlap = len(q & set(tokenize(s)))
            if overlap > best_overlap:
                best, best_overlap = s, overlap
    return best


@dataclass
class AnswerEvalResult:
    config: str
    n_queries: int
    answer_recall: float
    contains_gold: float
    exact_match: float
    f1: float
    faithfulness: float
    unsupported_rate: float  # share of answers with at least one unsupported claim
    abstained: float = 0.0  # share of queries the reader declined to answer (model readers only)
    unparseable: int = 0  # replies that never parsed: scored wrong, left out of faithfulness

    def row(self) -> str:
        return (
            f"| {self.config} | {self.answer_recall:.3f} | {self.contains_gold:.3f} "
            f"| {self.exact_match:.3f} | {self.f1:.3f} | {self.faithfulness:.3f} "
            f"| {self.unsupported_rate:.3f} |"
        )


ANSWER_TABLE_HEADER = (
    "| config | answer recall@k | answer contains gold | EM | F1 | faithfulness "
    "| answers w/ unsupported claim |\n|---|---|---|---|---|---|---|"
)

READERS = ("best-sentence", "random-sentence")


def evaluate_answers(
    index,
    queries: list[dict],
    corpus: list[dict],
    reader: str | Reader = "best-sentence",
    k: int = 5,
    threshold: float = 0.8,
    seed: int = 0,
) -> AnswerEvalResult:
    """Retrieve top-k chunks, have `reader` answer from them, score the answer.

    `queries` rows need an `answers` list (gold strings). Readers:
    `best-sentence` answers from the retrieved chunks (grounded by construction, so its
    faithfulness should be ~1); `random-sentence` answers with a sentence from a random corpus
    passage instead (an ungrounded control, so a working faithfulness metric must score it low).
    A callable reader (e.g. `LLMReader`) is called as `reader(question, contexts)`.

    A model reader may abstain (None): that counts as a wrong answer that asserts nothing, so it is
    faithful by definition, and `abstained` reports how often it happened. A reply that never
    parsed counts as a wrong answer too, but there is no answer to check for faithfulness, so it
    is left out of the faithfulness averages rather than scored as faithful; `unparseable` counts
    them.
    """
    if isinstance(reader, str) and reader not in READERS:
        raise ValueError(f"unknown reader {reader!r}, expected one of {READERS}")
    if k < 1:
        raise ValueError("k must be >= 1")
    label = reader if isinstance(reader, str) else getattr(reader, "name", type(reader).__name__)
    rng = random.Random(seed)
    totals = Counter()
    for q in queries:
        golds = q.get("answers")
        if not golds:
            raise ValueError(f"query {q['query']!r} has no gold answers")
        contexts = [h.chunk.text for h in index.search(q["query"], k=k)]
        totals["recall"] += answer_recall(contexts, golds)
        abstain = False
        if reader == "best-sentence":
            answer = best_sentence(q["query"], contexts)
        elif reader == "random-sentence":
            answer = rng.choice(split_sentences(rng.choice(corpus)["text"]))
        else:
            try:
                answer = reader(q["query"], contexts)
            except UnparseableReply:
                totals["unparseable"] += 1
                continue
            abstain = answer is None
            totals["abstained"] += abstain
        if not abstain:  # an abstention scores 0 on correctness and asserts nothing
            totals["contains"] += contains_answer(answer, golds)
            totals["em"] += exact_match(answer, golds)
            totals["f1"] += token_f1(answer, golds)
        faith = faithfulness("" if abstain else answer, contexts, threshold)
        totals["faith"] += faith.score
        totals["unsupported"] += bool(faith.unsupported)
    n = max(len(queries), 1)
    judged = max(len(queries) - totals["unparseable"], 1)
    return AnswerEvalResult(
        config=f"{index.name} top-{k} + {label}",
        n_queries=len(queries),
        answer_recall=totals["recall"] / n,
        contains_gold=totals["contains"] / n,
        exact_match=totals["em"] / n,
        f1=totals["f1"] / n,
        faithfulness=totals["faith"] / judged,
        unsupported_rate=totals["unsupported"] / judged,
        abstained=totals["abstained"] / n,
        unparseable=totals["unparseable"],
    )
