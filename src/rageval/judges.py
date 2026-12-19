"""Score the faithfulness judges themselves: a labelled test set of grounded vs broken answers.

A faithfulness score is only useful if you know what it misses. This module builds pairs of
answers about a passage with the label known by construction: one answer the passage supports, and
a minimally edited copy that it does not. A judge is any function `(answer, contexts) -> score in
[0, 1]`, so a lexical check and an LLM judge can be graded on the same pairs.

Pair kinds (clean answer -> corrupted answer):

- `swap-foreign`: a passage sentence -> one name or number replaced by one the passage never has
- `swap-local`: the same, but the replacement occurs elsewhere in the same passage
- `negation`: a passage sentence -> "not" inserted after its first auxiliary verb
- `qa-wrong`: "<question>: <gold answer>" -> the same question with another name/number from the
  passage. Here even the clean side is a human paraphrase, not text copied from the passage.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

from .answers import faithfulness, split_sentences
from .llm_judge import UnparseableReply

Judge = Callable[[str, list[str]], float]
KINDS = ("swap-foreign", "swap-local", "negation", "qa-wrong")

_NUMBER = r"\d+(?:[.,]\d+)*"
_NUMBER_SPAN = re.compile(rf"(?<![\w.,]){_NUMBER}(?!\w)")
_NAME_SPAN = re.compile(r"(?<![\w-])[A-Z][a-z]+(?: [A-Z][a-z]+)*(?![\w-])")
_AUX = re.compile(r"\b(is|are|was|were|can|could|will|would)\b(?! not\b)")
_NEGATIVE = re.compile(r"\b(not|no|never|none|neither|nor|without)\b|n't\b", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Pair:
    kind: str
    clean: str  # supported by `context`
    corrupt: str  # not supported by `context`
    context: str


Spans = dict[str, list[str]]  # "number" / "name" -> the spans of that type


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def spans(sentence: str, common: frozenset[str] = frozenset()) -> Spans:
    """Names and numbers in a sentence.

    A capital letter does not always mean a name, so two cases are skipped: position 0 (start of
    the sentence) and single words in `common`, the words also seen in lowercase ("There", "War").
    """
    return {
        "number": [m.group() for m in _NUMBER_SPAN.finditer(sentence)],
        "name": [
            m.group() for m in _NAME_SPAN.finditer(sentence)
            if m.start() > 0 and m.group().lower() not in common
        ],
    }


def _has(text: str, span: str) -> bool:
    return f" {' '.join(_words(span))} " in f" {' '.join(_words(text))} "


def _overlaps(a: str, b: str) -> bool:
    return not set(_words(a)).isdisjoint(_words(b))


def _replace(sentence: str, old: str, new: str) -> str:
    """Replace whole-token occurrences of `old`, all of them, so no correct copy survives."""
    return re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", lambda _: new, sentence)


def _swap(rng: random.Random, sentence: str, found: Spans, pool: Spans) -> str | None:
    """Replace one of the `found` spans with a same-type span from `pool` new to the sentence."""
    options = [(kind, span) for kind, group in found.items() for span in dict.fromkeys(group)]
    rng.shuffle(options)
    for kind, old in options:
        new = [s for s in pool[kind] if not _has(sentence, s) and not _overlaps(s, old)]
        if new:
            return _replace(sentence, old, rng.choice(new))
    return None


def _pool(text: str, common: frozenset[str]) -> Spans:
    """Distinct names and numbers in `text`, in order of appearance."""
    pool: dict[str, dict[str, None]] = {"number": {}, "name": {}}
    for sentence in split_sentences(text):
        for kind, found in spans(sentence, common).items():
            pool[kind].update(dict.fromkeys(found))
    return {kind: list(found) for kind, found in pool.items()}


def _answer_type(answer: str) -> str | None:
    if re.fullmatch(_NUMBER, answer):
        return "number"
    return "name" if _NAME_SPAN.fullmatch(answer) else None


def build_pairs(queries: list[dict], corpus: list[dict], seed: int = 0) -> list[Pair]:
    """Up to one pair of each kind per query, skipping kinds its passage has no material for.

    `queries` rows need `relevant` (the first id is the passage) and `answers`.
    """
    rng = random.Random(seed)
    docs = {d["id"]: d["text"] for d in corpus}
    common = frozenset(w for text in docs.values() for w in re.findall(r"\b[a-z]+\b", text))
    local_pools = {doc_id: _pool(text, common) for doc_id, text in docs.items()}
    everywhere = {
        kind: list(dict.fromkeys(s for p in local_pools.values() for s in p[kind]))
        for kind in ("number", "name")
    }
    pairs = []
    for q in queries:
        if not q.get("answers"):
            raise ValueError(f"query {q['query']!r} has no gold answers")
        doc_id = q["relevant"][0]
        passage, local = docs[doc_id], local_pools[doc_id]
        sentences = split_sentences(passage)

        s = rng.choice(sentences)
        found = spans(s, common)
        # 50 random candidates are plenty; checking every name in the corpus would be slow.
        foreign = {
            kind: [c for c in rng.sample(v, min(len(v), 50)) if not _overlaps(c, passage)]
            for kind, v in everywhere.items()
        }
        if (bad := _swap(rng, s, found, foreign)) is not None:
            pairs.append(Pair("swap-foreign", s, bad, passage))
        if (bad := _swap(rng, s, found, local)) is not None:
            pairs.append(Pair("swap-local", s, bad, passage))

        negatable = [s for s in sentences if _AUX.search(s) and not _NEGATIVE.search(s)]
        if negatable:
            s = rng.choice(negatable)
            pairs.append(Pair("negation", s, _AUX.sub(r"\1 not", s, count=1), passage))

        gold = next((a for a in q["answers"] if _answer_type(a) and _has(passage, a)), None)
        if gold:
            # A candidate must not share a word with any gold answer, or appear in the question.
            wrong = [
                c for c in local[_answer_type(gold)]
                if not _has(q["query"], c) and not any(_overlaps(c, g) for g in q["answers"])
            ]
            if wrong:
                stem = q["query"].strip().rstrip("?").rstrip()
                pairs.append(
                    Pair("qa-wrong", f"{stem}: {gold}", f"{stem}: {rng.choice(wrong)}", passage)
                )
    return pairs


def lexical_judge(answer: str, contexts: list[str]) -> float:
    """Content-word support of the weakest sentence: the score `faithfulness` thresholds."""
    return min((c.support for c in faithfulness(answer, contexts).claims), default=1.0)


def bigram_judge(answer: str, contexts: list[str]) -> float:
    """Share of the answer's word pairs (stopwords kept) that occur in one single context.

    Word order and "not" now count, at the price of penalizing every rewording.
    """
    def bigrams(text: str) -> set[tuple[str, str]]:
        words = _words(text)
        return set(pairwise(words))

    want = bigrams(answer)
    if not want:
        return 1.0
    return max((len(want & bigrams(c)) / len(want) for c in contexts), default=0.0)


JUDGES: dict[str, Judge] = {"lexical": lexical_judge, "bigram": bigram_judge}


@dataclass
class JudgeResult:
    judge: str
    kind: str
    n: int
    threshold: float
    caught: float  # corrupted answers scored below the threshold
    false_alarms: float  # clean answers scored below the threshold
    pair_accuracy: float  # clean scored above its corrupted copy; a tie counts half

    def row(self) -> str:
        return (
            f"| {self.judge} | {self.kind} | {self.n} | {self.threshold:.2f} | {self.caught:.3f} "
            f"| {self.false_alarms:.3f} | {self.pair_accuracy:.3f} |"
        )


JUDGE_TABLE_HEADER = (
    "| judge | pair kind | pairs | threshold | caught | false alarms | pair accuracy |\n"
    "|---|---|---|---|---|---|---|"
)

Scored = list[tuple[str, float, float]]  # (kind, clean score, corrupt score)


def sample_pairs(pairs: list[Pair], per_kind: int, seed: int = 0) -> list[Pair]:
    """At most `per_kind` random pairs of each kind, for judges that cost money per call."""
    rng = random.Random(seed)
    out = []
    for kind in KINDS:
        group = [p for p in pairs if p.kind == kind]
        out += rng.sample(group, min(per_kind, len(group)))
    return out


def score_pairs(judge: Judge, pairs: list[Pair], skipped: list[Pair] | None = None) -> Scored:
    """Run the judge once on both sides of every pair.

    If the judge gives no valid score for either side, the whole pair is added to `skipped`, so
    the caught and false-alarm rates keep the same denominator. Without `skipped` it raises.
    """
    scored = []
    for p in pairs:
        try:
            scored.append((p.kind, judge(p.clean, [p.context]), judge(p.corrupt, [p.context])))
        except UnparseableReply:
            if skipped is None:
                raise
            skipped.append(p)
    return scored


def pick_threshold(scored: Scored) -> float:
    """The cut that maximizes (caught - false alarms), each pair kind weighted equally.

    Tune this on held-out pairs, never on the ones you report. Ties go to the lowest cut, the one
    that flags the fewest answers.
    """
    if not scored:
        raise ValueError("need at least one scored pair")
    kinds = {kind for kind, _, _ in scored}

    def gain(t: float) -> float:
        return sum(
            (r.caught - r.false_alarms) / len(kinds) for r in summarize("", scored, t)
        )

    return max((i / 100 for i in range(1, 101)), key=lambda t: round(gain(t), 9))


def summarize(judge: str, scored: Scored, threshold: float) -> list[JudgeResult]:
    """One result per pair kind present in `scored`."""
    out = []
    for kind in KINDS:
        rows = [(clean, bad) for k, clean, bad in scored if k == kind]
        if not rows:
            continue
        n = len(rows)
        out.append(
            JudgeResult(
                judge=judge,
                kind=kind,
                n=n,
                threshold=threshold,
                caught=sum(bad < threshold for _, bad in rows) / n,
                false_alarms=sum(clean < threshold for clean, _ in rows) / n,
                pair_accuracy=sum((c > b) + 0.5 * (c == b) for c, b in rows) / n,
            )
        )
    return out
