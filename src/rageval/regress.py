"""Retrieval regression gate: save a run, then fail CI if a later run is significantly worse.

`rageval eval --save run.json` writes every config's mean metrics *and* its per-query scores,
plus a fingerprint of what was measured (corpus, queries, chunking, candidate depth).
`rageval eval --baseline run.json` reruns, pairs each config with the saved one query by query,
and exits non-zero if any gated metric dropped by more than `--max-drop` **and** the drop is
significant under the paired randomization test in `stats.py`. Requiring both keeps the gate
from flapping: a 0.02 drop that is three queries flipping on a 50-query set is not a
regression you can act on, and a significant 0.001 drop is not one worth blocking a merge for.

Pairing only makes sense on the same queries, so a baseline whose fingerprint differs from the
current run is refused rather than compared. Latency is saved but never gated: it depends on
the machine, and CI runners are noisy.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .evaluate import METRICS, EvalResult
from .stats import compare_paired

FORMAT_VERSION = 1


def fingerprint(corpus: list[dict], queries: list[dict], **params) -> str:
    """A hash naming exactly what was measured: corpus, queries (in order), and `params`."""
    h = hashlib.sha256()
    for part in (corpus, queries, params):
        h.update(json.dumps(part, sort_keys=True, ensure_ascii=False).encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def save_run(path: str | Path, results: list[EvalResult], fp: str, setup: dict) -> None:
    """Write `results` (means and per-query scores) with fingerprint `fp` to `path`."""
    configs = {}
    for r in results:
        if r.config in configs:
            raise ValueError(f"config {r.config!r} appears twice; --save needs unique configs")
        configs[r.config] = {
            "n_queries": r.n_queries,
            "metrics": {m: sum(r.per_query[m]) / max(r.n_queries, 1) for m in METRICS},
            "p50_ms": r.p50_ms,
            "per_query": {m: r.per_query[m] for m in METRICS},
        }
    doc = {"format": FORMAT_VERSION, "fingerprint": fp, "setup": setup, "configs": configs}
    text = json.dumps(doc, indent=1)
    # one line per per-query list, so a saved baseline diffs readably in git
    text = re.sub(r"\[\s*([-0-9.e,\s]*?)\s*\]",
                  lambda m: "[" + re.sub(r"\s+", "", m.group(1)).replace(",", ", ") + "]", text)
    Path(path).write_text(text + "\n", encoding="utf8")


def load_run(path: str | Path) -> dict:
    """Read a saved run; raises ValueError with the reason if it isn't one this version reads."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(doc, dict) or doc.get("format") != FORMAT_VERSION:
        raise ValueError(f"{path} is not a rageval run (format {FORMAT_VERSION})")
    for key in ("fingerprint", "configs"):
        if key not in doc:
            raise ValueError(f"{path} has no {key!r}")
    return doc


@dataclass(frozen=True)
class GateCheck:
    config: str
    metric: str
    status: str  # "ok", "improved", "regressed", or "missing" (config not in this run)
    baseline: float | None = None
    current: float | None = None
    p_value: float | None = None
    wins: int = 0  # queries the current run scores higher on
    losses: int = 0

    @property
    def diff(self) -> float | None:
        if self.baseline is None or self.current is None:
            return None
        return self.current - self.baseline

    @property
    def failed(self) -> bool:
        return self.status in ("regressed", "missing")


def check_against(baseline: dict, results: list[EvalResult], fp: str,
                  metrics: tuple[str, ...] = ("recall@10", "ndcg@10"), max_drop: float = 0.01,
                  alpha: float = 0.05, resamples: int = 10_000,
                  seed: int = 0) -> list[GateCheck]:
    """Compare `results` with a loaded `baseline` run. One `GateCheck` per (config, metric).

    Every config in the baseline must be in `results` (a missing one fails: a config silently
    dropped from the run would otherwise pass the gate). Configs only in `results` are new and
    not checked. A metric regresses when it fell by more than `max_drop` and the paired
    randomization test puts p below `alpha`; it improved under the mirror-image condition.
    """
    if baseline["fingerprint"] != fp:
        raise ValueError(
            f"baseline fingerprint {baseline['fingerprint']} != this run's {fp}: the corpus, "
            "queries, chunking or --candidates changed, so per-query scores can't be paired. "
            "Regenerate the baseline with --save.")
    unknown = [m for m in metrics if m not in METRICS]
    if unknown:
        raise ValueError(f"unknown metric(s) {unknown}; choose from {list(METRICS)}")
    if max_drop < 0 or not 0 < alpha < 1:
        raise ValueError("need max_drop >= 0 and 0 < alpha < 1")
    current = {r.config: r for r in results}
    checks = []
    for config, saved in baseline["configs"].items():
        now = current.get(config)
        for m in metrics:
            if now is None:
                checks.append(GateCheck(config, m, "missing", baseline=saved["metrics"][m]))
                continue
            c = compare_paired(saved["per_query"][m], now.per_query[m], resamples, seed)
            status = "ok"
            if c.significant(alpha) and c.diff < -max_drop:
                status = "regressed"
            elif c.significant(alpha) and c.diff > max_drop:
                status = "improved"
            checks.append(GateCheck(config, m, status, c.mean_a, c.mean_b, c.p_value,
                                    c.wins, c.losses))
    return checks


GATE_HEADER = (
    "| config | metric | baseline | now | diff | p | wins / losses | status |\n"
    "|---|---|---|---|---|---|---|---|"
)


def gate_row(c: GateCheck) -> str:
    if c.status == "missing":
        return f"| {c.config} | {c.metric} | {c.baseline:.3f} | - | - | - | - | MISSING |"
    p = f"{c.p_value:.4f}" if c.p_value >= 1e-4 else "<0.0001"
    status = c.status.upper() if c.failed else c.status
    return (f"| {c.config} | {c.metric} | {c.baseline:.3f} | {c.current:.3f} | {c.diff:+.3f} "
            f"| {p} | {c.wins} / {c.losses} | {status} |")

