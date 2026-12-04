"""Regenerate every figure in assets/ from real eval runs on the SQuAD v1.1 dev benchmark.

    python scripts/build_squad.py && bash scripts/download_glove.sh
    pip install -e ".[viz]" && python scripts/make_figures.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rageval.evaluate import build_index, load_jsonl
from rageval.metrics import dedupe

ASSETS, DATA = ROOT / "assets", ROOT / "data" / "squad-dev"
BG, PANEL, GRID, FG, MUTED = "#0d1117", "#161b22", "#30363d", "#e6edf3", "#8b949e"
COLORS = {"hashing-512": "#8b949e", "glove-100": "#58a6ff", "bm25": "#3fb950",
          "hybrid:bm25+glove-100": "#d2a8ff"}
LABELS = {"hashing-512": "hashed bag-of-words", "glove-100": "GloVe dense (mean-pooled)",
          "bm25": "BM25", "hybrid:bm25+glove-100": "hybrid RRF (BM25 + GloVe)"}
DEPTH = 50

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "axes.edgecolor": GRID, "axes.labelcolor": FG, "text.color": FG,
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 12,
    "axes.spines.top": False, "axes.spines.right": False,
})


def ranks(spec: str, corpus, queries, size=400, overlap=0) -> tuple[list[int | None], float]:
    """1-based rank of the relevant passage for each query (None if not in top DEPTH)."""
    index = build_index(corpus, spec, size, overlap)
    out, lat = [], []
    for q in queries:
        t0 = time.perf_counter()
        hits = index.search(q["query"], k=DEPTH * 3)
        lat.append((time.perf_counter() - t0) * 1000)
        ranked = dedupe([h.chunk.doc_id for h in hits])[:DEPTH]
        rel = q["relevant"][0]
        out.append(ranked.index(rel) + 1 if rel in ranked else None)
    lat.sort()
    return out, lat[len(lat) // 2]


def recall(r: list[int | None], k: int) -> float:
    return sum(x is not None and x <= k for x in r) / len(r)


def mrr(r: list[int | None]) -> float:
    return sum(1 / x for x in r if x) / len(r)


def title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=15, fontweight="bold", pad=12)


def fig_ablation(res: dict) -> None:
    metrics = [("recall@1", lambda r: recall(r, 1)), ("recall@5", lambda r: recall(r, 5)),
               ("recall@10", lambda r: recall(r, 10)), ("MRR", mrr)]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    w = 0.2
    for j, (spec, (r, _)) in enumerate(res.items()):
        vals = [f(r) for _, f in metrics]
        xs = [i + (j - 1.5) * w for i in range(len(metrics))]
        ax.bar(xs, vals, w * 0.92, color=COLORS[spec], label=LABELS[spec])
        for x, v in zip(xs, vals, strict=True):
            ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=9, color=FG)
    ax.set_xticks(range(len(metrics)), [m for m, _ in metrics])
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    title(ax, "retriever ablation on SQuAD v1.1 dev (2,067 passages, 1,000 questions)")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.08), frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(ASSETS / "ablation.png", dpi=160)
    plt.close(fig)


def fig_recall_curve(res: dict) -> None:
    ks = list(range(1, DEPTH + 1))
    fig, ax = plt.subplots(figsize=(12, 4.6))
    for spec, (r, _) in res.items():
        ax.plot(ks, [recall(r, k) for k in ks], color=COLORS[spec], lw=2.2, label=LABELS[spec])
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("k (passages retrieved)")
    ax.set_ylabel("recall@k")
    ax.grid(alpha=0.6)
    title(ax, "recall@k: how deep do you need to retrieve?")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "recall_at_k.png", dpi=160)
    plt.close(fig)


def fig_chunk_sweep(corpus, queries) -> dict:
    sizes = [25, 50, 100, 200, 400]
    sweep = {}
    fig, ax = plt.subplots(figsize=(12, 4.4))
    for spec in ("bm25", "glove-100"):
        vals = []
        for s in sizes:
            r, _ = ranks(spec, corpus, queries, size=s, overlap=s // 5 if s < 400 else 0)
            vals.append(recall(r, 5))
        sweep[spec] = vals
        ax.plot(range(len(sizes)), vals, "o-", color=COLORS[spec], lw=2.2, ms=7,
                label=LABELS[spec])
        for i, v in enumerate(vals):
            ax.text(i, v + 0.025, f"{v:.2f}", ha="center", fontsize=10)
    ax.set_xticks(range(len(sizes)), [f"{s} words" for s in sizes[:-1]] + ["whole passage"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("recall@5")
    ax.grid(alpha=0.6)
    title(ax, "chunk size sweep (20% overlap): BM25 wants whole passages, dense likes tiny chunks")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "chunk_sweep.png", dpi=160)
    plt.close(fig)
    return sweep


def gif_terminal() -> None:
    """Replays the real CLI: runs `rageval eval` and animates its actual stdout."""
    import subprocess

    cmd = ["rageval", "eval", "--corpus", "data/squad-dev/corpus.jsonl",
           "--queries", "data/squad-dev/queries.jsonl", "--chunk-size", "400", "--overlap", "0",
           "--retrievers", "hashing-512", "glove-100", "bm25", "hybrid:bm25+glove-100"]
    out = subprocess.run([sys.executable, "-m", "rageval.cli", *cmd[1:]], cwd=ROOT,
                         capture_output=True, text=True, check=True,
                         env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
    lines = ["$ rageval eval --corpus data/squad-dev/corpus.jsonl \\",
             "    --queries data/squad-dev/queries.jsonl --chunk-size 400 \\",
             "    --retrievers hashing-512 glove-100 bm25 hybrid:bm25+glove-100", ""]
    lines += out.stdout.rstrip().splitlines()
    fig = plt.figure(figsize=(11, 3.9))
    fig.patch.set_facecolor("#010409")
    for i, c in enumerate(["#f85149", "#d29922", "#3fb950"]):
        fig.text(0.03 + i * 0.025, 0.93, "●", color=c, fontsize=12)
    txt = fig.text(0.03, 0.84, "", va="top", family="DejaVu Sans Mono", fontsize=10.5,
                   color=FG, linespacing=1.5)
    script = []  # (number of full lines, partial chars of next line)
    for li, line in enumerate(lines):
        step = 5 if li < 3 else len(line) or 1
        script += [(li, c) for c in range(0, len(line) + 1, step)]
    script += [(len(lines), 0)] * 30

    def update(i):
        n, c = script[i]
        body = "\n".join(lines[:n] + ([lines[n][:c]] if n < len(lines) else []))
        txt.set_text(body + ("█" if i % 2 == 0 and n < len(lines) else ""))
        return (txt,)

    anim = animation.FuncAnimation(fig, update, frames=len(script))
    anim.save(ASSETS / "demo.gif", writer=animation.PillowWriter(fps=14), dpi=100)
    plt.close(fig)


def banner(res: dict, out: str, size: tuple[float, float]) -> None:
    fig = plt.figure(figsize=size)
    fig.text(0.05, 0.72, "rag-eval-engine", fontsize=50, fontweight="bold")
    fig.text(0.05, 0.56, "RAG you can measure", fontsize=21, color=MUTED)
    fig.text(0.05, 0.40, "recall@k · MRR · nDCG · BM25 / dense / hybrid · MCP server",
             fontsize=13.5, color="#58a6ff", family="DejaVu Sans Mono")
    bm = recall(res["bm25"][0], 5)
    fig.text(0.05, 0.13, f"{bm:.0%}", fontsize=46, fontweight="bold", color="#3fb950")
    fig.text(0.205, 0.155, "recall@5 on 1,000 SQuAD questions (BM25)", fontsize=15)
    ax = fig.add_axes([0.66, 0.24, 0.30, 0.56])
    specs = list(res)
    vals = [recall(res[s][0], 5) for s in specs]
    ax.barh(range(len(specs)), vals, color=[COLORS[s] for s in specs], height=0.65)
    ax.set_yticks(range(len(specs)), [LABELS[s].split(" (")[0] for s in specs], fontsize=10)
    ax.set_xlim(0, 1)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_facecolor(BG)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    fig.text(0.66, 0.07, "recall@5 by retriever", fontsize=11, color=MUTED)
    fig.text(0.05, 0.03, "github.com/suryaj13/rag-eval-engine", fontsize=11, color=MUTED,
             family="DejaVu Sans Mono")
    fig.savefig(ASSETS / out, dpi=100)
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    corpus, queries = load_jsonl(DATA / "corpus.jsonl"), load_jsonl(DATA / "queries.jsonl")
    res = {spec: ranks(spec, corpus, queries) for spec in COLORS}
    summary = {s: {"recall@1": recall(r, 1), "recall@5": recall(r, 5),
                   "recall@10": recall(r, 10), "mrr": mrr(r), "p50_ms": p50}
               for s, (r, p50) in res.items()}
    fig_ablation(res)
    fig_recall_curve(res)
    summary["chunk_sweep_recall@5"] = fig_chunk_sweep(corpus, queries)
    gif_terminal()
    banner(res, "banner.png", (12.8, 4.0))
    banner(res, "social_preview.png", (12.8, 6.4))
    (ASSETS / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
