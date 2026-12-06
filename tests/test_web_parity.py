"""The browser playground (web/src/engine/engine.js) must reproduce the published benchmark numbers."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_port_reproduces_benchmark():
    js = json.loads(subprocess.run(["node", str(ROOT / "web" / "parity" / "parity.js")],
                                   capture_output=True, text=True, check=True).stdout)
    published = json.loads((ROOT / "assets" / "results.json").read_text())
    for name in ("bm25", "glove-100", "hybrid:bm25+glove-100"):
        for metric in ("recall@1", "recall@5", "recall@10"):
            assert js[name][metric] == pytest.approx(published[name][metric], abs=1e-9), (name, metric)
        # tied scores can order differently deep in the list (e.g. rank 38 vs 39), which moves
        # MRR in the 6th decimal; every reported digit still matches
        assert js[name]["mrr"] == pytest.approx(published[name]["mrr"], abs=5e-4), name


def test_site_shows_the_published_numbers():
    site = json.loads((ROOT / "web" / "public" / "data" / "results.json").read_text())
    assert site == json.loads((ROOT / "assets" / "results.json").read_text())
