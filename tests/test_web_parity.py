"""The browser playground (docs/engine.js) must reproduce the published benchmark numbers."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_port_reproduces_benchmark():
    js = json.loads(subprocess.run(["node", str(ROOT / "docs" / "parity.js")],
                                   capture_output=True, text=True, check=True).stdout)
    published = json.loads((ROOT / "assets" / "results.json").read_text())
    for name in ("bm25", "glove-100", "hybrid:bm25+glove-100"):
        for metric in ("recall@1", "recall@5", "recall@10", "mrr"):
            assert js[name][metric] == pytest.approx(published[name][metric], abs=1e-9), (name, metric)
