#!/usr/bin/env bash
# GloVe 6B 100d (Wikipedia + Gigaword), mirrored by gensim-data on GitHub releases. ~128 MB.
set -euo pipefail
mkdir -p ~/.cache/rageval
curl -L -o ~/.cache/rageval/glove-wiki-gigaword-100.gz \
  https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz
