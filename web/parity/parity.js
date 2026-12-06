// node web/parity/parity.js -> benchmark numbers computed by the JS port on web/public/data/
import { readFileSync } from "node:fs";
import { BM25Index, GloveEmbedder, HybridIndex, VectorIndex, buildIndex, rankOf, summarize } from "../src/engine/engine.js";

const load = (f) => readFileSync(new URL(`../public/data/${f}`, import.meta.url));
const corpus = JSON.parse(load("corpus.json"));
const queries = JSON.parse(load("queries.json"));
const raw = load("glove_vecs.f16");
const f16 = new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2);
const glove = new GloveEmbedder(JSON.parse(load("glove_vocab.json")), f16);
const specs = {
  bm25: () => new BM25Index(),
  "glove-100": () => new VectorIndex(glove),
  "hybrid:bm25+glove-100": () => new HybridIndex(new BM25Index(), new VectorIndex(glove)),
};
const out = {};
for (const [name, make] of Object.entries(specs)) {
  const idx = buildIndex(make(), corpus);
  out[name] = summarize(queries.map(([q, rel]) => rankOf(idx, q, rel)));
}
console.log(JSON.stringify(out));
