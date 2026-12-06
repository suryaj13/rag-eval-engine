// JS port of rageval's chunking, BM25, GloVe embedder, vector index, RRF hybrid and metrics
// (src/rageval/*.py), so the playground runs entirely in the browser.
// tests/test_web_parity.py checks the JS benchmark numbers against the Python ones.

const TOKEN = /[a-z0-9]+/g;
const STOPWORDS = new Set(("a an and are as at be by for from has he in is it its of on that the to " +
  "was were will with what which who whom when where why how did do does").split(" "));

export const tokensOf = (text) => text.toLowerCase().match(TOKEN) || [];
export const tokenize = (text) => tokensOf(text).filter((t) => !STOPWORDS.has(t));

export function chunkText(docId, text, size = 200, overlap = 40) {
  if (size <= 0) throw new Error("size must be positive");
  if (overlap < 0 || overlap >= size) throw new Error("overlap must be in [0, size)");
  const words = text.split(/\s+/).filter(Boolean);
  const chunks = [];
  const step = size - overlap;
  for (let n = 0, start = 0; start < words.length; n++, start += step) {
    chunks.push({ id: `${docId}#${n}`, docId, text: words.slice(start, start + size).join(" ") });
    if (start + size >= words.length) break;
  }
  return chunks;
}

function topK(scores, k, keep = () => true) {
  const idx = [];
  for (let i = 0; i < scores.length; i++) if (keep(scores[i])) idx.push(i);
  idx.sort((a, b) => scores[b] - scores[a] || a - b);
  return idx.slice(0, k);
}

export class BM25Index {
  constructor(k1 = 1.2, b = 0.75) {
    Object.assign(this, { k1, b, name: "bm25", chunks: [], lens: [], postings: new Map() });
  }
  add(chunks) {
    for (const c of chunks) {
      const i = this.chunks.length;
      this.chunks.push(c);
      const toks = tokenize(c.text);
      this.lens.push(toks.length);
      const tf = new Map();
      for (const t of toks) tf.set(t, (tf.get(t) || 0) + 1);
      for (const [t, f] of tf) {
        if (!this.postings.has(t)) this.postings.set(t, []);
        this.postings.get(t).push([i, f]);
      }
    }
  }
  search(query, k = 10) {
    const n = this.chunks.length;
    if (!n) return [];
    const avg = this.lens.reduce((a, b) => a + b, 0) / n;
    const scores = new Float32Array(n);
    for (const term of new Set(tokenize(query))) {
      const plist = this.postings.get(term);
      if (!plist) continue;
      const idf = Math.log(1 + (n - plist.length + 0.5) / (plist.length + 0.5));
      for (const [i, tf] of plist) {
        scores[i] += (idf * tf * (this.k1 + 1)) / (tf + this.k1 * (1 - this.b + (this.b * this.lens[i]) / avg));
      }
    }
    return topK(scores, k, (s) => s > 0).map((i) => ({ chunk: this.chunks[i], score: scores[i] }));
  }
}

function halfToFloat(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

export class GloveEmbedder {
  // vocab: string[], f16: Uint16Array of vocab.length * dim half floats
  constructor(vocab, f16, dim = 100) {
    this.name = `glove-${dim}`;
    this.dim = dim;
    this.index = new Map(vocab.map((w, i) => [w, i]));
    this.vecs = new Float32Array(f16.length);
    for (let i = 0; i < f16.length; i++) this.vecs[i] = halfToFloat(f16[i]);
  }
  embedOne(text) {
    const out = new Float32Array(this.dim);
    let n = 0;
    for (const t of tokensOf(text)) {
      const id = this.index.get(t);
      if (id === undefined) continue;
      n += 1;
      for (let d = 0; d < this.dim; d++) out[d] += this.vecs[id * this.dim + d];
    }
    if (n) for (let d = 0; d < this.dim; d++) out[d] /= n;
    let norm = 0;
    for (let d = 0; d < this.dim; d++) norm += out[d] * out[d];
    norm = Math.sqrt(norm) || 1;
    for (let d = 0; d < this.dim; d++) out[d] /= norm;
    return out;
  }
}

export class VectorIndex {
  constructor(embedder) {
    Object.assign(this, { embedder, name: embedder.name, chunks: [], vecs: [] });
  }
  add(chunks) {
    for (const c of chunks) { this.chunks.push(c); this.vecs.push(this.embedder.embedOne(c.text)); }
  }
  search(query, k = 10) {
    if (!this.chunks.length) return [];
    const q = this.embedder.embedOne(query), dim = q.length;
    const scores = new Float32Array(this.chunks.length);
    this.vecs.forEach((v, i) => { let s = 0; for (let d = 0; d < dim; d++) s += v[d] * q[d]; scores[i] = s; });
    return topK(scores, k).map((i) => ({ chunk: this.chunks[i], score: scores[i] }));
  }
}

// fusion "rrf": w * 2/(rrfK + rank)  ·  fusion "score": w * min-max-normalized score
// (weight = share for retriever a; 0.5 + rrf is classic unweighted RRF). Mirrors bm25.py.
export function fuse(listA, listB, { weight = 0.5, fusion = "rrf", rrfK = 60, k = 10 } = {}) {
  const fused = new Map(), byId = new Map();
  for (const [hits, w] of [[listA, weight], [listB, 1 - weight]]) {
    const hi = hits.length ? hits[0].score : 0, lo = hits.length ? hits[hits.length - 1].score : 0;
    const span = hi - lo || 1;
    hits.forEach((hit, r) => {
      const s = fusion === "rrf" ? (2 * w) / (rrfK + r + 1) : (w * (hit.score - lo)) / span;
      fused.set(hit.chunk.id, (fused.get(hit.chunk.id) || 0) + s);
      byId.set(hit.chunk.id, hit.chunk);
    });
  }
  return [...fused.keys()].sort((x, y) => fused.get(y) - fused.get(x)).slice(0, k)
    .map((id) => ({ chunk: byId.get(id), score: fused.get(id) }));
}

export class HybridIndex {
  constructor(a, b, rrfK = 60, depth = 100, weight = 0.5, fusion = "rrf") {
    Object.assign(this, { a, b, rrfK, depth, weight, fusion, name: `hybrid(${a.name} + ${b.name})` });
  }
  add(chunks) { this.a.add(chunks); this.b.add(chunks); }
  search(query, k = 10) {
    return fuse(this.a.search(query, this.depth), this.b.search(query, this.depth),
                { weight: this.weight, fusion: this.fusion, rrfK: this.rrfK, k });
  }
}

export function buildIndex(index, docs, size = 400, overlap = 0) {
  for (const [id, text] of docs) index.add(chunkText(id, text, size, overlap));
  return index;
}

export function dedupe(ids) { return [...new Set(ids)]; }

// rank (1-based) of `relevant` in the deduped doc ranking, or null if not in the top `depth`
export function rankOf(index, query, relevant, depth = 50) {
  const docs = dedupe(index.search(query, depth * 3).map((h) => h.chunk.docId)).slice(0, depth);
  const r = docs.indexOf(relevant);
  return r < 0 ? null : r + 1;
}

export function summarize(ranks) {
  const n = ranks.length || 1;
  const recall = (k) => ranks.filter((r) => r !== null && r <= k).length / n;
  return {
    "recall@1": recall(1), "recall@5": recall(5), "recall@10": recall(10),
    mrr: ranks.reduce((s, r) => s + (r ? 1 / r : 0), 0) / n,
    "ndcg@10": ranks.reduce((s, r) => s + (r && r <= 10 ? 1 / Math.log2(r + 1) : 0), 0) / n,
  };
}
