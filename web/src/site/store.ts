import { useEffect, useState } from "react";
import { BM25Index, GloveEmbedder, HybridIndex, VectorIndex, buildIndex, dedupe } from "@/engine/engine.js";

export type Key = "bm25" | "glove" | "hybrid";
export const KEYS: Key[] = ["bm25", "glove", "hybrid"];
export const TONE: Record<Key, string> = { bm25: "var(--r-bm25)", glove: "var(--r-glove)", hybrid: "var(--r-hybrid)" };
export const LABEL: Record<Key, string> = { bm25: "BM25", glove: "GloVe dense", hybrid: "Hybrid" };
export const PUBLISHED: Record<Key, string> = { bm25: "bm25", glove: "glove-100", hybrid: "hybrid:bm25+glove-100" };

export type Rag = {
  corpus: [string, string][]; queries: [string, string][]; text: Map<string, string>; gold: Map<string, string>;
  idx: Partial<Record<Key, any>>; glove: any; published: any; stage: "bm25" | "all";
};

let state: Rag | null = null;
const subs = new Set<() => void>();
let started = false;
const json = (u: string) => fetch(u).then((r) => r.json());

async function boot() {
  const [corpus, queries, published] = await Promise.all([json("data/corpus.json"), json("data/queries.json"), json("data/results.json")]);
  state = { corpus, queries, published, text: new Map(corpus), gold: new Map(queries), idx: { bm25: buildIndex(new BM25Index(), corpus) }, glove: null, stage: "bm25" };
  subs.forEach((f) => f());
  const [vocab, buf] = await Promise.all([json("data/glove_vocab.json"), fetch("data/glove_vecs.f16").then((r) => r.arrayBuffer())]);
  const glove = new GloveEmbedder(vocab, new Uint16Array(buf));
  state = { ...state, glove, stage: "all", idx: { ...state.idx, glove: buildIndex(new VectorIndex(glove), corpus), hybrid: buildIndex(new HybridIndex(new BM25Index(), new VectorIndex(glove)), corpus) } };
  (window as any).__rag = state;
  subs.forEach((f) => f());
}

/** The corpus, the 1,000 labelled questions and the three indexes; BM25 is ready first, GloVe a moment later. */
export function useRag() {
  const [, bump] = useState(0);
  useEffect(() => {
    const f = () => bump((x) => x + 1);
    subs.add(f);
    if (!started) { started = true; boot(); }
    return () => { subs.delete(f); };
  }, []);
  return state;
}

export const articleOf = (docId: string) => docId.split("#")[0].replace(/_/g, " ");

/** Top documents for a query: chunk hits collapsed to their passage, best chunk score kept. */
export function topDocs(index: any, query: string, text: Map<string, string> | null, k = 5) {
  const hits = index.search(query, 150);
  const best = new Map<string, any>();
  for (const h of hits) if (!best.has(h.chunk.docId)) best.set(h.chunk.docId, h);
  return (dedupe(hits.map((h: any) => h.chunk.docId)) as string[]).slice(0, k)
    .map((id) => ({ docId: id, score: best.get(id).score as number, text: text?.get(id) ?? (best.get(id).chunk.text as string) }));
}
