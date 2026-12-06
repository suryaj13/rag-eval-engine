import { useEffect, useMemo, useState } from "react";
import { Button } from "@/components/base/buttons/button";
import { SegmentedControl, SegmentedControlItem } from "@/components/base/segmented-control/segmented-control";
import { Slider } from "@/components/base/slider/slider";
import { rankOf } from "@/engine/engine.js";
import { HitColumns } from "@/site/Hits";
import { Ladder } from "@/site/Ladder";
import { KEYS, topDocs, useRag, type Key } from "@/site/store";

export function Search({ q, ask }: { q: string; ask: (q: string) => void }) {
  const rag = useRag();
  const [draft, setDraft] = useState(q);
  const [weight, setWeight] = useState(0.5), [fusion, setFusion] = useState("rrf");
  const query = q || rag?.queries[3][0] || "";
  useEffect(() => { setDraft(query); }, [query]);

  const samples = useMemo(() => rag ? [rag.queries[3][0], rag.queries[11][0], "who invented alternating current?", rag.queries[27][0], "what causes the amazon rainforest to lose trees?", rag.queries[40][0]] : [], [rag?.queries]);
  const out = useMemo(() => {
    if (!rag || !query) return null;
    if (rag.idx.hybrid) { rag.idx.hybrid.weight = weight; rag.idx.hybrid.fusion = fusion; }
    const goldId = rag.gold.get(query);
    const lists: Partial<Record<Key, any>> = {}, ranks: Partial<Record<Key, number | null>> = {};
    for (const k of KEYS) if (rag.idx[k]) { lists[k] = topDocs(rag.idx[k], query, rag.text); if (goldId) ranks[k] = rankOf(rag.idx[k], query, goldId); }
    return { goldId, lists, ranks };
  }, [rag, rag?.stage, query, weight, fusion]);
  const labels = { hybrid: `Hybrid, ${Math.round(weight * 100)}% BM25` };

  return (
    <>
      <div className="py-8">
        <h1 className="max-w-[20em] text-balance text-[clamp(28px,4vw,44px)] font-semibold leading-[1.1] tracking-[-0.022em]">Ask one question. See which retriever finds the labelled answer.</h1>
        <p className="mt-3.5 max-w-[68ch] text-[16px] text-text-secondary">2,067 passages from 48 Wikipedia articles (the SQuAD v1.1 dev set), searched three ways in your browser. 1,000 of the questions come with a passage a human marked as the answer, so each retriever can be scored instead of eyeballed.</p>
      </div>

      <form className="flex flex-wrap gap-2.5" onSubmit={(e) => { e.preventDefault(); if (draft.trim()) ask(draft.trim()); }}>
        <input value={draft} onChange={(e) => setDraft(e.target.value)} placeholder="e.g. which team won super bowl 50?" aria-label="Question" autoComplete="off"
          className="h-11 min-w-0 flex-1 basis-72 rounded-xl border border-border-button-default bg-background-primary-default px-4 text-[16px] shadow-xs outline-none placeholder:text-text-placeholder focus-visible:border-accent-500 focus-visible:ring-2 focus-visible:ring-accent-200" />
        <Button type="submit" className="h-11 px-4">Search</Button>
        <Button type="button" variant="secondary" className="h-11 px-4" disabled={!rag} onClick={() => rag && ask(rag.queries[Math.floor(Math.random() * rag.queries.length)][0])}>Random labelled question</Button>
      </form>
      <div className="mt-3 flex flex-wrap gap-2">
        {samples.map((s, i) => (
          <button key={s} onClick={() => ask(s)} className={`${i > 2 ? "hidden sm:block" : ""} rounded-full border px-3 py-1 text-left text-body-regular transition-colors hover:border-neutral-400 hover:text-text-primary ${s === query ? "border-neutral-400 bg-background-primary-default text-text-primary" : "border-separator-border text-text-secondary"}`}>{s}</button>
        ))}
      </div>

      {!rag && <p className="mt-8 font-mono text-body-regular text-text-secondary">loading 2,067 passages…</p>}
      {rag && out && (
        <div className="mt-7 space-y-5">
          {out.goldId ? <Ladder ranks={out.ranks} labels={labels} /> : (
            <p className="rounded-2xl border border-separator-border bg-background-primary-default px-5 py-4 text-text-secondary">This isn't one of the 1,000 labelled questions, so there's no answer passage to score against. The three result lists below are still live.</p>
          )}
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-body-regular text-text-secondary">
            <span className="text-text-primary">Hybrid mix</span>
            <SegmentedControl aria-label="Fusion method" selectedKeys={[fusion]} onSelectionChange={(k) => setFusion([...k][0] as string)}>
              <SegmentedControlItem id="rrf">rank fusion</SegmentedControlItem><SegmentedControlItem id="score">score fusion</SegmentedControlItem>
            </SegmentedControl>
            <span className="flex items-center gap-2.5">all dense
              <span className="w-44"><Slider aria-label="BM25 share of the hybrid" thumbLabel="BM25 share" value={weight} onChange={setWeight} minValue={0} maxValue={1} step={0.05} showTooltip={false} /></span>
              all BM25</span>
            {rag.stage !== "all" && <span className="font-mono text-caption-1-regular">BM25 ready, loading GloVe vectors (4.5 MB)…</span>}
          </div>
          <HitColumns query={query} lists={out.lists} goldId={out.goldId} labels={labels} />
        </div>
      )}
    </>
  );
}
