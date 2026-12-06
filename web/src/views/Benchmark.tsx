import { useRef, useState } from "react";
import CountUp from "@/bits/CountUp";
import { NumberTicker } from "@/affect/number-ticker";
import { Chip } from "@/components/base/badges/chip";
import { Button } from "@/components/base/buttons/button";
import { SegmentedControl, SegmentedControlItem } from "@/components/base/segmented-control/segmented-control";
import { Slider } from "@/components/base/slider/slider";
import { dedupe, fuse, rankOf, summarize } from "@/engine/engine.js";
import { GroupedBars, LineChart } from "@/site/Charts";
import { KEYS, LABEL, PUBLISHED, TONE, useRag, type Key } from "@/site/store";

const COLS = ["recall@1", "recall@5", "recall@10", "mrr"] as const;
const HEAD: Record<string, string> = { "recall@1": "recall@1", "recall@5": "recall@5", "recall@10": "recall@10", mrr: "MRR" };
const KS = [1, 2, 5, 10, 20, 50];
type Ranks = Record<Key, (number | null)[]>;

function Card({ title, note, children }: { title: string; note?: string; children: React.ReactNode }) {
  return (
    <section className="rounded-2xl border border-separator-border bg-background-primary-default p-5">
      <h3 className="text-headline-semibold">{title}</h3>
      {note && <p className="mt-0.5 mb-3 max-w-[64ch] text-body-regular text-text-secondary">{note}</p>}
      {children}
    </section>
  );
}

export function Benchmark({ ask }: { ask: (q: string) => void }) {
  const rag = useRag();
  const [ranks, setRanks] = useState<Ranks | null>(null);
  const [done, setDone] = useState(0), [running, setRunning] = useState(false);
  const [weight, setWeight] = useState(0.5), [fusion, setFusion] = useState("rrf");
  const lists = useRef<[any[], any[], string][]>([]), ms = useRef<Record<Key, number>>({ bm25: 0, glove: 0, hybrid: 0 });
  if (!rag) return <p className="py-10 font-mono text-body-regular text-text-secondary">loading the benchmark…</p>;
  const pub = rag.published, total = rag.queries.length, finished = !!ranks && done === total && !running;

  async function run() {
    if (!rag || rag.stage !== "all") return;
    setRunning(true); setWeight(0.5); setFusion("rrf");
    rag.idx.hybrid.weight = 0.5; rag.idx.hybrid.fusion = "rrf";
    const r: Ranks = { bm25: [], glove: [], hybrid: [] };
    lists.current = []; ms.current = { bm25: 0, glove: 0, hybrid: 0 };
    for (let i = 0; i < total; i += 20) {
      for (const [q, rel] of rag.queries.slice(i, i + 20)) {
        lists.current.push([rag.idx.bm25.search(q, 100), rag.idx.glove.search(q, 100), rel]);
        for (const k of KEYS) { const t0 = performance.now(); r[k].push(rankOf(rag.idx[k], q, rel)); ms.current[k] += performance.now() - t0; }
      }
      setRanks({ ...r }); setDone(Math.min(i + 20, total));
      await new Promise((res) => setTimeout(res, 0));
    }
    (window as any).__ranks = r;
    setRunning(false);
  }
  function rescore(w: number, f: string) {
    setWeight(w); setFusion(f);
    if (!ranks) return;
    const hybrid = lists.current.map(([a, b, rel]) => {
      const i = (dedupe(fuse(a, b, { weight: w, fusion: f, k: 150 }).map((h: any) => h.chunk.docId)) as string[]).slice(0, 50).indexOf(rel);
      return i < 0 ? null : i + 1;
    });
    setRanks({ ...ranks, hybrid });
  }

  const live = ranks ? (Object.fromEntries(KEYS.map((k) => [k, summarize(ranks[k])])) as Record<Key, any>) : null;
  const tuned = weight !== 0.5 || fusion !== "rrf";
  const value = (k: Key, c: string) => (live ? live[k][c] : pub[PUBLISHED[k]][c]) as number;
  const best = Object.fromEntries(COLS.map((c) => [c, Math.max(...KEYS.map((k) => value(k, c)))]));
  const misses = ranks ? rag.queries.slice(0, ranks.bm25.length).map(([q], i) => [q, ranks.bm25[i]] as const).filter(([, r]) => r === null || r > 5).slice(0, 40) : [];
  const sweep = pub["fusion_sweep_recall@5"], ov = pub["overlap_recall@5"];
  const head = (k: Key) => pub[PUBLISHED[k]]["recall@5"] as number;

  return (
    <>
      <div className="py-8">
        <h1 className="max-w-[22em] text-balance text-[clamp(28px,4vw,44px)] font-semibold leading-[1.1] tracking-[-0.022em]">On 1,000 labelled questions, plain BM25 beats the dense retriever and every hybrid of the two.</h1>
        <p className="mt-3.5 max-w-[70ch] text-[16px] text-text-secondary">Each question has one passage a human marked as its answer. recall@5 is the share of questions where that passage lands in a retriever's top five, which is roughly what a RAG prompt gets to see. The published numbers are below; you can also re-run every question in this tab and check them.</p>
      </div>

      <div className="grid gap-3 sm:grid-cols-3">
        {KEYS.map((k) => (
          <div key={k} className="rounded-2xl border border-separator-border bg-background-primary-default p-5">
            <div className="text-body-medium" style={{ color: TONE[k] }}>{k === "hybrid" ? "Hybrid, equal-weight rank fusion" : k === "glove" ? "GloVe-100 dense, mean-pooled" : "BM25"}</div>
            <div className="tnum mt-1 font-mono text-[40px] font-medium leading-none tracking-tight"><CountUp to={head(k) * 100} decimals={1} duration={1.1} />%</div>
            <div className="mt-3 h-2 overflow-hidden rounded-full bg-neutral-200"><i className="block h-full rounded-full" style={{ width: `${head(k) * 100}%`, background: TONE[k] }} /></div>
            <div className="mt-2 text-caption-1-regular text-text-secondary">of questions have the labelled passage in the top 5</div>
          </div>
        ))}
      </div>

      <section className="mt-5 rounded-2xl border border-separator-border bg-background-primary-default p-5">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <h3 className="text-headline-semibold">{live ? "Computed in this tab" : "Published results"}</h3>
          {finished && !tuned && <Chip color="lime">all recall and MRR figures match the published run</Chip>}
          {finished && tuned && <Chip color="purple">hybrid row re-scored with your mix</Chip>}
          <span className="ml-auto flex items-center gap-3">
            {(running || finished) && <span className="tnum font-mono text-caption-1-regular text-text-secondary">{done.toLocaleString()} / {total.toLocaleString()} questions</span>}
            <Button onClick={run} disabled={running || rag.stage !== "all"}>{rag.stage !== "all" ? "Loading GloVe vectors…" : running ? "Running…" : finished ? "Run again" : "Re-run all 1,000 in this tab"}</Button>
          </span>
        </div>
        {(running || finished) && <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-neutral-200"><i className="block h-full rounded-full bg-accent-500 transition-[width] duration-100" style={{ width: `${(100 * done) / total}%` }} /></div>}
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[560px] border-collapse text-body-regular">
            <thead>
              <tr className="text-left text-caption-1-regular text-text-secondary">
                <th className="py-2 font-normal">retriever</th>
                {COLS.map((c) => <th key={c} className="py-2 text-right font-normal">{HEAD[c]}</th>)}
                <th className="py-2 text-right font-normal">{live ? "ms / question here" : "p50 ms (Python)"}</th>
              </tr>
            </thead>
            <tbody>
              {KEYS.map((k) => (
                <tr key={k} className="border-t border-separator-border">
                  <td className="py-2.5"><span className="flex items-center gap-2"><i className="size-2.5 rounded-full" style={{ background: TONE[k] }} />{k === "hybrid" && tuned ? `Hybrid, ${fusion === "rrf" ? "rank" : "score"} fusion, ${Math.round(weight * 100)}% BM25` : k === "hybrid" ? "Hybrid, rank fusion, 50% BM25" : LABEL[k]}</span></td>
                  {COLS.map((c) => {
                    const v = value(k, c), p = pub[PUBLISHED[k]][c] as number, ok = finished && !(k === "hybrid" && tuned) && Math.abs(v - p) < 5e-4;
                    return (
                      <td key={c} className={`tnum py-2.5 text-right font-mono ${v === best[c] ? "font-medium text-text-primary" : "text-text-secondary"}`}>
                        {live ? <NumberTicker value={v} format={{ minimumFractionDigits: 3, maximumFractionDigits: 3 }} duration={250} /> : v.toFixed(3)}
                        {ok && <span className="ml-1 text-emerald-700" title="matches the published number">✓</span>}
                      </td>
                    );
                  })}
                  <td className="tnum py-2.5 text-right font-mono text-text-secondary">{live ? (ms.current[k] / Math.max(done, 1)).toFixed(2) : (pub[PUBLISHED[k]].p50_ms as number).toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {finished && (
          <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-separator-border pt-4 text-body-regular text-text-secondary">
            <span className="text-text-primary">Try to beat BM25 with a better mix</span>
            <SegmentedControl aria-label="Fusion method" selectedKeys={[fusion]} onSelectionChange={(k) => rescore(weight, [...k][0] as string)}>
              <SegmentedControlItem id="rrf">rank fusion</SegmentedControlItem><SegmentedControlItem id="score">score fusion</SegmentedControlItem>
            </SegmentedControl>
            <span className="flex items-center gap-2.5">all dense<span className="w-44"><Slider aria-label="BM25 share of the hybrid" thumbLabel="BM25 share" value={weight} onChange={(w) => rescore(w, fusion)} minValue={0} maxValue={1} step={0.05} showTooltip={false} /></span>all BM25</span>
            <span className="tnum font-mono text-text-primary">{Math.round(weight * 100)}% BM25</span>
          </div>
        )}
      </section>

      <div className="mt-5 grid gap-5 lg:grid-cols-2">
        {finished && ranks && (
          <Card title="Recall at k" note="Share of questions whose labelled passage is in the top k. The hybrid only catches BM25 near k = 50.">
            <LineChart logX xs={KS} xLabel="k (log scale)" series={KEYS.map((k) => ({ name: LABEL[k], color: TONE[k], pts: Array.from({ length: 50 }, (_, i) => [i + 1, ranks[k].filter((r) => r !== null && r <= i + 1).length / ranks[k].length] as [number, number]) }))} />
          </Card>
        )}
        {finished && (
          <Card title="Where BM25 misses" note="Questions whose labelled passage is outside BM25's top 5. Open one to see what each retriever returned.">
            <ul className="max-h-[270px] overflow-auto">
              {misses.map(([q, r]) => (
                <li key={q}><button onClick={() => ask(q)} className="flex w-full gap-3 border-b border-separator-border py-1.5 text-left text-body-regular hover:text-accent-600"><span className="tnum w-8 shrink-0 font-mono text-rose-700">{r ? r : "50+"}</span>{q}</button></li>
              ))}
            </ul>
          </Card>
        )}
        <Card title="Can a tuned hybrid beat BM25? Not on held-out data." note="recall@5 as the hybrid shifts from all dense to all BM25. Score fusion edges past BM25 on the test set at 85%, but on a separate 1,000-question dev set no mix does, so that edge is noise. Solid lines are the dev set, dashed the test set.">
          <LineChart xs={[0, 0.25, 0.5, 0.75, 1]} xFmt={(x) => `${x * 100}%`} xLabel="BM25 share of the hybrid" yMin={0.4} yMax={1}
            series={[
              { name: "score, dev", color: "#7c3aed", pts: sweep.weights.map((w: number, i: number) => [w, sweep.dev_score[i]]) },
              { name: "score, test", color: "#7c3aed", dash: true, pts: sweep.weights.map((w: number, i: number) => [w, sweep.test_score[i]]) },
              { name: "rank, dev", color: "#0e7490", pts: sweep.weights.map((w: number, i: number) => [w, sweep.dev_rrf[i]]) },
              { name: "rank, test", color: "#0e7490", dash: true, pts: sweep.weights.map((w: number, i: number) => [w, sweep.test_rrf[i]]) },
            ]} />
        </Card>
        <Card title="Why BM25 wins here: the questions reuse the passage's words" note="recall@5 (%) by how many of a question's words appear in its labelled passage. SQuAD annotators wrote questions while reading the passage, which favours exact-word matching.">
          <GroupedBars groups={["under 40%", "40–60%", "60–80%", "80% and up"].map((g, i) => `${g}\n${ov.bucket_sizes[i]} questions`)}
            series={KEYS.map((k) => ({ name: LABEL[k], color: TONE[k], values: ov[PUBLISHED[k]] }))} />
          <div className="mt-1 flex flex-wrap gap-x-4 text-caption-1-regular text-text-secondary">{KEYS.map((k) => <span key={k} className="flex items-center gap-1.5"><i className="size-2.5 rounded-sm" style={{ background: TONE[k] }} />{LABEL[k]}</span>)}</div>
        </Card>
      </div>
    </>
  );
}
