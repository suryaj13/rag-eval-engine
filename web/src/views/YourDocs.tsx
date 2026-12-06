import { useRef, useState } from "react";
import { Button } from "@/components/base/buttons/button";
import { Slider } from "@/components/base/slider/slider";
import { BM25Index, HybridIndex, VectorIndex, chunkText } from "@/engine/engine.js";
import { HitColumns } from "@/site/Hits";
import { useRag, type Key } from "@/site/store";

export function YourDocs() {
  const rag = useRag();
  const [text, setText] = useState(""), [size, setSize] = useState(80), [overlap, setOverlap] = useState(20);
  const [status, setStatus] = useState(""), [q, setQ] = useState(""), [asked, setAsked] = useState("");
  const idx = useRef<Partial<Record<Key, any>> | null>(null);

  async function addFiles(files: FileList | null) {
    if (!files) return;
    const parts = await Promise.all([...files].map((f) => f.text()));
    setText((t) => [t.trim(), ...parts].filter(Boolean).join("\n\n"));
  }
  function build() {
    const docs = text.split(/\n\s*\n/).map((s) => s.trim()).filter(Boolean);
    if (!docs.length) { setStatus("Paste or upload some text first."); return; }
    const ix: Partial<Record<Key, any>> = { bm25: new BM25Index() };
    if (rag?.glove) { ix.glove = new VectorIndex(rag.glove); ix.hybrid = new HybridIndex(new BM25Index(), new VectorIndex(rag.glove)); }
    let chunks = 0;
    docs.forEach((d, i) => { const cs = chunkText(`document ${i + 1}`, d, size, Math.min(overlap, size - 1)); chunks += cs.length; Object.values(ix).forEach((x) => x.add(cs)); });
    idx.current = ix; setAsked("");
    setStatus(`Indexed ${docs.length} document${docs.length > 1 ? "s" : ""} as ${chunks} chunk${chunks > 1 ? "s" : ""}.`);
  }
  const lists = asked && idx.current ? Object.fromEntries(Object.entries(idx.current).map(([k, ix]) => [k, ix.search(asked, 5).map((h: any) => ({ docId: h.chunk.id, score: h.score, text: h.chunk.text }))])) : null;

  return (
    <>
      <div className="py-8">
        <h1 className="text-display-3-semibold tracking-tight">Search your own text</h1>
        <p className="mt-2 max-w-[72ch] text-text-secondary">Paste notes or docs, with a blank line between documents, or add .txt and .md files. They are chunked and indexed in this tab and never leave your browser. The GloVe vectors only cover the roughly 22,000 words in the SQuAD passages, so BM25 is the fair comparison on your text.</p>
      </div>
      <textarea value={text} onChange={(e) => setText(e.target.value)} placeholder="Paste documents here…" aria-label="Your documents"
        className="min-h-44 w-full resize-y rounded-xl border border-border-button-default bg-background-primary-default p-3.5 font-mono text-[13px] leading-relaxed outline-none focus-visible:border-accent-500 focus-visible:ring-2 focus-visible:ring-accent-200" />
      <div className="mt-3 flex flex-wrap items-center gap-x-6 gap-y-3 text-body-regular text-text-secondary">
        <input type="file" accept=".txt,.md,.markdown,.csv,.json" multiple onChange={(e) => addFiles(e.target.files)} aria-label="Add files" className="max-w-60 text-caption-1-regular" />
        <span className="flex items-center gap-2.5">chunk size <b className="tnum w-20 whitespace-nowrap font-mono font-medium text-text-primary">{size} words</b><span className="w-36"><Slider aria-label="Chunk size" thumbLabel="Chunk size" value={size} onChange={setSize} minValue={20} maxValue={400} step={10} showTooltip={false} /></span></span>
        <span className="flex items-center gap-2.5">overlap <b className="tnum w-6 font-mono font-medium text-text-primary">{overlap}</b><span className="w-28"><Slider aria-label="Overlap" thumbLabel="Overlap" value={overlap} onChange={setOverlap} minValue={0} maxValue={100} step={5} showTooltip={false} /></span></span>
        <Button onClick={build}>Index it</Button>
        <span aria-live="polite" className="text-text-primary">{status}</span>
      </div>
      <form className="mt-6 flex gap-2.5" onSubmit={(e) => { e.preventDefault(); setAsked(q.trim()); }}>
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search your documents…" aria-label="Search your documents" autoComplete="off" disabled={!idx.current}
          className="h-11 min-w-0 flex-1 rounded-xl border border-border-button-default bg-background-primary-default px-4 text-[16px] outline-none placeholder:text-text-placeholder focus-visible:border-accent-500 focus-visible:ring-2 focus-visible:ring-accent-200 disabled:opacity-50" />
        <Button type="submit" className="h-11 px-4" disabled={!idx.current}>Search</Button>
      </form>
      {lists && <div className="mt-6"><HitColumns query={asked} lists={lists} /></div>}
    </>
  );
}
