import { useEffect, useState } from "react";
import { PillTab, PillTabList } from "@/components/base/tabs/pill-tab";
import { Benchmark } from "@/views/Benchmark";
import { Search } from "@/views/Search";
import { YourDocs } from "@/views/YourDocs";

const PAGES = [{ id: "search", label: "Search" }, { id: "benchmark", label: "Benchmark" }, { id: "docs", label: "Your docs" }];

function parse() {
  const h = decodeURIComponent(window.location.hash.replace(/^#/, ""));
  if (h.startsWith("q=")) return { page: "search", q: h.slice(2) };
  return { page: PAGES.some((p) => p.id === h) ? h : "search", q: "" };
}

export function App() {
  const [loc, setLoc] = useState(parse);
  useEffect(() => {
    const on = () => setLoc(parse());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  const go = (page: string) => { window.location.hash = page; };
  const ask = (q: string) => { window.location.hash = `q=${encodeURIComponent(q)}`; };
  return (
    <div className="min-h-screen bg-background-secondary-default text-text-primary">
      <nav className="flex flex-wrap items-center gap-x-5 gap-y-2 border-b border-separator-border bg-background-primary-default px-4 py-3 sm:px-7">
        <a href="#search" className="flex items-center gap-2.5 font-mono text-[17px] font-medium tracking-tight">
          <span className="relative flex h-4 w-6 items-center" aria-hidden>
            <i className="absolute inset-x-0 h-px bg-neutral-400" /><i className="absolute left-0.5 size-2.5 rounded-full" style={{ background: "var(--r-bm25)" }} />
          </span>
          rag-eval-engine
        </a>
        <PillTabList aria-label="Pages">
          {PAGES.map((p) => <PillTab key={p.id} variant="gray" isSelected={loc.page === p.id} onSelect={() => go(p.id)}>{p.label}</PillTab>)}
        </PillTabList>
        <div className="ml-auto flex gap-4 text-body-regular">
          <a className="text-text-secondary hover:text-text-primary" href="https://github.com/suryaj13/rag-eval-engine#results">Write-up</a>
          <a className="text-text-secondary hover:text-text-primary" href="https://github.com/suryaj13/rag-eval-engine">GitHub</a>
        </div>
      </nav>
      <main className="mx-auto max-w-[1280px] px-4 pb-12 sm:px-7">
        {loc.page === "search" && <Search q={loc.q} ask={ask} />}
        {loc.page === "benchmark" && <Benchmark ask={ask} />}
        {loc.page === "docs" && <YourDocs />}
      </main>
      <footer className="flex flex-wrap gap-x-6 gap-y-1.5 border-t border-separator-border bg-background-primary-default px-4 py-5 text-body-regular text-text-secondary sm:px-7">
        <span className="mr-auto">Built by <a className="text-text-primary underline-offset-2 hover:underline" href="https://github.com/suryaj13">Surya Jagarlamudi</a>. Engine in Python with an MCP server; this page runs a JavaScript port that CI checks against the published numbers.</span>
        <a className="hover:text-text-primary" href="https://suryaj13.github.io/nano-infer/">nano-infer</a>
        <a className="hover:text-text-primary" href="https://suryaj13.github.io/max-exploit/">max-exploit</a>
        <a className="hover:text-text-primary" href="https://suryaj13.github.io/nano-solver/">nano-solver</a>
      </footer>
    </div>
  );
}
