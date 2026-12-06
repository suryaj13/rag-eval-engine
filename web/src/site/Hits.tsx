import { tokenize } from "@/engine/engine.js";
import { Chip } from "@/components/base/badges/chip";
import { KEYS, LABEL, TONE, articleOf, type Key } from "@/site/store";

function Snippet({ passage, query, width = 48 }: { passage: string; query: string; width?: number }) {
  const terms = new Set<string>(tokenize(query));
  const words = passage.split(/\s+/);
  const hit = (w: string) => (w.toLowerCase().match(/[a-z0-9]+/g) || []).some((t) => terms.has(t));
  let first = words.findIndex(hit);
  first = Math.max(0, first < 0 ? 0 : first - 12);
  const win = words.slice(first, first + width);
  return (
    <p className="passage text-text-primary">
      {first > 0 && "… "}
      {win.map((w, i) => <span key={i}>{hit(w) ? <mark>{w}</mark> : w} </span>)}
      {first + width < words.length && "…"}
    </p>
  );
}

export type Hit = { docId: string; score: number; text: string };

/** Three ranked lists side by side. The gold passage, when the question has one, is outlined. */
export function HitColumns({ query, lists, goldId, labels }: { query: string; lists: Partial<Record<Key, Hit[]>>; goldId?: string; labels?: Partial<Record<Key, string>> }) {
  return (
    <div className="grid gap-5 lg:grid-cols-3">
      {KEYS.filter((k) => lists[k]).map((k) => (
        <section key={k} className="min-w-0">
          <h3 className="mb-2 flex items-center gap-2 text-headline-semibold" style={{ color: TONE[k] }}>
            <i className="size-2.5 rounded-full" style={{ background: TONE[k] }} />{labels?.[k] ?? LABEL[k]}
          </h3>
          <ol className="space-y-2.5">
            {lists[k]!.map((h, i) => {
              const gold = h.docId === goldId;
              return (
                <li key={h.docId} className={`rounded-xl border bg-background-primary-default px-4 py-3 ${gold ? "border-amber-500 shadow-[0_0_0_3px_var(--gold-bg)]" : "border-separator-border"}`}>
                  <div className="mb-1 flex items-baseline gap-2 text-caption-1-regular text-text-secondary">
                    <span className="tnum font-mono">{i + 1}</span>
                    <span className="truncate text-body-medium text-text-primary">{articleOf(h.docId)}</span>
                    {gold && <Chip color="yellow">labelled answer</Chip>}
                    <span className="tnum ml-auto font-mono">{h.score.toFixed(3)}</span>
                  </div>
                  <Snippet passage={h.text} query={query} />
                </li>
              );
            })}
            {!lists[k]!.length && <li className="text-text-secondary">No passage shares a word with this question.</li>}
          </ol>
        </section>
      ))}
    </div>
  );
}
