import { KEYS, LABEL, TONE, type Key } from "@/site/store";

const DEPTH = 50, TICKS = [1, 2, 5, 10, 20, 50];
const pos = (r: number) => (Math.log(r) / Math.log(DEPTH)) * 100;

/**
 * Where each retriever ranked the labelled answer, on one shared log scale from 1 to 50.
 * Left is better; the shaded band is the top 5, which is what a RAG prompt usually gets.
 */
export function Ladder({ ranks, labels }: { ranks: Partial<Record<Key, number | null>>; labels?: Partial<Record<Key, string>> }) {
  return (
    <div className="rounded-2xl border border-separator-border bg-background-primary-default px-4 py-4 sm:px-5" role="img"
      aria-label={KEYS.filter((k) => k in ranks).map((k) => `${LABEL[k]}: ${ranks[k] ? `rank ${ranks[k]}` : "not in the top 50"}`).join("; ")}>
      <div className="grid grid-cols-[6.5rem_minmax(0,1fr)_8.5rem] items-center gap-x-3 gap-y-2.5 sm:grid-cols-[8rem_minmax(0,1fr)_9.5rem]">
        {KEYS.filter((k) => k in ranks).map((k) => {
          const r = ranks[k];
          return (
            <div key={k} className="contents">
              <span className="truncate text-body-medium" style={{ color: TONE[k] }}>{labels?.[k] ?? LABEL[k]}</span>
              <div className="relative h-7">
                <div className="absolute inset-y-0 left-0 rounded-l-md bg-amber-100" style={{ width: `${pos(5)}%` }} />
                <div className="absolute inset-x-0 top-1/2 h-px bg-neutral-300" />
                {TICKS.map((t) => <i key={t} className="absolute top-1/2 h-2 w-px -translate-y-1/2 bg-neutral-300" style={{ left: `${pos(t)}%` }} />)}
                {r ? (
                  <span className="absolute top-1/2 size-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white shadow transition-[left] duration-300" style={{ left: `${pos(r)}%`, background: TONE[k] }} />
                ) : (
                  <span className="absolute right-0 top-1/2 size-4 translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-dashed border-neutral-400 bg-white" />
                )}
              </div>
              <span className="tnum pl-2 text-right text-body-medium">{r ? <>rank <b className="font-mono">{r}</b></> : <span className="text-rose-700">not in top {DEPTH}</span>}</span>
            </div>
          );
        })}
        <span />
        <div className="relative h-4 text-caption-1-regular text-text-secondary">
          {TICKS.map((t) => <span key={t} className="tnum absolute -translate-x-1/2 font-mono" style={{ left: `${pos(t)}%` }}>{t}</span>)}
        </div>
        <span />
      </div>
      <p className="mt-2 text-caption-1-regular text-text-secondary">Rank of the human-labelled answer passage in each retriever's results. The shaded band is the top 5.</p>
    </div>
  );
}
