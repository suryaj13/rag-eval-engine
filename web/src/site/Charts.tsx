type Series = { name: string; color: string; pts: [number, number][]; dash?: boolean };

/** Small SVG line chart with direct end labels; x positions come from `xs`, y is a 0..1 share. */
export function LineChart({ series, xs, xLabel, xFmt = String, yMin = 0, yMax = 1, logX = false, height = 240 }: {
  series: Series[]; xs: number[]; xLabel: string; xFmt?: (x: number) => string; yMin?: number; yMax?: number; logX?: boolean; height?: number;
}) {
  const W = 560, H = height, pad = { l: 38, r: 108, t: 10, b: 34 };
  const x0 = xs[0], x1 = xs[xs.length - 1];
  const X = (x: number) => pad.l + (logX ? Math.log(x / x0) / Math.log(x1 / x0) : (x - x0) / (x1 - x0)) * (W - pad.l - pad.r);
  const Y = (v: number) => H - pad.b - ((v - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => yMin + t * (yMax - yMin));
  // nudge end labels apart so they never overlap
  const ends = series.map((s) => ({ s, y: Y(s.pts[s.pts.length - 1][1]) })).sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label={`${series.map((s) => s.name).join(", ")} by ${xLabel}`}>
      {yTicks.map((v) => (
        <g key={v}>
          <line x1={pad.l} x2={W - pad.r} y1={Y(v)} y2={Y(v)} stroke="#e5e5e5" />
          <text x={pad.l - 6} y={Y(v) + 4} textAnchor="end" fontSize="11" fill="#737373" fontFamily="IBM Plex Mono, monospace">{v.toFixed(2)}</text>
        </g>
      ))}
      {xs.map((x) => <text key={x} x={X(x)} y={H - 16} textAnchor="middle" fontSize="11" fill="#737373" fontFamily="IBM Plex Mono, monospace">{xFmt(x)}</text>)}
      <text x={(pad.l + W - pad.r) / 2} y={H - 2} textAnchor="middle" fontSize="11.5" fill="#525252">{xLabel}</text>
      {series.map((s) => (
        <path key={s.name} d={s.pts.map(([x, y], i) => `${i ? "L" : "M"}${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join("")} fill="none" stroke={s.color} strokeWidth="2.2" strokeDasharray={s.dash ? "5 4" : undefined} strokeLinejoin="round" />
      ))}
      {ends.map(({ s, y }) => <text key={s.name} x={W - pad.r + 8} y={y + 4} fontSize="12" fontWeight="500" fill={s.color}>{s.name}</text>)}
    </svg>
  );
}

/** Grouped bars: one group per bucket, one bar per series, values 0..1 labelled on top. */
export function GroupedBars({ groups, series, height = 240 }: { groups: string[]; series: { name: string; color: string; values: number[] }[]; height?: number }) {
  const W = 560, H = height, pad = { l: 8, r: 8, t: 22, b: 44 };
  const gw = (W - pad.l - pad.r) / groups.length, bw = Math.min(30, (gw - 18) / series.length);
  const Y = (v: number) => H - pad.b - v * (H - pad.t - pad.b);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label="recall at 5 by lexical overlap bucket">
      <line x1={pad.l} x2={W - pad.r} y1={Y(0)} y2={Y(0)} stroke="#d4d4d4" />
      {groups.map((g, gi) => {
        const gx = pad.l + gi * gw + (gw - bw * series.length - 2 * (series.length - 1)) / 2;
        return (
          <g key={g}>
            {series.map((s, si) => (
              <g key={s.name}>
                <rect x={gx + si * (bw + 2)} y={Y(s.values[gi])} width={bw} height={Y(0) - Y(s.values[gi])} rx="3" fill={s.color} />
                <text x={gx + si * (bw + 2) + bw / 2} y={Y(s.values[gi]) - 5} textAnchor="middle" fontSize="10.5" fill="#404040" fontFamily="IBM Plex Mono, monospace">{Math.round(s.values[gi] * 100)}</text>
              </g>
            ))}
            {g.split("\n").map((line, li) => <text key={li} x={pad.l + gi * gw + gw / 2} y={H - 26 + li * 14} textAnchor="middle" fontSize="11.5" fill={li ? "#737373" : "#262626"}>{line}</text>)}
          </g>
        );
      })}
    </svg>
  );
}
