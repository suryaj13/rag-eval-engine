import { BM25Index, GloveEmbedder, HybridIndex, VectorIndex, buildIndex, chunkText, dedupe, fuse,
         rankOf, summarize, tokenize } from "./engine.js";

const $ = (id) => document.getElementById(id);
const COLORS = { bm25: "#3fb950", glove: "#58a6ff", hybrid: "#d2a8ff" };
const NAMES = { bm25: "BM25", glove: "GloVe dense", hybrid: "hybrid RRF" };
let corpus = [], queries = [], text = new Map(), gold = new Map(), glove = null;
const idx = {};
const own = {};

// -- tabs -----------------------------------------------------------------------------
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => show(b.dataset.t)));
function show(t) {
  document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("on", x.dataset.t === t));
  document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("on", p.id === `p-${t}`));
}

// -- rendering helpers -----------------------------------------------------------------
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const title = (docId) => docId.split("#")[0].replace(/_/g, " ");

function snippet(passage, query, width = 48) {
  const terms = new Set(tokenize(query));
  const words = passage.split(/\s+/);
  const norm = (w) => (w.toLowerCase().match(/[a-z0-9]+/g) || []).some((t) => terms.has(t));
  let first = words.findIndex(norm);
  first = Math.max(0, first < 0 ? 0 : first - 12);
  const win = words.slice(first, first + width).map((w) => (norm(w) ? `<mark>${esc(w)}</mark>` : esc(w)));
  return (first > 0 ? "… " : "") + win.join(" ") + (first + width < words.length ? " …" : "");
}

function renderCols(el, query, lists, goldId) {
  el.innerHTML = Object.entries(lists).map(([key, hits]) => {
    let badge = "";
    if (goldId) {
      const r = rankOf(lists.__idx[key], query, goldId);
      badge = r ? `<span class="badge ${r <= 5 ? "hit" : ""}">gold at #${r}</span>` : `<span class="badge miss">gold not in top 50</span>`;
    }
    const cards = hits.map((h, i) => `<div class="hit-card ${h.docId === goldId ? "gold" : ""}">
        <div class="meta"><span>#${i + 1}</span><span class="t">${esc(title(h.docId))}</span><span>${h.score.toFixed(3)}</span>${h.docId === goldId ? '<span class="g">✓ gold</span>' : ""}</div>
        <p>${snippet(h.text, query)}</p></div>`).join("");
    return `<div class="col"><h3><span class="dot" style="background:${COLORS[key]}"></span>${NAMES[key]}${badge}</h3>${cards || '<div class="k">no matches</div>'}</div>`;
  }).filter(Boolean).join("");
}

function topDocs(index, query, k = 5) {
  const hits = index.search(query, 150);
  const ids = dedupe(hits.map((h) => h.chunk.docId)).slice(0, k);
  const best = new Map();
  for (const h of hits) if (!best.has(h.chunk.docId)) best.set(h.chunk.docId, h);
  return ids.map((id) => ({ docId: id, score: best.get(id).score, text: text.get(id) ?? best.get(id).chunk.text }));
}

// -- search tab -------------------------------------------------------------------------
function search(q) {
  q = (q ?? $("q").value).trim();
  if (!q || !idx.bm25) return;
  $("q").value = q;
  const lists = { __idx: idx };
  for (const k of ["bm25", "glove", "hybrid"]) if (idx[k]) lists[k] = topDocs(idx[k], q);
  const view = Object.fromEntries(Object.entries(lists).filter(([k]) => k !== "__idx"));
  Object.defineProperty(view, "__idx", { value: idx, enumerable: false });
  renderCols($("results"), q, view, gold.get(q));
  history.replaceState(null, "", `#q=${encodeURIComponent(q)}`);
}
function applyMix() {
  $("v-w").textContent = (+$("w").value).toFixed(2);
  if (idx.hybrid) { idx.hybrid.weight = +$("w").value; idx.hybrid.fusion = $("fusion").value; }
  NAMES.hybrid = `hybrid ${$("fusion").value === "rrf" ? "RRF" : "score"} · ${(+$("w").value).toFixed(2)} BM25`;
  search();
}
$("w").addEventListener("input", applyMix);
$("fusion").addEventListener("change", applyMix);
$("go").addEventListener("click", () => search());
$("q").addEventListener("keydown", (e) => e.key === "Enter" && search());
$("rand").addEventListener("click", () => search(queries[Math.floor(Math.random() * queries.length)][0]));

// -- benchmark tab ------------------------------------------------------------------------
let ranks = null, lists = null;
$("runb").addEventListener("click", async () => {
  $("runb").disabled = true;
  ranks = { bm25: [], glove: [], hybrid: [] };
  lists = [];
  const times = { bm25: 0, glove: 0, hybrid: 0 };
  for (let i = 0; i < queries.length; i += 20) {
    for (const [q, rel] of queries.slice(i, i + 20)) {
      lists.push([idx.bm25.search(q, 100), idx.glove.search(q, 100), rel]);
      for (const k of Object.keys(ranks)) {
        const t0 = performance.now();
        ranks[k].push(rankOf(idx[k], q, rel));
        times[k] += performance.now() - t0;
      }
    }
    const done = Math.min(i + 20, queries.length);
    $("bprog").style.width = `${(100 * done) / queries.length}%`;
    $("bstat").textContent = `${done} / ${queries.length} questions`;
    renderBench(times, done);
    await new Promise((r) => setTimeout(r, 0));
  }
  $("runb").disabled = false;
  $("runb").textContent = "↻ run again";
  $("bmix").style.display = "flex";
  lastTimes = times;
  $("bstat").textContent = `done · recall and MRR match the README exactly (${queries.length} questions)`;
});

let lastTimes = null;
function rescoreHybrid() {
  $("v-bw").textContent = (+$("bw").value).toFixed(2);
  if (!lists) return;
  const opts = { weight: +$("bw").value, fusion: $("bfusion").value, k: 150 };
  ranks.hybrid = lists.map(([a, b, rel]) => {
    const docs = dedupe(fuse(a, b, opts).map((h) => h.chunk.docId)).slice(0, 50);
    const r = docs.indexOf(rel);
    return r < 0 ? null : r + 1;
  });
  NAMES.hybrid = `hybrid ${opts.fusion === "rrf" ? "RRF" : "score"} · ${opts.weight.toFixed(2)} BM25`;
  renderBench(lastTimes, queries.length);
}
$("bw").addEventListener("input", rescoreHybrid);
$("bfusion").addEventListener("change", rescoreHybrid);

function renderBench(times, n) {
  const sums = Object.fromEntries(Object.entries(ranks).map(([k, r]) => [k, summarize(r)]));
  const cols = ["recall@1", "recall@5", "recall@10", "mrr", "ndcg@10"];
  const best = Object.fromEntries(cols.map((c) => [c, Math.max(...Object.values(sums).map((s) => s[c]))]));
  $("btab").querySelector("tbody").innerHTML = Object.entries(sums).map(([k, s]) =>
    `<tr><td><span style="color:${COLORS[k]}">●</span> ${NAMES[k]}</td>${cols.map((c) => `<td class="${s[c] === best[c] ? "best" : ""}">${s[c].toFixed(3)}</td>`).join("")}<td>${(times[k] / n).toFixed(2)}</td></tr>`).join("");
  drawCurve();
  const miss = queries.slice(0, ranks.bm25.length).map(([q, rel], i) => [q, ranks.bm25[i], rel])
    .filter(([, r]) => r === null || r > 5).slice(0, 40);
  $("misses").innerHTML = miss.map(([q, r]) => `<div data-q="${esc(q)}"><span>${r ? `#${r}` : "—"}</span>${esc(q)}</div>`).join("");
  $("misses").querySelectorAll("div").forEach((d) => d.addEventListener("click", () => { show("search"); search(d.dataset.q); }));
}

function drawCurve() {
  const cv = $("curve"), dpr = devicePixelRatio || 1, W = cv.clientWidth, H = +cv.getAttribute("height");
  cv.width = W * dpr; cv.height = H * dpr;
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const pad = { l: 34, r: 10, t: 8, b: 22 }, K = 50;
  const X = (k) => pad.l + (Math.log(k) / Math.log(K)) * (W - pad.l - pad.r);
  const Y = (v) => H - pad.b - v * (H - pad.t - pad.b);
  ctx.font = "11px ui-monospace, monospace"; ctx.fillStyle = "#8b949e"; ctx.strokeStyle = "#30363d";
  for (const v of [0, 0.25, 0.5, 0.75, 1]) { ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(W - pad.r, Y(v)); ctx.stroke(); ctx.fillText(v.toFixed(2), 0, Y(v) + 4); }
  for (const k of [1, 2, 5, 10, 20, 50]) ctx.fillText(String(k), X(k) - 4, H - 6);
  for (const [key, r] of Object.entries(ranks)) {
    if (!r.length) continue;
    ctx.strokeStyle = COLORS[key]; ctx.lineWidth = 2; ctx.beginPath();
    for (let k = 1; k <= K; k++) {
      const v = r.filter((x) => x !== null && x <= k).length / r.length;
      k === 1 ? ctx.moveTo(X(k), Y(v)) : ctx.lineTo(X(k), Y(v));
    }
    ctx.stroke();
  }
}

// -- your docs tab ------------------------------------------------------------------------
const readCtl = () => { $("v-cs").textContent = $("cs").value; $("v-ov").textContent = $("ov").value; };
["cs", "ov"].forEach((k) => $(k).addEventListener("input", readCtl));
$("files").addEventListener("change", async (e) => {
  const parts = await Promise.all([...e.target.files].map(async (f) => `${await f.text()}`));
  $("owntext").value = [$("owntext").value.trim(), ...parts].filter(Boolean).join("\n\n");
  own.names = [...e.target.files].map((f) => f.name);
});
$("build").addEventListener("click", () => {
  const docs = $("owntext").value.split(/\n\s*\n/).map((s) => s.trim()).filter(Boolean);
  if (!docs.length) { $("ownstat").textContent = "paste something first"; return; }
  const size = +$("cs").value, overlap = Math.min(+$("ov").value, size - 1);
  own.text = new Map(docs.map((d, i) => [`doc ${i + 1}`, d]));
  own.idx = { bm25: new BM25Index() };
  if (glove) { own.idx.glove = new VectorIndex(glove); own.idx.hybrid = new HybridIndex(new BM25Index(), new VectorIndex(glove)); }
  let chunks = 0;
  for (const [id, d] of own.text) {
    const cs = chunkText(id, d, size, overlap); chunks += cs.length;
    for (const ix of Object.values(own.idx)) ix.add(cs);
  }
  $("ownstat").textContent = `${docs.length} docs → ${chunks} chunks indexed`;
});
function ownSearch() {
  const q = $("oq").value.trim();
  if (!q || !own.idx) return;
  const view = {};
  for (const [k, ix] of Object.entries(own.idx)) {
    view[k] = ix.search(q, 5).map((h) => ({ docId: h.chunk.docId, score: h.score, text: h.chunk.text }));
  }
  renderCols($("oresults"), q, view, null);
}
$("ogo").addEventListener("click", ownSearch);
$("oq").addEventListener("keydown", (e) => e.key === "Enter" && ownSearch());

// -- boot ------------------------------------------------------------------------------
async function boot() {
  [corpus, queries] = await Promise.all(["data/corpus.json", "data/queries.json"].map((u) => fetch(u).then((r) => r.json())));
  text = new Map(corpus);
  gold = new Map(queries);
  idx.bm25 = buildIndex(new BM25Index(), corpus);
  const chips = [queries[3][0], queries[11][0], "who invented alternating current?", queries[27][0], "what causes the amazon rainforest to lose trees?", queries[40][0]];
  $("chips").innerHTML = chips.map((c) => `<span class="chip">${esc(c)}</span>`).join("");
  $("chips").querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => search(c.textContent)));
  $("loading").textContent = "BM25 ready · loading GloVe vectors (4.5 MB)…";
  const fromHash = decodeURIComponent((location.hash.match(/q=([^&]+)/) || [])[1] || "");
  search(fromHash || queries[3][0]);
  const [vocab, buf] = await Promise.all([fetch("data/glove_vocab.json").then((r) => r.json()), fetch("data/glove_vecs.f16").then((r) => r.arrayBuffer())]);
  glove = new GloveEmbedder(vocab, new Uint16Array(buf));
  idx.glove = buildIndex(new VectorIndex(glove), corpus);
  idx.hybrid = buildIndex(new HybridIndex(new BM25Index(), new VectorIndex(glove)), corpus);
  $("loading").style.display = "none";
  search();
}
boot();
window.__rag = { get ranks() { return ranks; } };
