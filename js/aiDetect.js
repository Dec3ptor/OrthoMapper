// Detect with AI: anything in a site seen from above, outlined and named. The splats are drawn from
// straight above (topImage.js); Segment Anything outlines every distinct thing in that picture and
// CLIP names each one from a list of words (aiDetectWorker.js, open models in the browser); the
// splats then give what a photo cannot: how high each thing stands, so a green roof is not called
// a lawn nor a flat lawn a tree, and real sizes.
import { topImage } from './topImage.js';
import { groundModel, pieces, trace, extent } from './siteDetect.js';

export const TRANSFORMERS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';

// What to look for: the word CLIP compares (what it is called in photos), the name shown, how high
// such a thing stands (ground: flat on the ground; low: up to about head height; raised: above
// that; any), its usual area seen from above (m², or null), and whether touching pieces are one
// thing (merge: a lawn in parts is one lawn; never roofs, which touch their neighbours').
export const VOCAB = [
  ['a house roof', 'Roof', 'raised', [20, 3000]], ['a garage roof', 'Roof', 'raised', [12, 3000]], ['an apartment building', 'Building', 'raised', [80, 20000]],
  ['a metal shed roof', 'Shed', 'raised', [2, 40]], ['a carport', 'Carport', 'raised', [10, 60]], ['a pergola', 'Pergola', 'raised', [5, 60]],
  ['a shade sail', 'Shade sail', 'raised', [5, 80]], ['a greenhouse', 'Greenhouse', 'raised', [4, 300]],
  ['a tree', 'Tree', 'raised', [3, 800]], ['a palm tree', 'Palm tree', 'raised', [2, 80]], ['a hedge', 'Hedge', 'low', [1, 300]], ['a bush', 'Bush', 'low', [0.3, 30]],
  ['a garden bed', 'Garden bed', 'ground', [1, 300]],
  ['solar panels', 'Solar panels', 'any', [1.5, 120]], ['a skylight', 'Skylight', 'any', [0.2, 4]], ['an air conditioner unit', 'Air conditioner', 'any', [0.3, 3]],
  ['a water tank', 'Water tank', 'low', [0.5, 25]],
  ['a swimming pool', 'Pool', 'ground', [5, 300]], ['a pond', 'Pond', 'ground', [1, 2000]], ['a spa hot tub', 'Spa', 'low', [2, 12]], ['water', 'Water', 'ground', null, 1],
  ['a grass lawn', 'Lawn', 'ground', null, 1], ['a sports field', 'Sports field', 'ground', [2000, null], 1], ['a tennis court', 'Court', 'ground', [150, 1500]], ['a basketball court', 'Court', 'ground', [80, 1000]],
  ['an asphalt road', 'Road', 'ground', [30, null], 1], ['a concrete driveway', 'Driveway', 'ground', [8, 400], 1], ['a footpath', 'Footpath', 'ground', null, 1], ['a car park', 'Car park', 'ground', [100, null], 1],
  ['concrete paving', 'Paving', 'ground', null, 1], ['a timber deck', 'Deck', 'low', [3, 200]], ['a patio', 'Patio', 'ground', [4, 200]], ['gravel', 'Gravel', 'ground', null, 1], ['bare dirt', 'Dirt', 'ground', null, 1],
  ['sand', 'Sand', 'ground', null, 1], ['mulch', 'Mulch', 'ground', null, 1], ['a farm field', 'Field', 'ground', [1000, null], 1],
  ['a car', 'Car', 'low', [5, 16]], ['a truck', 'Truck', 'low', [10, 70]], ['a van', 'Van', 'low', [6, 16]], ['a boat', 'Boat', 'low', [3, 80]], ['a trailer', 'Trailer', 'low', [2, 25]], ['a caravan', 'Caravan', 'low', [6, 30]],
  ['a motorbike', 'Motorbike', 'low', [0.8, 3]], ['a trampoline', 'Trampoline', 'low', [4, 30]], ['a playground', 'Playground', 'low', [4, 300]], ['outdoor furniture', 'Outdoor furniture', 'low', [0.5, 20]],
  ['an umbrella', 'Umbrella', 'low', [1, 15]], ['a fence', 'Fence', 'low', null], ['a wall', 'Wall', 'low', null], ['a wheelie bin', 'Bin', 'low', [0.15, 1.2]], ['a rock', 'Rock', 'any', [0.1, 60]],
  ['a shadow', 'Shadow', 'any', null],
].map(([word, name, kind, area, merge]) => ({ word, name, kind, area: area || null, merge: !!merge }));
const HIDE = new Set(['Shadow']);

/** How likely a thing of this kind stands h metres above the ground (a factor on CLIP's guess). */
export function heightFit(kind, h) {
  // (strong: CLIP's guesses are sharp, a few times apart for look-alikes such as a grey road and a
  // grey roof, and the splats' heights are good to well under a metre)
  if (!Number.isFinite(h)) return 1;
  if (kind === 'ground') return h < 0.6 ? 1 : h < 1.5 ? 0.3 : h < 3 ? 0.05 : 0.01;
  if (kind === 'raised') return h > 2.2 ? 1 : h > 1.2 ? 0.4 : h > 0.7 ? 0.05 : 0.01;
  if (kind === 'low') return h < 0.15 ? 0.3 : h < 3.2 ? 1 : h < 4.5 ? 0.2 : 0.03;
  return 1;
}

/** How likely a thing whose usual area is range [min, max] (m², either open) is this big. */
export function sizeFit(range, a) {
  if (!range || !Number.isFinite(a)) return 1;
  const [lo, hi] = range, r = lo != null && a < lo ? lo / a : hi != null && a > hi ? a / hi : 1;
  return r <= 1 ? 1 : r < 1.5 ? 0.5 : r < 3 ? 0.1 : 0.02;
}

const PALETTE = ['#ff6b6b', '#5ee38a', '#4cc3ff', '#ffd43b', '#c58cff', '#ff9f43', '#38d9c9', '#f783ac', '#a9e34b', '#74a9ff', '#e8c39e', '#ffffff'];

/**
 * The detections from the AI's masks: { items, types, summary }. top: topImage(); seg: the worker's
 * { mw, mh, fx, fy, masks: [{ x0, y0, x1, y1, bits, score, names: [[word, p], …] }] }; k: model units
 * to metres; vocab: the words looked for (VOCAB and the user's own, by word).
 */
export function aiResult(top, seg, { k = 1, vocab = VOCAB } = {}) {
  const { w, h, px, x0, y1, z } = top, { mw, mh, fx, fy } = seg;
  const byWord = new Map(vocab.map((v) => [v.word, v]));
  const G = groundModel(z, w, h, px, k);
  const pix = (u, v) => Math.min(h - 1, Math.floor((v + 0.5) * fy)) * w + Math.min(w - 1, Math.floor((u + 0.5) * fx));
  const above = (c) => { const p = pix(c % mw, Math.floor(c / mw)); return (z[p] - G[p]) * k; };
  const cellM2 = fx * px * fy * px * k * k;
  // each mask: its cells, how high it stands, and its name with the heights taken into account
  const found = [];
  for (const m of seg.masks) {
    const bw = m.x1 - m.x0 + 1, cells = [];
    for (let v = m.y0; v <= m.y1; v++) for (let u = m.x0; u <= m.x1; u++) if (m.bits[(v - m.y0) * bw + u - m.x0]) cells.push(v * mw + u);
    const hs = cells.map(above).filter(Number.isFinite).sort((a, b) => a - b);
    const hgt = hs.length ? hs[Math.floor(0.9 * (hs.length - 1))] : NaN;
    const area = cells.length * cellM2;
    const scored = m.names.map(([word, p]) => { const v = byWord.get(word) || { word, name: word, kind: 'any' }; return [v, p * heightFit(v.kind, hgt) * sizeFit(v.area, area)]; }).sort((a, b) => b[1] - a[1]);
    const sum = scored.reduce((s, x) => s + x[1], 0) || 1;
    // (a mask over a fifth of the site that is not ground is SAM taking several things as one)
    if (cells.length > 0.2 * mw * mh && scored[0][0].kind !== 'ground') continue;
    found.push({ cells, height: hgt, v: scored[0][0], p: scored[0][1] / sum, score: m.score });
  }
  // a thing inside a bigger one of the same name (a roof's plane within the roof): the bigger only
  found.sort((a, b) => b.cells.length - a.cells.length);
  const owner = new Map();
  const kept = [];
  for (const f of found) {
    let grid = owner.get(f.v.name);
    if (!grid) owner.set(f.v.name, (grid = new Uint8Array(mw * mh)));
    let inside = 0; for (const c of f.cells) inside += grid[c];
    if (inside > 0.8 * f.cells.length) continue;
    for (const c of f.cells) grid[c] = 1;
    kept.push(f);
  }
  found.length = 0; found.push(...kept);
  // the pieces of a thing that spreads (lawn, road, roof planes) as one; others as found
  const groups = [];
  const spread = new Map();
  for (const f of found) {
    if (HIDE.has(f.v.name)) continue;
    if (f.v.merge) { let g = spread.get(f.v.name); if (!g) spread.set(f.v.name, (g = [])); g.push(f); } else groups.push([f.v, [f]]);
  }
  for (const list of spread.values()) {
    const mask = new Uint8Array(mw * mh), owner = new Int32Array(mw * mh).fill(-1);
    list.forEach((f, i) => { for (const c of f.cells) { mask[c] = 1; owner[c] = i; } });
    // (touching or a cell apart: SAM's pieces of one roof or lawn leave thin seams)
    const near = mask.slice();
    for (let c = 0; c < mask.length; c++) if (mask[c]) { const u = c % mw; if (u > 0) near[c - 1] = 1; if (u < mw - 1) near[c + 1] = 1; if (c >= mw) near[c - mw] = 1; if (c + mw < near.length) near[c + mw] = 1; }
    for (const grown of pieces(near, mw, mh)) {
      const cells = grown.filter((c) => mask[c]);
      if (!cells.length) continue;
      const parts = [...new Set(cells.map((c) => owner[c]))].map((i) => list[i]);
      const hs = parts.map((f) => f.height).filter(Number.isFinite);
      groups.push([list[0].v, [{ cells, shape: grown, height: hs.length ? Math.max(...hs) : NaN, p: Math.max(...parts.map((f) => f.p)), score: Math.max(...parts.map((f) => f.score)) }]]);
    }
  }
  // as items: outline (the largest piece's), label point, measures
  const items = [], count = new Map();
  const world = (c) => { const u = c % mw, v = Math.floor(c / mw), p = pix(u, v); const X = x0 + (u + 0.5) * fx * px, Y = y1 - (v + 0.5) * fy * px; return [X, Y, Number.isFinite(z[p]) ? z[p] : G[p]]; };
  for (const [v, [f]] of groups) {
    const area = f.cells.length * cellM2;
    if (area < 0.4) continue;
    const mask = new Uint8Array(mw * mh); for (const c of f.shape || f.cells) mask[c] = 1;
    const parts = pieces(mask, mw, mh).sort((a, b) => b.length - a.length);
    const outline = trace(mask, mw, mh, parts[0]).map(world);
    if (outline.length < 3) continue;
    let best = f.cells[0], bz = -Infinity, sx = 0, sy = 0;
    for (const c of f.cells) { const p = world(c); sx += p[0]; sy += p[1]; if (p[2] > bz) { bz = p[2]; best = c; } }
    const topPt = [sx / f.cells.length, sy / f.cells.length, world(best)[2]];
    const n = (count.get(v.name) || 0) + 1; count.set(v.name, n);
    const [L, W] = extent(f.cells.map((c) => world(c))).map((d) => d * k);
    const lines = [`${area < 20 ? area.toFixed(1) : Math.round(area).toLocaleString()} m²`];
    if (v.kind !== 'ground' && L > 0.5) lines.push(`${L.toFixed(1)} × ${W.toFixed(1)} m`);
    if (f.height > 0.4 && v.kind !== 'ground') lines.push(`${f.height.toFixed(1)} m high`);
    lines.push(`${Math.round(f.p * 100)}% sure`);
    items.push({ type: v.name, name: `${v.name} ${n}`, lines, outline, top: topPt, area, height: Number.isFinite(f.height) ? f.height : null, sure: f.p });
  }
  // the biggest first within each type; types by how much there is of them
  const total = new Map(); for (const it of items) total.set(it.type, (total.get(it.type) || 0) + it.area);
  const order = [...total.keys()].sort((a, b) => total.get(b) - total.get(a));
  items.sort((a, b) => order.indexOf(a.type) - order.indexOf(b.type) || b.area - a.area);
  items.forEach((it, i) => { it.id = i + 1; });
  const types = order.map((t, i) => ({ key: t, label: t, colour: PALETTE[i] || '#9aa8ad', count: items.filter((it) => it.type === t).length }));
  const summary = items.length ? `${items.length} things: ` + types.slice(0, 6).map((t) => `${t.count} ${t.label.toLowerCase()}`).join(', ') + (types.length > 6 ? ', …' : '') : 'Nothing found.';
  return { items, types, summary };
}

/** The user's own words (comma separated) as more things to look for. */
export function ownWords(text) {
  return [...new Set(String(text || '').split(/[,;\n]/).map((s) => s.trim().toLowerCase()).filter((s) => s && s.length < 40))]
    .map((s) => ({ word: /^(a|an|the)\s/.test(s) || /s$/.test(s) ? s : `a ${s}`, name: s[0].toUpperCase() + s.slice(1), kind: 'any', merge: false }));
}

const RUN = 'orthomapper.aiRun', CAREFUL = 'orthomapper.aiCareful';
const store = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { if (v == null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch { /* ignore */ } } };

/**
 * Whether the last run was cut short (the browser closed the page in the middle, most likely for
 * memory): then this run goes carefully (smaller batches: slower, the same result). { crashed, careful }.
 */
export function aiWay() {
  const crashed = !!store.get(RUN);
  if (crashed) { store.set(RUN, null); store.set(CAREFUL, '1'); }
  return { crashed, careful: store.get(CAREFUL) === '1' };
}

/**
 * Where each mask stands in the world, for drawing it from the splats: { X0, Y0, X1, Y1 (its box),
 * zg (the ground under it), zt (its top: the 95th percentile of the surface in it) }, or null.
 */
export function objectBoxes(top, seg, k = 1) {
  const { w, h, px, x0, y1, z } = top, { fx, fy } = seg;
  const G = groundModel(z, w, h, px, k);
  return seg.masks.map((m) => {
    const bw = m.x1 - m.x0 + 1, zs = [], gs = [];
    for (let v = m.y0; v <= m.y1; v++) for (let u = m.x0; u <= m.x1; u++) {
      if (!m.bits[(v - m.y0) * bw + u - m.x0]) continue;
      const p = Math.min(h - 1, Math.floor((v + 0.5) * fy)) * w + Math.min(w - 1, Math.floor((u + 0.5) * fx));
      if (Number.isFinite(z[p])) zs.push(z[p]);
      if (Number.isFinite(G[p])) gs.push(G[p]);
    }
    if (!zs.length) return null;
    zs.sort((a, b) => a - b); gs.sort((a, b) => a - b);
    const zt = zs[Math.floor(0.95 * (zs.length - 1))], zg = Math.min(gs.length ? gs[gs.length >> 1] : zs[0], zt);
    return { X0: x0 + m.x0 * fx * px, X1: x0 + (m.x1 + 1) * fx * px, Y0: y1 - (m.y1 + 1) * fy * px, Y1: y1 - m.y0 * fy * px, zg, zt };
  });
}

/** The splats the picture was drawn from (shown, not faint), packed for the namer's worker. */
function packSplats(S, n, visible, minOpacity = 0.02) {
  const keep = [];
  for (let i = 0; i < n; i++) { const o = i * 16; if (1 / (1 + Math.exp(-S[o + 3])) >= minOpacity && visible(i) && Number.isFinite(S[o] + S[o + 1] + S[o + 2])) keep.push(i); }
  const P = new Float32Array(keep.length * 16);
  keep.forEach((i, j) => P.set(S.subarray(i * 16, i * 16 + 16), j * 16));
  return { S: P, n: keep.length };
}

/** One job in a worker of its own, closed after (that hands its memory back). */
function job(msg, transfer, onProgress) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('./aiDetectWorker.js', import.meta.url), { type: 'module' });
    worker.onmessage = ({ data }) => {
      if (data.progress) { onProgress(data.stage, data.f, data); return; }
      worker.terminate();
      if (data.error) reject(new Error(data.error)); else resolve(data);
    };
    worker.onerror = (e) => { worker.terminate(); reject(new Error(e.message || 'The AI could not start')); };
    worker.postMessage(msg, transfer);
  });
}

/**
 * Run it: the picture from the splats, then SAM's outlines and CLIP's names (each in its own
 * worker, one after the other), the result. scene: { S, n, visible }; onProgress(stage, f, info).
 * Resolves to aiResult()'s, with .device.
 */
export async function detectAI(scene, { k = 1, words = '', lib = TRANSFORMERS, onProgress = () => {}, careful = false } = {}) {
  const top = topImage(scene.S, scene.n, { side: 1024, visible: scene.visible });
  const vocab = [...VOCAB, ...ownWords(words).filter((o) => !VOCAB.some((v) => v.word === o.word))];
  const image = { rgba: top.rgba, w: top.w, h: top.h };
  const device = store.get('orthomapper.aiDevice') || 'auto';
  // (set while it runs: still set at the next start means the page was closed in the middle)
  store.set(RUN, String(Date.now()));
  try {
    const seg = await job({ job: 'sam', lib, device, careful, image }, [], onProgress);
    const bits = seg.masks.map((m) => m.bits);
    // CLIP names each from four views drawn from the splats (above and three sides)
    const boxes = objectBoxes(top, seg, k), splats = packSplats(scene.S, scene.n, scene.visible || (() => true));
    const { names, views, ms } = await job({ job: 'clip', lib, careful, image, keep: +(store.get('orthomapper.aiViews') || 0), words: vocab.map((v) => v.word), seg: { fx: seg.fx, fy: seg.fy, masks: seg.masks }, boxes, splats, geo: { x0: top.x0, y1: top.y1, px: top.px } }, [splats.S.buffer], onProgress);
    seg.masks.forEach((m, i) => { m.bits = bits[i]; m.names = names[i]; });
    const r = aiResult(top, seg, { k, vocab });
    r.device = seg.device; r.ms = ms;
    if (views) { globalThis.__aiViews = views.map((v) => ({ v: v.pics, above: v.above, names: names[v.i].slice(0, 3) })); globalThis.__aiMs = ms; } // (only when asked for, for checking)
    // it finished: the normal batches again next time
    store.set(CAREFUL, null);
    return r;
  } finally { store.set(RUN, null); }
}
