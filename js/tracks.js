// Builds multi-view tracks from pairwise matches (union-find over keypoints), so that a ground
// feature seen in many photos becomes one 3D point.
import { MSTRIDE } from './match.js';

class UF {
  constructor(n) { this.p = new Int32Array(n); for (let i = 0; i < n; i++) this.p[i] = i; }
  find(a) { const p = this.p; while (p[a] !== a) { p[a] = p[p[a]]; a = p[a]; } return a; }
  union(a, b) { a = this.find(a); b = this.find(b); if (a !== b) { if (a < b) this.p[b] = a; else this.p[a] = b; } }
}

/**
 * kps: Map imageId -> { kp: Float32Array [x,y,score]*, s: match scale, w, h (match px) }
 * pairs: [{ i, j, matches: Float32Array (MSTRIDE) }]
 * Returns { n, start: Int32Array, cam: Int32Array, u, v: Float64Array (full-res px), lum: Float32Array, ncc: Float32Array }
 * where observations of track t are start[t] .. start[t+1]-1.
 */
export function buildTracks(kps, pairs, { mergeTol = 0.8, maxSpread = 1.5 } = {}) {
  // Typed arrays throughout: a big flight has millions of match ends, and a JavaScript array or
  // object per point costs several times its numbers (phones run out of memory here otherwise).
  const ids = [...kps.keys()].sort((a, b) => a - b);
  const off = new Map();
  let total = 0;
  for (const id of ids) { off.set(id, total); total += kps.get(id).kp.length / 3; }
  let extra = 0;
  for (const p of pairs) extra += 2 * p.matches.length / MSTRIDE;
  const N = total + extra;
  const uf = new UF(N);
  // node data: image, x, y (match coords), lum, ncc
  const nImg = new Int32Array(N), nX = new Float32Array(N), nY = new Float32Array(N), nL = new Float32Array(N), nC = new Float32Array(N);
  const used = new Uint8Array(N);
  for (const id of ids) {
    const o = off.get(id), kp = kps.get(id).kp;
    for (let k = 0; k < kp.length / 3; k++) { nImg[o + k] = id; nX[o + k] = kp[3 * k]; nY[o + k] = kp[3 * k + 1]; nC[o + k] = 1; }
  }
  // spatial hash of keypoints per image for merging: one open-addressed table per image
  // (cell key -> first keypoint), keypoints of a cell chained in index order
  const cell = 2;
  const cellKey = (x, y) => Math.floor(x / cell) * 65536 + Math.floor(y / cell);
  const chain = new Int32Array(total).fill(-1);
  const tables = new Map();
  for (const id of ids) {
    const o = off.get(id), n = kps.get(id).kp.length / 3;
    let size = 16;
    while (size < n * 2) size *= 2;
    const keys = new Float64Array(size).fill(NaN), head = new Int32Array(size).fill(-1), tail = new Int32Array(size);
    for (let k = 0; k < n; k++) {
      const key = cellKey(nX[o + k], nY[o + k]);
      let h = hashOf(key, size);
      while (head[h] >= 0 && keys[h] !== key) h = (h + 1) & (size - 1);
      if (head[h] < 0) { keys[h] = key; head[h] = o + k; } else chain[tail[h]] = o + k;
      tail[h] = o + k;
    }
    tables.set(id, { keys, head, size });
  }
  const nearestKp = (id, x, y) => {
    const T = tables.get(id);
    const cx = Math.floor(x / cell), cy = Math.floor(y / cell);
    let best = -1, bd = mergeTol * mergeTol;
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
      const key = (cx + dx) * 65536 + cy + dy;
      let h = hashOf(key, T.size);
      while (T.head[h] >= 0 && T.keys[h] !== key) h = (h + 1) & (T.size - 1);
      for (let n = T.head[h]; n >= 0; n = chain[n]) { const d = (nX[n] - x) ** 2 + (nY[n] - y) ** 2; if (d < bd) { bd = d; best = n; } }
    }
    return best;
  };
  let next = total;
  for (const p of pairs) {
    const M = p.matches, oi = off.get(p.i);
    if (oi == null || !kps.has(p.j)) continue;
    for (let r = 0; r < M.length; r += MSTRIDE) {
      let a;
      if (M[r] >= 0) a = oi + M[r];
      else {
        // match anchored at a non-keypoint location: its own node, merged with a nearby keypoint
        a = next++;
        nImg[a] = p.i; nX[a] = M[r + 1]; nY[a] = M[r + 2]; nC[a] = 1;
        const ka = nearestKp(p.i, nX[a], nY[a]);
        if (ka >= 0) uf.union(a, ka);
      }
      used[a] = 1;
      if (!nL[a]) nL[a] = M[r + 6];
      const xj = M[r + 3], yj = M[r + 4];
      const b = next++;
      nImg[b] = p.j; nX[b] = xj; nY[b] = yj; nL[b] = M[r + 7]; nC[b] = M[r + 5]; used[b] = 1;
      uf.union(a, b);
      const kb = nearestKp(p.j, xj, yj);
      if (kb >= 0) uf.union(b, kb);
    }
  }
  tables.clear();
  // group used nodes by root (groups in order of first appearance, nodes in index order)
  const gOf = new Int32Array(N).fill(-1); // root -> group
  const root = new Int32Array(next);
  let G = 0, nUsed = 0;
  for (let n = 0; n < next; n++) {
    if (!used[n]) continue;
    const r = uf.find(n);
    root[n] = r; nUsed++;
    if (gOf[r] < 0) gOf[r] = G++;
  }
  const gStart = new Int32Array(G + 1);
  for (let n = 0; n < next; n++) if (used[n]) gStart[gOf[root[n]] + 1]++;
  for (let g = 0; g < G; g++) gStart[g + 1] += gStart[g];
  const members = new Int32Array(nUsed), fill = gStart.slice(0, G);
  for (let n = 0; n < next; n++) if (used[n]) members[fill[gOf[root[n]]]++] = n;
  // one track per group: per image, average close observations; conflicting ones kill the track
  const start = new Int32Array(G + 1), cam = new Int32Array(nUsed), u = new Float64Array(nUsed), v = new Float64Array(nUsed);
  const lum = new Float32Array(nUsed), ncc = new Float32Array(nUsed);
  let nt = 0, no = 0, dropped = 0;
  const imgs = [];
  for (let g = 0; g < G; g++) {
    const m0 = gStart[g], m1 = gStart[g + 1];
    imgs.length = 0;
    for (let q = m0; q < m1; q++) { const id = nImg[members[q]]; if (!imgs.includes(id)) imgs.push(id); }
    if (imgs.length < 2) continue;
    let ok = true;
    const o0 = no;
    for (const id of imgs) {
      let sx = 0, sy = 0, sl = 0, nl = 0, sc = 0, cnt = 0;
      for (let q = m0; q < m1; q++) { const n = members[q]; if (nImg[n] !== id) continue; sx += nX[n]; sy += nY[n]; if (nL[n]) { sl += nL[n]; nl++; } sc += nC[n]; cnt++; }
      sx /= cnt; sy /= cnt;
      for (let q = m0; q < m1; q++) { const n = members[q]; if (nImg[n] === id && Math.hypot(nX[n] - sx, nY[n] - sy) > maxSpread) ok = false; }
      if (!ok) break;
      const s = kps.get(id).s;
      cam[no] = id; u[no] = (sx + 0.5) / s - 0.5; v[no] = (sy + 0.5) / s - 0.5; lum[no] = nl ? sl / nl : 0; ncc[no] = sc / cnt; no++;
    }
    if (!ok) { dropped++; no = o0; continue; }
    start[++nt] = no;
  }
  return {
    n: nt, start: start.slice(0, nt + 1), cam: cam.slice(0, no),
    u: u.slice(0, no), v: v.slice(0, no), lum: lum.slice(0, no), ncc: ncc.slice(0, no), dropped,
  };
}

// slot of a (non-negative or small negative integer) cell key in a power-of-two table
function hashOf(key, size) { return (Math.imul(key | 0, 0x9e3779b1) >>> 0) & (size - 1); }

/** Track length histogram (for the report). */
export function trackStats(tr) {
  const hist = new Map();
  let obs = 0;
  for (let t = 0; t < tr.n; t++) { const L = tr.start[t + 1] - tr.start[t]; obs += L; hist.set(L, (hist.get(L) || 0) + 1); }
  return { tracks: tr.n, observations: obs, meanLength: tr.n ? obs / tr.n : 0, hist: [...hist].sort((a, b) => a[0] - b[0]) };
}
