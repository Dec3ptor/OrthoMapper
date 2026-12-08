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
  // spatial hash of keypoints per image for merging
  const hash = new Map();
  const cell = 2;
  for (const id of ids) {
    const m = new Map(), kp = kps.get(id).kp, o = off.get(id);
    for (let k = 0; k < kp.length / 3; k++) {
      const key = Math.floor(kp[3 * k] / cell) * 65536 + Math.floor(kp[3 * k + 1] / cell);
      if (!m.has(key)) m.set(key, []);
      m.get(key).push(o + k);
    }
    hash.set(id, m);
  }
  const nearestKp = (id, x, y) => {
    const m = hash.get(id);
    const cx = Math.floor(x / cell), cy = Math.floor(y / cell);
    let best = -1, bd = mergeTol * mergeTol;
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
      const list = m.get((cx + dx) * 65536 + cy + dy);
      if (!list) continue;
      for (const n of list) { const d = (nX[n] - x) ** 2 + (nY[n] - y) ** 2; if (d < bd) { bd = d; best = n; } }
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
  // group used nodes by root
  const groups = new Map();
  for (let n = 0; n < next; n++) {
    if (!used[n]) continue;
    const r = uf.find(n);
    let g = groups.get(r);
    if (!g) { g = []; groups.set(r, g); }
    g.push(n);
  }
  const start = [0], cam = [], u = [], v = [], lum = [], ncc = [];
  let dropped = 0;
  for (const [, g] of groups) {
    // per image: average close observations; conflicting ones kill the track
    const per = new Map();
    for (const n of g) { const id = nImg[n]; if (!per.has(id)) per.set(id, []); per.get(id).push(n); }
    if (per.size < 2) continue;
    let ok = true;
    const rows = [];
    for (const [id, list] of per) {
      let sx = 0, sy = 0, sl = 0, nl = 0, sc = 0;
      for (const n of list) { sx += nX[n]; sy += nY[n]; if (nL[n]) { sl += nL[n]; nl++; } sc += nC[n]; }
      sx /= list.length; sy /= list.length;
      for (const n of list) if (Math.hypot(nX[n] - sx, nY[n] - sy) > maxSpread) ok = false;
      if (!ok) break;
      const s = kps.get(id).s;
      rows.push([id, (sx + 0.5) / s - 0.5, (sy + 0.5) / s - 0.5, nl ? sl / nl : 0, sc / list.length]);
    }
    if (!ok) { dropped++; continue; }
    for (const r of rows) { cam.push(r[0]); u.push(r[1]); v.push(r[2]); lum.push(r[3]); ncc.push(r[4]); }
    start.push(cam.length);
  }
  return {
    n: start.length - 1, start: Int32Array.from(start), cam: Int32Array.from(cam),
    u: Float64Array.from(u), v: Float64Array.from(v), lum: Float32Array.from(lum), ncc: Float32Array.from(ncc), dropped,
  };
}

/** Track length histogram (for the report). */
export function trackStats(tr) {
  const hist = new Map();
  let obs = 0;
  for (let t = 0; t < tr.n; t++) { const L = tr.start[t + 1] - tr.start[t]; obs += L; hist.set(L, (hist.get(L) || 0) + 1); }
  return { tracks: tr.n, observations: obs, meanLength: tr.n ? obs / tr.n : 0, hist: [...hist].sort((a, b) => a[0] - b[0]) };
}
