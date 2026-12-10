// Full 3D, step 2: a triangle mesh from the fused point cloud (mvs.js), with walls, overhangs and
// the space under things where the photos saw them.
//
// The surface is the zero level of a smooth function on a grid of voxels: at each grid point near
// the cloud, the weighted mean of its signed distance to the nearby points' tangent planes (each
// point's normal faces the cameras that saw it, so the function is positive in front of a surface
// and negative behind it). Grid points without enough points nearby are left out, so the mesh stops
// where the photos stop instead of guessing. The zero level is cut out with surface nets (a vertex
// in each cube the surface crosses, quads across the grid edges it crosses: no case table, no
// cracks), stray bits are dropped, and the mesh is simplified to the triangle budget by quadric edge
// collapses (flat ground gets few large triangles, edges and detail keep many small ones).

const BS = 8; // block: 8³ grid points

/** Open-addressing hash map from non-negative integer keys (below 2^52) to int32 values. */
class NumMap {
  constructor(cap = 1 << 16) { this.cap = cap; this.keys = new Float64Array(cap).fill(-1); this.vals = new Int32Array(cap); this.size = 0; }
  slot(k) {
    const m = this.cap - 1;
    let h = (Math.imul((k >>> 0) ^ Math.floor(k / 4294967296), 0x9e3779b1) >>> 0) & m;
    while (this.keys[h] !== -1 && this.keys[h] !== k) h = (h + 1) & m;
    return h;
  }
  get(k) { const s = this.slot(k); return this.keys[s] === k ? this.vals[s] : -1; }
  set(k, v) {
    if (2 * (this.size + 1) > this.cap) this.grow();
    const s = this.slot(k);
    if (this.keys[s] !== k) { this.keys[s] = k; this.size++; }
    this.vals[s] = v;
  }
  grow() {
    const ok = this.keys, ov = this.vals;
    this.cap *= 2; this.keys = new Float64Array(this.cap).fill(-1); this.vals = new Int32Array(this.cap); this.size = 0;
    for (let i = 0; i < ok.length; i++) if (ok[i] !== -1) this.set(ok[i], ov[i]);
  }
}

/** A growable typed array. */
class Grow {
  constructor(Type, cap = 1 << 16) { this.T = Type; this.a = new Type(cap); this.n = 0; }
  push(v) { if (this.n === this.a.length) { const b = new this.T(this.a.length * 2); b.set(this.a); this.a = b; } this.a[this.n++] = v; }
  push3(x, y, z) { if (this.n + 3 > this.a.length) { const b = new this.T(this.a.length * 2); b.set(this.a); this.a = b; } this.a[this.n] = x; this.a[this.n + 1] = y; this.a[this.n + 2] = z; this.n += 3; }
  out() { return this.a.slice(0, this.n); }
}

/**
 * The implicit surface on a voxel grid. P: { xyz, nrm (Int8 ×127), n }; voxel: grid step (m).
 * Returns { blocks: { map (key → index), bx, by, bz, f (512 per block, NaN = not defined) }, g0 (grid origin), voxel }.
 */
export function implicitGrid(P, voxel, { support = 2, minWeight = null } = {}) {
  const { xyz, nrm, n } = P, R = support, R2 = R * R;
  let x0 = Infinity, y0 = Infinity, z0 = Infinity;
  for (let i = 0; i < n; i++) { x0 = Math.min(x0, xyz[3 * i]); y0 = Math.min(y0, xyz[3 * i + 1]); z0 = Math.min(z0, xyz[3 * i + 2]); }
  const g0 = [(Math.floor(x0 / voxel) - R - 2) * voxel, (Math.floor(y0 / voxel) - R - 2) * voxel, (Math.floor(z0 / voxel) - R - 2) * voxel];
  const map = new NumMap(1 << 12), bx = new Grow(Int32Array, 1024), by = new Grow(Int32Array, 1024), bz = new Grow(Int32Array, 1024);
  let sw = new Float32Array(512 * 1024), sf = new Float32Array(512 * 1024), nb = 0;
  const KEY = 1 << 16;
  const block = (X, Y, Z) => {
    const k = X + KEY * (Y + KEY * Z);
    let b = map.get(k);
    if (b >= 0) return b;
    b = nb++;
    if (nb * 512 > sw.length) { const a = new Float32Array(sw.length * 2); a.set(sw); sw = a; const c = new Float32Array(sf.length * 2); c.set(sf); sf = c; }
    map.set(k, b); bx.push(X); by.push(Y); bz.push(Z);
    return b;
  };
  let lastK = -1, lastB = -1;
  for (let i = 0; i < n; i++) {
    const ux = (xyz[3 * i] - g0[0]) / voxel, uy = (xyz[3 * i + 1] - g0[1]) / voxel, uz = (xyz[3 * i + 2] - g0[2]) / voxel;
    const nx = nrm[3 * i] / 127, ny = nrm[3 * i + 1] / 127, nz = nrm[3 * i + 2] / 127;
    const ia = Math.ceil(ux - R), ib = Math.floor(ux + R), ja = Math.ceil(uy - R), jb = Math.floor(uy + R), ka = Math.ceil(uz - R), kb = Math.floor(uz + R);
    for (let k = ka; k <= kb; k++) {
      const dz = k - uz;
      for (let j = ja; j <= jb; j++) {
        const dy = j - uy, dyz = dy * dy + dz * dz;
        if (dyz >= R2) continue;
        for (let ii = ia; ii <= ib; ii++) {
          const dx = ii - ux, d2 = dx * dx + dyz;
          if (d2 >= R2) continue;
          const X = ii >> 3, Y = j >> 3, Z = k >> 3, key = X + KEY * (Y + KEY * Z);
          if (key !== lastK) { lastK = key; lastB = block(X, Y, Z); }
          const t = 1 - d2 / R2, w = t * t, s = lastB * 512 + ((k & 7) * 8 + (j & 7)) * 8 + (ii & 7);
          sw[s] += w; sf[s] += w * (dx * nx + dy * ny + dz * nz);
        }
      }
    }
  }
  // grid points with enough weight: compared with what a grid point on a surface of points gets
  let wmin = minWeight;
  if (wmin == null) {
    const smp = [];
    for (let s = 0; s < nb * 512; s += 7) if (sw[s] > 0) smp.push(sw[s]);
    smp.sort((a, b) => a - b);
    wmin = 0.2 * (smp[Math.floor(smp.length * 0.75)] || 1);
  }
  const f = sf; // in place: f = sf / sw (voxels), NaN where not defined
  for (let s = 0; s < nb * 512; s++) f[s] = sw[s] >= wmin ? sf[s] / sw[s] : NaN;
  return { blocks: { map, bx: bx.out(), by: by.out(), bz: bz.out(), f: f.subarray(0, nb * 512), n: nb }, g0, voxel, KEY };
}

/**
 * Triangles of the zero level by surface nets: a vertex in each cube the surface crosses (the mean of
 * where it crosses the cube's edges), and for each grid edge it crosses, a quad joining the four
 * cubes around that edge (split along its shorter diagonal). Faces turn outwards (towards f > 0).
 * Returns { pos (grid units, Float64), idx (Int32), nv, nt }.
 */
export function zeroLevel(G) {
  const { blocks: B, KEY } = G, f = B.f;
  const pos = new Grow(Float64Array, 1 << 18), idx = new Grow(Int32Array, 1 << 18), cubes = new NumMap(1 << 16);
  // global grid point (x, y, z) → index into f (−1 when its block doesn't exist)
  let lk = -1, lb = -1;
  const at = (x, y, z) => {
    const k = (x >> 3) + KEY * ((y >> 3) + KEY * (z >> 3));
    if (k !== lk) { lk = k; lb = B.map.get(k); }
    return lb < 0 ? -1 : lb * 512 + ((z & 7) * 8 + (y & 7)) * 8 + (x & 7);
  };
  const val = (x, y, z) => { const s = at(x, y, z); return s < 0 ? NaN : f[s]; };
  const v8 = new Float64Array(8);
  // the vertex of the cube with lower corner (x, y, z), made when first needed (−1: no surface there)
  const cubeVert = (x, y, z) => {
    const key = x + 524288 * (y + 524288 * z);
    let v = cubes.get(key);
    if (v !== -1) return v;
    let neg = 0;
    for (let c = 0; c < 8; c++) {
      const w = val(x + (c & 1), y + ((c >> 1) & 1), z + ((c >> 2) & 1));
      if (w !== w) { cubes.set(key, -2); return -2; }
      v8[c] = w; if (w < 0) neg++;
    }
    if (!neg || neg === 8) { cubes.set(key, -2); return -2; }
    let sx = 0, sy = 0, sz = 0, m = 0;
    for (let c = 0; c < 8; c++) for (const d of [1, 2, 4]) {
      if (c & d) continue;
      const a = v8[c], b = v8[c | d];
      if ((a < 0) === (b < 0)) continue;
      const t = a / (a - b), e = c | d;
      sx += (c & 1) + t * ((e & 1) - (c & 1)); sy += ((c >> 1) & 1) + t * (((e >> 1) & 1) - ((c >> 1) & 1)); sz += ((c >> 2) & 1) + t * (((e >> 2) & 1) - ((c >> 2) & 1));
      m++;
    }
    v = pos.n / 3;
    pos.push3(x + sx / m, y + sy / m, z + sz / m);
    cubes.set(key, v);
    return v;
  };
  const quad = (a, b, c, d) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    const p = pos.a, d2 = (i, j) => (p[3 * i] - p[3 * j]) ** 2 + (p[3 * i + 1] - p[3 * j + 1]) ** 2 + (p[3 * i + 2] - p[3 * j + 2]) ** 2;
    if (d2(a, c) <= d2(b, d)) { idx.push3(a, b, c); idx.push3(a, c, d); } else { idx.push3(a, b, d); idx.push3(b, c, d); }
  };
  for (let b = 0; b < B.n; b++) {
    const X0 = B.bx[b] * BS, Y0 = B.by[b] * BS, Z0 = B.bz[b] * BS;
    for (let k = 0; k < BS; k++) for (let j = 0; j < BS; j++) for (let i = 0; i < BS; i++) {
      const fa = f[b * 512 + (k * 8 + j) * 8 + i];
      if (fa !== fa) continue;
      const x = X0 + i, y = Y0 + j, z = Z0 + k;
      // the three grid edges from this point, in +x, +y, +z
      for (let ax = 0; ax < 3; ax++) {
        const fb = ax === 0 ? val(x + 1, y, z) : ax === 1 ? val(x, y + 1, z) : val(x, y, z + 1);
        if (fb !== fb || (fa < 0) === (fb < 0)) continue;
        // the four cubes around the edge, anticlockwise seen from +axis (the other two axes in turn)
        let q;
        if (ax === 0) q = [cubeVert(x, y, z), cubeVert(x, y - 1, z), cubeVert(x, y - 1, z - 1), cubeVert(x, y, z - 1)];
        else if (ax === 1) q = [cubeVert(x, y, z), cubeVert(x, y, z - 1), cubeVert(x - 1, y, z - 1), cubeVert(x - 1, y, z)];
        else q = [cubeVert(x, y, z), cubeVert(x - 1, y, z), cubeVert(x - 1, y - 1, z), cubeVert(x, y - 1, z)];
        // that order faces +axis: right when the outside (f > 0) is that way
        if (fa < 0) quad(q[0], q[1], q[2], q[3]); else quad(q[0], q[3], q[2], q[1]);
      }
    }
  }
  return { pos: pos.out(), idx: idx.out(), nv: pos.n / 3, nt: idx.n / 3 };
}

/** Drop pieces of the mesh with fewer than minTris triangles. Returns { pos, idx, nv, nt }. */
export function dropSmallPieces(M, minTris) {
  const { pos, idx, nv } = M, nt = idx.length / 3, par = new Int32Array(nv);
  for (let i = 0; i < nv; i++) par[i] = i;
  const find = (x) => { while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; } return x; };
  for (let t = 0; t < nt; t++) {
    const a = find(idx[3 * t]), b = find(idx[3 * t + 1]), c = find(idx[3 * t + 2]);
    if (a !== b) par[a] = b;
    const r = find(b);
    if (find(c) !== r) par[find(c)] = r;
  }
  const cnt = new Int32Array(nv);
  for (let t = 0; t < nt; t++) cnt[find(idx[3 * t])]++;
  const keep = new Int32Array(nv).fill(-1), oi = new Grow(Int32Array, idx.length || 1), op = new Grow(Float64Array, pos.length || 1);
  for (let t = 0; t < nt; t++) {
    if (cnt[find(idx[3 * t])] < minTris) continue;
    for (let k = 0; k < 3; k++) {
      const v = idx[3 * t + k];
      if (keep[v] < 0) { keep[v] = op.n / 3; op.push3(pos[3 * v], pos[3 * v + 1], pos[3 * v + 2]); }
      oi.push(keep[v]);
    }
  }
  return { pos: op.out(), idx: oi.out(), nv: op.n / 3, nt: oi.n / 3 };
}

/**
 * Close small holes (where the photos found nothing to match, such as a plain roof): each loop of
 * border edges no longer than maxLength (in pos units) gets a fan of triangles to its middle, facing
 * as the triangles around it. Loops through a vertex where the border branches are left open, and
 * so are long ones (the mesh's outline). Returns { pos, idx, nv, nt, filled }.
 */
export function fillHoles(M, maxLength, maxEdges = 400) {
  const { pos, idx } = M, nt = idx.length / 3, nv = pos.length / 3;
  // directed edges as the triangles run; a border edge a → b is one whose b → a no triangle has
  const keys = new Float64Array(3 * nt);
  for (let t = 0; t < nt; t++) for (let k = 0; k < 3; k++) keys[3 * t + k] = idx[3 * t + k] * nv + idx[3 * t + ((k + 1) % 3)];
  const sorted = keys.slice().sort();
  const count = (key) => {
    let lo = 0, hi = sorted.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] < key) lo = m + 1; else hi = m; }
    let n = 0;
    while (lo + n < sorted.length && sorted[lo + n] === key) n++;
    return n;
  };
  const next = new Int32Array(nv).fill(-1), branch = new Uint8Array(nv);
  for (let i = 0; i < sorted.length; i++) {
    const key = sorted[i];
    if ((i > 0 && sorted[i - 1] === key) || (i + 1 < sorted.length && sorted[i + 1] === key)) continue;
    const a = Math.floor(key / nv), b = key - a * nv;
    if (count(b * nv + a)) continue;
    if (next[a] >= 0) branch[a] = 1; else next[a] = b;
  }
  const seen = new Int32Array(nv), loop = [], P = new Grow(Float64Array, 1024), I = new Grow(Int32Array, 4096);
  let walk = 0, filled = 0;
  for (let s = 0; s < nv; s++) {
    if (next[s] < 0 || branch[s] || seen[s]) continue;
    walk++;
    loop.length = 0;
    let v = s, len = 0, ok = false;
    while (true) {
      if (branch[v] || next[v] < 0 || (seen[v] && seen[v] !== walk)) break;
      if (seen[v] === walk) { ok = v === s; break; }
      seen[v] = walk; loop.push(v);
      const w = next[v];
      len += Math.hypot(pos[3 * w] - pos[3 * v], pos[3 * w + 1] - pos[3 * v + 1], pos[3 * w + 2] - pos[3 * v + 2]);
      if (len > maxLength || loop.length > maxEdges) break;
      v = w;
    }
    if (!ok || loop.length < 3) continue;
    let cx = 0, cy = 0, cz = 0;
    for (const u of loop) { cx += pos[3 * u]; cy += pos[3 * u + 1]; cz += pos[3 * u + 2]; }
    const c = nv + P.n / 3;
    P.push3(cx / loop.length, cy / loop.length, cz / loop.length);
    for (const u of loop) I.push3(next[u], u, c);
    filled++;
  }
  const op = new Float64Array(pos.length + P.n), oi = new Int32Array(idx.length + I.n);
  op.set(pos); op.set(P.a.subarray(0, P.n), pos.length); oi.set(idx); oi.set(I.a.subarray(0, I.n), idx.length);
  return { pos: op, idx: oi, nv: op.length / 3, nt: oi.length / 3, filled };
}

/**
 * Quadric edge-collapse simplification to about target triangles (after the fast method of
 * S. Forstmann: rounds of collapses below a rising error threshold, with checks against folding
 * triangles over). Edges along the mesh's border only collapse along it, and keep its line.
 * pos in units near the mesh's detail (errors are compared with fixed thresholds).
 */
export function simplifyMesh(M, target, { onProgress } = {}) {
  let pos = Float64Array.from(M.pos), nv = pos.length / 3;
  let tv = Int32Array.from(M.idx), nt = tv.length / 3;
  if (nt <= target) return { pos, idx: tv, nv, nt };
  const Q = new Float64Array(10 * nv), border = new Uint8Array(nv), tstart = new Int32Array(nv), tcount = new Int32Array(nv);
  let err = new Float64Array(4 * nt), del = new Uint8Array(nt), dirty = new Uint8Array(nt), tn = new Float64Array(3 * nt);
  let refT = new Int32Array(3 * nt + 1024), refV = new Uint8Array(3 * nt + 1024), nref = 0;
  const pushRef = (t, v) => {
    if (nref === refT.length) { const a = new Int32Array(refT.length * 2); a.set(refT); refT = a; const b = new Uint8Array(refV.length * 2); b.set(refV); refV = b; }
    refT[nref] = t; refV[nref] = v; nref++;
  };
  const addPlane = (v, a, b, c, d, w) => {
    const o = 10 * v;
    Q[o] += w * a * a; Q[o + 1] += w * a * b; Q[o + 2] += w * a * c; Q[o + 3] += w * a * d; Q[o + 4] += w * b * b;
    Q[o + 5] += w * b * c; Q[o + 6] += w * b * d; Q[o + 7] += w * c * c; Q[o + 8] += w * c * d; Q[o + 9] += w * d * d;
  };
  const q = new Float64Array(10), P = new Float64Array(3);
  const verr = (x, y, z) => q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x + q[4] * y * y + 2 * q[5] * y * z + 2 * q[6] * y + q[7] * z * z + 2 * q[8] * z + q[9];
  // error of collapsing edge (a, b), and the point it collapses to (into P)
  const calc = (a, b) => {
    for (let k = 0; k < 10; k++) q[k] = Q[10 * a + k] + Q[10 * b + k];
    const bd = border[a] && border[b];
    const det = q[0] * (q[4] * q[7] - q[5] * q[5]) - q[1] * (q[1] * q[7] - q[5] * q[2]) + q[2] * (q[1] * q[5] - q[4] * q[2]);
    if (!bd && Math.abs(det) > 1e-12) {
      const r0 = -q[3], r1 = -q[6], r2 = -q[8];
      P[0] = (r0 * (q[4] * q[7] - q[5] * q[5]) - q[1] * (r1 * q[7] - q[5] * r2) + q[2] * (r1 * q[5] - q[4] * r2)) / det;
      P[1] = (q[0] * (r1 * q[7] - r2 * q[5]) - r0 * (q[1] * q[7] - q[5] * q[2]) + q[2] * (q[1] * r2 - r1 * q[2])) / det;
      P[2] = (q[0] * (q[4] * r2 - q[5] * r1) - q[1] * (q[1] * r2 - r1 * q[2]) + r0 * (q[1] * q[5] - q[4] * q[2])) / det;
      // a point far from the edge means a badly conditioned system: use the edge's best point
      const mx = (pos[3 * a] + pos[3 * b]) / 2, my = (pos[3 * a + 1] + pos[3 * b + 1]) / 2, mz = (pos[3 * a + 2] + pos[3 * b + 2]) / 2;
      const L = Math.hypot(pos[3 * a] - pos[3 * b], pos[3 * a + 1] - pos[3 * b + 1], pos[3 * a + 2] - pos[3 * b + 2]);
      if (Math.hypot(P[0] - mx, P[1] - my, P[2] - mz) <= 2 * L + 1e-9) return verr(P[0], P[1], P[2]);
    }
    const e1 = verr(pos[3 * a], pos[3 * a + 1], pos[3 * a + 2]), e2 = verr(pos[3 * b], pos[3 * b + 1], pos[3 * b + 2]);
    const mx = (pos[3 * a] + pos[3 * b]) / 2, my = (pos[3 * a + 1] + pos[3 * b + 1]) / 2, mz = (pos[3 * a + 2] + pos[3 * b + 2]) / 2, e3 = verr(mx, my, mz);
    const e = Math.min(e1, e2, e3);
    if (e === e1) { P[0] = pos[3 * a]; P[1] = pos[3 * a + 1]; P[2] = pos[3 * a + 2]; } else if (e === e2) { P[0] = pos[3 * b]; P[1] = pos[3 * b + 1]; P[2] = pos[3 * b + 2]; } else { P[0] = mx; P[1] = my; P[2] = mz; }
    return e;
  };
  const normalOf = (t) => {
    const a = tv[3 * t], b = tv[3 * t + 1], c = tv[3 * t + 2];
    const ux = pos[3 * b] - pos[3 * a], uy = pos[3 * b + 1] - pos[3 * a + 1], uz = pos[3 * b + 2] - pos[3 * a + 2];
    const vx = pos[3 * c] - pos[3 * a], vy = pos[3 * c + 1] - pos[3 * a + 1], vz = pos[3 * c + 2] - pos[3 * a + 2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const L = Math.hypot(nx, ny, nz) || 1;
    tn[3 * t] = nx / L; tn[3 * t + 1] = ny / L; tn[3 * t + 2] = nz / L;
  };
  const edgeErrors = (t) => {
    for (let j = 0; j < 3; j++) err[4 * t + j] = calc(tv[3 * t + j], tv[3 * t + ((j + 1) % 3)]);
    err[4 * t + 3] = Math.min(err[4 * t], err[4 * t + 1], err[4 * t + 2]);
  };
  // (re)build the vertex → triangle references; on the first round also quadrics, borders, errors
  const update = (first) => {
    if (!first) {
      let m = 0;
      for (let t = 0; t < nt; t++) {
        if (del[t]) continue;
        if (m !== t) {
          tv[3 * m] = tv[3 * t]; tv[3 * m + 1] = tv[3 * t + 1]; tv[3 * m + 2] = tv[3 * t + 2];
          for (let k = 0; k < 4; k++) err[4 * m + k] = err[4 * t + k];
          tn[3 * m] = tn[3 * t]; tn[3 * m + 1] = tn[3 * t + 1]; tn[3 * m + 2] = tn[3 * t + 2];
        }
        m++;
      }
      nt = m; del.fill(0, 0, nt);
    }
    tcount.fill(0);
    for (let t = 0; t < nt; t++) for (let j = 0; j < 3; j++) tcount[tv[3 * t + j]]++;
    let s = 0;
    for (let v = 0; v < nv; v++) { tstart[v] = s; s += tcount[v]; tcount[v] = 0; }
    if (refT.length < 3 * nt + 1024) { refT = new Int32Array(3 * nt + 1024); refV = new Uint8Array(3 * nt + 1024); }
    for (let t = 0; t < nt; t++) for (let j = 0; j < 3; j++) { const v = tv[3 * t + j], r = tstart[v] + tcount[v]++; refT[r] = t; refV[r] = j; }
    nref = s;
    if (!first) return;
    // borders: edges with one triangle
    const ids = [], cnt = [];
    for (let v = 0; v < nv; v++) {
      ids.length = 0; cnt.length = 0;
      for (let k = 0; k < tcount[v]; k++) {
        const t = refT[tstart[v] + k];
        for (let j = 0; j < 3; j++) {
          const u = tv[3 * t + j];
          if (u === v) continue;
          const i = ids.indexOf(u);
          if (i < 0) { ids.push(u); cnt.push(1); } else cnt[i]++;
        }
      }
      for (let i = 0; i < ids.length; i++) if (cnt[i] === 1) { border[v] = 1; border[ids[i]] = 1; }
    }
    for (let t = 0; t < nt; t++) {
      normalOf(t);
      const a = tv[3 * t], nx = tn[3 * t], ny = tn[3 * t + 1], nz = tn[3 * t + 2];
      const d = -(nx * pos[3 * a] + ny * pos[3 * a + 1] + nz * pos[3 * a + 2]);
      for (let j = 0; j < 3; j++) addPlane(tv[3 * t + j], nx, ny, nz, d, 1);
      // border edges: a plane through the edge, upright to the triangle, holds the border's line
      for (let j = 0; j < 3; j++) {
        const u = tv[3 * t + j], w = tv[3 * t + ((j + 1) % 3)];
        if (!border[u] || !border[w]) continue;
        let shared = 0;
        for (let k = 0; k < tcount[u]; k++) { const t2 = refT[tstart[u] + k]; if (t2 !== t && (tv[3 * t2] === w || tv[3 * t2 + 1] === w || tv[3 * t2 + 2] === w)) shared++; }
        if (shared) continue;
        const ex = pos[3 * w] - pos[3 * u], ey = pos[3 * w + 1] - pos[3 * u + 1], ez = pos[3 * w + 2] - pos[3 * u + 2];
        let px = ey * nz - ez * ny, py = ez * nx - ex * nz, pz = ex * ny - ey * nx;
        const L = Math.hypot(px, py, pz) || 1;
        px /= L; py /= L; pz /= L;
        const pd = -(px * pos[3 * u] + py * pos[3 * u + 1] + pz * pos[3 * u + 2]);
        addPlane(u, px, py, pz, pd, 10); addPlane(w, px, py, pz, pd, 10);
      }
    }
    for (let t = 0; t < nt; t++) edgeErrors(t);
  };
  let dflag0 = new Uint8Array(64), dflag1 = new Uint8Array(64);
  // whether moving vertex a (joined to b) to P folds or squashes one of a's other triangles
  const flipped = (a, b, D) => {
    for (let k = 0; k < tcount[a]; k++) {
      const t = refT[tstart[a] + k];
      if (del[t]) continue;
      const s = refV[tstart[a] + k], i1 = tv[3 * t + ((s + 1) % 3)], i2 = tv[3 * t + ((s + 2) % 3)];
      if (i1 === b || i2 === b) { D[k] = 1; continue; }
      let d1x = pos[3 * i1] - P[0], d1y = pos[3 * i1 + 1] - P[1], d1z = pos[3 * i1 + 2] - P[2];
      let d2x = pos[3 * i2] - P[0], d2y = pos[3 * i2 + 1] - P[1], d2z = pos[3 * i2 + 2] - P[2];
      const l1 = Math.hypot(d1x, d1y, d1z) || 1, l2 = Math.hypot(d2x, d2y, d2z) || 1;
      d1x /= l1; d1y /= l1; d1z /= l1; d2x /= l2; d2y /= l2; d2z /= l2;
      if (Math.abs(d1x * d2x + d1y * d2y + d1z * d2z) > 0.999) return true;
      let nx = d1y * d2z - d1z * d2y, ny = d1z * d2x - d1x * d2z, nz = d1x * d2y - d1y * d2x;
      const L = Math.hypot(nx, ny, nz) || 1;
      D[k] = 0;
      if ((nx * tn[3 * t] + ny * tn[3 * t + 1] + nz * tn[3 * t + 2]) / L < 0.2) return true;
    }
    return false;
  };
  let deleted = 0;
  const retarget = (a, v, D) => {
    for (let k = 0; k < tcount[v]; k++) {
      const r = tstart[v] + k, t = refT[r];
      if (del[t]) continue;
      if (D[k]) { del[t] = 1; deleted++; continue; }
      tv[3 * t + refV[r]] = a;
      dirty[t] = 1;
      normalOf(t);
      edgeErrors(t);
      pushRef(t, refV[r]);
    }
  };
  const start = nt;
  for (let it = 0; it < 120; it++) {
    if (nt - deleted <= target) break;
    if (it % 5 === 0) { update(it === 0); deleted = 0; }
    dirty.fill(0, 0, nt);
    const thr = 1e-9 * Math.pow(it + 3, 7);
    for (let t = 0; t < nt; t++) {
      if (err[4 * t + 3] > thr || del[t] || dirty[t]) continue;
      for (let j = 0; j < 3; j++) {
        if (err[4 * t + j] > thr) continue;
        const a = tv[3 * t + j], b = tv[3 * t + ((j + 1) % 3)];
        if (border[a] !== border[b]) continue;
        calc(a, b);
        if (dflag0.length < tcount[a]) dflag0 = new Uint8Array(2 * tcount[a]);
        if (dflag1.length < tcount[b]) dflag1 = new Uint8Array(2 * tcount[b]);
        if (flipped(a, b, dflag0) || flipped(b, a, dflag1)) continue;
        pos[3 * a] = P[0]; pos[3 * a + 1] = P[1]; pos[3 * a + 2] = P[2];
        for (let k = 0; k < 10; k++) Q[10 * a + k] += Q[10 * b + k];
        const ts = nref;
        retarget(a, a, dflag0);
        retarget(a, b, dflag1);
        const tc = nref - ts;
        if (tc <= tcount[a]) { refT.copyWithin(tstart[a], ts, ts + tc); refV.copyWithin(tstart[a], ts, ts + tc); nref = ts; }
        else tstart[a] = ts;
        tcount[a] = tc;
        break;
      }
      if (nt - deleted <= target) break;
    }
    onProgress?.(Math.min(1, (start - (nt - deleted)) / Math.max(1, start - target)));
  }
  // the result: live triangles, and the vertices they use
  const map = new Int32Array(nv).fill(-1), op = new Grow(Float64Array, 3 * Math.max(16, target)), oi = new Grow(Int32Array, 3 * Math.max(16, target));
  for (let t = 0; t < nt; t++) {
    if (del[t]) continue;
    const a = tv[3 * t], b = tv[3 * t + 1], c = tv[3 * t + 2];
    if (a === b || b === c || a === c) continue;
    for (const v of [a, b, c]) {
      if (map[v] < 0) { map[v] = op.n / 3; op.push3(pos[3 * v], pos[3 * v + 1], pos[3 * v + 2]); }
      oi.push(map[v]);
    }
  }
  return { pos: op.out(), idx: oi.out(), nv: op.n / 3, nt: oi.n / 3 };
}

/**
 * The mesh of a point cloud (see the top of this file). P: { xyz, nrm, n } (local metres); voxel:
 * grid step (m); maxTris: triangle budget. Returns { pos (Float32: x, y relative to origin, z),
 * idx (Uint32), nv, nt, origin: [ox, oy], step: voxel }.
 */
export function pointsMesh(P, { voxel, maxTris = 1e6, minPiece = null, onProgress } = {}) {
  const say = (f) => onProgress?.(f);
  const G = implicitGrid(P, voxel);
  say(0.3);
  let M = zeroLevel(G);
  say(0.45);
  M = dropSmallPieces(M, minPiece ?? Math.max(40, Math.round(M.nt * 0.0005)));
  // holes up to about 1.5 m across (a 5 m loop), or 24 voxels round at coarse voxels
  M = fillHoles(M, Math.max(24, 5 / voxel));
  say(0.5);
  if (M.nt > maxTris) M = simplifyMesh(M, maxTris, { onProgress: (f) => say(0.5 + 0.48 * f) });
  // grid units → local metres, relative to the middle
  const g0 = G.g0, nv = M.nv;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let v = 0; v < nv; v++) { const x = g0[0] + M.pos[3 * v] * voxel, y = g0[1] + M.pos[3 * v + 1] * voxel; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  const ox = Math.round((x0 + x1) / 2), oy = Math.round((y0 + y1) / 2);
  const pos = new Float32Array(3 * nv);
  for (let v = 0; v < nv; v++) {
    pos[3 * v] = g0[0] + M.pos[3 * v] * voxel - ox;
    pos[3 * v + 1] = g0[1] + M.pos[3 * v + 1] * voxel - oy;
    pos[3 * v + 2] = g0[2] + M.pos[3 * v + 2] * voxel;
  }
  say(1);
  return { pos, idx: Uint32Array.from(M.idx), nv, nt: M.nt, origin: [ox, oy], step: voxel, bounds: [x0, y0, x1, y1] };
}
