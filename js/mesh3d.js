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
 * The implicit surface on a voxel grid. P: { xyz, nrm (Int8 ×127), n, size (optional: the ground
 * each point's pixel covers, m) }; voxel: grid step (m). A point reaches `support` voxels, or, where
 * its pixel covered more ground than about two thirds of a voxel (a photo looking across the
 * surface), as far as that in proportion along the surface (a disc, support voxels thick), up to
 * maxReach: then only a share of those points is used, so the work stays about the same. Without
 * that the rows of points an
 * angled photo makes of far ground, close along a row but far apart between rows, each became a
 * thin tube of their own, and photos from all round an orbit a lattice of them.
 * Returns { blocks: { map (key → index), bx, by, bz, f (512 per block, NaN = not defined) }, g0 (grid origin), voxel }.
 */
export function implicitGrid(P, voxel, { support = 2, minWeight = null, maxReach = 6 } = {}) {
  const { xyz, nrm, n } = P, size = P.size || null, sk = 1.5 / voxel;
  const S2 = support * support;
  let R = support, R2 = S2, wk = 1;
  let x0 = Infinity, y0 = Infinity, z0 = Infinity;
  for (let i = 0; i < n; i++) { x0 = Math.min(x0, xyz[3 * i]); y0 = Math.min(y0, xyz[3 * i + 1]); z0 = Math.min(z0, xyz[3 * i + 2]); }
  const m0 = Math.ceil(size ? Math.max(support, maxReach) : support) + 2;
  const g0 = [(Math.floor(x0 / voxel) - m0) * voxel, (Math.floor(y0 / voxel) - m0) * voxel, (Math.floor(z0 / voxel) - m0) * voxel];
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
    if (size) {
      R = Math.min(maxReach, Math.max(support, size[i] * sk)); R2 = R * R;
      // (a share of support / R of these points, each counting R / support times: an even spread,
      // from a hash of the index)
      if (R > support && ((Math.imul(i, 2654435761) >>> 0) / 4294967296) * R >= support) continue;
      wk = R / support;
    }
    const disc = R > support;
    const ux = (xyz[3 * i] - g0[0]) / voxel, uy = (xyz[3 * i + 1] - g0[1]) / voxel, uz = (xyz[3 * i + 2] - g0[2]) / voxel;
    let nx = nrm[3 * i] / 127, ny = nrm[3 * i + 1] / 127, nz = nrm[3 * i + 2] / 127;
    if (disc) { const L = Math.hypot(nx, ny, nz) || 1; nx /= L; ny /= L; nz /= L; }
    const ia = Math.ceil(ux - R), ib = Math.floor(ux + R), ja = Math.ceil(uy - R), jb = Math.floor(uy + R), ka = Math.ceil(uz - R), kb = Math.floor(uz + R);
    for (let k = ka; k <= kb; k++) {
      const dz = k - uz;
      for (let j = ja; j <= jb; j++) {
        const dy = j - uy, dyz = dy * dy + dz * dz;
        if (dyz >= R2) continue;
        for (let ii = ia; ii <= ib; ii++) {
          const dx = ii - ux, d2 = dx * dx + dyz;
          if (d2 >= R2) continue;
          // (reaching further: along the surface only, a disc support voxels thick)
          const dn = dx * nx + dy * ny + dz * nz;
          let t;
          if (disc) { const dn2 = dn * dn; if (dn2 >= S2) continue; t = 1 - (d2 - dn2) / R2 - dn2 / S2; if (t <= 0) continue; } else t = 1 - d2 / R2;
          const X = ii >> 3, Y = j >> 3, Z = k >> 3, key = X + KEY * (Y + KEY * Z);
          if (key !== lastK) { lastK = key; lastB = block(X, Y, Z); }
          const w = wk * t * t, s = lastB * 512 + ((k & 7) * 8 + (j & 7)) * 8 + (ii & 7);
          sw[s] += w; sf[s] += w * dn;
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
 * Inside or outside, everywhere, coarsely: an indicator function (about 1 inside the solid, 0 in the
 * air) on a grid of cf voxels (a multiple of the block, as coarse as keeps it to maxNodes), from the
 * points' normals by solving a Poisson equation (as in Poisson surface reconstruction): the normals,
 * averaged at each grid node, are the indicator's gradient (pointing out of the solid), and the
 * indicator is the function whose Laplacian is their divergence. The air above is fixed at 0; the
 * other sides let the ground run on. Returns { i0, j0, k0, nx, ny, nz, cf, chi, iso } (iso: the mean
 * indicator at the points, where the surface is).
 */
export function coarseIndicator(G, P, { maxNodes = 6e5, iters = 300 } = {}) {
  const B = G.blocks, voxel = G.voxel, g0 = G.g0;
  let X0 = Infinity, Y0 = Infinity, Z0 = Infinity, X1 = -Infinity, Y1 = -Infinity, Z1 = -Infinity;
  for (let b = 0; b < B.n; b++) {
    X0 = Math.min(X0, B.bx[b]); X1 = Math.max(X1, B.bx[b]); Y0 = Math.min(Y0, B.by[b]); Y1 = Math.max(Y1, B.by[b]); Z0 = Math.min(Z0, B.bz[b]); Z1 = Math.max(Z1, B.bz[b]);
  }
  // nodes every cf voxels, two blocks past the blocks on every side
  let cf = BS, i0, j0, k0, nx, ny, nz;
  for (;;) {
    i0 = Math.floor(((X0 - 2) * BS) / cf); j0 = Math.floor(((Y0 - 2) * BS) / cf); k0 = Math.floor(((Z0 - 2) * BS) / cf);
    nx = Math.ceil(((X1 + 3) * BS) / cf) - i0 + 1; ny = Math.ceil(((Y1 + 3) * BS) / cf) - j0 + 1; nz = Math.ceil(((Z1 + 3) * BS) / cf) - k0 + 1;
    if (nx * ny * nz <= maxNodes) break;
    cf *= 2;
  }
  const N = nx * ny * nz, sxy = nx * ny;
  const Vx = new Float32Array(N), Vy = new Float32Array(N), Vz = new Float32Array(N), W = new Float32Array(N);
  const { xyz, nrm, n } = P;
  const node = (i, out) => {
    // fractional node coordinates of point i
    out[0] = (xyz[3 * i] - g0[0]) / voxel / cf - i0; out[1] = (xyz[3 * i + 1] - g0[1]) / voxel / cf - j0; out[2] = (xyz[3 * i + 2] - g0[2]) / voxel / cf - k0;
  };
  const u = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    node(i, u);
    const a = Math.floor(u[0]), b = Math.floor(u[1]), c = Math.floor(u[2]);
    if (a < 0 || b < 0 || c < 0 || a >= nx - 1 || b >= ny - 1 || c >= nz - 1) continue;
    const fx = u[0] - a, fy = u[1] - b, fz = u[2] - c, ex = nrm[3 * i] / 127, ey = nrm[3 * i + 1] / 127, ez = nrm[3 * i + 2] / 127;
    for (let q = 0; q < 8; q++) {
      const w = (q & 1 ? fx : 1 - fx) * (q & 2 ? fy : 1 - fy) * (q & 4 ? fz : 1 - fz), s = (c + (q >> 2)) * sxy + (b + ((q >> 1) & 1)) * nx + a + (q & 1);
      Vx[s] += w * ex; Vy[s] += w * ey; Vz[s] += w * ez; W[s] += w;
    }
  }
  // the mean normal at each node (nodes with few points count for less)
  const ws = [];
  for (let s = 0; s < N; s += 3) if (W[s] > 0) ws.push(W[s]);
  ws.sort((a, b) => a - b);
  const wref = 0.5 * (ws[ws.length >> 1] || 1);
  for (let s = 0; s < N; s++) { const d = Math.max(W[s], wref); Vx[s] /= d; Vy[s] /= d; Vz[s] /= d; }
  // A χ = div V, A the negative Laplacian: the neighbours in the grid, and the air (0) above the top
  const rhs = new Float64Array(N);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const s = k * sxy + j * nx + i;
    rhs[s] = 0.5 * ((i < nx - 1 ? Vx[s + 1] : 0) - (i > 0 ? Vx[s - 1] : 0) + (j < ny - 1 ? Vy[s + nx] : 0) - (j > 0 ? Vy[s - nx] : 0) + (k < nz - 1 ? Vz[s + sxy] : 0) - (k > 0 ? Vz[s - sxy] : 0));
  }
  const apply = (x, out) => {
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) {
      const r = k * sxy + j * nx;
      for (let i = 0; i < nx; i++) {
        const s = r + i;
        let d = 0, t = 0;
        if (i > 0) { d++; t += x[s - 1]; }
        if (i < nx - 1) { d++; t += x[s + 1]; }
        if (j > 0) { d++; t += x[s - nx]; }
        if (j < ny - 1) { d++; t += x[s + nx]; }
        if (k > 0) { d++; t += x[s - sxy]; }
        d++; if (k < nz - 1) t += x[s + sxy];
        out[s] = d * x[s] - t;
      }
    }
  };
  // a first guess down each column (the indicator rising through each surface), then conjugate gradients
  const chi = new Float64Array(N);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    let acc = 0;
    for (let k = nz - 1; k >= 0; k--) { const s = k * sxy + j * nx + i; acc += Vz[s]; chi[s] = acc; }
  }
  const r = new Float64Array(N), p = new Float64Array(N), Ap = new Float64Array(N);
  apply(chi, Ap);
  let rr = 0, bb = 0;
  for (let s = 0; s < N; s++) { r[s] = rhs[s] - Ap[s]; p[s] = r[s]; rr += r[s] * r[s]; bb += rhs[s] * rhs[s]; }
  for (let it = 0; it < iters && rr > 1e-10 * bb; it++) {
    apply(p, Ap);
    let pAp = 0;
    for (let s = 0; s < N; s++) pAp += p[s] * Ap[s];
    const a = rr / pAp;
    let rn = 0;
    for (let s = 0; s < N; s++) { chi[s] += a * p[s]; r[s] -= a * Ap[s]; rn += r[s] * r[s]; }
    const beta = rn / rr;
    rr = rn;
    for (let s = 0; s < N; s++) p[s] = r[s] + beta * p[s];
  }
  const C = { i0, j0, k0, nx, ny, nz, cf, chi: Float32Array.from(chi), iso: 0.5 };
  // where the surface is: the mean indicator at the points
  let sum = 0, m = 0;
  const step = Math.max(1, Math.floor(n / 50000)), at = coarseAt(C);
  for (let i = 0; i < n; i += step) { const v = at((xyz[3 * i] - g0[0]) / voxel, (xyz[3 * i + 1] - g0[1]) / voxel, (xyz[3 * i + 2] - g0[2]) / voxel); if (v === v) { sum += v; m++; } }
  C.iso = m && sum > 0 ? sum / m : 0.5;
  return C;
}

/** The coarse indicator at grid point (x, y, z) (grid units), by trilinear interpolation; 0 outside. */
function coarseAt(C) {
  const { i0, j0, k0, nx, ny, nz, cf, chi } = C, sxy = nx * ny;
  const node = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ? 0 : chi[k * sxy + j * nx + i]);
  return (x, y, z) => {
    const u = x / cf - i0, v = y / cf - j0, w = z / cf - k0, a = Math.floor(u), b = Math.floor(v), c = Math.floor(w), fx = u - a, fy = v - b, fz = w - c;
    if (a >= 0 && b >= 0 && c >= 0 && a < nx - 1 && b < ny - 1 && c < nz - 1) {
      const s = c * sxy + b * nx + a;
      return ((chi[s] * (1 - fx) + chi[s + 1] * fx) * (1 - fy) + (chi[s + nx] * (1 - fx) + chi[s + nx + 1] * fx) * fy) * (1 - fz)
        + ((chi[s + sxy] * (1 - fx) + chi[s + sxy + 1] * fx) * (1 - fy) + (chi[s + sxy + nx] * (1 - fx) + chi[s + sxy + nx + 1] * fx) * fy) * fz;
    }
    return ((node(a, b, c) * (1 - fx) + node(a + 1, b, c) * fx) * (1 - fy) + (node(a, b + 1, c) * (1 - fx) + node(a + 1, b + 1, c) * fx) * fy) * (1 - fz)
      + ((node(a, b, c + 1) * (1 - fx) + node(a + 1, b, c + 1) * fx) * (1 - fy) + (node(a, b + 1, c + 1) * (1 - fx) + node(a + 1, b + 1, c + 1) * fx) * fy) * fz;
  };
}

/**
 * The coarse indicator as a value like the fine one (voxels, positive in the air, negative inside):
 * g(x, y, z) in grid units.
 */
export function coarseValue(C) {
  const at = coarseAt(C), s = (0.5 * C.cf) / C.iso;
  return (x, y, z) => (C.iso - at(x, y, z)) * s;
}

/**
 * More blocks: those within reach blocks of the blocks there are where the coarse value g comes within
 * near of zero (all: every one within reach). Their grid points are undefined, for bridgeGaps to fill.
 * (A block lies inside one coarse cell, where g is trilinear: its range is that of its corners.)
 * Returns the number added.
 */
export function growBlocks(G, g, { reach = 2, all = false, near = 4 } = {}) {
  const B = G.blocks, KEY = G.KEY, seen = new NumMap(1 << 14), ax = [], ay = [], az = [];
  const crosses = (X, Y, Z) => {
    let lo = Infinity, hi = -Infinity;
    for (let c = 0; c < 8; c++) { const v = g((X + (c & 1)) * BS, (Y + ((c >> 1) & 1)) * BS, (Z + (c >> 2)) * BS); lo = Math.min(lo, v); hi = Math.max(hi, v); }
    return lo < near && hi > -near;
  };
  for (let b = 0; b < B.n; b++) {
    const X = B.bx[b], Y = B.by[b], Z = B.bz[b];
    for (let dz = -reach; dz <= reach; dz++) for (let dy = -reach; dy <= reach; dy++) for (let dx = -reach; dx <= reach; dx++) {
      const x = X + dx, y = Y + dy, z = Z + dz;
      if (x < 0 || y < 0 || z < 0) continue;
      const k = x + KEY * (y + KEY * z);
      if (B.map.get(k) >= 0 || seen.get(k) >= 0) continue;
      seen.set(k, 1);
      if (all || crosses(x, y, z)) { ax.push(x); ay.push(y); az.push(z); }
    }
  }
  const m = ax.length;
  if (!m) return 0;
  const f = new Float32Array((B.n + m) * 512);
  f.set(B.f);
  f.fill(NaN, B.n * 512);
  const cat = (a, extra) => { const o = new Int32Array(B.n + m); o.set(a); o.set(extra, B.n); return o; };
  B.bx = cat(B.bx, ax); B.by = cat(B.by, ay); B.bz = cat(B.bz, az);
  for (let i = 0; i < m; i++) B.map.set(ax[i] + KEY * (ay[i] + KEY * az[i]), B.n + i);
  B.f = f; B.n += m;
  return m;
}

/**
 * Fill the undefined grid points of the blocks (gaps in the points, such as a plain roof): with the
 * coarse value g, moved to agree with the defined points around (their difference from g, spread
 * smoothly into the gap: each undefined point becomes the mean of its neighbours). A gap closes with a
 * surface joining its edges and following the coarse surface between them, and the coarse surface
 * (smoother than the scene: it rounds corners) adds nothing beside the defined points. edge: past the
 * blocks the difference runs on ('free') or fades to nothing ('zero': the field then meets g there).
 * Returns the mask of the points that were defined.
 */
export function bridgeGaps(G, g, { iters = 12, omega = 1.6, edge = 'free' } = {}) {
  const B = G.blocks, f = B.f, nb = B.n, KEY = G.KEY, known = new Uint8Array(nb * 512), d = new Float32Array(nb * 512);
  const unk = new Grow(Int32Array, 1 << 16);
  for (let b = 0; b < nb; b++) {
    const X0 = B.bx[b] * BS, Y0 = B.by[b] * BS, Z0 = B.bz[b] * BS;
    for (let s = 0; s < 512; s++) {
      const q = b * 512 + s;
      if (f[q] === f[q]) { known[q] = 1; d[q] = f[q] - g(X0 + (s & 7), Y0 + ((s >> 3) & 7), Z0 + (s >> 6)); } else unk.push(q);
    }
  }
  const U = unk.out();
  if (!U.length) return known;
  // each block's six neighbours (−1: none)
  const nbr = new Int32Array(6 * nb);
  for (let b = 0; b < nb; b++) {
    const X = B.bx[b], Y = B.by[b], Z = B.bz[b];
    const look = (x, y, z) => (x < 0 || y < 0 || z < 0 ? -1 : B.map.get(x + KEY * (y + KEY * z)));
    nbr[6 * b] = look(X - 1, Y, Z); nbr[6 * b + 1] = look(X + 1, Y, Z); nbr[6 * b + 2] = look(X, Y - 1, Z);
    nbr[6 * b + 3] = look(X, Y + 1, Z); nbr[6 * b + 4] = look(X, Y, Z - 1); nbr[6 * b + 5] = look(X, Y, Z + 1);
  }
  // the six neighbours of grid point q (−1: past the blocks)
  const six = new Int32Array(6);
  const around = (q) => {
    const b = q >> 9, s = q & 511, i = s & 7, j = (s >> 3) & 7, k = s >> 6;
    let e;
    six[0] = i > 0 ? q - 1 : (e = nbr[6 * b]) >= 0 ? e * 512 + s + 7 : -1;
    six[1] = i < 7 ? q + 1 : (e = nbr[6 * b + 1]) >= 0 ? e * 512 + s - 7 : -1;
    six[2] = j > 0 ? q - 8 : (e = nbr[6 * b + 2]) >= 0 ? e * 512 + s + 56 : -1;
    six[3] = j < 7 ? q + 8 : (e = nbr[6 * b + 3]) >= 0 ? e * 512 + s - 56 : -1;
    six[4] = k > 0 ? q - 64 : (e = nbr[6 * b + 4]) >= 0 ? e * 512 + s + 448 : -1;
    six[5] = k < 7 ? q + 64 : (e = nbr[6 * b + 5]) >= 0 ? e * 512 + s - 448 : -1;
  };
  // a first value, outwards from the defined points, a step at a time: the mean of the neighbours a
  // step nearer them
  const when = new Uint8Array(nb * 512).fill(255); // steps from the defined points (255: not reached)
  let front = new Grow(Int32Array, 1 << 16), next = new Grow(Int32Array, 1 << 16);
  for (let q = 0; q < nb * 512; q++) if (known[q]) { when[q] = 0; front.push(q); }
  for (let step = 1; front.n && step < 255; step++) {
    next.n = 0;
    for (let u = 0; u < front.n; u++) {
      around(front.a[u]);
      for (let c = 0; c < 6; c++) { const r = six[c]; if (r >= 0 && when[r] === 255) { when[r] = step; next.push(r); } }
    }
    for (let u = 0; u < next.n; u++) {
      const q = next.a[u];
      around(q);
      let t = 0, m = 0;
      for (let c = 0; c < 6; c++) { const r = six[c]; if (r >= 0 && when[r] === step - 1) { t += d[r]; m++; } }
      d[q] = t / m;
    }
    [front, next] = [next, front];
  }
  // then smooth: each the mean of its neighbours (past the blocks: as itself, or 0)
  const zero = edge === 'zero';
  for (let it = 0; it < iters; it++) {
    for (let u = 0; u < U.length; u++) {
      const q = U[u];
      around(q);
      let t = 0, m = 0;
      for (let c = 0; c < 6; c++) { const r = six[c]; if (r >= 0) { t += d[r]; m++; } else if (zero) m++; }
      if (m) d[q] += omega * (t / m - d[q]);
    }
  }
  for (let u = 0; u < U.length; u++) {
    const q = U[u], b = q >> 9, s = q & 511;
    f[q] = g(B.bx[b] * BS + (s & 7), B.by[b] * BS + ((s >> 3) & 7), B.bz[b] * BS + (s >> 6)) + d[q];
  }
  return known;
}

/**
 * Triangles of the zero level by surface nets: a vertex in each cube the surface crosses (the mean of
 * where it crosses the cube's edges), and for each grid edge it crosses, a quad joining the four
 * cubes around that edge (split along its shorter diagonal). Faces turn outwards (towards f > 0).
 * Without g, only where the blocks define f. With g (a value everywhere: the coarse one), the blocks'
 * own points still decide where there is surface, but cubes at their edges take g beyond them; and
 * closed: the surface everywhere g crosses zero too (inside the coarse grid and at its sides), at the
 * blocks' detail, which closes it. Returns { pos (grid units, Float64), idx (Int32), nv, nt }.
 */
export function zeroLevel(G, { g = null, closed = false, C = null, known = null } = {}) {
  const { blocks: B, KEY } = G, f = B.f;
  const pos = new Grow(Float64Array, 1 << 18), idx = new Grow(Int32Array, 1 << 18), cubes = new NumMap(1 << 16), guess = known ? new Grow(Uint8Array, 1 << 16) : null;
  // global grid point (x, y, z) → index into f (−1 when its block doesn't exist)
  let lk = -1, lb = -1;
  const at = (x, y, z) => {
    const k = (x >> 3) + KEY * ((y >> 3) + KEY * (z >> 3));
    if (k !== lk) { lk = k; lb = B.map.get(k); }
    return lb < 0 ? -1 : lb * 512 + ((z & 7) * 8 + (y & 7)) * 8 + (x & 7);
  };
  const val = g ? (x, y, z) => { const s = at(x, y, z); return s < 0 ? g(x, y, z) : f[s]; } : (x, y, z) => { const s = at(x, y, z); return s < 0 ? NaN : f[s]; };
  const v8 = new Float64Array(8);
  // the vertex of the cube with lower corner (x, y, z), made when first needed (−1: no surface there)
  const cubeVert = (x, y, z) => {
    const key = x + 524288 * (y + 524288 * z);
    let v = cubes.get(key);
    if (v !== -1) return v;
    let neg = 0, seen = 0; // seen: corners defined by the points
    for (let c = 0; c < 8; c++) {
      const s = at(x + (c & 1), y + ((c >> 1) & 1), z + ((c >> 2) & 1));
      const w = s >= 0 ? f[s] : g ? g(x + (c & 1), y + ((c >> 1) & 1), z + ((c >> 2) & 1)) : NaN;
      if (w !== w) { cubes.set(key, -2); return -2; }
      v8[c] = w; if (w < 0) neg++;
      if (known && s >= 0 && known[s]) seen++;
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
    if (guess) guess.push(seen === 8 ? 0 : 1);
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
      const x = X0 + i, y = Y0 + j, z = Z0 + k, q0 = b * 512 + (k * 8 + j) * 8 + i;
      // the three grid edges from this point, in +x, +y, +z (not closed: to points in the blocks)
      for (let ax = 0; ax < 3; ax++) {
        const inside = ax === 0 ? i < 7 : ax === 1 ? j < 7 : k < 7;
        const fb = inside ? f[q0 + (ax === 0 ? 1 : ax === 1 ? 8 : 64)] : ax === 0 ? val(x + 1, y, z) : ax === 1 ? val(x, y + 1, z) : val(x, y, z + 1);
        if (fb !== fb || (fa < 0) === (fb < 0)) continue;
        if (g && !closed && !inside && (ax === 0 ? at(x + 1, y, z) : ax === 1 ? at(x, y + 1, z) : at(x, y, z + 1)) < 0) continue;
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
  if (closed && g && C) {
    // beyond the blocks: the edges from the points just outside them into them, and every coarse
    // cell where g changes sign (with the air around the coarse grid), at the same detail
    const edge = (x, y, z, fa) => {
      for (let ax = 0; ax < 3; ax++) {
        const fb = ax === 0 ? val(x + 1, y, z) : ax === 1 ? val(x, y + 1, z) : val(x, y, z + 1);
        if ((fa < 0) === (fb < 0)) continue;
        let q;
        if (ax === 0) q = [cubeVert(x, y, z), cubeVert(x, y - 1, z), cubeVert(x, y - 1, z - 1), cubeVert(x, y, z - 1)];
        else if (ax === 1) q = [cubeVert(x, y, z), cubeVert(x, y, z - 1), cubeVert(x - 1, y, z - 1), cubeVert(x - 1, y, z)];
        else q = [cubeVert(x, y, z), cubeVert(x - 1, y, z), cubeVert(x - 1, y - 1, z), cubeVert(x, y - 1, z)];
        if (fa < 0) quad(q[0], q[1], q[2], q[3]); else quad(q[0], q[3], q[2], q[1]);
      }
    };
    const done = new NumMap(1 << 12), has = (X, Y, Z) => B.map.get(X + KEY * (Y + KEY * Z)) >= 0;
    const outside = (X, Y, Z) => {
      const k = X + KEY * (Y + KEY * Z);
      if (has(X, Y, Z) || done.get(k) >= 0) return;
      done.set(k, 1);
      const x0 = X * BS, y0 = Y * BS, z0 = Z * BS;
      for (let k2 = 0; k2 < BS; k2++) for (let j = 0; j < BS; j++) for (let i = 0; i < BS; i++) edge(x0 + i, y0 + j, z0 + k2, val(x0 + i, y0 + j, z0 + k2));
    };
    // the blocks just below, behind and left of each block (their edges reach into it)
    for (let b = 0; b < B.n; b++) {
      const X = B.bx[b], Y = B.by[b], Z = B.bz[b];
      for (let dz = -1; dz <= 0; dz++) for (let dy = -1; dy <= 0; dy++) for (let dx = -1; dx <= 0; dx++) if (dx || dy || dz) outside(X + dx, Y + dy, Z + dz);
    }
    // coarse cells where g changes sign
    const { i0, j0, k0, nx, ny, nz, cf } = C, per = cf / BS;
    for (let k = -1; k < nz; k++) for (let j = -1; j < ny; j++) for (let i = -1; i < nx; i++) {
      let neg = 0;
      for (let c = 0; c < 8; c++) if (g((i0 + i + (c & 1)) * cf, (j0 + j + ((c >> 1) & 1)) * cf, (k0 + k + (c >> 2)) * cf) < 0) neg++;
      if (!neg || neg === 8) continue;
      for (let c = 0; c < per * per * per; c++) outside((i0 + i) * per + (c % per), (j0 + j) * per + (Math.floor(c / per) % per), (k0 + k) * per + Math.floor(c / (per * per)));
    }
  }
  return { pos: pos.out(), idx: idx.out(), nv: pos.n / 3, nt: idx.n / 3, guess: guess ? guess.out() : null };
}

/**
 * Keep the guessed surface (triangles with a corner in a cube not wholly defined by the points: made
 * by bridgeGaps) only where it fills a gap: each connected piece of it stays if at most maxOpen of its
 * border is open (the rest joins the surface from the points); a piece running off past the points
 * (the edge of the area, or a thin patch of points) goes. Pieces of the surface from the points under
 * minData triangles count as guessed. Returns the mesh, with trimmed: triangles dropped.
 */
export function trimGuesses(M, guess, { maxOpen = 0.1, minData = 40 } = {}) {
  const { idx, nv } = M, nt = idx.length / 3, tg = new Uint8Array(nt);
  let any = 0;
  for (let t = 0; t < nt; t++) if (guess[idx[3 * t]] || guess[idx[3 * t + 1]] || guess[idx[3 * t + 2]]) { tg[t] = 1; any++; }
  if (!any) return { ...M, trimmed: 0 };
  // the triangles at each vertex
  const start = new Int32Array(nv + 1), list = new Int32Array(3 * nt);
  for (let i = 0; i < 3 * nt; i++) start[idx[i] + 1]++;
  for (let v = 0; v < nv; v++) start[v + 1] += start[v];
  const fill = start.slice(0, nv);
  for (let i = 0; i < 3 * nt; i++) list[fill[idx[i]]++] = (i / 3) | 0;
  const par = new Int32Array(nt);
  for (let t = 0; t < nt; t++) par[t] = t;
  const find = (x) => { while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; } return x; };
  // other triangles on edge k of t: call each(u)
  const across = (t, k, each) => {
    const a = idx[3 * t + k], b = idx[3 * t + ((k + 1) % 3)];
    let other = 0;
    for (let p = start[a]; p < start[a + 1]; p++) {
      const u = list[p];
      if (u === t || (idx[3 * u] !== b && idx[3 * u + 1] !== b && idx[3 * u + 2] !== b)) continue;
      other++;
      each(u);
    }
    return other;
  };
  // small pieces of surface from the points: guessed too
  for (let t = 0; t < nt; t++) if (!tg[t]) for (let k = 0; k < 3; k++) across(t, k, (u) => { if (!tg[u]) { const r = find(t), q = find(u); if (r !== q) par[r] = q; } });
  const size = new Int32Array(nt);
  for (let t = 0; t < nt; t++) if (!tg[t]) size[find(t)]++;
  for (let t = 0; t < nt; t++) if (!tg[t] && size[find(t)] < minData) tg[t] = 1;
  for (let t = 0; t < nt; t++) par[t] = t;
  const open = new Int32Array(nt), joined = new Int32Array(nt);
  for (let t = 0; t < nt; t++) {
    if (!tg[t]) continue;
    for (let k = 0; k < 3; k++) {
      const other = across(t, k, (u) => { if (tg[u]) { const r = find(t), q = find(u); if (r !== q) par[r] = q; } else joined[t]++; });
      if (!other) open[t]++;
    }
  }
  const O = new Int32Array(nt), J = new Int32Array(nt);
  for (let t = 0; t < nt; t++) if (tg[t]) { const r = find(t); O[r] += open[t]; J[r] += joined[t]; }
  const oi = new Grow(Int32Array, idx.length);
  let trimmed = 0;
  for (let t = 0; t < nt; t++) {
    if (tg[t]) { const r = find(t); if (O[r] > maxOpen * (O[r] + J[r])) { trimmed++; continue; } }
    oi.push3(idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]);
  }
  return { pos: M.pos, idx: oi.out(), nv, nt: oi.n / 3, trimmed };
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
 * Make a closed, outward-facing mesh manifold: every edge in exactly two triangles, every vertex one
 * fan. Where pieces touch along an edge (the surface passing twice through a grid cell, or
 * simplification folding faces together), the triangles round the edge are paired so each pair holds
 * one wedge of solid, and each piece gets its own copy of the shared vertices, moved `nudge` (grid
 * units) into its own side so that files without vertex indices (STL) keep them apart. Triangle pairs
 * that lie on each other facing opposite ways (zero-volume fins) are removed first.
 */
export function makeManifold(M, { nudge = 0.03 } = {}) {
  const P = M.pos, nv = M.nv;
  let idx = M.idx, nt = M.nt;
  // 1. fins: the same three vertices twice, facing opposite ways
  {
    const seen = new Map(), drop = new Uint8Array(nt);
    for (let t = 0; t < nt; t++) {
      let a = idx[3 * t], b = idx[3 * t + 1], c = idx[3 * t + 2];
      if (a === b || b === c || a === c) { drop[t] = 1; continue; }
      // rotate so the smallest vertex is first; the facing is then whether b < c
      while (a > b || a > c) { const x = a; a = b; b = c; c = x; }
      const up = b < c, key = up ? `${a},${b},${c}` : `${a},${c},${b}`;
      const prev = seen.get(key);
      if (!prev) seen.set(key, { up, list: [t] });
      else if (prev.up !== up && prev.list.length) { drop[t] = 1; drop[prev.list.pop()] = 1; }
      else { prev.up = up; prev.list.push(t); }
    }
    let m = 0;
    const out = new Int32Array(3 * nt);
    for (let t = 0; t < nt; t++) if (!drop[t]) { out[3 * m] = idx[3 * t]; out[3 * m + 1] = idx[3 * t + 1]; out[3 * m + 2] = idx[3 * t + 2]; m++; }
    idx = out.subarray(0, 3 * m); nt = m;
  }
  // 2. the triangles of every edge: half-edges bucketed by their lower vertex
  const nh = 3 * nt, start = new Int32Array(nv + 1), lo = new Int32Array(nh), hi = new Int32Array(nh);
  for (let h = 0; h < nh; h++) {
    const a = idx[h], b = idx[h - (h % 3) + ((h % 3) + 1) % 3];
    lo[h] = Math.min(a, b); hi[h] = Math.max(a, b); start[lo[h] + 1]++;
  }
  for (let v = 0; v < nv; v++) start[v + 1] += start[v];
  const fill = start.slice(0, nv), byLo = new Int32Array(nh);
  for (let h = 0; h < nh; h++) byLo[fill[lo[h]]++] = h;
  // union-find over corners (corner h: the vertex idx[h] in triangle h/3); `base` holds the joins
  // through edges in two triangles, the crowded edges' pairings are added on a copy
  let up = new Int32Array(nh);
  for (let h = 0; h < nh; h++) up[h] = h;
  const find = (x) => { while (up[x] !== x) { up[x] = up[up[x]]; x = up[x]; } return x; };
  const join = (x, y) => { x = find(x); y = find(y); if (x !== y) up[x] = y; };
  const cornerOf = (t, v) => (idx[3 * t] === v ? 3 * t : idx[3 * t + 1] === v ? 3 * t + 1 : 3 * t + 2);
  const link = (t1, t2, a, b) => { join(cornerOf(t1, a), cornerOf(t2, a)); join(cornerOf(t1, b), cornerOf(t2, b)); };
  // the crowded edges: { a, b, F (triangles round the edge, in angle order), ways (pairings to try), way }
  const crowd = [];
  const hs = [];
  for (let a = 0; a < nv; a++) {
    for (let i = start[a]; i < start[a + 1]; i++) {
      const h = byLo[i];
      if (h < 0) continue;
      const b = hi[h];
      hs.length = 0;
      for (let j = i; j < start[a + 1]; j++) if (byLo[j] >= 0 && hi[byLo[j]] === b) { hs.push(byLo[j]); if (j > i) byLo[j] = -1; }
      if (hs.length === 2) { link((hs[0] / 3) | 0, (hs[1] / 3) | 0, a, b); continue; }
      if (hs.length < 2) continue;
      // round the edge a→b: each triangle's angle about it, and whether it runs a→b (s = 1) or b→a
      const ex = P[3 * b] - P[3 * a], ey = P[3 * b + 1] - P[3 * a + 1], ez = P[3 * b + 2] - P[3 * a + 2];
      const eL = Math.hypot(ex, ey, ez) || 1, e0 = ex / eL, e1 = ey / eL, e2 = ez / eL;
      // a frame (u, w) across the edge
      let ux = 0, uy = 0, uz = 0;
      if (Math.abs(e0) < 0.6) ux = 1; else uy = 1;
      const dd = ux * e0 + uy * e1 + uz * e2;
      ux -= dd * e0; uy -= dd * e1; uz -= dd * e2;
      const uL = Math.hypot(ux, uy, uz); ux /= uL; uy /= uL; uz /= uL;
      const wx = e1 * uz - e2 * uy, wy = e2 * ux - e0 * uz, wz = e0 * uy - e1 * ux;
      const F = hs.map((hh) => {
        const t = (hh / 3) | 0, s = idx[hh] === a ? 1 : 0;
        const c = idx[3 * t] !== a && idx[3 * t] !== b ? idx[3 * t] : idx[3 * t + 1] !== a && idx[3 * t + 1] !== b ? idx[3 * t + 1] : idx[3 * t + 2];
        const dx = P[3 * c] - P[3 * a], dy = P[3 * c + 1] - P[3 * a + 1], dz = P[3 * c + 2] - P[3 * a + 2];
        return { t, s, th: Math.atan2(dx * wx + dy * wy + dz * wz, dx * ux + dy * uy + dz * uz) };
      }).sort((p, q) => p.th - q.th);
      const k = F.length, ways = [];
      // the wedge from F[i] to F[i+1] (counter-clockwise about a→b) is solid when F[i] faces away from
      // it: a triangle running a→b faces counter-clockwise (its normal is e × d, d turned a quarter
      // turn on), so the solid is on its clockwise side. First choice: pairs that each hold a wedge
      // of solid; second: the other alternating pairs (pairs that each hold a wedge of air)
      if (k % 2 === 0) {
        for (const off of [0, 1]) {
          const W = [];
          for (let i = off; i < k + off; i += 2) { const p = i % k, q = (i + 1) % k; if (F[p].s === F[q].s) { W.length = 0; break; } W.push([F[p].t, F[q].t]); }
          if (W.length) ways.push({ W, solid: F[off].s === 0 });
        }
        ways.sort((x, y) => y.solid - x.solid);
      }
      // not alternating (folded geometry): each a→b with the next b→a round the edge, or the previous
      for (const dir of [1, -1]) {
        const used = new Uint8Array(k), W = [];
        for (let i = 0; i < k; i++) {
          if (used[i] || F[i].s !== 1) continue;
          for (let j = 1; j < k; j++) { const q = (((i + dir * j) % k) + k) % k; if (!used[q] && F[q].s !== 1) { used[i] = used[q] = 1; W.push([F[i].t, F[q].t]); break; } }
        }
        ways.push({ W });
      }
      crowd.push({ a, b, F, ways, way: 0 });
    }
  }
  const base = up.slice();
  // 3. one vertex per fan: corner groups beyond a vertex's first get new vertices. A fan can pass
  // through a crowded edge twice, and then a pairing keeps it whole: such an edge tries its next
  // pairing, and the fans are found again
  let outIdx, extra, split;
  for (let round = 0; ; round++) {
    up = base.slice();
    for (const c of crowd) for (const [t1, t2] of c.ways[c.way].W) link(t1, t2, c.a, c.b);
    const firstRoot = new Int32Array(nv).fill(-1), newOf = new Int32Array(nh).fill(-1);
    outIdx = new Uint32Array(nh); extra = []; split = new Uint8Array(nv);
    for (let h = 0; h < nh; h++) {
      const v = idx[h], r = find(h);
      if (firstRoot[v] < 0) firstRoot[v] = r;
      if (r === firstRoot[v]) { outIdx[h] = v; continue; }
      if (newOf[r] < 0) { newOf[r] = nv + extra.length; extra.push(v); split[v] = 1; }
      outIdx[h] = newOf[r];
    }
    if (round === 3) break;
    let again = 0;
    for (const c of crowd) {
      const seen = new Map();
      let over = false;
      for (const f of c.F) {
        const key = `${outIdx[cornerOf(f.t, c.a)]},${outIdx[cornerOf(f.t, c.b)]}`;
        const m = (seen.get(key) || 0) + 1;
        seen.set(key, m);
        if (m > 2) over = true;
      }
      if (over && c.way + 1 < c.ways.length) { c.way++; again++; }
    }
    if (!again) break;
  }
  const crowded = crowd.length;
  const nv2 = nv + extra.length, pos = new Float64Array(3 * nv2);
  pos.set(P.subarray(0, 3 * nv));
  for (let i = 0; i < extra.length; i++) { const v = extra[i]; pos[3 * (nv + i)] = P[3 * v]; pos[3 * (nv + i) + 1] = P[3 * v + 1]; pos[3 * (nv + i) + 2] = P[3 * v + 2]; }
  // move each copy of a split vertex a little towards its own fan
  if (extra.length && nudge > 0) {
    const sum = new Float64Array(3 * nv2), isSplit = (u) => (u < nv ? split[u] : 1);
    for (let h = 0; h < nh; h++) {
      const u = outIdx[h];
      if (!isSplit(u)) continue;
      const t = (h / 3) | 0;
      for (let j = 0; j < 3; j++) {
        const o = outIdx[3 * t + j];
        if (o === u) continue;
        sum[3 * u] += pos[3 * o] - pos[3 * u]; sum[3 * u + 1] += pos[3 * o + 1] - pos[3 * u + 1]; sum[3 * u + 2] += pos[3 * o + 2] - pos[3 * u + 2];
      }
    }
    for (let u = 0; u < nv2; u++) {
      if (!isSplit(u)) continue;
      const L = Math.hypot(sum[3 * u], sum[3 * u + 1], sum[3 * u + 2]);
      if (L > 0) for (let k = 0; k < 3; k++) pos[3 * u + k] += (nudge * sum[3 * u + k]) / L;
    }
  }
  return { pos, idx: outIdx, nv: nv2, nt, crowded, split: extra.length };
}

/**
 * The mesh of a point cloud (see the top of this file). P: { xyz, nrm, n } (local metres); voxel:
 * grid step (m); maxTris: triangle budget. bridge: close the gaps next to the points (bridgeGaps,
 * with the coarse indicator); closed: a closed solid (the surface everywhere the coarse indicator
 * says, and flat sides and base where the solid meets the edges of its grid). Returns { pos (Float32:
 * x, y relative to origin, z), idx (Uint32), nv, nt, origin: [ox, oy], step: voxel }.
 */
export function pointsMesh(P, { voxel, maxTris = 1e6, minPiece = null, bridge = true, closed = false, onProgress } = {}) {
  const say = (f) => onProgress?.(f);
  const G = implicitGrid(P, voxel);
  say(0.2);
  let C = null, g = null, known = null;
  if (bridge || closed) {
    C = coarseIndicator(G, P);
    g = coarseValue(C);
    say(0.3);
    growBlocks(G, g, { reach: 2, all: closed });
    known = bridgeGaps(G, g, { edge: closed ? 'zero' : 'free' });
  }
  say(0.38);
  let M = zeroLevel(G, { g, closed, C, known: closed ? null : known });
  if (M.guess) M = trimGuesses(M, M.guess, { minData: minPiece ?? Math.max(40, Math.round(M.nt * 0.0005)) });
  say(0.45);
  M = dropSmallPieces(M, minPiece ?? Math.max(40, Math.round(M.nt * 0.0005)));
  // what is still open: holes up to about 1.5 m across (a 5 m loop), or 24 voxels round
  if (!closed) M = fillHoles(M, Math.max(24, 5 / voxel));
  say(0.5);
  if (M.nt > maxTris) M = simplifyMesh(M, maxTris, { onProgress: (f) => say(0.5 + 0.48 * f) });
  // a solid for printing and CAD: every edge in two triangles
  if (closed) M = makeManifold(M);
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
