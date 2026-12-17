// Full 3D, step 3: the 3D mesh's texture, from the photos themselves. Each triangle takes its colour
// from the photo that sees it best (biggest and most head-on, and not hidden behind anything),
// neighbouring triangles keep to the same photo where that costs little (fewer seams), and each run
// of triangles on one photo becomes a piece of the texture: that part of the photo, copied into one
// image (the atlas) at a common scale chosen so that everything fits.

/**
 * Which photos see each triangle, and how well (for some of the photos; a worker does a share).
 * M: { pos (x, y relative to origin, z), idx, origin }; cams: [{ i (photo index), K, R, C }]
 * (full-size intrinsics). Each photo draws the mesh's depths at about raster pixels across; a
 * triangle counts as seen when it faces the photo, lies inside it and isn't behind what the photo
 * sees there. Its score is its size in the photo (full-size pixels²). Keeps the best k per triangle:
 * { cam (Int32, photo index or −1), score (Float32) }, k per triangle.
 */
export function faceViews(M, cams, { raster = 800, k = 4, tol = 0.01, minTol = 0.05 } = {}) {
  const { pos, idx } = M, [ox, oy] = M.origin, nv = pos.length / 3, nt = idx.length / 3;
  const cam = new Int32Array(nt * k).fill(-1), score = new Float32Array(nt * k);
  const U = new Float32Array(nv), V = new Float32Array(nv), Z = new Float32Array(nv);
  for (const c of cams) {
    const { K, R, C } = c, s = Math.min(1, raster / Math.max(K.w, K.h)), W = Math.ceil(K.w * s), H = Math.ceil(K.h * s);
    // vertices in the photo (full-size pixels) and their depths
    for (let v = 0; v < nv; v++) {
      const dx = pos[3 * v] + ox - C[0], dy = pos[3 * v + 1] + oy - C[1], dz = pos[3 * v + 2] - C[2];
      const z = R[6] * dx + R[7] * dy + R[8] * dz;
      Z[v] = z;
      if (z <= 1e-3) continue;
      const x = (R[0] * dx + R[1] * dy + R[2] * dz) / z, y = (R[3] * dx + R[4] * dy + R[5] * dz) / z, r2 = x * x + y * y;
      const rad = 1 + r2 * (K.k1 + r2 * (K.k2 + r2 * K.k3));
      U[v] = K.f * (x * rad + 2 * K.p1 * x * y + K.p2 * (r2 + 2 * x * x)) + K.cx;
      V[v] = K.f * (y * rad + K.p1 * (r2 + 2 * y * y) + 2 * K.p2 * x * y) + K.cy;
    }
    // the nearest depth at each raster pixel (every triangle marks at least the pixel of its middle)
    const zb = new Float32Array(W * H).fill(Infinity);
    for (let t = 0; t < nt; t++) {
      const a = idx[3 * t], b = idx[3 * t + 1], d = idx[3 * t + 2];
      if (Z[a] <= 1e-3 || Z[b] <= 1e-3 || Z[d] <= 1e-3) continue;
      const ax = (U[a] + 0.5) * s - 0.5, ay = (V[a] + 0.5) * s - 0.5, bx = (U[b] + 0.5) * s - 0.5, by = (V[b] + 0.5) * s - 0.5, cx = (U[d] + 0.5) * s - 0.5, cy = (V[d] + 0.5) * s - 0.5;
      const x0 = Math.max(0, Math.ceil(Math.min(ax, bx, cx))), x1 = Math.min(W - 1, Math.floor(Math.max(ax, bx, cx)));
      const y0 = Math.max(0, Math.ceil(Math.min(ay, by, cy))), y1 = Math.min(H - 1, Math.floor(Math.max(ay, by, cy)));
      const ia = 1 / Z[a], ib = 1 / Z[b], ic = 1 / Z[d];
      const mx = Math.round((ax + bx + cx) / 3), my = Math.round((ay + by + cy) / 3);
      if (mx >= 0 && my >= 0 && mx < W && my < H) { const zm = 3 / (ia + ib + ic); if (zm < zb[my * W + mx]) zb[my * W + mx] = zm; }
      if (x0 > x1 || y0 > y1) continue;
      const den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
      if (Math.abs(den) < 1e-12) continue;
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const l1 = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / den, l2 = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / den, l3 = 1 - l1 - l2;
        if (l1 < -1e-6 || l2 < -1e-6 || l3 < -1e-6) continue;
        const z = 1 / (l1 * ia + l2 * ib + l3 * ic), q = y * W + x;
        if (z < zb[q]) zb[q] = z;
      }
    }
    // each triangle: facing the photo, inside it, and as near as the depths there
    const mg = 2;
    for (let t = 0; t < nt; t++) {
      const a = idx[3 * t], b = idx[3 * t + 1], d = idx[3 * t + 2];
      if (Z[a] <= 1e-3 || Z[b] <= 1e-3 || Z[d] <= 1e-3) continue;
      if (U[a] < mg || V[a] < mg || U[b] < mg || V[b] < mg || U[d] < mg || V[d] < mg) continue;
      if (U[a] > K.w - 1 - mg || U[b] > K.w - 1 - mg || U[d] > K.w - 1 - mg || V[a] > K.h - 1 - mg || V[b] > K.h - 1 - mg || V[d] > K.h - 1 - mg) continue;
      // facing: anticlockwise in the picture is the front (y down: the signed area is negative)
      const area = ((U[b] - U[a]) * (V[d] - V[a]) - (U[d] - U[a]) * (V[b] - V[a])) / 2;
      if (area >= 0) continue;
      const zc = 3 / (1 / Z[a] + 1 / Z[b] + 1 / Z[d]), tl = Math.max(minTol, tol * zc);
      // the middle, and points part way to each corner
      let seen = 0;
      for (let q = 0; q < 4; q++) {
        const wa = q === 0 ? 1 / 3 : q === 1 ? 0.7 : 0.15, wb = q === 0 ? 1 / 3 : q === 2 ? 0.7 : 0.15, wd = 1 - wa - wb;
        const x = Math.round((wa * U[a] + wb * U[b] + wd * U[d] + 0.5) * s - 0.5), y = Math.round((wa * V[a] + wb * V[b] + wd * V[d] + 0.5) * s - 0.5);
        if (x < 0 || y < 0 || x >= W || y >= H) continue;
        const z = 1 / (wa / Z[a] + wb / Z[b] + wd / Z[d]);
        if (z <= zb[y * W + x] + tl) seen++;
      }
      if (seen < 3) continue;
      // keep the best k
      const sc = -area, o = t * k;
      if (sc <= score[o + k - 1] && cam[o + k - 1] >= 0) continue;
      let j = k - 1;
      while (j > 0 && (cam[o + j - 1] < 0 || score[o + j - 1] < sc)) { cam[o + j] = cam[o + j - 1]; score[o + j] = score[o + j - 1]; j--; }
      cam[o + j] = c.i; score[o + j] = sc;
    }
  }
  return { cam, score, k };
}

/** Merge faceViews results (from several workers) into the best k per triangle. */
export function mergeViews(parts, nt) {
  const k = parts[0].k, cam = new Int32Array(nt * k).fill(-1), score = new Float32Array(nt * k);
  const bc = [], bs = [];
  for (let t = 0; t < nt; t++) {
    bc.length = 0; bs.length = 0;
    for (const P of parts) for (let j = 0; j < k; j++) { const c = P.cam[t * k + j]; if (c >= 0) { bc.push(c); bs.push(P.score[t * k + j]); } }
    const ord = bs.map((_, i) => i).sort((x, y) => bs[y] - bs[x]).slice(0, k);
    ord.forEach((i, j) => { cam[t * k + j] = bc[i]; score[t * k + j] = bs[i]; });
  }
  return { cam, score, k };
}

/** Triangles sharing an edge: Int32Array(3·nt), the neighbour across edge j (corner j to j+1), −1 at borders. */
export function faceNeighbours(idx) {
  const nt = idx.length / 3, keys = new Float64Array(3 * nt), ord = new Int32Array(3 * nt);
  for (let t = 0; t < nt; t++) for (let j = 0; j < 3; j++) {
    const a = idx[3 * t + j], b = idx[3 * t + ((j + 1) % 3)];
    keys[3 * t + j] = Math.min(a, b) * 4294967296 + Math.max(a, b);
    ord[3 * t + j] = 3 * t + j;
  }
  ord.sort((p, q) => keys[p] - keys[q]);
  const nb = new Int32Array(3 * nt).fill(-1);
  for (let i = 0; i + 1 < ord.length; i++) {
    const p = ord[i], q = ord[i + 1];
    if (keys[p] !== keys[q] || (i + 2 < ord.length && keys[ord[i + 2]] === keys[p])) continue; // only edges of exactly two
    if (i > 0 && keys[ord[i - 1]] === keys[p]) continue;
    nb[p] = (q / 3) | 0; nb[q] = (p / 3) | 0;
  }
  return nb;
}

/**
 * The photo for each triangle: its best view, except that a triangle takes a neighbour's photo when
 * that photo sees it nearly as well (a few rounds; fewer, bigger pieces and so fewer seams).
 * Returns Int32Array labels (photo index, −1 = no photo sees it).
 */
export function chooseLabels(V, nb, nt, { lambda = 0.35, rounds = 6 } = {}) {
  const { cam, score, k } = V, lab = new Int32Array(nt);
  for (let t = 0; t < nt; t++) lab[t] = cam[t * k];
  for (let r = 0; r < rounds; r++) {
    let changed = 0;
    for (let t = 0; t < nt; t++) {
      if (cam[t * k] < 0) continue;
      const top = score[t * k];
      let best = lab[t], bestE = Infinity;
      for (let j = 0; j < k; j++) {
        const c = cam[t * k + j];
        if (c < 0) break;
        let e = 1 - score[t * k + j] / top;
        for (let q = 0; q < 3; q++) { const u = nb[3 * t + q]; if (u >= 0 && lab[u] !== c) e += lambda; }
        if (e < bestE - 1e-9) { bestE = e; best = c; }
      }
      if (best !== lab[t]) { lab[t] = best; changed++; }
    }
    if (!changed) break;
  }
  return lab;
}

/**
 * The texture atlas: pieces (runs of neighbouring triangles on one photo), each that part of its
 * photo, packed into one image of width side and at most side tall, all at one scale (at most the
 * photos' own detail). M: the mesh; labels: per triangle; cams: per photo index { K, R, C }.
 * Returns { pos, idx, uv (atlas, 0..1 from the top left), nv, nt, origin, W, H, scale, draws:
 * Map(photo index → [{ sx, sy, sw, sh, dx, dy, dw, dh }] (drawImage arguments)), grey: [x, y, w, h]
 * (the patch for triangles no photo sees), labels (each output triangle's photo) }.
 */
export function atlasPlan(M, labels, nb, cams, { side = 4096, pad = 2 } = {}) {
  const { pos, idx } = M, [ox, oy] = M.origin, nt = idx.length / 3;
  // pieces: flood fill over neighbours with the same photo
  const piece = new Int32Array(nt).fill(-1), stack = new Int32Array(nt), pieces = [];
  for (let t0 = 0; t0 < nt; t0++) {
    if (piece[t0] >= 0) continue;
    const L = labels[t0], id = pieces.length, list = [];
    let top = 0; stack[top++] = t0; piece[t0] = id;
    while (top) {
      const t = stack[--top]; list.push(t);
      for (let q = 0; q < 3; q++) { const u = nb[3 * t + q]; if (u >= 0 && piece[u] < 0 && labels[u] === L) { piece[u] = id; stack[top++] = u; } }
    }
    pieces.push({ L, tris: list });
  }
  // each piece's corners in its photo (full-size pixels) and its box there
  const proj = (c, v, out) => {
    const { K, R, C } = cams[c];
    const dx = pos[3 * v] + ox - C[0], dy = pos[3 * v + 1] + oy - C[1], dz = pos[3 * v + 2] - C[2];
    const z = Math.max(1e-6, R[6] * dx + R[7] * dy + R[8] * dz);
    const x = (R[0] * dx + R[1] * dy + R[2] * dz) / z, y = (R[3] * dx + R[4] * dy + R[5] * dz) / z, r2 = x * x + y * y;
    const rad = 1 + r2 * (K.k1 + r2 * (K.k2 + r2 * K.k3));
    out[0] = K.f * (x * rad + 2 * K.p1 * x * y + K.p2 * (r2 + 2 * x * x)) + K.cx;
    out[1] = K.f * (y * rad + K.p1 * (r2 + 2 * y * y) + 2 * K.p2 * x * y) + K.cy;
  };
  const pr = [0, 0];
  let maxSide = 1;
  for (const P of pieces) {
    if (P.L < 0) continue;
    const verts = new Map();
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const t of P.tris) for (let j = 0; j < 3; j++) {
      const v = idx[3 * t + j];
      if (verts.has(v)) continue;
      proj(P.L, v, pr);
      verts.set(v, [pr[0], pr[1]]);
      x0 = Math.min(x0, pr[0]); y0 = Math.min(y0, pr[1]); x1 = Math.max(x1, pr[0]); y1 = Math.max(y1, pr[1]);
    }
    Object.assign(P, { verts, x0, y0, bw: x1 - x0, bh: y1 - y0 });
    maxSide = Math.max(maxSide, P.bw, P.bh);
  }
  const live = pieces.filter((P) => P.L >= 0).sort((a, b) => b.bh - a.bh);
  // shelf packing at scale s: positions, and the height used (Infinity if a piece is too wide)
  const pack = (s) => {
    let x = 0, y = 0, shelf = 0;
    for (const P of live) {
      const w = Math.ceil(P.bw * s) + 2 * pad + 1, h = Math.ceil(P.bh * s) + 2 * pad + 1;
      if (w > side) return Infinity;
      if (x + w > side) { y += shelf; x = 0; shelf = 0; }
      P.dx = x; P.dy = y; P.dw = w; P.dh = h;
      x += w; shelf = Math.max(shelf, h);
    }
    return y + shelf + 8; // (and the grey patch)
  };
  let lo = 0, hi = 1;
  if (pack(1) <= side) lo = 1;
  else {
    for (let i = 0; i < 30; i++) { const m = (lo + hi) / 2; if (pack(m) <= side) lo = m; else hi = m; }
  }
  const scale = lo || 1e-3, H = Math.min(side, Math.max(8, Math.ceil(pack(scale))));
  // the mesh again, a copy of each vertex per piece, with its place in the atlas
  const W = side, opos = new Float32Array(3 * idx.length), ouv = new Float32Array(2 * idx.length), oidx = new Uint32Array(idx.length);
  const grey = [0, H - 6, 6, 6], tlab = new Int32Array(nt);
  let nv = 0, ti = 0;
  const draws = new Map();
  for (const P of pieces) {
    const remap = new Map();
    let su = 0, sv = 0;
    if (P.L >= 0) {
      const sx = P.x0 + 0.5 - pad / scale, sy = P.y0 + 0.5 - pad / scale;
      if (!draws.has(P.L)) draws.set(P.L, []);
      draws.get(P.L).push({ sx, sy, sw: P.dw / scale, sh: P.dh / scale, dx: P.dx, dy: P.dy, dw: P.dw, dh: P.dh });
      su = sx; sv = sy;
    }
    for (const t of P.tris) {
      tlab[ti / 3] = P.L;
      for (let j = 0; j < 3; j++) {
        const v = idx[3 * t + j];
        let o = remap.get(v);
        if (o === undefined) {
          o = nv++; remap.set(v, o);
          opos[3 * o] = pos[3 * v]; opos[3 * o + 1] = pos[3 * v + 1]; opos[3 * o + 2] = pos[3 * v + 2];
          if (P.L >= 0) {
            const [u, w] = P.verts.get(v);
            ouv[2 * o] = (P.dx + (u + 0.5 - su) * scale) / W; ouv[2 * o + 1] = (P.dy + (w + 0.5 - sv) * scale) / H;
          } else { ouv[2 * o] = (grey[0] + 3) / W; ouv[2 * o + 1] = (grey[1] + 3) / H; }
        }
        oidx[ti++] = o;
      }
    }
  }
  return { pos: opos.slice(0, 3 * nv), idx: oidx, uv: ouv.slice(0, 2 * nv), nv, nt, origin: M.origin, W, H, scale, draws, grey, labels: tlab, pieces: pieces.length };
}
