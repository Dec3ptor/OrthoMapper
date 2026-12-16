// Full 3D on a synthetic scene (tests/scene3d.js: a 10 × 8 × 6 m box on textured ground, seen by
// cameras on an orbit): depth maps, fusion, the mesh and its walls, simplifying, and the texture atlas.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { orbit, tiePoints, sceneDistance, BOX } from './scene3d.js';
import { planViews, depthMap, fuseMaps, despeckle } from '../js/mvs.js';
import { pointsMesh, simplifyMesh, makeManifold } from '../js/mesh3d.js';
import { faceViews, mergeViews, faceNeighbours, chooseLabels, atlasPlan } from '../js/texture3d.js';

// small pictures, so the whole file runs in seconds
const cams = orbit({ n: 16, w: 240, h: 180, f: 200 });
const plan = planViews(cams, tiePoints(2000), 2000, { maxN: 4 });
const maps = [];
for (let i = 0; i < cams.length; i++) {
  const c = cams[i], P = plan[i], v = (j) => ({ K: cams[j].K, R: cams[j].R, C: cams[j].C, img: cams[j].img, w: cams[j].w, h: cams[j].h });
  const r = await depthMap({ ref: v(i), nbs: P.nb.map(v), ...P });
  maps.push({ K: c.K, R: c.R, C: c.C, w: r.w, h: r.h, depth: r.depth, nb: P.nb });
}
const cloud = fuseMaps(maps, { minViews: 2 });
const WALLS = 2 * (BOX.x1 - BOX.x0 + BOX.y1 - BOX.y0) * BOX.top;

function areas(M) {
  let all = 0, walls = 0;
  const p = M.pos;
  for (let t = 0; t < M.nt; t++) {
    const a = 3 * M.idx[3 * t], b = 3 * M.idx[3 * t + 1], c = 3 * M.idx[3 * t + 2];
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2], vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, L = Math.hypot(nx, ny, nz);
    all += L / 2;
    if (Math.abs(nz) < 0.3 * L) walls += L / 2;
  }
  return { all, walls };
}
const offSurface = (M, tol) => {
  let far = 0;
  for (let v = 0; v < M.nv; v++) if (sceneDistance(M.pos[3 * v] + M.origin[0], M.pos[3 * v + 1] + M.origin[1], M.pos[3 * v + 2]) > tol) far++;
  return far / M.nv;
};

test('neighbours: each photo pairs with photos beside it on the orbit, and has a depth range', () => {
  for (let i = 0; i < cams.length; i++) {
    const P = plan[i];
    assert.ok(P.nb.length >= 2, `photo ${i}: ${P.nb.length} neighbours`);
    for (const j of P.nb) { const d = Math.min(Math.abs(i - j), cams.length - Math.abs(i - j)); assert.ok(d <= 3, `photo ${i} paired with ${j}`); }
    assert.ok(P.dmin > 5 && P.dmax < 80 && P.dmin < P.dmed && P.dmed < P.dmax, JSON.stringify(P));
  }
});

test('depth maps: most of each picture, within a fraction of a percent', () => {
  for (let i = 0; i < cams.length; i += 3) {
    const c = cams[i], M = maps[i];
    let gt = 0, n = 0, bad = 0;
    const e = [];
    for (let p = 0; p < M.w * M.h; p++) {
      if (c.depth[p] > 0) gt++;
      if (!(M.depth[p] > 0)) continue;
      n++;
      const re = Math.abs(M.depth[p] - c.depth[p]) / c.depth[p];
      e.push(re);
      if (re > 0.03) bad++;
    }
    e.sort((a, b) => a - b);
    assert.ok(n > 0.7 * gt, `photo ${i}: ${n} of ${gt} pixels`);
    assert.ok(e[e.length >> 1] < 0.005, `photo ${i}: median error ${e[e.length >> 1]}`);
    assert.ok(bad < 0.03 * n, `photo ${i}: ${bad} of ${n} off by more than 3%`);
  }
});

test('despeckle drops small islands and keeps large patches', () => {
  const w = 40, h = 30, d = new Float32Array(w * h);
  for (let y = 5; y < 25; y++) for (let x = 5; x < 30; x++) d[y * w + x] = 10 + 0.01 * x;
  d[2 * w + 35] = 50; d[2 * w + 36] = 50; // an island of two
  d[10 * w + 10] = 30; // a jump inside the patch: on its own
  despeckle(d, w, h, 5);
  assert.equal(d[2 * w + 35], 0);
  assert.equal(d[10 * w + 10], 0);
  assert.ok(d[20 * w + 20] > 0);
});

test('fusion: the points lie on the scene, the walls among them', () => {
  assert.ok(cloud.n > 50000, `${cloud.n} points`);
  let near = 0, wall = 0;
  for (let i = 0; i < cloud.n; i++) {
    if (sceneDistance(cloud.xyz[3 * i], cloud.xyz[3 * i + 1], cloud.xyz[3 * i + 2]) < 0.15) near++;
    if (Math.abs(cloud.nrm[3 * i + 2]) < 40) wall++;
  }
  assert.ok(near > 0.97 * cloud.n, `${near} of ${cloud.n} within 15 cm`);
  assert.ok(wall > 0.02 * cloud.n, `${wall} wall-facing points`);
  assert.ok(cloud.spacing > 0.02 && cloud.spacing < 0.3, `spacing ${cloud.spacing}`);
  for (let i = 0; i < cloud.n; i += 97) assert.ok(cloud.views[i] >= 2);
});

test('mesh: on the scene, with its walls, nearly every edge shared by at most two triangles', () => {
  const M = pointsMesh(cloud, { voxel: 0.25, maxTris: 1e6 });
  assert.ok(offSurface(M, 0.15) < 0.01, `off the surface: ${offSurface(M, 0.15)}`);
  const { walls } = areas(M);
  assert.ok(walls > 0.75 * WALLS && walls < 1.15 * WALLS, `walls ${walls.toFixed(0)} m² of ${WALLS}`);
  const uses = new Map();
  for (let t = 0; t < M.nt; t++) for (let k = 0; k < 3; k++) {
    const a = M.idx[3 * t + k], b = M.idx[3 * t + ((k + 1) % 3)], key = Math.min(a, b) * 4194304 + Math.max(a, b);
    uses.set(key, (uses.get(key) || 0) + 1);
  }
  // (surface nets join four triangles at an edge where a voxel face is a saddle: rare)
  let over = 0;
  for (const u of uses.values()) if (u > 2) over++;
  assert.ok(over < 0.002 * uses.size, `${over} of ${uses.size} edges in more than two triangles`);
  for (let t = 0; t < M.nt; t++) { const a = M.idx[3 * t], b = M.idx[3 * t + 1], c = M.idx[3 * t + 2]; assert.ok(a !== b && b !== c && a !== c); }
});

test('simplified mesh keeps to the budget, the surface and the walls', () => {
  const M = pointsMesh(cloud, { voxel: 0.25, maxTris: 15000, bridge: false });
  assert.ok(M.nt <= 15000 && M.nt > 10000, `${M.nt} triangles`);
  assert.ok(offSurface(M, 0.2) < 0.01, `off the surface: ${offSurface(M, 0.2)}`);
  const { walls } = areas(M);
  assert.ok(walls > 0.7 * WALLS, `walls ${walls.toFixed(0)} m² of ${WALLS}`);
  // simplifying a flat grid: two triangles' worth of corners stay
  const n = 20, pos = new Float32Array(3 * (n + 1) ** 2), idx = [];
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) pos.set([i, j, 0], 3 * (j * (n + 1) + i));
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const a = j * (n + 1) + i; idx.push(a, a + 1, a + n + 2, a, a + n + 2, a + n + 1); }
  const S = simplifyMesh({ pos, idx: Uint32Array.from(idx), nv: (n + 1) ** 2, nt: 2 * n * n }, 50);
  assert.ok(S.nt <= 50, `flat grid: ${S.nt} triangles`);
  for (let v = 0; v < S.nv; v++) assert.equal(S.pos[3 * v + 2], 0);
});

test('texture: each triangle gets a photo that sees it, and the atlas shows that photo', () => {
  const M = pointsMesh(cloud, { voxel: 0.25, maxTris: 40000, bridge: false });
  const cs = cams.map((c, i) => ({ i, K: c.K, R: c.R, C: c.C }));
  const V = mergeViews([faceViews(M, cs.slice(0, 8), { raster: 240 }), faceViews(M, cs.slice(8), { raster: 240 })], M.nt);
  const nb = faceNeighbours(M.idx), labels = chooseLabels(V, nb, M.nt);
  let none = 0;
  for (let t = 0; t < M.nt; t++) if (labels[t] < 0) none++;
  assert.ok(none < 0.02 * M.nt, `${none} triangles unseen`);
  const A = atlasPlan(M, labels, nb, cs, { side: 1024 });
  assert.ok(A.W <= 1024 && A.H <= 1024 && A.nt === M.nt);
  for (let i = 0; i < 2 * A.nv; i++) assert.ok(A.uv[i] >= 0 && A.uv[i] <= 1);
  // paint the atlas as the app does (each piece copied from its photo), then compare triangle middles
  const W = A.W, H = A.H, img = new Float32Array(W * H).fill(128);
  for (const [c, list] of A.draws) {
    const im = cams[c];
    for (const d of list) for (let y = d.dy; y < d.dy + d.dh; y++) for (let x = d.dx; x < d.dx + d.dw; x++) {
      const u = d.sx + ((x + 0.5 - d.dx) * d.sw) / d.dw - 0.5, v = d.sy + ((y + 0.5 - d.dy) * d.sh) / d.dh - 0.5;
      const iu = Math.max(0, Math.min(im.w - 2, Math.floor(u))), iv = Math.max(0, Math.min(im.h - 2, Math.floor(v)));
      const fx = Math.max(0, Math.min(1, u - iu)), fy = Math.max(0, Math.min(1, v - iv)), q = iv * im.w + iu;
      img[y * W + x] = (im.img[q] * (1 - fx) + im.img[q + 1] * fx) * (1 - fy) + (im.img[q + im.w] * (1 - fx) + im.img[q + im.w + 1] * fx) * fy;
    }
  }
  let err = 0, n = 0;
  for (let t = 0; t < A.nt; t += 5) {
    const L = A.labels[t];
    if (L < 0) continue;
    const [a, b, c] = [A.idx[3 * t], A.idx[3 * t + 1], A.idx[3 * t + 2]];
    const u = ((A.uv[2 * a] + A.uv[2 * b] + A.uv[2 * c]) / 3) * W - 0.5, v = ((A.uv[2 * a + 1] + A.uv[2 * b + 1] + A.uv[2 * c + 1]) / 3) * H - 0.5;
    const X = [0, 1, 2].map((k) => (A.pos[3 * a + k] + A.pos[3 * b + k] + A.pos[3 * c + k]) / 3 + (k < 2 ? A.origin[k] : 0));
    const im = cams[L], R = im.R, dx = X[0] - im.C[0], dy = X[1] - im.C[1], dz = X[2] - im.C[2], zc = R[6] * dx + R[7] * dy + R[8] * dz;
    const pu = (im.K.f * (R[0] * dx + R[1] * dy + R[2] * dz)) / zc + im.K.cx, pv = (im.K.f * (R[3] * dx + R[4] * dy + R[5] * dz)) / zc + im.K.cy;
    err += Math.abs(im.img[Math.round(pv) * im.w + Math.round(pu)] - img[Math.round(v) * W + Math.round(u)]);
    n++;
  }
  assert.ok(n > 1000 && err / n < 15, `mean difference ${(err / n).toFixed(1)} grey levels over ${n}`);
});

test('small holes are closed, facing as the triangles around them, and the outline is left open', async () => {
  const { fillHoles } = await import('../js/mesh3d.js');
  // a 12 × 12 grid of squares with a 2 × 2 hole in the middle
  const n = 12, pos = [], idx = [];
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) pos.push(i, j, 0);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    if (i >= 5 && i < 7 && j >= 5 && j < 7) continue;
    const a = j * (n + 1) + i;
    idx.push(a, a + 1, a + n + 2, a, a + n + 2, a + n + 1);
  }
  const M = { pos: Float64Array.from(pos), idx: Int32Array.from(idx) };
  const F = fillHoles(M, 20);
  assert.equal(F.filled, 1);
  assert.equal(F.nt, idx.length / 3 + 8);
  for (let t = idx.length / 3; t < F.nt; t++) {
    const [a, b, c] = [F.idx[3 * t], F.idx[3 * t + 1], F.idx[3 * t + 2]];
    const nz = (F.pos[3 * b] - F.pos[3 * a]) * (F.pos[3 * c + 1] - F.pos[3 * a + 1]) - (F.pos[3 * b + 1] - F.pos[3 * a + 1]) * (F.pos[3 * c] - F.pos[3 * a]);
    assert.ok(nz > 0, 'fill faces up like the grid');
  }
  assert.equal(fillHoles(M, 7).filled, 0); // longer than allowed: left open
});

test('a gap in the points (a plain roof) is bridged at the roof, and nothing is guessed past the points', () => {
  // no points on the middle 6 × 6 m of the roof
  const keep = [];
  for (let i = 0; i < cloud.n; i++) if (!(Math.abs(cloud.xyz[3 * i]) < 3 && Math.abs(cloud.xyz[3 * i + 1]) < 3 && cloud.xyz[3 * i + 2] > BOX.top - 1)) keep.push(i);
  const xyz = new Float32Array(3 * keep.length), nrm = new Int8Array(3 * keep.length);
  keep.forEach((i, j) => { xyz.set(cloud.xyz.subarray(3 * i, 3 * i + 3), 3 * j); nrm.set(cloud.nrm.subarray(3 * i, 3 * i + 3), 3 * j); });
  const P = { xyz, nrm, n: keep.length };
  const inHole = (M) => {
    let n = 0, off = 0;
    for (let v = 0; v < M.nv; v++) {
      const x = M.pos[3 * v] + M.origin[0], y = M.pos[3 * v + 1] + M.origin[1], z = M.pos[3 * v + 2];
      if (Math.abs(x) < 2.5 && Math.abs(y) < 2.5 && z > 1) { n++; if (Math.abs(z - BOX.top) > 0.3) off++; }
    }
    return { n, off };
  };
  const open = pointsMesh(P, { voxel: 0.25, maxTris: 1e6, bridge: false });
  assert.equal(inHole(open).n, 0, 'without bridging the hole stays');
  const M = pointsMesh(P, { voxel: 0.25, maxTris: 1e6 });
  const h = inHole(M);
  assert.ok(h.n > 150, `${h.n} vertices across the hole`);
  assert.ok(h.off <= 0.02 * h.n, `${h.off} of them off the roof`);
  assert.ok(offSurface(M, 0.2) < 0.01, `off the surface: ${offSurface(M, 0.2)}`);
  // no more than the points cover (the thin edge of the area is not filled in)
  let r = 0, r0 = 0;
  for (let v = 0; v < M.nv; v++) r = Math.max(r, Math.hypot(M.pos[3 * v] + M.origin[0], M.pos[3 * v + 1] + M.origin[1]));
  for (let v = 0; v < open.nv; v++) r0 = Math.max(r0, Math.hypot(open.pos[3 * v] + open.origin[0], open.pos[3 * v + 1] + open.origin[1]));
  assert.ok(r < r0 + 12, `reaches ${r.toFixed(1)} m, the points' mesh ${r0.toFixed(1)} m`);
});

test('closed solid: manifold (every edge in two triangles, one fan per vertex), facing out, on the scene where there are points', () => {
  const M = pointsMesh(cloud, { voxel: 0.5, maxTris: 60000, closed: true });
  assert.ok(M.nt <= 60000 && M.nt > 30000, `${M.nt} triangles`);
  // edges by vertex index, and by position as an STL reader sees them (vertices merged where equal)
  const byPos = new Map(), at = new Int32Array(M.nv);
  for (let v = 0; v < M.nv; v++) {
    const k = `${M.pos[3 * v]},${M.pos[3 * v + 1]},${M.pos[3 * v + 2]}`;
    if (!byPos.has(k)) byPos.set(k, byPos.size);
    at[v] = byPos.get(k);
  }
  for (const [name, id] of [['index', (v) => v], ['position', (v) => at[v]]]) {
    const uses = new Map();
    for (let t = 0; t < M.nt; t++) for (let k = 0; k < 3; k++) {
      const a = id(M.idx[3 * t + k]), b = id(M.idx[3 * t + ((k + 1) % 3)]), key = Math.min(a, b) * 4194304 + Math.max(a, b);
      uses.set(key, (uses.get(key) || 0) + 1);
    }
    let once = 0, over = 0;
    for (const u of uses.values()) { if (u === 1) once++; if (u > 2) over++; }
    assert.equal(once, 0, `open edges (by ${name})`);
    assert.equal(over, 0, `edges in more than two triangles (by ${name})`);
  }
  // every vertex one fan: its triangles joined through its edges
  const tris = Array.from({ length: M.nv }, () => []);
  for (let t = 0; t < M.nt; t++) for (let k = 0; k < 3; k++) tris[M.idx[3 * t + k]].push(t);
  let pinched = 0;
  for (let v = 0; v < M.nv; v++) {
    const T = tris[v];
    if (!T.length) continue;
    const others = (t) => [0, 1, 2].map((k) => M.idx[3 * t + k]).filter((u) => u !== v);
    const seen = new Set([T[0]]), todo = [T[0]];
    while (todo.length) {
      const t = todo.pop(), o = others(t);
      for (const t2 of T) if (!seen.has(t2) && others(t2).some((u) => o.includes(u))) { seen.add(t2); todo.push(t2); }
    }
    if (seen.size !== T.length) pinched++;
  }
  assert.equal(pinched, 0, 'vertices where pieces touch');
  // volume (positive: facing out), about the ground's box down to the base plus the building
  let vol = 0;
  const p = M.pos;
  for (let t = 0; t < M.nt; t++) {
    const a = 3 * M.idx[3 * t], b = 3 * M.idx[3 * t + 1], c = 3 * M.idx[3 * t + 2];
    vol += (p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1]) - p[a + 1] * (p[b] * p[c + 2] - p[b + 2] * p[c]) + p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c])) / 6;
  }
  assert.ok(vol > 0, `volume ${vol}`);
  let near = 0, n = 0;
  for (let v = 0; v < M.nv; v++) {
    const x = p[3 * v] + M.origin[0], y = p[3 * v + 1] + M.origin[1], z = p[3 * v + 2];
    if (Math.abs(x) < 30 && Math.abs(y) < 30 && z > -0.5) { n++; if (sceneDistance(x, y, z) < 0.5) near++; }
  }
  assert.ok(n > 1000 && near > 0.98 * n, `${near} of ${n} top vertices on the scene`);
});

test('makeManifold: two solids touching along an edge are parted, a fin is removed', () => {
  // two tetrahedra (facing out) sharing the edge 0–1, and a zero-volume fin on one of them
  const pos = Float64Array.from([0, 0, 0, 0, 0, 1, 1, 0, 0, 0.5, 1, 0.5, -1, 0, 0, -0.5, -1, 0.5]);
  const tet = (a, b, c, d) => [a, c, b, a, b, d, b, c, d, c, a, d];
  const idx = [...tet(0, 1, 2, 3), ...tet(1, 0, 4, 5), 0, 2, 3, 0, 3, 2];
  const R = makeManifold({ pos, idx: Int32Array.from(idx), nv: 6, nt: idx.length / 3 });
  assert.equal(R.nt, 8);
  assert.equal(R.split, 2, 'the shared edge’s two vertices copied');
  const uses = new Map();
  for (let t = 0; t < R.nt; t++) for (let k = 0; k < 3; k++) {
    const a = R.idx[3 * t + k], b = R.idx[3 * t + ((k + 1) % 3)], key = `${Math.min(a, b)},${Math.max(a, b)}`;
    uses.set(key, (uses.get(key) || 0) + 1);
  }
  assert.deepEqual([...new Set(uses.values())], [2]);
  // the copies are moved apart, each into its own tetrahedron
  const d = (u, v) => Math.hypot(R.pos[3 * u] - R.pos[3 * v], R.pos[3 * u + 1] - R.pos[3 * v + 1], R.pos[3 * u + 2] - R.pos[3 * v + 2]);
  for (const copy of [6, 7]) {
    const gap = Math.min(d(copy, 0), d(copy, 1));
    assert.ok(gap > 0.02 && gap < 0.1, `gap ${gap}`);
  }
});

test('rows of points far apart (ground seen at a slant) join into one surface, not a tube per row', () => {
  // flat ground: rows 0.9 m apart, points 5 cm apart along each row, a little noise; voxel 15 cm
  const xs = [], ns = [], sz = [];
  let seed = 3;
  const rnd = () => { seed = (seed * 1103515245 + 12345) >>> 0; return seed / 4294967296 - 0.5; };
  for (let r = 0; r <= 12; r++) for (let x = 0; x <= 10; x += 0.05) { xs.push(x, r * 0.9, 0.02 * rnd()); ns.push(0, 0, 127); sz.push(0.9); }
  const P = { xyz: Float32Array.from(xs), nrm: Int8Array.from(ns), n: xs.length / 3 };
  const cover = (M) => {
    // the share of the ground between the first and last rows that the mesh covers, on a 10 cm grid
    const hit = new Uint8Array(100 * 108);
    for (let t = 0; t < M.nt; t++) {
      const v = [0, 1, 2].map((k) => { const i = M.idx[3 * t + k]; return [M.pos[3 * i] + M.origin[0], M.pos[3 * i + 1] + M.origin[1]]; });
      for (let gy = 0; gy < 108; gy++) for (let gx = 0; gx < 100; gx++) {
        const x = gx * 0.1 + 0.05, y = gy * 0.1 + 0.05;
        const s = (a, b) => (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
        const d1 = s(v[0], v[1]), d2 = s(v[1], v[2]), d3 = s(v[2], v[0]);
        if (!((d1 < 0 || d2 < 0 || d3 < 0) && (d1 > 0 || d2 > 0 || d3 > 0))) hit[gy * 100 + gx] = 1;
      }
    }
    return hit.reduce((a, b) => a + b, 0) / hit.length;
  };
  const plain = pointsMesh(P, { voxel: 0.15, maxTris: 1e5, bridge: false });
  const sized = pointsMesh({ ...P, size: Float32Array.from(sz) }, { voxel: 0.15, maxTris: 1e5, bridge: false });
  const a = cover(plain), b = cover(sized);
  assert.ok(a < 0.6, `without sizes the rows stay apart: ${a.toFixed(2)} covered`);
  assert.ok(b > 0.95, `with sizes the rows join: ${b.toFixed(2)} covered`);
  let off = 0;
  for (let v = 0; v < sized.nv; v++) if (Math.abs(sized.pos[3 * v + 2]) > 0.05) off++;
  assert.ok(off < 0.01 * sized.nv, `${off} of ${sized.nv} corners off the ground`);
});

test('fused points carry the ground their pixel covers, larger where the photo looks across the surface', () => {
  assert.ok(cloud.size && cloud.size.length === cloud.n);
  let lo = Infinity, hi = 0;
  for (let i = 0; i < cloud.n; i++) { lo = Math.min(lo, cloud.size[i]); hi = Math.max(hi, cloud.size[i]); }
  assert.ok(lo > 0 && lo < 2 * cloud.spacing, `smallest ${lo} against spacing ${cloud.spacing}`);
  assert.ok(hi > 2 * lo, `largest ${hi}`);
});
