// The 3D view's scenes (js/scene3d.js): the scene file, the app's own 3D downloads read back and
// put in place, picking with a ray, heights from a mesh, the ground under and around a model, and
// colour GeoTIFFs (js/geotiff.js raster) for ortho maps.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { writeScene, readScene, readModelGLB, readPLYFile, readLASFile, MeshPicker, meshGrid, pointsGrid, fillGrid, gridMesh, groundAxis, groundHeights, gridToLocal, uvGrid, readNotes } from '../js/scene3d.js';
import { writeGLB, writePLY } from '../js/meshio.js';
import { writeLAS } from '../js/las.js';
import { SF, writeSplatPLY, quatRot } from '../js/splat.js';
import { LocalFrame, toUTM, fromUTM, utmZone, utmEpsg } from '../js/geo.js';
import { writeTiff, deflateTile, deflateFloatTile } from '../js/tiff.js';
import { openGeoTiff } from '../js/geotiff.js';
import { projectionFor } from '../js/proj.js';

let seed = 11;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
const buf = async (blob) => (await blob.arrayBuffer());

/** A bumpy height-map mesh over [-20, 20]², relative to origin. */
function bumpy(nx = 20) {
  const pos = [], uv = [], idx = [];
  for (let j = 0; j <= nx; j++) for (let i = 0; i <= nx; i++) {
    const x = -20 + (40 * i) / nx, y = -20 + (40 * j) / nx;
    pos.push(x, y, 3 * Math.sin(x / 5) * Math.cos(y / 7) + 10); uv.push(i / nx, 1 - j / nx);
  }
  for (let j = 0; j < nx; j++) for (let i = 0; i < nx; i++) { const a = j * (nx + 1) + i; idx.push(a, a + 1, a + nx + 2, a, a + nx + 2, a + nx + 1); }
  const P = Float32Array.from(pos);
  return { pos: P, uv: Float32Array.from(uv), idx: Uint32Array.from(idx), nv: P.length / 3, nt: idx.length / 3, bounds: [-20, -20, 20, 20], origin: [0, 0], step: 2, tolerance: 0.01 };
}

test('a scene file keeps everything in it', async () => {
  const mesh = bumpy(), n = 50, S = new Float32Array(SF * n).map(() => rnd());
  const pts = { pos: new Float32Array(30).map(() => rnd()), col: new Uint8Array(40).map(() => 255 * rnd()), n: 10, dense: true, cell: 0.2, origin: [3, 4] };
  const surface = { x0: -20, y0: -20, cell: 1, w: 41, h: 41, z: new Float32Array(41 * 41).map(() => rnd()) };
  const ortho = { name: 'o', w: 4, h: 3, jpeg: new Uint8Array([255, 216, 255, 217]), alpha: new Uint8Array(12).fill(255), grid: { x0: -5, y0: -5, x1: 5, y1: 5, n: 2, uv: new Float32Array(18).map(() => rnd()) } };
  const blob = await writeScene({ name: 'test', frame: { lat0: 50, lon0: 15, h0: 200 }, heights: 'takeoff', kind: 'height', mesh, texJPEG: new Uint8Array([1, 2, 3]), points: pts, splats: { S, n }, surface, ortho });
  const s = await readScene(await buf(blob));
  assert.equal(s.name, 'test');
  assert.deepEqual(s.frame, { lat0: 50, lon0: 15, h0: 200 });
  assert.equal(s.heights, 'takeoff');
  assert.deepEqual([...s.mesh.pos], [...mesh.pos]);
  assert.deepEqual([...s.mesh.idx], [...mesh.idx]);
  assert.deepEqual([...s.mesh.uv], [...mesh.uv]);
  assert.deepEqual(s.mesh.origin, [0, 0]);
  assert.deepEqual([...new Uint8Array(await s.texBlob.arrayBuffer())], [1, 2, 3]);
  assert.deepEqual([...s.points.pos], [...pts.pos]);
  assert.deepEqual([...s.points.col], [...pts.col]);
  assert.deepEqual(s.points.origin, [3, 4]);
  assert.deepEqual([...s.splats.S], [...S]);
  assert.deepEqual([...s.surface.z], [...surface.z]);
  assert.equal(s.ortho.w, 4);
  assert.deepEqual([...s.ortho.grid.uv], [...ortho.grid.uv]);
  assert.deepEqual([...s.ortho.alpha], [...ortho.alpha]);
  await assert.rejects(readScene(await buf(new Blob([new Uint8Array(100)]))), /zip|scene/i);
});

/** The app's way into UTM (as exports.js): a frame, its UTM zone and a point's UTM. */
const site = { lat: 49.9, lon: 15.4 };
function utmOf(frame, x, y) { const g = frame.toGeodetic(x, y, 0), u = toUTM(g[0], g[1], utmZone(site.lat, site.lon), false); return [u.e, u.n]; }

test("the app's .glb opens in place", async () => {
  const frame = new LocalFrame(site.lat, site.lon, 0), zone = utmZone(site.lat, site.lon), epsg = utmEpsg(zone, false);
  // a model 100 m east and 50 m north of the frame's origin
  const mesh = bumpy(), [E0, N0] = utmOf(frame, 100, 50).map(Math.round), G = new Float32Array(3 * mesh.nv);
  for (let i = 0; i < mesh.nv; i++) {
    const [e, n] = utmOf(frame, 100 + mesh.pos[3 * i], 50 + mesh.pos[3 * i + 1]);
    G[3 * i] = e - E0; G[3 * i + 1] = mesh.pos[3 * i + 2]; G[3 * i + 2] = -(n - N0);
  }
  const blob = writeGLB({ pos: G, idx: mesh.idx, uv: mesh.uv, image: new Uint8Array([255, 216, 255, 217]), extras: { crs: `EPSG:${epsg}`, offset: [E0, N0, 0], notes: ['heights: relative to the take-off point'] } });
  const s = readModelGLB(await buf(blob), 'm');
  assert.equal(s.heights, 'takeoff');
  assert.ok(s.frame && s.texBlob);
  assert.equal(s.mesh.nt, mesh.nt);
  // every corner back where it was (through lat/lon, so frames may differ)
  const F = LocalFrame.fromJSON(s.frame);
  let worst = 0;
  for (let i = 0; i < mesh.nv; i += 7) {
    const g = F.toGeodetic(s.mesh.pos[3 * i] + s.mesh.origin[0], s.mesh.pos[3 * i + 1] + s.mesh.origin[1], 0), e = frame.toENU(g[0], g[1], 0);
    worst = Math.max(worst, Math.hypot(e[0] - 100 - mesh.pos[3 * i], e[1] - 50 - mesh.pos[3 * i + 1]), Math.abs(s.mesh.pos[3 * i + 2] - mesh.pos[3 * i + 2]));
  }
  assert.ok(worst < 0.01, `off by ${worst} m`);
});

test("the app's splat .ply opens in place, turned back", async () => {
  // splats in a frame far enough from the zone's middle that the grid is turned
  const frame = new LocalFrame(site.lat, site.lon + 2.2, 0), zone = utmZone(site.lat, site.lon + 2.2), n = 20;
  const S = new Float32Array(SF * n);
  for (let i = 0; i < n; i++) {
    const o = SF * i;
    S[o] = 30 * rnd(); S[o + 1] = 30 * rnd(); S[o + 2] = 5 * rnd(); S[o + 3] = rnd() - 0.5;
    S[o + 4] = -2 + rnd(); S[o + 5] = -2 + rnd(); S[o + 6] = -3 + rnd();
    const q = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5, rnd() - 0.5], l = Math.hypot(...q);
    for (let k = 0; k < 4; k++) S[o + 8 + k] = q[k] / l;
    S[o + 12] = rnd(); S[o + 13] = rnd(); S[o + 14] = rnd();
  }
  // as exports.js writes it
  const ut = (x, y) => { const g = frame.toGeodetic(x, y, 0), u = toUTM(g[0], g[1], zone, false); return [u.e, u.n]; };
  const [e0, n0] = ut(15, 15), [e1, n1] = ut(16, 15), E0 = Math.round(e0), N0 = Math.round(n0);
  const turn = Math.atan2(n1 - n0, e1 - e0), k = Math.hypot(e1 - e0, n1 - n0);
  assert.ok(Math.abs(turn) > 0.01, 'the grid is turned here');
  const P = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { const [e, nn] = ut(S[SF * i], S[SF * i + 1]); P[3 * i] = e - E0; P[3 * i + 1] = nn - N0; P[3 * i + 2] = S[SF * i + 2]; }
  const blob = writeSplatPLY(S, n, { P, turn, k, comments: ['Gaussian splats from OrthoMapper', `coordinates: UTM zone ${zone}N (EPSG:${utmEpsg(zone, false)}) in metres, less an offset of ${E0} E, ${N0} N`, `offset ${E0} ${N0} 0`, 'heights: relative to the take-off point'] });
  const s = readPLYFile(await buf(blob), 's');
  assert.equal(s.kind, 'splats');
  const F = LocalFrame.fromJSON(s.frame);
  let worst = 0, worstR = 0, worstS = 0;
  for (let i = 0; i < n; i++) {
    const o = SF * i, g = F.toGeodetic(s.splats.S[o], s.splats.S[o + 1], 0), e = frame.toENU(g[0], g[1], 0);
    worst = Math.max(worst, Math.hypot(e[0] - S[o], e[1] - S[o + 1]));
    // the splat's axes, in the original frame: compare the rotation matrices (frames differ by a turn: measure it)
    worstS = Math.max(worstS, ...[4, 5, 6].map((c) => Math.abs(s.splats.S[o + c] - S[o + c])));
    const A = quatRot(S[o + 8], S[o + 9], S[o + 10], S[o + 11]), B = quatRot(s.splats.S[o + 8], s.splats.S[o + 9], s.splats.S[o + 10], s.splats.S[o + 11]);
    // the two frames' turn at this point
    const g2 = F.toGeodetic(s.splats.S[o] + 1, s.splats.S[o + 1], 0), e2 = frame.toENU(g2[0], g2[1], 0), a = Math.atan2(e2[1] - e[1], e2[0] - e[0]);
    const c = Math.cos(a), si = Math.sin(a);
    for (let col = 0; col < 3; col++) {
      const bx = B[col], by = B[3 + col], bz = B[6 + col];
      const rx = c * bx - si * by, ry = si * bx + c * by;
      worstR = Math.max(worstR, Math.abs(rx - A[col]), Math.abs(ry - A[3 + col]), Math.abs(bz - A[6 + col]));
    }
  }
  assert.ok(worst < 0.01, `centres off by ${worst} m`);
  assert.ok(worstR < 2e-3, `axes off by ${worstR}`);
  assert.ok(worstS < 2e-3, `sizes off by ${worstS}`);
});

test('point and mesh .ply, and LAS, open in place', async () => {
  const frame = new LocalFrame(site.lat, site.lon, 0), zone = utmZone(site.lat, site.lon), epsg = utmEpsg(zone, false), n = 200;
  const [E0, N0] = utmOf(frame, 0, 0).map(Math.round);
  const P = new Float32Array(3 * n), rgb = new Uint8Array(3 * n), X = [], Y = [], Z = [];
  for (let i = 0; i < n; i++) {
    const x = 40 * rnd(), y = 40 * rnd(), [e, nn] = utmOf(frame, x, y);
    P[3 * i] = e - E0; P[3 * i + 1] = nn - N0; P[3 * i + 2] = 5 + rnd(); rgb[3 * i] = i; rgb[3 * i + 1] = 2; rgb[3 * i + 2] = 3;
    X.push(e); Y.push(nn); Z.push(P[3 * i + 2]);
  }
  const notes = [`coordinates: UTM zone ${zone}N (EPSG:${epsg}) in metres, less an offset of ${E0} E, ${N0} N`, `offset ${E0} ${N0} 0`, 'heights: relative to the take-off point'];
  const p = readPLYFile(await buf(writePLY({ pos: P, rgb, comments: notes })), 'p');
  assert.equal(p.kind, 'points');
  assert.equal(p.points.n, n);
  assert.equal(p.points.col[4 * 7], 7);
  const F = LocalFrame.fromJSON(p.frame), [ox, oy] = p.points.origin;
  const back = (Fr, x, y) => { const g = Fr.toGeodetic(x, y, 0); return frame.toENU(g[0], g[1], 0); };
  const e = back(F, p.points.pos[0] + ox, p.points.pos[1] + oy), [e2, n2] = utmOf(frame, e[0], e[1]);
  assert.ok(Math.hypot(e2 - E0 - P[0], n2 - N0 - P[1]) < 0.01);
  // the mesh
  const m = bumpy(4), mp = Float32Array.from(m.pos);
  const pm = readPLYFile(await buf(writePLY({ pos: mp, idx: m.idx, rgb: new Uint8Array(3 * m.nv).fill(9) })), 'mesh');
  assert.equal(pm.kind, 'model');
  assert.equal(pm.mesh.nt, m.nt);
  assert.equal(pm.frame, null);
  assert.equal(pm.points.n, m.nv);
  // an ASCII one
  const ascii = 'ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 1\n3 0 1 2\n';
  const pa = readPLYFile(new TextEncoder().encode(ascii).buffer);
  assert.equal(pa.mesh.nt, 1);
  // LAS
  const L = readLASFile(await buf(writeLAS({ n, x: X, y: Y, z: Z, rgb }, epsg)), 'l');
  assert.equal(L.points.n, n);
  const FL = LocalFrame.fromJSON(L.frame), el = back(FL, L.points.pos[0] + L.points.origin[0], L.points.pos[1] + L.points.origin[1]), [e3, n3] = utmOf(frame, el[0], el[1]);
  assert.ok(Math.hypot(e3 - X[0], n3 - Y[0]) < 0.01);
  assert.equal(L.points.col[4], 1);
});

test('the notes in a file are read', () => {
  const r = readNotes(['coordinates: UTM zone 33N (EPSG:32633) in metres, less an offset of 500000 E, 5500000 N', 'offset 500000 5500000 0', 'heights: in the height system of the ground control points']);
  assert.deepEqual(r, { epsg: 32633, offset: [500000, 5500000, 0], heights: 'gcp' });
});

test('picking finds the first surface along a ray, as checking every triangle does', () => {
  const m = bumpy(30), pk = new MeshPicker(m.pos, m.idx, m.nt);
  let agree = 0, both = 0;
  for (let k = 0; k < 300; k++) {
    const o = [(rnd() - 0.5) * 80, (rnd() - 0.5) * 80, 30 + 40 * rnd()], tgt = [(rnd() - 0.5) * 44, (rnd() - 0.5) * 44, 10], d = [tgt[0] - o[0], tgt[1] - o[1], tgt[2] - o[2]];
    let best = Infinity;
    for (let t = 0; t < m.nt; t++) best = Math.min(best, pk.tri(t, o, d));
    const t = pk.hit(o, d);
    if (best === Infinity) { assert.equal(t, -1); continue; }
    both++;
    if (Math.abs(t - best) < 1e-9) agree++;
  }
  assert.ok(both > 100);
  assert.equal(agree, both);
  // straight down
  const t = pk.hit([3, 4, 100], [0, 0, -1]);
  assert.ok(Math.abs(100 - t - (3 * Math.sin(3 / 5) * Math.cos(4 / 7) + 10)) < 0.2);
});

test('heights from a mesh and from points', () => {
  const m = bumpy(40), g = { x0: -20, y0: -20, cell: 1, w: 40, h: 40 }, { top, floor } = meshGrid(m, g);
  let worst = 0, below = 0;
  for (let j = 0; j < 40; j++) for (let i = 0; i < 40; i++) {
    const x = -19.5 + i, y = -19.5 + j, z = 3 * Math.sin(x / 5) * Math.cos(y / 7) + 10, k = j * 40 + i;
    worst = Math.max(worst, Math.abs(top[k] - z));
    if (floor[k] <= top[k] + 1e-6) below++;
  }
  assert.ok(worst < 0.05, `top off by ${worst}`);
  assert.equal(below, 1600);
  const pos = new Float32Array(3 * 4000);
  for (let i = 0; i < 4000; i++) { pos[3 * i] = 10 * rnd(); pos[3 * i + 1] = 10 * rnd(); pos[3 * i + 2] = pos[3 * i] * 0.5; }
  const p = pointsGrid(pos, 4000, { x0: 0, y0: 0, cell: 1, w: 12, h: 12 });
  assert.ok(Math.abs(p.top[5 * 12 + 4] - 2.25) < 0.3);
  assert.ok(Number.isNaN(p.top[11 * 12 + 11]));
  fillGrid(p.top, 12, 12);
  assert.ok(Number.isFinite(p.top[11 * 12 + 11]));
  // a mesh from a height grid with a hole
  const S = { x0: 0, y0: 0, cell: 2, w: 5, h: 4, z: new Float32Array(20).fill(1) };
  S.z[7] = NaN;
  const gm = gridMesh(S);
  assert.equal(gm.nv, 19);
  assert.ok(gm.nt >= 12 && gm.nt <= 22);
});

test('the ground stays under the model and meets a plane away from it', () => {
  const m = bumpy(40), Rn = 40, near = 64, xs = groundAxis(0, Rn, 400, near, 12), ys = xs;
  assert.equal(xs.length, near + 1 + 24);
  assert.ok(Math.abs(xs[0] + 400) < 1e-6 && Math.abs(xs.at(-1) - 400) < 1e-6);
  for (let i = 1; i < xs.length; i++) assert.ok(xs[i] > xs[i - 1]);
  const cell = (2 * Rn) / near, { floor } = meshGrid(m, { x0: -Rn, y0: -Rn, cell, w: near, h: near });
  const ia = 12, ib = 12 + near;
  const { z, plane } = groundHeights(xs, ys, [ia, ib, ia, ib, near, near], floor, { eps: 0.05, blend: 15 });
  const W = xs.length;
  // under the model, bilinear between the corners never comes above the surface
  let worst = -Infinity;
  for (let k = 0; k < 4000; k++) {
    const x = (rnd() - 0.5) * 39.8, y = (rnd() - 0.5) * 39.8;
    let i = 0; while (xs[i + 1] < x) i++;
    let j = 0; while (ys[j + 1] < y) j++;
    const tx = (x - xs[i]) / (xs[i + 1] - xs[i]), ty = (y - ys[j]) / (ys[j + 1] - ys[j]);
    const g = (z[j * W + i] * (1 - tx) + z[j * W + i + 1] * tx) * (1 - ty) + (z[(j + 1) * W + i] * (1 - tx) + z[(j + 1) * W + i + 1] * tx) * ty;
    worst = Math.max(worst, g - (3 * Math.sin(x / 5) * Math.cos(y / 7) + 10));
  }
  assert.ok(worst < 0.02, `the ground comes ${worst} m above the model`);
  // far away: the plane
  assert.ok(Math.abs(z[0] - (plane.a * xs[0] + plane.b * ys[0] + plane.c)) < 1e-3);
  assert.ok(Math.abs(plane.c - 10) < 3);
});

test('a local frame from a grid, and an image lookup over it', () => {
  const proj = projectionFor(32633), [x, y] = proj.fwd(50, 15.2);
  const T = gridToLocal((a, b) => proj.inv(a, b), [x - 1000, y - 1000, x + 1000, y + 1000]);
  let worst = 0;
  for (let k = 0; k < 50; k++) {
    const a = x + (rnd() - 0.5) * 2000, b = y + (rnd() - 0.5) * 2000, [la, lo] = proj.inv(a, b), e = T.frame.toENU(la, lo, 0), f = T.f(a, b);
    worst = Math.max(worst, Math.hypot(e[0] - f[0], e[1] - f[1]));
  }
  assert.ok(worst < 0.002, `off by ${worst} m`);
  // a lookup over the frame into Web Mercator: bilinear between samples
  const merc = projectionFor(3857), [mx0, my0] = merc.fwd(50.01, 15.19), [mx1, my1] = merc.fwd(49.99, 15.21);
  const at = (la, lo) => { const [a, b] = merc.fwd(la, lo); return [(a - mx0) / (mx1 - mx0), (b - my0) / (my1 - my0)]; };
  const G = uvGrid(T.frame, [-800, -800, 800, 800], at, 16);
  let w2 = 0;
  for (let k = 0; k < 50; k++) {
    const a = (rnd() - 0.5) * 1600, b = (rnd() - 0.5) * 1600, g = T.frame.toGeodetic(a, b, 0), exact = at(g[0], g[1]), got = G.get(a, b);
    w2 = Math.max(w2, Math.abs(exact[0] - got[0]) * 1400, Math.abs(exact[1] - got[1]) * 2200);
  }
  assert.ok(w2 < 0.05, `lookup off by ${w2} m`);
});

test('a colour GeoTIFF reads as a picture, from the overview that fits', async () => {
  // 512 × 512, RGBA, two levels (as the app's GeoTIFF download), left half red, right half blue, top rows clear
  const W = 512, levels = [];
  for (let l = 0; l < 2; l++) {
    const s = W >> l, tiles = [];
    for (let ty = 0; ty < s / 256; ty++) for (let tx = 0; tx < s / 256; tx++) {
      const px = new Uint8ClampedArray(256 * 256 * 4);
      for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
        const gx = tx * 256 + x, gy = ty * 256 + y, o = 4 * (y * 256 + x), right = gx >= s / 2;
        px[o] = right ? 0 : 200; px[o + 2] = right ? 220 : 0; px[o + 3] = gy < s / 8 ? 0 : 255;
      }
      tiles.push(await deflateTile(px, 256, 256, 4));
    }
    levels.push({ width: s, height: s, tiles });
  }
  const blob = writeTiff({ width: W, height: W, tile: 256, samples: 4, bits: 8, photometric: 2, extraSamples: [2], predictor: 2, levels, geo: { epsg: 3857, x0: 1700000, y0: 6500000, res: 0.5 } });
  const t = await openGeoTiff(new Uint8Array(await blob.arrayBuffer()));
  assert.ok(t.isImage);
  const c = t.corners();
  assert.ok(Math.abs(c[0][0] - c[1][0]) < 1e-9 && c[0][0] > c[3][0]);
  const r = await t.raster({ maxSide: 128 });
  assert.equal(r.w, 128); assert.equal(r.kx, 4);
  const at = (x, y) => [...r.rgba.subarray(4 * (y * r.w + x), 4 * (y * r.w + x) + 4)];
  assert.deepEqual(at(10, 60), [200, 0, 0, 255]);
  assert.deepEqual(at(100, 60), [0, 0, 220, 255]);
  assert.equal(at(10, 5)[3], 0);
  const full = await t.raster({ maxSide: 4096 });
  assert.equal(full.w, 512);
  assert.deepEqual([...full.rgba.subarray(4 * (300 * 512 + 400), 4 * (300 * 512 + 400) + 4)], [0, 0, 220, 255]);
  // heights still read as heights, and as a grid
  const ft = new Float32Array(256 * 256).map((_, k) => (k % 256) * 0.1);
  const dblob = writeTiff({ width: 256, height: 256, tile: 256, samples: 1, bits: 32, sampleFormat: 3, photometric: 1, predictor: 3, levels: [{ width: 256, height: 256, tiles: [await deflateFloatTile(ft, 256, 256)] }], geo: { epsg: 32633, x0: 500000, y0: 5500000, res: 1 }, nodata: -9999 });
  const d = await openGeoTiff(new Uint8Array(await dblob.arrayBuffer()));
  assert.equal(d.isImage, false);
  const g = await d.raster({ maxSide: 64 });
  assert.equal(g.w, 64);
  assert.ok(Math.abs(g.z[10] - 4.15) < 1e-4); // (the average of 4.0 to 4.3)
});
