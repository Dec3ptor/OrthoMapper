// Surface meshes (simplified, trimmed, no cracks) and the 3D model writers read back.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { surfaceMesh, modelBounds, closeSolid } from '../js/mesh.js';
import { writeGLB, readGLB, writeOBJ, writeMTL, writePLY, writeSTL, writeXYZ } from '../js/meshio.js';
import { heightFn } from '../js/surface.js';

// a 60 × 40 m site at 10 cm: gentle slope, a 6 m high house with a pitched roof, and a tree
function site() {
  const cell = 0.1, w = 601, h = 401, z = new Float32Array(w * h);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const x = i * cell, y = j * cell;
    let v = 0.05 * x + 0.02 * y + 0.3 * Math.sin(x / 3) * Math.cos(y / 4);
    if (x > 20 && x < 32 && y > 12 && y < 24) v += 4 + 2 * (1 - Math.abs(y - 18) / 6);
    const d = Math.hypot(x - 45, y - 28);
    if (d < 3) v += 5 * Math.cos((d / 3) * Math.PI / 2);
    z[j * w + i] = v;
  }
  return { x0: 0, y0: 0, cell, w, h, z };
}

function edges(idx) {
  const m = new Map();
  for (let t = 0; t < idx.length; t += 3) for (let k = 0; k < 3; k++) {
    const a = idx[t + k], b = idx[t + ((k + 1) % 3)], key = Math.min(a, b) * 1e7 + Math.max(a, b);
    m.set(key, (m.get(key) || 0) + 1);
  }
  return m;
}

test('surface mesh keeps within the triangle budget and the height tolerance', () => {
  const S = site(), hf = heightFn(S);
  const M = surfaceMesh(S, { maxTris: 20000, tile: 128 });
  assert.ok(M.nt <= 20000 && M.nt > 8000, `triangles ${M.nt}`);
  assert.ok(M.tolerance > 0 && M.tolerance < 0.5, `tolerance ${M.tolerance}`);
  // every grid point lies within the tolerance of the mesh (checked by interpolating each triangle)
  const P = M.pos, [ox, oy] = M.origin;
  let worst = 0;
  for (let t = 0; t < M.idx.length; t += 3) {
    const a = 3 * M.idx[t], b = 3 * M.idx[t + 1], c = 3 * M.idx[t + 2];
    const xs = [P[a], P[b], P[c]], ys = [P[a + 1], P[b + 1], P[c + 1]];
    const det = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2]);
    for (let y = Math.min(...ys); y <= Math.max(...ys) + 1e-6; y += S.cell) for (let x = Math.min(...xs); x <= Math.max(...xs) + 1e-6; x += S.cell) {
      const l1 = ((ys[1] - ys[2]) * (x - xs[2]) + (xs[2] - xs[1]) * (y - ys[2])) / det, l2 = ((ys[2] - ys[0]) * (x - xs[2]) + (xs[0] - xs[2]) * (y - ys[2])) / det, l3 = 1 - l1 - l2;
      if (l1 < -1e-6 || l2 < -1e-6 || l3 < -1e-6) continue;
      const zm = l1 * P[a + 2] + l2 * P[b + 2] + l3 * P[c + 2];
      worst = Math.max(worst, Math.abs(zm - hf(x + ox, y + oy)));
    }
  }
  // the tolerance is checked at the middle of each long edge; elsewhere a little more is possible
  assert.ok(worst < 4 * M.tolerance + 0.02, `worst ${worst} vs tolerance ${M.tolerance}`);
  // more triangles, closer fit
  const M2 = surfaceMesh(S, { maxTris: 80000, tile: 128 });
  assert.ok(M2.tolerance < M.tolerance);
});

test('surface mesh is watertight across tiles and faces up', () => {
  const S = site();
  const M = surfaceMesh(S, { maxTris: 30000, tile: 64 });
  const E = edges(M.idx);
  let open = 0;
  for (const c of E.values()) { assert.ok(c <= 2, 'an edge is shared by more than two triangles'); if (c === 1) open++; }
  // only the outline is open: about the perimeter (2 × (600 + 400) cells at most)
  assert.ok(open <= 2000, `open edges ${open}`);
  for (let t = 0; t < M.idx.length; t += 3) {
    const a = 3 * M.idx[t], b = 3 * M.idx[t + 1], c = 3 * M.idx[t + 2], P = M.pos;
    assert.ok((P[b] - P[a]) * (P[c + 1] - P[a + 1]) - (P[b + 1] - P[a + 1]) * (P[c] - P[a]) > 0, 'clockwise triangle');
  }
});

test('surface mesh is trimmed to the mapped ground', () => {
  const S = site();
  // a disc of 15 m radius, and the box around it
  const inside = (x, y) => Math.hypot(x - 30, y - 20) < 15;
  const cov = { x0: 0, y0: 0, cell: 1, w: 61, h: 41, z: new Float32Array(61 * 41) };
  for (let j = 0; j < 41; j++) for (let i = 0; i < 61; i++) cov.z[j * 61 + i] = inside(i, j) ? 1 : 0;
  const b = modelBounds(S, cov, null);
  assert.deepEqual(b.map(Math.round), [15, 5, 45, 35]);
  const M = surfaceMesh(S, { bounds: b, inside, maxTris: 30000, tile: 128 });
  let area = 0;
  for (let t = 0; t < M.idx.length; t += 3) {
    const a = 3 * M.idx[t], bb = 3 * M.idx[t + 1], c = 3 * M.idx[t + 2], P = M.pos;
    for (const p of [a, bb, c]) assert.ok(Math.hypot(P[p] + M.origin[0] - 30, P[p + 1] + M.origin[1] - 20) < 15.001, 'vertex outside');
    area += ((P[bb] - P[a]) * (P[c + 1] - P[a + 1]) - (P[bb + 1] - P[a + 1]) * (P[c] - P[a])) / 2;
  }
  // close to the disc's area, a cell's width short at the edge
  assert.ok(Math.abs(area - Math.PI * 225) < 0.02 * Math.PI * 225, `area ${area}`);
});

test('closed solid for printing: every edge shared by two triangles, in opposite directions', () => {
  const S = site();
  const inside = (x, y) => Math.hypot(x - 30, y - 20) < 15 && Math.hypot(x - 30, y - 20) > 3; // a ring: an outline with a hole
  const M = surfaceMesh(S, { bounds: [14, 4, 46, 36], inside, maxTris: 20000, tile: 128 });
  const C = closeSolid(M.pos, M.idx, -5);
  const dir = new Map();
  for (let t = 0; t < C.idx.length; t += 3) for (let k = 0; k < 3; k++) {
    const a = C.idx[t + k], b = C.idx[t + ((k + 1) % 3)], key = a + ',' + b;
    assert.ok(!dir.has(key), 'a directed edge twice: ' + key);
    dir.set(key, 1);
  }
  for (const key of dir.keys()) { const [a, b] = key.split(','); assert.ok(dir.has(b + ',' + a), 'an open edge'); }
  // its volume (divergence theorem) is the area above the base, more or less
  let vol = 0;
  for (let t = 0; t < C.idx.length; t += 3) {
    const [a, b, c] = [C.idx[t], C.idx[t + 1], C.idx[t + 2]].map((i) => [C.pos[3 * i], C.pos[3 * i + 1], C.pos[3 * i + 2]]);
    vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
  }
  assert.ok(vol > Math.PI * (225 - 9) * 5, `volume ${vol}`);
});

test('surface mesh of a plane is two triangles per tile', () => {
  const M = surfaceMesh({ plane: { a: 0.1, b: 0, c: 3 } }, { bounds: [0, 0, 128, 64], maxCells: 128 * 64, maxTris: 1000, tile: 64 });
  assert.equal(M.nt, 4);
  assert.ok(M.tolerance < 1e-3);
});

test('glb holds the mesh, texture and coordinates', async () => {
  const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, -1, 1, 2, -1]), idx = new Uint32Array([0, 1, 2, 1, 3, 2]), uv = new Float32Array([0, 1, 1, 1, 0, 0, 1, 0]);
  const image = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3]);
  const blob = writeGLB({ pos, idx, uv, image, extras: { epsg: 32630, offset: [699000, 5710000, 0] } });
  const buf = await blob.arrayBuffer();
  assert.equal(buf.byteLength % 4, 0);
  assert.equal(new DataView(buf).getUint32(8, true), buf.byteLength);
  const { json, bin } = readGLB(buf);
  assert.equal(json.asset.version, '2.0');
  assert.deepEqual(json.asset.extras.offset, [699000, 5710000, 0]);
  const acc = (i) => { const a = json.accessors[i], v = json.bufferViews[a.bufferView]; return { a, v }; };
  const P = acc(json.meshes[0].primitives[0].attributes.POSITION);
  assert.deepEqual(Array.from(new Float32Array(bin, P.v.byteOffset, 12)), Array.from(pos));
  assert.deepEqual(P.a.max, [1, 2, 0]);
  const I = acc(json.meshes[0].primitives[0].indices);
  assert.deepEqual(Array.from(new Uint32Array(bin, I.v.byteOffset, 6)), Array.from(idx));
  const im = json.bufferViews[json.images[0].bufferView];
  assert.deepEqual(Array.from(new Uint8Array(bin, im.byteOffset, im.byteLength)), Array.from(image));
  for (const v of json.bufferViews) assert.equal(v.byteOffset % 4, 0);
});

test('obj, ply, stl and xyz read back', async () => {
  const pos = new Float32Array([10, 20, 1, 11, 20, 1.5, 10, 21, 2]), idx = new Uint32Array([0, 1, 2]), uv = new Float32Array([0, 0, 1, 0, 0, 1]);
  const obj = await writeOBJ({ pos, idx, uv, mtl: 'model.mtl', comments: ['offset 699000 5710000 0'] }).text();
  assert.match(obj, /^# offset 699000 5710000 0\nmtllib model.mtl\n/);
  assert.match(obj, /\nv 11\.000 20\.000 1\.500\n/);
  assert.match(obj, /\nvt 0\.000000 1\.000000\n/);
  assert.match(obj, /\nf 1\/1 2\/2 3\/3\n$/);
  assert.match(writeMTL('model.jpg'), /map_Kd model\.jpg/);
  const rgb = new Uint8Array([255, 0, 0, 0, 255, 0, 0, 0, 255]);
  const ply = new Uint8Array(await writePLY({ pos, idx, rgb, comments: ['UTM zone 30N'] }).arrayBuffer());
  const text = new TextDecoder().decode(ply.subarray(0, 300)), end = text.indexOf('end_header\n') + 11;
  assert.match(text, /element vertex 3\n/); assert.match(text, /element face 1\n/);
  const dv = new DataView(ply.buffer, end);
  assert.equal(ply.length - end, 3 * 15 + 13);
  assert.equal(dv.getFloat32(15, true), 11); assert.equal(dv.getUint8(15 + 13), 255);
  assert.equal(dv.getUint8(45), 3); assert.equal(dv.getInt32(45 + 9, true), 2);
  const stl = new DataView(await writeSTL({ pos, idx }).arrayBuffer());
  assert.equal(stl.byteLength, 84 + 50);
  assert.equal(stl.getUint32(80, true), 1);
  assert.ok(stl.getFloat32(84 + 8, true) > 0.6, 'normal points up');
  const xyz = await writeXYZ({ x: [699000.12345], y: [5710000.5], z: [3.25], rgb: [1, 2, 3], n: 1 }).text();
  assert.equal(xyz, '699000.123 5710000.500 3.250 1 2 3\n');
});

test('drawClipped: a part reaching past the image is cut back, and its place in proportion', async () => {
  const { drawClipped } = await import('../js/model3d.js');
  const calls = [], g = { drawImage: (...a) => calls.push(a) };
  const img = { width: 100, height: 50 };
  // inside: as given
  drawClipped(g, img, 10, 10, 20, 20, 0, 0, 40, 40);
  assert.deepEqual(calls.pop(), [img, 10, 10, 20, 20, 0, 0, 40, 40]);
  // 10 px past the left and 5 past the bottom, drawn at twice the size
  drawClipped(g, img, -10, 35, 40, 20, 100, 200, 80, 40);
  assert.deepEqual(calls.pop(), [img, 0, 35, 30, 15, 120, 200, 60, 30]);
  // wholly outside: nothing
  drawClipped(g, img, 120, 0, 10, 10, 0, 0, 10, 10);
  assert.equal(calls.length, 0);
});
