import test from 'node:test';
import assert from 'node:assert/strict';
import { readSplatGLB, readSplatFile, readDotSplat, guessUp, transformSplats, middleAndGround, topView, turnZ, qmul } from '../js/splatfile.js';
import { SF, SH0, HF, sigmoid, writeSplatPLY } from '../js/splat.js';

/** A .glb from a glTF document and binary chunks (each accessor's data). */
function glb(json, chunks) {
  let off = 0;
  const views = [], parts = [];
  for (const c of chunks) { const b = new Uint8Array(c.buffer, c.byteOffset, c.byteLength); views.push({ buffer: 0, byteOffset: off, byteLength: b.length }); parts.push(b); off += b.length; const pad = (4 - (off % 4)) % 4; if (pad) { parts.push(new Uint8Array(pad)); off += pad; } }
  const doc = { asset: { version: '2.0' }, ...json, buffers: [{ byteLength: off }], bufferViews: views };
  let js = new TextEncoder().encode(JSON.stringify(doc));
  const jp = (4 - (js.length % 4)) % 4;
  js = Uint8Array.from([...js, ...new Array(jp).fill(0x20)]);
  const total = 12 + 8 + js.length + 8 + off, out = new Uint8Array(total), dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true); dv.setUint32(4, 2, true); dv.setUint32(8, total, true);
  dv.setUint32(12, js.length, true); dv.setUint32(16, 0x4e4f534a, true); out.set(js, 20);
  dv.setUint32(20 + js.length, off, true); dv.setUint32(24 + js.length, 0x004e4942, true);
  let q = 28 + js.length;
  for (const p of parts) { out.set(p, q); q += p.length; }
  return out.buffer;
}
const accs = (list) => list.map(([type, count, ct = 5126, normalized = false], i) => ({ bufferView: i, componentType: ct, count, type, ...(normalized ? { normalized } : {}) }));

test('a KHR_gaussian_splatting .glb: y up to z up, linear sizes and opacities, colour from the 0th harmonic, degree 1 turned', () => {
  // two splats in glTF axes: one 2 m up (y), one 3 m towards the viewer (z, = south)
  const pos = new Float32Array([0, 2, 0, 0, 0, 3]);
  const rot = new Float32Array([0, 0, 0, 1, Math.SQRT1_2, 0, 0, Math.SQRT1_2]); // xyzw: none, then 90° about x
  const scale = new Float32Array([0.1, 0.2, 0.3, 1, 1, 1]);
  const opacity = new Float32Array([0.8, 0.25]);
  const dc = new Float32Array([1, 0, -1, 0, 0, 0]);
  // degree 1: splat 0's red brightens towards +x in glTF (h_1 = −g_x... g = (−h1, −h_{−1}, h0)): h1 = −1
  const s10 = new Float32Array(6), s11 = new Float32Array(6), s12 = new Float32Array([-1, 0, 0, 0, 0, 0]);
  const json = {
    scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ mode: 0, attributes: { POSITION: 0, 'KHR_gaussian_splatting:ROTATION': 1, 'KHR_gaussian_splatting:SCALE': 2, 'KHR_gaussian_splatting:OPACITY': 3, 'KHR_gaussian_splatting:SH_DEGREE_0_COEF_0': 4, 'KHR_gaussian_splatting:SH_DEGREE_1_COEF_0': 5, 'KHR_gaussian_splatting:SH_DEGREE_1_COEF_1': 6, 'KHR_gaussian_splatting:SH_DEGREE_1_COEF_2': 7 }, extensions: { KHR_gaussian_splatting: { kernel: 'ellipse', colorSpace: 'srgb_rec709_display' } } }] }],
    accessors: accs([['VEC3', 2], ['VEC4', 2], ['VEC3', 2], ['SCALAR', 2], ['VEC3', 2], ['VEC3', 2], ['VEC3', 2], ['VEC3', 2]]),
    extensionsUsed: ['KHR_gaussian_splatting'],
  };
  const r = readSplatGLB(glb(json, [pos, rot, scale, opacity, dc, s10, s11, s12]));
  assert.equal(r.n, 2);
  const S = r.S, near = (a, b, t = 1e-5) => assert.ok(Math.abs(a - b) < t, `${a} vs ${b}`);
  near(S[0], 0); near(S[1], 0); near(S[2], 2); // up
  near(S[SF], 0); near(S[SF + 1], -3); near(S[SF + 2], 0); // towards the viewer: south
  near(sigmoid(S[3]), 0.8); near(Math.exp(S[4]), 0.1); near(Math.exp(S[6]), 0.3);
  near(S[12], 0.5 + SH0); near(S[13], 0.5); near(S[14], 0.5 - SH0);
  // a splat turned 90° about glTF x and then the axes: its long axis (z: 0.3) now points... its quaternion is unit
  for (const i of [0, 1]) near(Math.hypot(S[SF * i + 8], S[SF * i + 9], S[SF * i + 10], S[SF * i + 11]), 1);
  // splat 0 (no turn of its own): the axes' turn, 90° about x
  near(Math.abs(S[8]), Math.SQRT1_2); near(Math.abs(S[9]), Math.SQRT1_2);
  // degree 1: glTF +x is east, so red still brightens towards +x (east): g = (−h2, −h0, h1) = (1, 0, 0)
  const H = r.H;
  near(-H[8], 1); near(-H[0], 0); near(H[4], 0);
});

test('the earlier drafts (log sizes, logit opacities, _SCALE names), node places and normalized numbers', () => {
  const pos = new Float32Array([1, 0, 0]);
  const rot = new Int8Array([0, 0, 0, 127]); // snorm8 xyzw
  const scale = new Float32Array([Math.log(0.5), Math.log(0.5), Math.log(0.5)]);
  const opacity = new Float32Array([2]); // logit
  const col = new Uint8Array([255, 0, 0, 255]);
  const json = {
    scene: 0, scenes: [{ nodes: [0] }], nodes: [{ children: [1], translation: [10, 0, 0] }, { mesh: 0, scale: [2, 2, 2] }],
    meshes: [{ primitives: [{ mode: 0, attributes: { POSITION: 0, _ROTATION: 1, _SCALE: 2, _OPACITY: 3, COLOR_0: 4 } }] }],
    accessors: accs([['VEC3', 1], ['VEC4', 1, 5120, true], ['VEC3', 1], ['SCALAR', 1], ['VEC4', 1, 5121, true]]),
  };
  const r = readSplatGLB(glb(json, [pos, rot, scale, opacity, col]));
  const S = r.S, near = (a, b, t = 1e-4) => assert.ok(Math.abs(a - b) < t, `${a} vs ${b}`);
  near(S[0], 12); near(S[1], 0); near(S[2], 0); // 10 + 2 × 1, east
  near(Math.exp(S[4]), 1); // 0.5 × 2
  near(sigmoid(S[3]), sigmoid(2));
  near(S[12], 1); near(S[13], 0); // COLOR_0 (sRGB space: linear 1 and 0 stay)
});

test('a .glb of triangles is told apart; compressed splats are refused with their name', () => {
  const json = { meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }], accessors: accs([['VEC3', 3]]) };
  assert.throws(() => readSplatGLB(glb(json, [new Float32Array(9)])), (e) => e.mesh === true && /mesh/.test(e.message));
  const j2 = { ...json, extensionsRequired: ['KHR_gaussian_splatting_compression_spz_2'] };
  assert.throws(() => readSplatGLB(glb(j2, [new Float32Array(9)])), /spz/);
});

test('.splat files, this app’s own .ply, and the up direction found for files without one', async () => {
  // a .splat: a flat field of 400 splats on the x–z plane (y the thin, up direction) with posts up +y
  const n = 500, buf = new ArrayBuffer(32 * n), dv = new DataView(buf), u8 = new Uint8Array(buf);
  for (let i = 0; i < n; i++) {
    const o = 32 * i, post = i >= 400;
    dv.setFloat32(o, (i % 20) - 10, true); dv.setFloat32(o + 4, post ? (i - 400) / 20 : 0, true); dv.setFloat32(o + 8, Math.floor((i % 400) / 20) - 10, true);
    for (let a = 0; a < 3; a++) dv.setFloat32(o + 12 + 4 * a, 0.2, true);
    u8.set([200, 100, 50, 255, 255, 128, 128, 128], o + 24);
  }
  const r = readDotSplat(buf);
  assert.equal(r.n, n);
  assert.ok(Math.abs(Math.exp(r.S[4]) - 0.2) < 1e-6);
  const R = guessUp(r.S, r.n);
  // +y is up: y goes to z
  assert.deepEqual(R.map((v) => Math.round(v)), [1, 0, 0, 0, 0, -1, 0, 1, 0]);
  const t = transformSplats(r.S, r.n, null, R);
  assert.ok(t.S[SF * 450 + 2] > 2, 'a post reaches up');
  // this app's .ply (UTM notes): placed again, z up
  const S0 = new Float32Array(SF * 2);
  for (let i = 0; i < 2; i++) { const o = SF * i; S0[o] = i; S0[o + 3] = 2; S0[o + 8] = 1; S0[o + 12] = 0.5; }
  const ply = writeSplatPLY(S0, 2, { comments: ['Gaussian splats from OrthoMapper', 'coordinates: EPSG:32756 offset 500000 6970000', 'heights relative to the take-off point'] });
  const f = readSplatFile(await ply.arrayBuffer(), 'x.ply');
  assert.ok(f.frame && f.up === 'z' && f.n === 2);
  assert.throws(() => readSplatFile(new ArrayBuffer(10), 'x.spz'), /spz/);
});

test('ground, middle and the view from above of placed splats', () => {
  // a 20 × 20 m ground at z 5 (0.5 m spacing) with a 4 × 4 m box 3 m tall in the middle
  const pts = [];
  for (let y = -10; y <= 10; y += 0.5) for (let x = -10; x <= 10; x += 0.5) pts.push([x, y, Math.abs(x) < 2 && Math.abs(y) < 2 ? 8 : 5]);
  const n = pts.length, S = new Float32Array(SF * n);
  pts.forEach(([x, y, z], i) => { const o = SF * i; S[o] = x + 100; S[o + 1] = y + 50; S[o + 2] = z; S[o + 3] = 3; S[o + 4] = S[o + 5] = S[o + 6] = Math.log(0.3); S[o + 8] = 1; S[o + 12] = z > 6 ? 1 : 0.2; S[o + 13] = 0.5; S[o + 14] = 0.2; });
  const g = middleAndGround(S, n);
  assert.ok(Math.abs(g.middle[0] - 100) < 0.6 && Math.abs(g.middle[1] - 50) < 0.6);
  assert.ok(Math.abs(g.ground - 5) < 1e-6);
  const v = topView(S, n, { maxCells: 1e5 });
  const at = (x, y) => { const i = Math.round((x - v.x0) / v.cell), j = Math.round((v.y1 - y) / v.cell); return j * v.w + i; };
  assert.equal(v.z[at(100, 50)], 8);
  assert.equal(v.z[at(95, 45)], 5);
  assert.equal(v.rgba[4 * at(100, 50)], 255);
  // turning: a compass turn of 90° takes north (+y) to east (+x)
  const T = turnZ(90);
  assert.ok(Math.abs(T[0] * 0 + T[1] * 1 - 1) < 1e-9 && Math.abs(T[3] * 0 + T[4] * 1) < 1e-9);
  assert.equal(qmul([1, 0, 0, 0], [0, 1, 0, 0])[1], 1);
});

test('3D models (meshes) as sites: a .glb of triangles read, set upright and seen from above', async () => {
  const { writeGLB } = await import('../js/meshio.js');
  const { read3DFile, uprightMesh, turnMesh, meshTopView, surfaceOfTop } = await import('../js/splatfile.js');
  // glTF axes (x east, y up, z south): a 10 × 10 m ground at y = 2 with a 2 m tall box in its north-east
  const P = [], I = [];
  const quad = (a, b, c, d) => { const k = P.length / 3; P.push(...a, ...b, ...c, ...d); I.push(k, k + 1, k + 2, k, k + 2, k + 3); };
  quad([0, 2, 0], [10, 2, 0], [10, 2, -10], [0, 2, -10]);
  quad([6, 4, -6], [8, 4, -6], [8, 4, -8], [6, 4, -8]);
  const blob = writeGLB({ pos: Float32Array.from(P), idx: Uint32Array.from(I) });
  const f = read3DFile(await blob.arrayBuffer(), 'm.glb');
  assert.equal(f.kind, 'mesh'); assert.equal(f.mesh.nt, 4); assert.equal(f.frame, null);
  const u = uprightMesh(f, {});
  const v = meshTopView(u.mesh, null, { maxCells: 4e4 });
  const at = (x, y) => v.z[Math.round((v.y1 - y) / v.cell) * v.w + Math.round((x - v.x0) / v.cell)];
  // its middle at 0, its ground (y = 2 in the file) at 0: the box's top 2 m up, 2 m east and north of the middle
  assert.ok(Math.abs(at(2, 2) - 2) < 1e-4, `box ${at(2, 2)}`);
  assert.ok(Math.abs(at(-3, -3)) < 1e-4);
  // turned 90° clockwise: the north-east box goes to the south-east
  const v2 = meshTopView(turnMesh(u.mesh, 90), null, { maxCells: 4e4 });
  const at2 = (x, y) => v2.z[Math.round((v2.y1 - y) / v2.cell) * v2.w + Math.round((x - v2.x0) / v2.cell)];
  assert.ok(Math.abs(at2(2, -2) - 2) < 1e-4 && Math.abs(at2(2, 2)) < 1e-4);
  // as the app's surface grid: row 0 the south
  const S = surfaceOfTop(v);
  assert.ok(Math.abs(S.z[Math.round((2 - S.y0) / S.cell) * S.w + Math.round((2 - S.x0) / S.cell)] - 2) < 1e-4);
});
