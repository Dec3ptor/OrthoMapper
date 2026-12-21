import { test } from 'node:test';
import assert from 'node:assert/strict';
import { splatPoints, surfacePoints, meshSplats, gltfAxes } from '../js/splatMesh.js';
import { quatFromZ } from '../js/splat.js';
import { surfaceStep, surfaceRates, SURFACE_TRAINING, FLAT } from '../js/gpusplat.js';
import { writeGLB, readGLB } from '../js/meshio.js';
import { SPLATS } from '../js/model3d.js';

// A flat yard with a box (a shed: 4 × 3 m, 2.5 m tall, flat top) on it, as flat solid splats: the
// yard green, the shed's top red, its walls grey.
function shed() {
  const P = [];
  const add = (x, y, z, n, rgb) => P.push([x, y, z, 4, Math.log(0.05), Math.log(0.05), Math.log(0.004), 0, ...quatFromZ(...n), ...rgb, 0]);
  for (let x = -6; x <= 6; x += 0.08) for (let y = -6; y <= 6; y += 0.08) {
    if (x > -2 && x < 2 && y > -1.5 && y < 1.5) add(x, y, 2.5, [0, 0, 1], [0.8, 0.2, 0.2]);
    else add(x, y, 0, [0, 0, 1], [0.3, 0.6, 0.3]);
  }
  for (let z = 0; z < 2.5; z += 0.08) {
    for (let x = -2; x <= 2; x += 0.08) { add(x, -1.5, z, [0, -1, 0], [0.5, 0.5, 0.5]); add(x, 1.5, z, [0, 1, 0], [0.5, 0.5, 0.5]); }
    for (let y = -1.5; y <= 1.5; y += 0.08) { add(-2, y, z, [-1, 0, 0], [0.5, 0.5, 0.5]); add(2, y, z, [1, 0, 0], [0.5, 0.5, 0.5]); }
  }
  const S = new Float32Array(P.length * 16); P.forEach((p, i) => S.set(p, i * 16));
  return { S, n: P.length };
}

test('surface training flattens splats to discs and makes opacities decisive', () => {
  const S = new Float32Array(16 * 2);
  S.set([0, 0, 0, 0.5, Math.log(0.1), Math.log(0.08), Math.log(0.06)], 0);
  S.set([0, 0, 0, -0.5, Math.log(0.1), Math.log(0.1), Math.log(0.1)], 16);
  for (let t = 0; t < 2000; t++) { surfaceStep(S, 0, 0.01, 0.003); surfaceStep(S, 16, 0.01, 0.003); }
  // the thinnest size goes down to a twentieth of the middle one, and no further; the others alone
  assert.ok(Math.abs(Math.exp(S[6]) / Math.exp(S[5]) - FLAT) < 1e-6);
  assert.ok(Math.abs(Math.exp(S[4]) - 0.1) < 1e-6 && Math.abs(Math.exp(S[5]) - 0.08) < 1e-6);
  assert.ok(S[3] > 5 && S[16 + 3] < -5, 'over half: solid; under: fades away');
  // the schedule: nothing early, flattening from 15 %, opacities only after the last reset (60 %)
  assert.deepEqual(surfaceRates(SURFACE_TRAINING, 100, 4200), { flat: 0, solid: 0 });
  assert.equal(surfaceRates(SURFACE_TRAINING, 2000, 4200).solid, 0);
  assert.ok(surfaceRates(SURFACE_TRAINING, 2000, 4200).flat === SURFACE_TRAINING.flat);
  assert.equal(surfaceRates(SURFACE_TRAINING, 4200, 4200).solid, SURFACE_TRAINING.solid);
});

test('the surface generation is Adaptive+ (paged photos, quarters, phone budget) with surface training', () => {
  const Q = SPLATS.meshReady, A = SPLATS.adaptivePlus;
  assert.ok(Q.plus && Q.meshReady && Q.surface && Q.adaptive);
  assert.deepEqual(Q.phone, A.phone);
  assert.equal(Q.maxN, A.maxN);
});

test('flat splats become a mesh of the yard and the shed, coloured from the splats', () => {
  const { S, n } = shed();
  const P = splatPoints(S, n);
  assert.ok(P.flat > 0.99);
  // normals face up on the ground and roof, outward on the walls
  const M = meshSplats(S, n, { maxTris: 60000 });
  assert.ok(M.nt > 500 && M.nt <= 60000, `${M.nt} triangles`);
  let roof = 0, ground = 0, wall = 0, red = 0, green = 0;
  for (let v = 0; v < M.nv; v++) {
    const x = M.pos[3 * v], y = M.pos[3 * v + 1], z = M.pos[3 * v + 2], r = M.rgba[4 * v], g = M.rgba[4 * v + 1];
    const inside = Math.abs(x) < 1.7 && Math.abs(y) < 1.2, out = Math.abs(x) > 2.5 || Math.abs(y) > 2;
    if (inside && Math.abs(z - 2.5) < 0.15) { roof++; if (r > 150 && g < 100) red++; }
    if (out && Math.abs(z) < 0.15 && Math.abs(x) < 5 && Math.abs(y) < 5) { ground++; if (g > r) green++; }
    if (z > 0.6 && z < 1.9 && Math.abs(Math.abs(x) - 2) < 0.2 && Math.abs(y) < 1.2) wall++;
  }
  assert.ok(roof > 20 && red / roof > 0.9, `roof ${roof}, red ${red}`);
  assert.ok(ground > 50 && green / ground > 0.9, `ground ${ground}, green ${green}`);
  assert.ok(wall > 5, `the shed's walls are in the mesh (${wall} corners)`);
  // a GLB with a colour a corner, y up
  const A = gltfAxes(M.pos);
  const glb = writeGLB({ pos: A.pos, idx: M.idx, rgba: M.rgba, name: 'shed', extras: { offset: A.offset } });
  return glb.arrayBuffer().then((buf) => {
    const { json } = readGLB(buf);
    const prim = json.meshes[0].primitives[0];
    assert.ok(prim.attributes.COLOR_0 != null);
    const acc = json.accessors[prim.attributes.COLOR_0];
    assert.equal(acc.type, 'VEC4'); assert.equal(acc.componentType, 5121); assert.equal(acc.normalized, true); assert.equal(acc.count, M.nv);
    assert.ok(json.accessors[0].max[1] > 2.3 && json.accessors[0].max[1] < 2.8, 'the shed stands 2.5 m up the y axis');
  });
});

test('see-through splats (most of a real surface run) still make the whole surface', () => {
  // the yard's splats each only 30 % solid, so too faint alone, though together they hide what is under them
  const { S, n } = shed();
  for (let i = 0; i < n; i++) if (S[16 * i + 2] < 0.01) S[16 * i + 3] = Math.log(0.3 / 0.7);
  const P = splatPoints(S, n), Q = surfacePoints(S, n);
  // splat by splat the yard has gone; as it looks, it is there
  const yard = (p, k, o) => Math.abs(p[3 * k + 2] + o) < 0.1 && (Math.abs(p[3 * k]) > 3 || Math.abs(p[3 * k + 1]) > 3);
  let a = 0, b = 0;
  for (let k = 0; k < P.n; k++) if (yard(P.xyz, k, P.origin[2])) a++;
  for (let k = 0; k < Q.n; k++) if (yard(Q.xyz, k, Q.origin[2])) b++;
  assert.ok(a < 0.05 * b && b > 5000, `yard points: ${a} from the splats, ${b} from how they look`);
  const M = meshSplats(S, n, { maxTris: 40000 });
  let ground = 0;
  for (let v = 0; v < M.nv; v++) if (Math.abs(M.pos[3 * v + 2]) < 0.15 && Math.abs(M.pos[3 * v]) > 3 && Math.abs(M.pos[3 * v]) < 5) ground++;
  assert.ok(ground > 50, `ground in the mesh (${ground} corners)`);
});
