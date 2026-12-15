import test from 'node:test';
import assert from 'node:assert/strict';
import { meshDSM, projectDSM } from '../js/meshdsm.js';

// a 40 × 40 m ground, a box building 10 × 10 m, 6 m tall (roof and one wall), one stray point 20 m
// up, placed at (100, 200) in the map's frame; the map's own (spiky) surface around it at -3 m
function scene() {
  const pos = [], idx = [];
  const quad = (a, b, c, d) => { const o = pos.length / 3; pos.push(...a, ...b, ...c, ...d); idx.push(o, o + 1, o + 2, o, o + 2, o + 3); };
  quad([0, 0, 0], [40, 0, 0], [40, 40, 0], [0, 40, 0]);
  quad([15, 15, 6], [25, 15, 6], [25, 25, 6], [15, 25, 6]);
  quad([15, 15, 0], [25, 15, 0], [25, 15, 6], [15, 15, 6]);
  pos.push(30, 30, 20); idx.push(0, 0, 0);
  const mesh = { pos: new Float32Array(pos), idx: new Uint32Array(idx), nv: pos.length / 3, nt: idx.length / 3, origin: [100, 200], step: 0.5 };
  const z = new Float32Array(61 * 61).fill(-3);
  for (let k = 0; k < z.length; k += 23) z[k] = 25; // spikes
  return { mesh, base: { x0: 90, y0: 190, cell: 1, w: 61, h: 61, z } };
}

test('height map from the full 3D model: roof, ground, gaps from the map, no stray spike', () => {
  const { mesh, base } = scene();
  const S = meshDSM(mesh, { base });
  const at = (x, y) => S.z[Math.round((y - S.y0) / S.cell) * S.w + Math.round((x - S.x0) / S.cell)];
  assert.equal(S.cell, 0.5);
  assert.equal(S.x0, 90); assert.equal(S.w, 121);
  assert.equal(at(120, 220), 6);
  assert.equal(at(115.5, 215.5), 6);
  assert.equal(at(105, 205), 0);
  assert.equal(at(139, 239), 0);
  assert.equal(at(130, 230), 0); // the stray point
  // outside the model: the map's own shape, lifted onto the model's ground (3 m up here)
  assert.ok(Math.abs(at(95, 195) - 0) < 0.05, at(95, 195));
  assert.ok(Math.abs(at(145, 245) - 0) < 0.05, at(145, 245));
  assert.ok(S.filled > 0.4 && S.filled < 0.6, S.filled);
  assert.ok(S.fromModel);
  for (const v of S.z) assert.ok(Number.isFinite(v));
});

test('height map from the model: kept until the model changes; none without one', () => {
  const { mesh, base } = scene();
  const p = { recon: { surface: base }, cache3d: { fullMesh: { mesh } } };
  const S = projectDSM(p);
  assert.ok(S?.fromModel);
  assert.equal(projectDSM(p), S);
  p.cache3d.fullMesh = { mesh: { ...mesh } };
  assert.notEqual(projectDSM(p), S);
  assert.equal(projectDSM({ recon: { surface: base }, cache3d: {} }), null);
});
