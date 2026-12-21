import { test } from 'node:test';
import assert from 'node:assert/strict';
import { rotVec } from '../js/gpusplat.js';

test('a turn by a vector: a rotation, about that axis, by its length', () => {
  const R = rotVec(0.1, -0.2, 0.3), a = Math.hypot(0.1, -0.2, 0.3);
  // orthonormal, determinant 1
  for (let r = 0; r < 3; r++) for (let s = 0; s < 3; s++) {
    const d = R[3 * r] * R[3 * s] + R[3 * r + 1] * R[3 * s + 1] + R[3 * r + 2] * R[3 * s + 2];
    assert.ok(Math.abs(d - (r === s ? 1 : 0)) < 1e-12);
  }
  // the axis stays; the angle is the length
  const k = [0.1 / a, -0.2 / a, 0.3 / a], Rk = [0, 1, 2].map((r) => R[3 * r] * k[0] + R[3 * r + 1] * k[1] + R[3 * r + 2] * k[2]);
  assert.ok(Rk.every((v, i) => Math.abs(v - k[i]) < 1e-12));
  assert.ok(Math.abs(Math.acos((R[0] + R[4] + R[8] - 1) / 2) - a) < 1e-12);
  // small: I + [θ]×
  const S = rotVec(1e-13, 0, 0);
  assert.deepEqual(S, [1, -0, 0, 0, 1, -1e-13, -0, 1e-13, 1]);
});
