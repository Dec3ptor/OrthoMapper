import { test } from 'node:test';
import assert from 'node:assert/strict';
import { coverageMask, heightFn } from '../js/surface.js';
import { fillInvalid } from '../js/render.js';
import { rng } from '../js/linalg.js';

// tie points scattered over a 100 m square, none in a 16 m disc at the centre, plus one stray point far out
function cloud() {
  const r = rng(7), pts = [];
  while (pts.length < 3 * 6000) {
    const x = r() * 100 - 50, y = r() * 100 - 50;
    if (x * x + y * y < 8 * 8) continue;
    pts.push(x, y, 0);
  }
  pts.push(140, 140, 0);
  return { xyz: Float64Array.from(pts), n: pts.length / 3 };
}
const bounds = { x0: -80, y0: -80, x1: 160, y1: 160 };

test('coverage mask: tie-point area with its holes, trimmed to what the photos see', () => {
  const { xyz, n } = cloud();
  const inside = (m, x, y) => heightFn(m)(x, y) >= 0.5;
  const m = coverageMask(xyz, n, bounds);
  assert.ok(m);
  assert.ok(inside(m, 0, 0), 'a hole in the tie points stays inside the map (it is a gap to fill)');
  assert.ok(inside(m, 30, -40) && inside(m, -49, 0));
  assert.ok(!inside(m, -65, 0) && !inside(m, 0, 70), 'nothing far past the points');
  assert.ok(!inside(m, 140, 140), 'a stray point does not make an island');
  // photos see only x < 20: the outline is pulled in there, an unseen disc in the middle stays inside
  const t = coverageMask(xyz, n, bounds, { sees: (x, y) => x < 20 && Math.hypot(x + 20, y) > 6 });
  assert.ok(inside(t, 10, 0) && !inside(t, 25, 0) && !inside(t, 40, 30));
  assert.ok(inside(t, -20, 0), 'an enclosed spot no photo sees is still inside');
});

test('fillInvalid: smooth fill of a hole from its surroundings', () => {
  const w = 64, h = 64, ch = new Float32Array(w * h), mask = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const hole = (x - 32) ** 2 + (y - 32) ** 2 < 20 ** 2;
    mask[y * w + x] = hole ? 0 : 1;
    ch[y * w + x] = hole ? 0 : 2 * x;
  }
  fillInvalid(ch, mask, w, h);
  let step = 0;
  for (let y = 14; y < 50; y++) for (let x = 14; x < 50; x++) step = Math.max(step, Math.abs(ch[y * w + x] - ch[y * w + x - 1]));
  assert.ok(step < 5, `no blocks (largest step ${step.toFixed(1)} for a ramp of 2 per pixel)`);
  assert.ok(ch[32 * w + 32] > 40 && ch[32 * w + 32] < 90, 'the centre takes a value between the two sides');
});
