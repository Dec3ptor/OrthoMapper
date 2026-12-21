import test from 'node:test';
import assert from 'node:assert/strict';
import { splatGrid, gather, lookAt, objectCameras, drawObject, splatPicture, VIEW } from '../js/objectViews.js';
import { SF, logit, renderCPU } from '../js/splat.js';

// a 2 m red cube of splats on a 20 m green ground
function scene() {
  const out = [];
  const put = (x, y, z, s, rgb) => out.push(x, y, z, logit(0.9), Math.log(s), Math.log(s), Math.log(s), 0, 1, 0, 0, 0, ...rgb, 0);
  for (let x = -10; x <= 10; x += 0.25) for (let y = -10; y <= 10; y += 0.25) put(x, y, 0, 0.15, [0.2, 0.6, 0.2]);
  for (let x = -1; x <= 1; x += 0.2) for (let y = -1; y <= 1; y += 0.2) for (let z = 0.2; z <= 2; z += 0.2) put(x, y, z, 0.12, [0.9, 0.1, 0.1]);
  return { S: Float32Array.from(out), n: out.length / SF };
}
const project = (cam, p) => {
  const d = [p[0] - cam.C[0], p[1] - cam.C[1], p[2] - cam.C[2]], R = cam.R;
  const X = R[0] * d[0] + R[1] * d[1] + R[2] * d[2], Y = R[3] * d[0] + R[4] * d[1] + R[5] * d[2], Z = R[6] * d[0] + R[7] * d[1] + R[8] * d[2];
  return [cam.f * X / Z + cam.cx, cam.f * Y / Z + cam.cy, Z];
};

test('object cameras: above (north up) and three sides, each looking at the thing', () => {
  const cams = objectCameras([5, 3, 1], 2);
  assert.equal(cams.length, 4);
  for (const c of cams) {
    const [u, v, Z] = project(c, [5, 3, 1]);
    assert.ok(Math.abs(u - VIEW / 2) < 1e-6 && Math.abs(v - VIEW / 2) < 1e-6 && Z > 0);
    // the ball round it fits in the picture
    const e = project(c, [5 + 2, 3, 1]), f = project(c, [5, 3 + 2, 1]);
    for (const [a, b] of [e, f]) assert.ok(a > 0 && a < VIEW && b > 0 && b < VIEW);
  }
  // from above: north is up the picture, east to the right
  const top = cams[0], n = project(top, [5, 4, 1]), east = project(top, [6, 3, 1]);
  assert.ok(n[1] < VIEW / 2 && east[0] > VIEW / 2);
  // from the side: higher is up the picture
  const up = project(cams[1], [5, 3, 2]);
  assert.ok(up[1] < VIEW / 2);
  assert.ok(Math.abs(lookAt([0, 0, 10], [0, 0, 0], 100).R[8] + 1) < 1e-9);
});

test('the splats near a thing, from the grid', () => {
  const { S, n } = scene(), g = splatGrid(S, n, 1);
  const ids = gather(g, S, [-1.5, -1.5, 1.5, 1.5]);
  let brute = 0; for (let i = 0; i < n; i++) if (Math.abs(S[i * SF]) <= 1.5 && Math.abs(S[i * SF + 1]) <= 1.5) brute++;
  assert.equal(ids.length, brute);
  assert.ok(ids.every((i) => Math.abs(S[i * SF]) <= 1.5 && Math.abs(S[i * SF + 1]) <= 1.5));
});

test('drawn from the side: the cube in the middle, red; the rest faded to grey', () => {
  const { S, n } = scene(), g = splatGrid(S, n, 1);
  const ids = gather(g, S, [-4, -4, 4, 4]), member = (i) => S[i * SF + 2] > 0.1;
  const cams = objectCameras([0, 0, 1], Math.hypot(1, 1, 1));
  for (const cam of cams) {
    const rgb = drawObject(S, ids, member, cam), at = (u, v) => [...rgb.subarray(3 * (v * VIEW + u), 3 * (v * VIEW + u) + 3)];
    const [r, gg, b] = at(VIEW / 2, VIEW / 2);
    assert.ok(r > 180 && gg < 80 && b < 80, `centre ${[r, gg, b]}`);
    // the ground (not part of it) is drawn, but faded towards grey: no strong green left
    let green = 0; for (let p = 0; p < VIEW * VIEW; p++) if (rgb[3 * p + 1] > rgb[3 * p] + 60) green++;
    assert.equal(green, 0);
  }
  // with every splat its own, the ground shows green
  const all = drawObject(S, ids, () => true, cams[1]);
  let green = 0; for (let p = 0; p < VIEW * VIEW; p++) if (all[3 * p + 1] > all[3 * p] + 60) green++;
  assert.ok(green > 1000);
});

test('the quick picture is the trainer\'s picture (renderCPU)', () => {
  // random splats, some overlapping heavily (pixels that fill up), seen at an angle
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const n = 3000, S = new Float64Array(n * SF);
  for (let i = 0; i < n; i++) {
    const o = i * SF;
    S[o] = rnd() * 4 - 2; S[o + 1] = rnd() * 4 - 2; S[o + 2] = rnd() * 2; S[o + 3] = logit(0.05 + 0.9 * rnd());
    for (let k = 4; k < 7; k++) S[o + k] = Math.log(0.02 + 0.2 * rnd());
    const q = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5, rnd() - 0.5], L = Math.hypot(...q); for (let k = 0; k < 4; k++) S[o + 8 + k] = q[k] / L;
    S[o + 12] = rnd(); S[o + 13] = rnd(); S[o + 14] = rnd();
  }
  for (const cam of objectCameras([0, 0, 1], 2.5, { size: 96 })) {
    const bg = [0.5, 0.5, 0.5], ref = renderCPU(S, n, cam, bg).img, mine = splatPicture(S, n, cam, bg);
    let worst = 0; for (let p = 0; p < ref.length; p++) worst = Math.max(worst, Math.abs(Math.round(255 * ref[p]) - mine[p]));
    assert.ok(worst <= 1, `differs by ${worst} of 255`);
  }
});
