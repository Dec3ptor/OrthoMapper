import { test } from 'node:test';
import assert from 'node:assert/strict';
import { planTiles, areaSplats, ownSplats, joinParts, mergeSplats, areaViews, areaCloud, photoDetail, siteBox, MARGIN } from '../js/areas.js';
import { SF, quatRot } from '../js/splat.js';

const box = [0, 0, 0, 120, 80, 10];

test('a phone gets more, smaller areas for the same detail, not less detail', () => {
  const g = 0.015, photoSide = 8064;
  const desk = planTiles(box, { detail: 'full', side: 2000, g, photoSide, maxN: areaSplats(16384, 1.5e6, false), maxAreas: 400 });
  const phone = planTiles(box, { detail: 'full', side: 1440, g, photoSide, maxN: areaSplats(2048, 3.75e5, true), maxAreas: 400 });
  assert.equal(desk.t, g); assert.equal(phone.t, g, 'both down to the photos\' own pixels');
  assert.ok(phone.areas.length > 2 * desk.areas.length, `${phone.areas.length} areas on a phone, ${desk.areas.length} on a desktop`);
  // each area (with its margins) within the training size and the splat budget
  for (const P of [desk, phone]) {
    const wide = Math.max(P.W, P.H) * (1 + 2 * MARGIN) / P.t;
    assert.ok(0.4 * wide * wide <= P.maxN * 1.25, 'splats an area needs within what it holds');
  }
  // too many: the detail is lowered to keep within the most areas
  const few = planTiles(box, { detail: 'full', side: 1440, g, photoSide, maxN: 3.75e5, maxAreas: 9 });
  assert.ok(few.areas.length <= 9 && few.capped && few.t > g);
  // x2: about twice the detail of one training over the site
  const x2 = planTiles(box, { detail: 'x2', side: 2000, g, photoSide, maxN: 1.5e6 });
  assert.ok(Math.abs(x2.gain - 2) < 0.01 && x2.areas.length >= 2 && x2.areas.length <= 9, `${x2.areas.length} areas`);
});

test('areas own every point once, and train with a margin', () => {
  const P = planTiles(box, { detail: 'x4', side: 2000, g: 0.015, photoSide: 8064, maxN: 1.5e6 });
  const n = 5000, S = new Float32Array(SF * n);
  for (let i = 0; i < n; i++) { S[SF * i] = -20 + Math.random() * 160; S[SF * i + 1] = -20 + Math.random() * 120; S[SF * i + 8] = 1; }
  const parts = P.areas.map((a) => ownSplats(S, n, a.own));
  assert.equal(parts.reduce((s, p) => s + p.n, 0), n, 'nothing lost or doubled, even outside the site');
  const J = joinParts(parts);
  assert.equal(J.n, n);
  const inner = P.areas.find((a) => Number.isFinite(a.own[0]) && Number.isFinite(a.own[2])) || P.areas[0];
  assert.ok(inner.box[0] < inner.own[0] || !Number.isFinite(inner.own[0]));
});

test('the photos that see an area', () => {
  const cloud = { n: 400, xyz: new Float32Array(1200) };
  for (let i = 0; i < 400; i++) { cloud.xyz[3 * i] = (i % 20) * 5; cloud.xyz[3 * i + 1] = Math.floor(i / 20) * 5; }
  // cameras straight down over a grid, 40 m up, 60° view
  const views = [];
  for (let x = 0; x <= 100; x += 20) for (let y = 0; y <= 100; y += 20) views.push({ K: { f: 1000, w: 1600, h: 1200, cx: 800, cy: 600 }, R: [1, 0, 0, 0, -1, 0, 0, 0, -1], C: [x, y, 40] });
  assert.ok(Math.abs(photoDetail(views, [50, 50, 0]) - 0.04) < 1e-9);
  const area = { own: [0, 0, 30, 30], box: [-5, -5, 35, 35] };
  const keep = areaViews(views, cloud, area);
  assert.ok(keep.length >= 8 && keep.length < views.length);
  for (const i of keep) assert.ok(views[i].C[0] <= 60 && views[i].C[1] <= 60, 'only photos near it');
  const c = areaCloud(cloud, area);
  assert.ok(c.n > 0 && c.n < cloud.n);
  const b = siteBox(cloud);
  assert.ok(b[0] >= 0 && b[3] <= 95);
});

test('merging keeps the look: one cube of splats becomes their spread, cover and colour', () => {
  // a 1 m square of 400 flat red discs, 5 cm apart, each 3 cm, half opaque
  const n = 400, S = new Float32Array(SF * n);
  for (let i = 0; i < n; i++) {
    const o = SF * i;
    S[o] = (i % 20) * 0.05; S[o + 1] = Math.floor(i / 20) * 0.05; S[o + 2] = 0;
    S[o + 3] = 0; S[o + 4] = S[o + 5] = Math.log(0.03); S[o + 6] = Math.log(0.002);
    S[o + 8] = 1; S[o + 12] = 0.9; S[o + 13] = 0.1; S[o + 14] = 0.1;
  }
  const M = mergeSplats(S, n, 4);
  assert.ok(M.n >= 2 && M.n <= 9, `${M.n} merged`);
  for (let q = 0; q < M.n; q++) {
    const o = SF * q;
    assert.ok(Math.abs(M.S[o + 12] - 0.9) < 1e-5 && Math.abs(M.S[o + 2]) < 1e-6);
    const R = quatRot(M.S[o + 8], M.S[o + 9], M.S[o + 10], M.S[o + 11]);
    // the thin axis still points up, and the cover stays solid (overlapping discs)
    const s = [M.S[o + 4], M.S[o + 5], M.S[o + 6]].map(Math.exp), thin = s.indexOf(Math.min(...s));
    assert.ok(Math.abs(Math.abs(R[6 + thin]) - 1) < 1e-3, 'flat, facing up');
    assert.ok(1 / (1 + Math.exp(-M.S[o + 3])) > 0.5);
    assert.ok(Math.max(...s) > 0.06, 'as wide as the part of the square it stands for');
  }
  // fewer than asked for: as they are
  assert.equal(mergeSplats(S, n, 1000).n, n);
});
