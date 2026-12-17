import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  lineLength, polygonArea, perimeter, profile, pointsNearLine, areaStats, crossSections, transects, acrossBearing,
  niceStep, contourInterval, isoSegments, joinSegments, contourLines, levelsBetween, writeDXF, PLANT, profileSVG, slopeShade,
} from '../js/measure.js';

const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg ?? ''} ${a} vs ${b} (±${tol})`);

test('lengths and areas on the flat', () => {
  near(lineLength([[0, 0], [3, 4], [3, 10]]), 11, 1e-12);
  near(polygonArea([[0, 0], [10, 0], [10, 5], [0, 5]]), 50, 1e-12);
  near(polygonArea([[0, 0], [0, 5], [10, 5], [10, 0]]), 50, 1e-12, 'either winding');
  near(perimeter([[0, 0], [3, 0], [3, 4]]), 12, 1e-12);
});

test('profile along a ramp: climb, length along the ground, slope', () => {
  const P = profile([[0, 0], [60, 0], [100, 0]], (E) => 0.1 * E + 2, { step: 0.5 });
  near(P.length, 100, 1e-9);
  near(P.length3d, 100 * Math.sqrt(1.01), 1e-6);
  near(P.climb, 10, 1e-9); near(P.descent, 0, 1e-12);
  near(P.zmin, 2, 1e-9); near(P.zmax, 12, 1e-9);
  near(P.maxSlope, 0.1, 1e-9);
  assert.ok(P.d.includes(60), 'the corner is a sample');
  // down and up again: a V
  const V = profile([[0, 0], [40, 0]], (E) => Math.abs(E - 20) * 0.5, { step: 0.25 });
  near(V.climb, 10, 1e-9); near(V.descent, 10, 1e-9); near(V.zmin, 0, 1e-9); near(V.d[V.iMin], 20, 1e-9);
});

test('cloud points near a line: distance along it and side', () => {
  const xyz = [5, 0.3, 1, 5, -0.3, 2, 15, 0.1, 3, 5, 2, 9, -3, 0, 4];
  const r = pointsNearLine([[0, 0], [10, 0], [10, 10]], Float64Array.from(xyz), 5, 0.5);
  assert.deepEqual(r.z, [1, 2]);
  near(r.d[0], 5, 1e-12);
  assert.ok(r.off[0] < 0 && r.off[1] > 0, 'left is negative (north of an eastward line), right positive');
});

test('volume of a cone on flat and on sloping ground, with each base', () => {
  const cone = (E, N) => Math.max(0, 5 - Math.hypot(E, N));
  const sq = [[-10, -10], [10, -10], [10, 10], [-10, 10]];
  const V = (Math.PI * 25 * 5) / 3;
  const a = areaStats(sq, cone);
  near(a.area, 400, 1e-9); near(a.perimeter, 80, 1e-9);
  near(a.cut, V, V * 0.01, 'cone volume');
  near(a.fill, 0, 1e-6);
  // base at 1 m: the cone above it (r 4, h 4), and the space below it everywhere else
  const b = areaStats(sq, cone, { base: 'custom', baseZ: 1 });
  near(b.cut, (Math.PI * 16 * 4) / 3, 0.7);
  near(b.fill, 400 - 25 * Math.PI + (14 * Math.PI) / 3, 0.7);
  // on a slope: the base fitted through the edge takes the slope away
  const tilt = (E, N) => 0.05 * E + 0.02 * N + 3 + cone(E, N);
  const c = areaStats(sq, tilt);
  near(c.cut, V, V * 0.01, 'cone on a slope');
  near(c.base.a, 0.05, 1e-3); near(c.base.b, 0.02, 1e-3);
  const low = areaStats(sq, tilt, { base: 'lowest' });
  assert.ok(low.cut > c.cut + 100, 'a level base at the lowest point counts the slope too');
  // surface area of a plane: plan area × sqrt(1 + slope²)
  const pl = areaStats([[0, 0], [30, 0], [30, 20], [0, 20]], (E) => 0.1 * E);
  near(pl.surfaceArea, 600 * Math.sqrt(1.01), 0.01);
  // a concave polygon: an L
  const Lp = areaStats([[0, 0], [20, 0], [20, 10], [10, 10], [10, 20], [0, 20]], () => 1, { base: 'custom', baseZ: 0 });
  near(Lp.area, 300, 1e-9); near(Lp.cut, 300, 1e-6);
});

test('cross-sections square to a bent line, left to right', () => {
  const S = crossSections([[0, 0], [50, 0], [50, 30]], 10, 8);
  assert.deepEqual(S.map((s) => s.chainage), [0, 10, 20, 30, 40, 50, 60, 70, 80]);
  // first leg runs east: sections run north (left) to south (right)
  assert.deepEqual(S[1].a, [10, 4]); assert.deepEqual(S[1].b, [10, -4]);
  // second leg runs north: sections run west to east
  const s = S.find((x) => x.chainage === 70);
  near(s.a[0], 46, 1e-9); near(s.a[1], 20, 1e-9); near(s.b[0], 54, 1e-9);
  assert.equal(crossSections([[0, 0], [25, 0]], 10, 4).map((x) => x.chainage).join(), '0,10,20,25');
});

test('transects across a long rectangle', () => {
  const rect = [[0, 0], [100, 0], [100, 20], [0, 20]];
  const br = acrossBearing(rect);
  assert.ok(br < 1 || br > 179, `across a long east-west area runs north-south (${br})`);
  const T = transects(rect, 10);
  assert.equal(T.lines.length, 10);
  for (const l of T.lines) near(Math.hypot(l.b[0] - l.a[0], l.b[1] - l.a[1]), 20, 1e-6);
  assert.deepEqual(T.lines.map((l) => Math.round(l.a[0] * 1000) / 1000), [5, 15, 25, 35, 45, 55, 65, 75, 85, 95], 'centred, half a spacing in');
  // given a direction: east-west lines, 5 m apart
  const T2 = transects(rect, 5, 90);
  assert.deepEqual(T2.lines.map((l) => Math.round(l.a[1] * 1000) / 1000).sort((a, b) => a - b), [2.5, 7.5, 12.5, 17.5]);
  for (const l of T2.lines) near(Math.abs(l.b[0] - l.a[0]), 100, 1e-6);
  // a diamond: no slivers at the tips
  const D = transects([[0, -50], [10, 0], [0, 50], [-10, 0]], 9, 90);
  assert.ok(D.lines.every((l) => Math.abs(l.b[0] - l.a[0]) >= 0.2 * 20 - 1e-9));
});

test('scales and contour intervals', () => {
  assert.equal(niceStep(10, 5), 2);
  assert.equal(niceStep(7.3, 6), 2);
  assert.equal(niceStep(0.9, 6), 0.2);
  assert.equal(contourInterval(100, 112), 1);
  assert.equal(contourInterval(0, 0.5), 0.1);
  assert.deepEqual(levelsBetween(1.2, 3.1, 0.5), [1.5, 2, 2.5, 3]);
});

test('contours: rings round a cone, straight lines on a slope, cut at the mask', () => {
  const w = 61, h = 61, cell = 0.25, x0 = -7.5, y0 = -7.5;
  const z = new Float32Array(w * h);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) z[j * w + i] = Math.max(0, 5 - Math.hypot(x0 + i * cell, y0 + j * cell));
  const [c1, c3] = contourLines({ x0, y0, cell, w, h, z }, [1, 3]);
  assert.equal(c1.lines.length, 1); assert.ok(c1.lines[0].closed);
  for (const [x, y] of c1.lines[0].pts) near(Math.hypot(x, y), 4, 0.03, 'ring at 1 m');
  for (const [x, y] of c3.lines[0].pts) near(Math.hypot(x, y), 2, 0.03, 'ring at 3 m');
  // a slope with half the grid masked out: open lines that stop at the mask
  const zp = new Float32Array(w * h), valid = new Uint8Array(w * h);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) { zp[j * w + i] = i * 0.1; valid[j * w + i] = j < 30 ? 1 : 0; }
  const lines = joinSegments(isoSegments(zp, w, h, 2.05, valid));
  assert.equal(lines.length, 1); assert.ok(!lines[0].closed);
  for (const [x] of lines[0].pts) near(x, 20.5, 1e-6);
  assert.equal(lines[0].pts.length, 30);
  // a saddle: the cell mean decides which corners join; every segment is used once
  const sad = joinSegments(isoSegments([1, 0, 1, 0, 1, 0, 1, 0, 1], 3, 3, 0.5));
  assert.equal(sad.reduce((n, l) => n + l.pts.length, 0) > 0, true);
});

test('DXF of contour polylines', () => {
  const d = writeDXF([{ layer: 'CONTOUR', pts: [[1, 2, 3], [4, 5, 3]], closed: false }, { layer: 'CONTOUR', pts: [[0, 0, 1], [1, 0, 1], [1, 1, 1]], closed: true }]);
  const L = d.trim().split('\r\n');
  assert.deepEqual(L.slice(0, 4), ['0', 'SECTION', '2', 'ENTITIES']);
  assert.deepEqual(L.slice(-4), ['0', 'ENDSEC', '0', 'EOF']);
  assert.equal(L.filter((x) => x === 'VERTEX').length, 5);
  assert.equal(L.filter((x) => x === 'SEQEND').length, 2);
});

test('plant indices, slope and shading, the chart', () => {
  assert.ok(PLANT.vari.f(60, 140, 50) > 0.4 && PLANT.gli.f(60, 140, 50) > 0.2, 'green leaves');
  near(PLANT.vari.f(120, 120, 120), 0, 1e-12); near(PLANT.gli.f(120, 120, 120), 0, 1e-12);
  assert.ok(PLANT.vari.f(150, 110, 80) < 0, 'bare soil');
  // shading: the light comes from the north-west
  const w = 5, h = 5, mk = (s) => { const z = new Float32Array(w * h); for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) z[j * w + i] = s * i; return { w, h, cell: 1, z }; };
  const up = slopeShade(mk(1), 1), dn = slopeShade(mk(-1), 1);
  near(up.slope[12], 45, 1e-4);
  assert.ok(up.shade[12] > dn.shade[12] + 0.5, 'rising to the east faces west, towards the light');
  const { svg, frame } = profileSVG({ x: [0, 5, 10], y: [3, 4, 3.5], dots: { x: [2], y: [3.6] }, refs: [{ x: 5, label: 'centre' }] });
  assert.ok(svg.startsWith('<svg') && svg.endsWith('</svg>'));
  assert.ok(frame.y0 <= 3 && frame.y1 >= 4 && frame.x1 === 10);
});
