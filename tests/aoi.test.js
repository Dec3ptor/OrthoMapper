import { test } from 'node:test';
import assert from 'node:assert/strict';
import { insideFn, edgeDistance, photosForArea, clipGrid, areaGrid, geojsonArea } from '../js/aoi.js';
import { heightFn } from '../js/surface.js';
import { renderChunk } from '../js/render.js';
import { makeIntrinsics, rotationFromYPR } from '../js/camera.js';
import { lonLatToPx, mercPixelSize, pxToLonLat, LocalFrame } from '../js/geo.js';

// an L-shaped (concave) area: the square 0..40 without its top-right quarter
const ELL = [[0, 0], [40, 0], [40, 20], [20, 20], [20, 40], [0, 40]];

test('inside test: concave polygon, either winding', () => {
  for (const poly of [ELL, ELL.slice().reverse()]) {
    const f = insideFn(poly);
    assert.ok(f(10, 10) && f(30, 10) && f(10, 30));
    assert.ok(!f(30, 30), 'the cut-out corner is outside');
    assert.ok(!f(-1, 10) && !f(10, 41) && !f(50, 50));
  }
  assert.equal(edgeDistance(ELL, 30, 30), 10);
  assert.equal(edgeDistance(ELL, 10, 10), 10);
});

test('photos for an area: the most central photos for every spot, not every photo that reaches it', () => {
  // 60 × 45 m footprints every 18 m across and 9 m along the lines (70% side, 80% front overlap)
  const feet = new Map(), cen = new Map();
  let id = 0;
  for (let j = 0; j < 30; j++) for (let i = 0; i < 14; i++) {
    const x = i * 18, y = j * 9;
    feet.set(id, [[x - 30, y - 22.5], [x + 30, y - 22.5], [x + 30, y + 22.5], [x - 30, y + 22.5]]);
    cen.set(id++, [x, y]);
  }
  const area = [[110, 120], [140, 120], [140, 150], [110, 150]];
  const { ids, margin } = photosForArea(feet, area);
  assert.ok(Math.abs(margin - 5.2) < 0.1, `a tenth of the footprint size (${margin})`);
  const all = photosForArea(feet, area, { perSpot: Infinity }).ids;
  const sees = (k, x, y) => insideFn(feet.get(k))(x, y);
  for (let y = 120; y <= 150; y += 2.5) for (let x = 110; x <= 140; x += 2.5) {
    const seeing = [...feet.keys()].filter((k) => sees(k, x, y));
    assert.ok(seeing.every((k) => all.has(k)), 'Infinity keeps every photo that sees the area');
    const kept = seeing.filter((k) => ids.has(k));
    assert.ok(kept.length >= Math.min(4, seeing.length) - 1, `${x},${y}: ${kept.length} of ${seeing.length} photos kept`);
    const best = seeing.sort((a, b) => Math.hypot(x - cen.get(a)[0], y - cen.get(a)[1]) - Math.hypot(x - cen.get(b)[0], y - cen.get(b)[1]))[0];
    assert.ok(ids.has(best), `${x},${y}: the photo centred nearest is kept`);
  }
  assert.ok(ids.size < all.size * 0.7, `${ids.size} of the ${all.size} photos that see the area`);
  assert.equal(photosForArea(feet, [[1000, 1000], [1010, 1000], [1010, 1010]]).ids.size, 0);
});

test('coverage cut to the area: the half-way line runs along its edge', () => {
  const cov = { x0: -10, y0: -10, cell: 2, w: 31, h: 31, z: new Float32Array(31 * 31).fill(1), mask: true };
  const m = heightFn(clipGrid(cov, ELL));
  assert.ok(m(10, 10) > 0.99 && m(30, 10) > 0.99, 'inside');
  assert.ok(m(30, 30) < 0.01 && m(-8, 10) < 0.01, 'outside');
  // straight edges: ½ on the edge, either side of it within a fraction of a cell
  for (const [x, y] of [[0, 10], [40, 10], [10, 0], [10, 40], [30, 20], [20, 30]]) assert.ok(Math.abs(m(x, y) - 0.5) < 0.02, `${x},${y}: ${m(x, y)}`);
  assert.ok(m(0.4, 10) > 0.5 && m(-0.4, 10) < 0.5);
  // a mask already narrower than the area is kept
  const narrow = { ...cov, z: cov.z.map((_, k) => ((k % 31) * 2 - 10 < 10 ? 1 : 0)) };
  assert.ok(heightFn(clipGrid(narrow, ELL))(15, 10) < 0.5);
  // from the area alone
  const g = heightFn(areaGrid(ELL, 1));
  assert.ok(g(10, 10) > 0.99 && g(30, 30) < 0.01 && Math.abs(g(40, 10) - 0.5) < 0.02);
});

test('GeoJSON area: first polygon, closing point dropped, latitude first', () => {
  const fc = { type: 'FeatureCollection', features: [{ type: 'Feature', geometry: { type: 'Point', coordinates: [1, 2] } },
    { type: 'Feature', properties: {}, geometry: { type: 'Polygon', coordinates: [[[-92, 46.8], [-91.99, 46.8], [-91.99, 46.81], [-92, 46.8]]] } }] };
  assert.deepEqual(geojsonArea(fc), [[46.8, -92], [46.8, -91.99], [46.81, -91.99]]);
  assert.deepEqual(geojsonArea({ type: 'MultiPolygon', coordinates: [[[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]] }), [[0, 0], [0, 1], [1, 1], [1, 0]]);
  assert.throws(() => geojsonArea({ type: 'Polygon', coordinates: [[[576700, 5188100], [576800, 5188100], [576800, 5188200]]] }), /latitude/);
  assert.throws(() => geojsonArea({ type: 'Point', coordinates: [0, 0] }), /polygon/);
});

test('render: pixels outside the area stay empty', () => {
  const lat0 = 46.84, lon0 = -92, F = new LocalFrame(lat0, lon0, 0);
  const K = makeIntrinsics(400, 300, 300), R = rotationFromYPR(0, -90, 0), C = [0, 0, 50];
  const data = new Uint8ClampedArray(400 * 300 * 4).fill(200);
  const pixels = new Map([[0, { data, w: 400, h: 300, s: 1 }]]);
  const z = 19, [cx, cy] = lonLatToPx(lon0, lat0, z), n = 128;
  const px0 = Math.round(cx) - n / 2, py0 = Math.round(cy) - n / 2;
  const job = {
    z, px0, py0, w: n, h: n, frame: { lat0, lon0, h0: 0 }, surface: { plane: { a: 0, b: 0, c: 0 } },
    images: [{ id: 0, K, R, C }], opts: { blend: 'feather', interp: 'bilinear' },
  };
  const east = (x, y) => { const g = pxToLonLat(px0 + x + 0.5, py0 + y + 0.5, z); return F.toENU(g[1], g[0], 0)[0]; };
  const full = renderChunk(job, pixels);
  assert.equal(full[3], 255);
  assert.equal(full[(n * n - 1) * 4 + 3], 255, 'the photo covers the whole chunk');
  // the west half only
  const cut = renderChunk({ ...job, area: [[-100, -100], [0, -100], [0, 100], [-100, 100]] }, pixels);
  let wrong = 0;
  for (let y = 0; y < n; y += 3) for (let x = 0; x < n; x += 3) {
    const e = east(x, y), a = cut[(y * n + x) * 4 + 3];
    if (Math.abs(e) > mercPixelSize(z, lat0) && (e < 0 ? a !== 255 : a !== 0)) wrong++;
  }
  assert.equal(wrong, 0);
});
