import { test } from 'node:test';
import assert from 'node:assert/strict';
import { lidarSourcesFor, requestSize, fillHoles, lidarFrom, lidarGround, LIDAR_SOURCES } from '../js/lidar.js';
import { lidarFit } from '../js/lidarfit.js';
import { writeTiff, deflateFloatTile } from '../js/tiff.js';

const box = (la, lo, d = 0.003) => [[la - d, lo - d], [la + d, lo + d]];
const src = (id) => LIDAR_SOURCES.find((p) => p.id === id);

test('lidar: the services for a place, and the size to ask for', () => {
  assert.deepEqual(lidarSourcesFor(box(-27.47, 153.03)).map((p) => p.id), ['qld', 'ga']);
  assert.deepEqual(lidarSourcesFor(box(-35.28, 149.13)).map((p) => p.id), ['ga']);
  assert.deepEqual(lidarSourcesFor(box(52.37, 4.89)).map((p) => p.id), ['nl']);
  assert.deepEqual(lidarSourcesFor(box(51.5, -0.12)).map((p) => p.id), ['ea']);
  assert.deepEqual(lidarSourcesFor(box(40.78, -73.97)).map((p) => p.id), ['us']);
  assert.deepEqual(lidarSourcesFor(box(35.68, 139.76)).map((p) => p.id), []);
  // ~600 m square at 1 m; a 20 km one within the service's limits
  const a = requestSize(src('qld'), box(-27.47, 153.03));
  assert.ok(a.w > 550 && a.w < 650 && a.h > 600 && a.h < 700 && a.res === 1, JSON.stringify(a));
  const b = requestSize(src('qld'), box(-27.47, 153.03, 0.1));
  assert.ok(b.w <= 4096 && b.h <= 2048 && b.w * b.h <= 4e6 + 1e4 && b.res > 5, JSON.stringify(b));
});

test('lidar: holes are filled from around them, far gaps are left', () => {
  const w = 60, h = 40, z = new Float32Array(w * h);
  const P = (i, j) => 10 + 0.1 * i - 0.05 * j;
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) z[j * w + i] = P(i, j);
  for (let j = 10; j < 16; j++) for (let i = 10; i < 16; i++) z[j * w + i] = NaN; // a building
  for (let j = 0; j < h; j++) for (let i = 40; i < w; i++) z[j * w + i] = NaN; // no lidar there
  const have = fillHoles(z, w, h, 5);
  assert.ok(have > 0.6 && have < 0.67);
  for (let j = 10; j < 16; j++) for (let i = 10; i < 16; i++) assert.ok(Math.abs(z[j * w + i] - P(i, j)) < 0.6, `${i},${j}: ${z[j * w + i]} vs ${P(i, j)}`);
  assert.ok(Number.isFinite(z[20 * w + 43]), 'next to the data: filled');
  assert.ok(Number.isNaN(z[20 * w + 55]), 'far from it: left');
});

// a lat/lon GeoTIFF of heights f(lat, lon) over bbox, as a fake service would send it
async function fakeTiff(bbox, f, n = 128) {
  const [[s, w], [nn, e]] = bbox, res = Math.max((e - w) / n, (nn - s) / n), W = Math.ceil((e - w) / res), H = Math.ceil((nn - s) / res);
  const tile = 64, tiles = [];
  for (let ty = 0; ty < Math.ceil(H / tile); ty++) for (let tx = 0; tx < Math.ceil(W / tile); tx++) {
    const t = new Float32Array(tile * tile).fill(-9999);
    for (let y = 0; y < tile; y++) for (let x = 0; x < tile; x++) {
      const i = tx * tile + x, j = ty * tile + y;
      if (i < W && j < H) t[y * tile + x] = f(nn - (j + 0.5) * res, w + (i + 0.5) * res);
    }
    tiles.push(await deflateFloatTile(t, tile, tile));
  }
  const blob = writeTiff({ width: W, height: H, tile, samples: 1, bits: 32, sampleFormat: 3, photometric: 1, predictor: 3, levels: [{ width: W, height: H, tiles }], geo: { epsg: 4326, x0: w, y0: nn, res } });
  return new Uint8Array(await blob.arrayBuffer()).buffer;
}
const answer = (buf, status = 200) => async () => ({ ok: status === 200, status, arrayBuffer: async () => buf });

test('lidar: a service’s heights, its no-data and its errors', async () => {
  const bb = box(-27.47, 153.03), mid = [-27.47, 153.03];
  const truth = (la, lo) => 20 + (la + 27.47) * 1000 + (lo - 153.03) * 500;
  // a building's worth of -9999 near the middle (the Queensland service's no-data)
  const buf = await fakeTiff(bb, (la, lo) => (Math.abs(la - mid[0]) < 0.0002 && Math.abs(lo - mid[1]) < 0.0002 ? -9999 : truth(la, lo)));
  const d = await lidarFrom(src('qld'), bb, { fetchFn: answer(buf) });
  assert.equal(d.lidar, 'qld');
  assert.equal(d.datum, 'AHD');
  assert.ok(d.coverage > 0.99);
  for (const [la, lo] of [mid, [-27.471, 153.031], [-27.4685, 153.0285]]) assert.ok(Math.abs(d.at(la, lo) - truth(la, lo)) < 0.1, `${la},${lo}: ${d.at(la, lo)}`);
  assert.equal(d.at(-27.5, 153.1), null, 'outside');
  await assert.rejects(lidarFrom(src('qld'), bb, { fetchFn: answer(buf, 429) }), /busy/);
  await assert.rejects(lidarFrom(src('qld'), bb, { fetchFn: answer(new TextEncoder().encode('<xml>error</xml>').buffer) }), /did not send/);
});

test('lidar: the next service, and the tiles for what lidar does not cover, lined up', async () => {
  const bb = box(-27.47, 153.03), truth = (la, lo) => 30 + (lo - 153.03) * 2000;
  // Queensland: only the western half (the east is no-data, far from the rest); GA: zeros (none)
  const west = await fakeTiff(bb, (la, lo) => (lo < 153.03 ? truth(la, lo) : -9999));
  const zeros = await fakeTiff(bb, () => 0);
  let calls = 0;
  const fetchFn = async (url) => { calls++; return answer(url.includes('qld.gov.au') ? west : zeros)(); };
  // the tiles: right shape, 4 m off (another datum)
  const fallback = async () => ({ source: 'tiles', resolution: 30, bare: true, at: (la, lo) => truth(la, lo) - 4 });
  const g = await lidarGround(bb, { fetchFn, fallback });
  assert.equal(g.lidar, 'qld');
  assert.equal(calls, 1);
  assert.ok(g.coverage > 0.4 && g.coverage < 0.7, `coverage ${g.coverage}`);
  assert.match(g.source, /the rest from tiles/);
  for (const lo of [153.028, 153.0325]) assert.ok(Math.abs(g.at(-27.47, lo) - truth(-27.47, lo)) < 0.2, `${lo}: ${g.at(-27.47, lo)} vs ${truth(-27.47, lo)}`);
  // GA alone (Canberra): all zeros, so the tiles, saying why
  const c = await lidarGround(box(-35.28, 149.13), { fetchFn, fallback });
  assert.equal(c.lidar, null);
  assert.match(c.source, /no online lidar for this place \(GA 5 m lidar: none here\)/);
  // lidar only: an error instead
  await assert.rejects(lidarGround(box(-35.28, 149.13), { fetchFn, fallback: null }), /no online lidar/);
});

test('lidar fit: the map’s offset and tilt, past trees and roofs', () => {
  const truth = (E, N) => 50 + 0.03 * E + 4 * Math.sin(N / 40);
  // the map: from take-off (−48.5 m), leaning 0.3 m per 100 m east and −0.1 north, with trees
  const tree = (E, N) => ((Math.floor(E / 25) + Math.floor(N / 25)) % 5 === 0 ? 9 : 0);
  let seed = 7;
  const noise = () => { seed = (seed * 16807) % 2147483647; return (seed / 2147483647 - 0.5) * 0.1; };
  const mapAt = (E, N) => truth(E, N) - 48.5 - 0.003 * E + 0.001 * N + tree(E, N) + noise();
  const fit = lidarFit({ mapAt, lidarAt: truth, box: [-150, -100, 150, 100] });
  assert.ok(fit.tiltFitted);
  assert.ok(Math.abs(fit.a - 48.5) < 0.1, `offset ${fit.a}`);
  assert.ok(Math.abs(fit.b - 0.003) < 0.0005 && Math.abs(fit.c + 0.001) < 0.0005, `tilt ${fit.b} ${fit.c}`);
  assert.ok(fit.spread < 0.15, `spread ${fit.spread}`);
  // a small map: the offset alone
  const small = lidarFit({ mapAt, lidarAt: truth, box: [0, 0, 40, 40] });
  assert.equal(small.tiltFitted, false);
  assert.ok(Math.abs(small.a - 48.5) < 0.2, `offset ${small.a}`);
  // no overlap: none
  assert.equal(lidarFit({ mapAt, lidarAt: () => null, box: [0, 0, 40, 40] }), null);
});

test('take-off height from a photo: the camera found on a drawn map, its barometer height taken off', async () => {
  const { renderView, locatePhoto, combineTakeoff, calibShots } = await import('../js/mission/calib.js');
  const { rotationFromYPR, makeIntrinsics } = await import('../js/camera.js');
  const hash = (i, j) => { let h = (i * 374761393 + j * 668265263) | 0; h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; };
  const sm = (t) => t * t * (3 - 2 * t);
  const noise = (x, y) => { const i = Math.floor(x), j = Math.floor(y), u = sm(x - i), v = sm(y - j), a = hash(i, j), b = hash(i + 1, j), c = hash(i, j + 1), d = hash(i + 1, j + 1); return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v; };
  const tex = (E, N) => { let g = 0, f = 0.5, a = 1; for (let o = 0; o < 5; o++) { g += a * noise(E * f, N * f); f *= 2; a *= 0.5; } return 40 + 90 * g; };
  const height = (E, N) => (Math.abs(E) > 150 || Math.abs(N) > 150 ? NaN : 2 * Math.sin(E / 30) + 0.03 * N + (Math.hypot(E - 10, N - 5) < 6 ? 8 : 0));
  const ground = { height, grey: (E, N) => (Number.isFinite(height(E, N)) ? tex(E, N) : null), z0: 0 };
  const W = 480, H = 360, K = makeIntrinsics(W, H, W * 0.75), takeoff = -1.3, got = [];
  // the calibration flight's own shots, from a take-off 60 m south of the mapped point
  for (const q of calibShots([0, -60], [0, 0])) {
    const Ct = [q.e, q.n, takeoff + q.height], Rt = rotationFromYPR(q.heading, q.pitch, 0);
    const photo = renderView(K, Rt, Ct, W, H, ground).G.map((v) => (Number.isFinite(v) ? v : 0));
    // the guess: GPS 3 m off, take-off taken as level with the map's 0, gimbal 2° off
    const r = locatePhoto(photo, W, H, K, [q.e + 3, q.n - 2, q.height], rotationFromYPR(q.heading + 2, q.pitch + 1.5, 0.5), ground, { radius: [16, 6, 3] });
    assert.ok(!r.fail, r.fail);
    assert.ok(Math.hypot(r.C[0] - Ct[0], r.C[1] - Ct[1]) < 0.3, `position ${r.C} vs ${Ct}`);
    got.push({ z: r.C[2] - q.height, sz: r.sigma[2] });
  }
  const B = combineTakeoff(got);
  assert.equal(B.n, 3);
  assert.ok(Math.abs(B.z - takeoff) < 0.1, `take-off ${B.z}`);
  // a photo of somewhere else: said so
  const off = locatePhoto(new Float32Array(W * H).fill(100), W, H, K, [900, 900, 40], rotationFromYPR(0, -90, 0), ground);
  assert.match(off.fail, /does not look at the mapped area/);
});
