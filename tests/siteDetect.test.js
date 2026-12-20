import { test } from 'node:test';
import assert from 'node:assert/strict';
import { detectSite, siteGeoJSON, pieces, trace } from '../js/siteDetect.js';
import { quatFromZ } from '../js/splat.js';

// A made-up site, in metres, x east and y north: a sloping lawn, a 12 × 8 m house with a 22° gable
// roof (ridge east–west, so the slopes face north and south) and solar panels on its south slope,
// a 6 × 3 m pool and a round tree.
function site({ rng = mulberry(7) } = {}) {
  const P = [];
  // flat splats (6 cm across, 6 mm thick) facing along n: hard surfaces; leaves face every way
  const add = (x, y, z, r, g, b, n = [0, 0, 1]) => { const q = quatFromZ(...n); P.push([x, y, z, 3, Math.log(0.06), Math.log(0.06), Math.log(0.006), 0, ...q, r, g, b, 0]); };
  const any = () => { const z = rng() * 2 - 1, a = rng() * 2 * Math.PI, s = Math.sqrt(1 - z * z); return [s * Math.cos(a), s * Math.sin(a), z]; };
  const ground = (x, y) => 0.02 * x + 0.01 * y; // falls to the west-south-west
  const pitch = 22 * Math.PI / 180;
  for (let x = -20; x <= 20; x += 0.1) for (let y = -20; y <= 20; y += 0.1) {
    const j = (rng() - 0.5) * 0.02;
    const inHouse = x >= -6 && x <= 6 && y >= -4 && y <= 4;
    const inPool = x >= 8 && x <= 14 && y >= 6 && y <= 9;
    if (inHouse) {
      const z = 3 + (4 - Math.abs(y)) * Math.tan(pitch) + j; // eaves 3 m, ridge on y = 0
      const solar = y < -1 && y > -3.2 && x > -4 && x < -0.5;
      const n = [0, -Math.sign(y) * Math.sin(pitch), Math.cos(pitch)]; // roof slopes face north and south
      if (solar) add(x, y, z + ground(x, y) + 0.05, 0.12, 0.16, 0.3, n);
      else add(x, y, z + ground(x, y), 0.55, 0.5, 0.48, n);
    } else if (inPool) add(x, y, ground(x, y) - 0.2 + j, 0.2, 0.6, 0.85);
    else add(x, y, ground(x, y) + j, 0.32 + j, 0.52, 0.26);
  }
  // the tree: a lumpy crown 5 m across, top about 7 m up, at (-12, 10)
  for (let t = 0; t < 9000; t++) {
    const a = rng() * 2 * Math.PI, r = Math.sqrt(rng()) * 2.5, x = -12 + r * Math.cos(a), y = 10 + r * Math.sin(a);
    const z = ground(x, y) + 4.5 + Math.sqrt(Math.max(0, 6.25 - r * r)) + (rng() - 0.5) * 1.2;
    const L = 0.7 + rng() * 0.6; add(x, y, z, 0.2 * L, (0.45 + rng() * 0.1) * L, 0.18 * L, any());
  }
  const S = new Float32Array(P.length * 16);
  P.forEach((p, i) => S.set(p, i * 16));
  return { S, n: P.length };
}
function mulberry(a) { return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

test('finds the house, its roof, its solar panels, the pool and the tree', () => {
  const r = detectSite(site(), { compass: true });
  const of = (t) => r.items.filter((i) => i.type === t);
  const [house] = of('building');
  assert.equal(of('building').length, 1);
  assert.ok(Math.abs(house.area - 96) < 15, `roof area ${house.area}`);
  assert.ok(Math.abs(house.pitch - 22) < 4, `pitch ${house.pitch}`);
  assert.ok(Math.abs(house.ridge - (3 + 4 * Math.tan(22 * Math.PI / 180))) < 0.7, `ridge ${house.ridge}`);
  assert.deepEqual([...house.facing].sort(), ['north', 'south']);
  assert.ok(Math.abs(house.size[0] - 12) < 1.5 && Math.abs(house.size[1] - 8) < 1.5, `size ${house.size}`);
  assert.ok(house.solarArea > 4 && house.solarArea < 11, `solar ${house.solarArea}`);
  const [pool] = of('pool');
  assert.equal(of('pool').length, 1);
  assert.ok(Math.abs(pool.area - 18) < 4, `pool ${pool.area}`);
  assert.ok(of('solar').length >= 1);
  const trees = of('tree');
  assert.ok(trees.length >= 1);
  const big = trees.sort((a, b) => b.area - a.area)[0];
  assert.ok(Math.hypot(big.top[0] + 12, big.top[1] - 10) < 1.5, 'the tree is where it was planted');
  assert.ok(big.height > 5.5 && big.height < 8.5, `tree height ${big.height}`);
  // outlines go round each thing: the house outline's corners sit near the house corners
  for (const [cx, cy] of [[-6, -4], [6, -4], [6, 4], [-6, 4]])
    assert.ok(house.outline.some(([x, y]) => Math.hypot(x - cx, y - cy) < 1), `a corner near ${cx},${cy}`);
  assert.ok(house.outline.length <= 20, 'the outline is simplified');
  assert.equal(r.slope.towards, 'south-west'); // 2 % west, 1 % south
  assert.match(house.label, /^Building 1: \d+ m² roof/);
  // GeoJSON: one closed polygon per thing
  const g = siteGeoJSON(r);
  assert.equal(g.features.length, r.items.length);
  for (const f of g.features) { const ring = f.geometry.coordinates[0]; assert.deepEqual(ring[0], ring[ring.length - 1]); }
});

test('the same site in other units (a model in feet) gives the same answers in metres', () => {
  const s = site(), k = 0.3048;
  for (let i = 0; i < s.n; i++) for (let a = 0; a < 3; a++) s.S[i * 16 + a] /= k;
  const r = detectSite(s, { k });
  const house = r.items.find((i) => i.type === 'building');
  assert.ok(Math.abs(house.area - 96) < 15 && Math.abs(house.pitch - 22) < 4, `${house.area} ${house.pitch}`);
  assert.deepEqual(house.facing, [], 'no compass directions when the model is not placed on a map');
});

test('pieces and outline tracing', () => {
  const W = 8, H = 6, m = new Uint8Array(W * H);
  for (let b = 1; b < 4; b++) for (let a = 1; a < 6; a++) m[b * W + a] = 1;
  m[5 * W + 7] = 1;
  const p = pieces(m, W, H).sort((a, b) => b.length - a.length);
  assert.deepEqual(p.map((c) => c.length), [15, 1]);
  const ring = trace(m, W, H, p[0]).map((c) => [c % W, Math.floor(c / W)]);
  assert.deepEqual(ring.sort().map(String), ['1,1', '1,3', '5,1', '5,3'], 'a rectangle simplifies to its four corners');
});
