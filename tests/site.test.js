import test from 'node:test';
import assert from 'node:assert/strict';
import { surfaceGrid, siteObstacles, splatSurface, meshSurface } from '../js/mission/obstacles.js';
import { SF } from '../js/splat.js';
import { planFlights } from '../js/mission/planner.js';
import { DRONES } from '../js/mission/drones.js';
import { buildMissionKmz } from '../js/mission/wpml.js';

// a site 120 × 100 m on a gentle slope: a building 20 × 12 m, 9 m tall (flat roof), and a tree (a
// rough round crown, 13 m tall), as a map's heights grid
function site() {
  const cell = 0.5, w = 241, h = 201, z = new Float32Array(w * h);
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const x = i * cell, y = j * cell;
    let v = 0.02 * x + 0.01 * y;
    if (x >= 30 && x <= 50 && y >= 40 && y <= 52) v += 9;
    const r = Math.hypot(x - 85, y - 50);
    if (r < 4.5) v += 13 * Math.sqrt(1 - (r / 4.5) ** 2) * (0.8 + 0.4 * rnd());
    z[j * w + i] = v;
  }
  return { x0: 0, y0: 0, cell, w, h, z };
}

test('site obstacles: the ground, a building and a tree, their outlines, heights and walls', () => {
  const G = surfaceGrid({ bbox: [0, 0, 120, 100], dsm: site(), maxCells: 2e5 });
  const O = siteObstacles(G);
  // the ground under the building: the slope, not the roof
  const g = O.at(40, 46);
  assert.ok(Math.abs(g.ground - (0.02 * 40 + 0.01 * 46)) < 0.3, `ground ${g.ground}`);
  assert.ok(Math.abs(g.hag - 9) < 0.5, `building height there ${g.hag}`);
  const b = O.objectAt(40, 46), t = O.objectAt(85, 50);
  assert.ok(b && t && b !== t, 'two things');
  assert.equal(b.kind, 'building');
  assert.equal(t.kind, 'tree');
  assert.ok(Math.abs(b.height - 9) < 0.6 && Math.abs(t.height - 13) < 2.5, `heights ${b.height} ${t.height}`);
  const [L, W] = [Math.max(...b.size), Math.min(...b.size)];
  assert.ok(Math.abs(L - 20) < 1.5 && Math.abs(W - 12) < 1.5, `size ${b.size}`);
  assert.equal(b.walls.length, 4);
  for (const wl of b.walls) {
    // each wall's outward side points away from the middle
    const mx = (wl.a[0] + wl.b[0]) / 2 - b.centre[0], my = (wl.a[1] + wl.b[1]) / 2 - b.centre[1];
    assert.ok(mx * wl.out[0] + my * wl.out[1] > 0, 'outwards');
  }
  // nothing tall in the open
  assert.equal(O.objectAt(10, 10, 1), null);
  assert.equal(O.objects.length, 2);
});

test('route check: too close over the roof is found, high enough is clear', () => {
  const G = surfaceGrid({ bbox: [0, 0, 120, 100], dsm: site(), maxCells: 2e5 });
  const O = siteObstacles(G);
  const roof = 0.02 * 40 + 0.01 * 46 + 9;
  const low = O.checkPath([[10, 46, roof + 2], [70, 46, roof + 2]], 5);
  assert.equal(low.length, 1);
  assert.ok(low[0].worst.object?.kind === 'building' && low[0].worst.d < 2.5, `worst ${low[0].worst.d}`);
  assert.ok(low[0].worst.need >= roof + 4.5, 'says how high is clear');
  assert.equal(O.checkPath([[10, 46, roof + 7], [70, 46, roof + 7]], 5).length, 0);
  // beside the wall, 8 m off: clear of a 5 m margin, not of a 10 m one
  assert.equal(O.checkPath([[30, 32, 8], [50, 32, 8]], 5).length, 0);
  assert.equal(O.checkPath([[30, 32, 8], [50, 32, 8]], 10).length, 1);
});

test('planner: a wall close-up faces the wall in rows, shots keep their own heading and tilt, the route is checked', async () => {
  const area = [[52.4, 0.1], [52.4, 0.1003], [52.4002, 0.1003], [52.4002, 0.1]];
  const base = { front: 0.75, side: 0.65, trigger: 'waypoint', hover: 1, pitch: -90 };
  // a wall along the south side, west to east: outwards is south
  const wall = { a: [52.4, 0.1], b: [52.4, 0.1003], out: [0, -1], z0: 3 };
  const shots = [{ lat: 52.3999, lon: 0.1001, height: 15, heading: 10, pitch: -20, dist: 20 }, { lat: 52.3998, lon: 0.1002, height: 25, heading: -30, pitch: -45, dist: 25 }];
  let calls = 0;
  const p = planFlights(area, [{ ...base, pattern: 'facade', height: 12, margin: 8, pitch: 0, wall }, { ...base, pattern: 'shots', height: 20, shots }], {
    drone: DRONES.mini5pro, clearanceMargin: 5,
    clearance: (path) => { calls++; return [{ from: 1, to: 2, d: 1.2, need: 22, at: [path[1][0], path[1][1]], h: path[1][2], worst: {}, object: { kind: 'tree', height: 14 } }]; },
  });
  const w = p.missions.flatMap((m) => m.waypointsLL.filter((q) => !q.transit));
  const facade = w.filter((q) => q.flight === 0), shot = w.filter((q) => q.flight === 1);
  // rows from 3 m to 12 m, every waypoint 8 m south of the wall, facing north, camera level
  const hs = [...new Set(facade.map((q) => q.height))].sort((a, b) => a - b);
  assert.ok(hs.length >= 3 && hs[0] === 3 && hs[hs.length - 1] === 12, `rows ${hs}`);
  for (const q of facade) {
    assert.ok(Math.abs((52.4 - q.lat) * 111320 - 8) < 0.3, `8 m off: ${(52.4 - q.lat) * 111320}`);
    assert.equal(q.heading, 0);
    assert.equal(q.pitch, 0);
  }
  assert.deepEqual(shot.map((q) => [q.height, q.heading, q.pitch]), [[15, 10, -20], [25, -30, -45]]);
  // the route checked: the place too close reported, and said
  assert.ok(calls >= 1 && p.conflicts.length >= 1);
  assert.equal(p.conflicts[0].object.kind, 'tree');
  assert.ok(p.advice[0].level === 'bad' && /Too close/.test(p.advice[0].text));
  // in the KMZ: a gimbal turn where the tilt changes, every photo
  const k = await buildMissionKmz(p.missions[0], p, DRONES.mini5pro);
  assert.ok((k.waylines.match(/gimbalRotate</g) || []).length >= 2, 'gimbal turns');
  assert.equal((k.waylines.match(/takePhoto</g) || []).length, p.missions[0].photos);
  // with nothing in the way: said clear
  const c = planFlights(area, [{ ...base, pattern: 'shots', height: 20, shots }], { drone: DRONES.mini5pro, clearance: () => [], clearanceMargin: 5 });
  assert.ok(c.advice.some((a) => a.level === 'good' && /Clear of everything/.test(a.text)));
  // a flight with its own outline: an orbit round a thing, not round the area
  const thing = [[52.4001, 0.10014], [52.4001, 0.10016], [52.40011, 0.10016], [52.40011, 0.10014]];
  const o = planFlights(area, [{ ...base, pattern: 'orbit', height: 20, margin: 10, front: 0.88, area: thing }], { drone: DRONES.mini5pro });
  assert.ok(o.flights[0].radius < 14, `orbit radius ${o.flights[0].radius}`);
});

// the same site as points on its surfaces: the ground, the building's roof and walls, the tree's
// crown (green), and stray points floating in the air
function sitePoints() {
  const P = [], C = [];
  let seed = 3;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const add = (x, y, z, c) => { P.push(x, y, z); C.push(...c); };
  const g = (x, y) => 0.02 * x + 0.01 * y;
  for (let x = 0; x <= 120; x += 0.35) for (let y = 0; y <= 100; y += 0.35) {
    const inB = x >= 30 && x <= 50 && y >= 40 && y <= 52, r = Math.hypot(x - 85, y - 50);
    if (inB) add(x, y, g(x, y) + 9, [150, 150, 155]);
    else if (r < 4.5) add(x, y, g(x, y) + 13 * Math.sqrt(1 - (r / 4.5) ** 2) * (0.8 + 0.4 * rnd()), [60, 120, 50]);
    else add(x, y, g(x, y) + 0.05 * (rnd() - 0.5), [140, 120, 90]);
  }
  for (let t = 0; t <= 9; t += 0.35) for (let u = 0; u <= 20; u += 0.35) { add(30 + u, 40, g(30 + u, 40) + t, [150, 150, 155]); add(30 + u, 52, g(30 + u, 52) + t, [150, 150, 155]); }
  const stray = 400;
  for (let k = 0; k < stray; k++) add(rnd() * 120, rnd() * 100, 25 + rnd() * 40, [200, 200, 255]);
  return { P: new Float32Array(P), C: new Uint8Array(C), stray };
}

test('site from splats: floaters left out, the building and the tree found from the splats alone', () => {
  const { P, C, stray } = sitePoints(), n = P.length / 3, S = new Float32Array(n * SF);
  for (let k = 0; k < n; k++) {
    const o = k * SF;
    S[o] = P[3 * k]; S[o + 1] = P[3 * k + 1]; S[o + 2] = P[3 * k + 2]; S[o + 3] = 3; S[o + 4] = S[o + 5] = S[o + 6] = Math.log(0.15); S[o + 8] = 1;
    for (let c = 0; c < 3; c++) S[o + 12 + c] = C[3 * k + c] / 255;
  }
  // and some big soft splats (background haze): not a surface
  const G = splatSurface({ bbox: [0, 0, 120, 100], splats: { S, n }, maxCells: 2e5 });
  assert.ok(G.floaters >= stray * 0.95 && G.floaters < stray * 1.5, `floaters ${G.floaters}`);
  const O = siteObstacles(G);
  const b = O.objectAt(40, 46), t = O.objectAt(85, 50);
  assert.equal(b?.kind, 'building');
  assert.equal(t?.kind, 'tree');
  assert.ok(Math.abs(b.height - 9) < 0.8, `building ${b.height}`);
  assert.ok(Math.abs(t.height - 13) < 3, `tree ${t.height}`);
  assert.ok(Math.abs(Math.max(...b.size) - 20) < 2 && Math.abs(Math.min(...b.size) - 12) < 2, `size ${b.size}`);
  assert.equal(O.objects.length, 2, 'nothing made of the floaters');
  assert.ok(Math.abs(O.at(10, 10).ground - g0(10, 10)) < 0.3);
});
const g0 = (x, y) => 0.02 * x + 0.01 * y;

test('site from the full 3D model: points spread over its faces', () => {
  // a box building on a ground plane, as faces (origin moved, as the meshes are)
  const pos = [], idx = [], ox = 1000, oy = 2000;
  const quad = (a, b, c, d) => { const k = pos.length / 3; pos.push(...a, ...b, ...c, ...d); idx.push(k, k + 1, k + 2, k, k + 2, k + 3); };
  const v = (x, y, z) => [x, y, z]; // (relative to the origin)
  for (let x = 0; x < 120; x += 10) for (let y = 0; y < 100; y += 10) quad(v(x, y, 0), v(x + 10, y, 0), v(x + 10, y + 10, 0), v(x, y + 10, 0));
  const B = [[30, 40], [50, 40], [50, 52], [30, 52]];
  quad(v(30, 40, 9), v(50, 40, 9), v(50, 52, 9), v(30, 52, 9));
  for (let k = 0; k < 4; k++) { const [a, b] = [B[k], B[(k + 1) % 4]]; quad(v(...a, 0), v(...b, 0), v(...b, 9), v(...a, 9)); }
  const mesh = { pos: new Float32Array(pos), idx: new Uint32Array(idx), nt: idx.length / 3, origin: [ox, oy] };
  const G = meshSurface({ bbox: [ox, oy, ox + 120, oy + 100], mesh, maxCells: 2e5 });
  const O = siteObstacles(G);
  const b = O.objectAt(ox + 40, oy + 46);
  assert.ok(b && Math.abs(b.height - 9) < 0.3, `height ${b?.height}`);
  assert.equal(b.kind, 'building');
  assert.ok(Math.abs(b.area - 240) < 40, `area ${b.area}`);
  assert.equal(O.objects.length, 1);
});
