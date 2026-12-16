import test from 'node:test';
import assert from 'node:assert/strict';
import { planFlights } from '../js/mission/planner.js';
import { DRONES, footprintAt } from '../js/mission/drones.js';
import { buildMissionKmz } from '../js/mission/wpml.js';
import { missionFromKmz, readWpml, simulate, footprint, rayGround } from '../js/mission/flightsim.js';

const small = [[51.5000, -0.1000], [51.5000, -0.0995], [51.5003, -0.0995], [51.5003, -0.1000]]; // ~35 × 33 m
const base = { front: 0.85, side: 0.7, margin: 15, trigger: 'waypoint', pitch: -90, hover: 1 };
const kmzOf = async (p, d, k = 0) => (await buildMissionKmz(p.missions[k], p, d)).blob.arrayBuffer();

test('an orbit then a grid: every photo taken, stopped, facing the centre on the orbit, then home', async () => {
  const p = planFlights(small, [{ ...base, pattern: 'orbit', height: 30, pitch: -45 }, { ...base, pattern: 'grid', height: 50, margin: 5 }], { drone: DRONES.mini5pro });
  const M = await missionFromKmz(await kmzOf(p, DRONES.mini5pro));
  assert.equal(M.waypoints.length, p.missions[0].waypointsLL.length);
  assert.equal(M.config.finishAction, 'goHome');
  const S = simulate(M, { drone: DRONES.mini5pro });
  const shots = p.missions[0].waypointsLL.filter((q) => !q.transit && !q.pass).length;
  assert.equal(S.photos.length, shots, 'one photo at each waypoint that shoots');
  assert.deepEqual(S.phases.map((x) => x.name), ['Take-off', 'To the first waypoint', 'Mission', 'Return home', 'Landing']);
  // stopped for every photo, at the waypoint's height, with the flight's camera pitch
  for (const ph of S.photos) {
    const q = S.at(ph.t + 0.01), w = S.waypoints[ph.wp];
    assert.ok(q.v < 1e-6, 'stopped');
    assert.ok(Math.hypot(ph.x - w.x, ph.y - w.y) < 1e-6 && Math.abs(ph.z - w.z) < 1e-6);
    assert.equal(ph.pitch, w.height === 30 ? -45 : -90);
  }
  // on the orbit the camera faces the centre
  const orbit = S.photos.filter((ph) => ph.z === 30);
  const cx = orbit.reduce((s, q) => s + q.x, 0) / orbit.length, cy = orbit.reduce((s, q) => s + q.y, 0) / orbit.length;
  for (const ph of orbit) {
    const toCentre = (Math.atan2(cx - ph.x, cy - ph.y) * 180) / Math.PI;
    assert.ok(Math.abs(((toCentre - ph.yaw + 540) % 360) - 180) < 2, `yaw ${ph.yaw} vs ${toCentre}`);
  }
  // ends on the ground at home, after climbing to the return height
  const end = S.at(S.stats.duration);
  assert.ok(Math.hypot(end.x - S.home[0], end.y - S.home[1]) < 1e-6 && Math.abs(end.z) < 1e-6);
  assert.ok(S.stats.maxHeight >= (M.config.rthHeight ?? 30) - 1e-6); // (DJI Fly files leave it to the drone's setting)
  // time runs forward and the speed never passes the legs' own
  let last = -1;
  for (const g of S.segs) { assert.ok(g.t0 >= last - 1e-9); last = g.t0; }
  assert.ok(S.stats.maxSpeed <= Math.max(DRONES.mini5pro.maxSpeed, ...M.waypoints.map((w) => w.speed)) + 1e-6);
  assert.ok(S.stats.duration > S.stats.missionTime && S.stats.batteryUsed > 0);
});

test('photos every so many metres along the lines (distance trigger)', async () => {
  const area = [[51.5000, -0.1000], [51.5000, -0.0980], [51.5015, -0.0980], [51.5015, -0.1000]];
  const p = planFlights(area, [{ ...base, pattern: 'grid', height: 80, trigger: 'distance', hover: 0 }], { drone: DRONES.m3e });
  const M = await missionFromKmz(await kmzOf(p, DRONES.m3e));
  const iv = M.groups.find((g) => g.trigger === 'multipleDistance');
  assert.ok(iv && iv.param > 0);
  const S = simulate(M, { drone: DRONES.m3e });
  const along = S.photos.filter((ph) => ph.kind === 'interval');
  assert.ok(along.length > 10);
  // consecutive photos on one line are the interval apart
  let checked = 0;
  for (let k = 1; k < along.length; k++) {
    const a = along[k - 1], b = along[k], d = Math.hypot(b.x - a.x, b.y - a.y);
    if (S.at(a.t).wp === S.at(b.t).wp && d < iv.param * 1.5) { assert.ok(Math.abs(d - iv.param) < 0.05, `${d} vs ${iv.param}`); checked++; }
  }
  assert.ok(checked > 5, `${checked} spacings checked`);
});

test('heights above the ground: rising ground is warned about; a footprint matches the planner', () => {
  const wl = `<kml xmlns:wpml="http://www.uav.com/wpmz/1.0.2"><Document><wpml:missionConfig><wpml:flyToWaylineMode>safely</wpml:flyToWaylineMode><wpml:finishAction>noAction</wpml:finishAction><wpml:takeOffSecurityHeight>20</wpml:takeOffSecurityHeight><wpml:globalTransitionalSpeed>8</wpml:globalTransitionalSpeed></wpml:missionConfig>
<Folder><wpml:executeHeightMode>relativeToStartPoint</wpml:executeHeightMode><wpml:autoFlightSpeed>5</wpml:autoFlightSpeed>
<Placemark><Point><coordinates>0,0</coordinates></Point><wpml:index>0</wpml:index><wpml:executeHeight>40</wpml:executeHeight><wpml:waypointSpeed>5</wpml:waypointSpeed></Placemark>
<Placemark><Point><coordinates>0.002,0</coordinates></Point><wpml:index>1</wpml:index><wpml:executeHeight>40</wpml:executeHeight><wpml:waypointSpeed>5</wpml:waypointSpeed></Placemark>
</Folder></Document></kml>`;
  const M = readWpml(wl);
  assert.equal(M.waypoints.length, 2);
  // ground rising 1 m in 5 eastwards: 222 m on, 44 m up, above the 40 m route
  const S = simulate(M, { drone: DRONES.mini5pro, ground: (x) => Math.max(0, x) / 5 });
  assert.ok(S.stats.minAgl < 0);
  assert.equal(S.warnings[0].level, 'bad');
  assert.match(S.warnings.map((w) => w.text).join(' '), /hovering/);
  const flat = simulate(M, { drone: DRONES.mini5pro });
  assert.ok(Math.abs(flat.stats.minAgl - 20) < 1e-6, 'lowest: the safe take-off height');
  // straight down from 100 m: the planner's footprint
  const d = DRONES.mini5pro, fp = footprint({ x: 0, y: 0, z: 100, yaw: 0, pitch: -90 }, d.hfov, d.vfov, () => 0), want = footprintAt(d, 100);
  const across = Math.hypot(fp.corners[1][0] - fp.corners[0][0], fp.corners[1][1] - fp.corners[0][1]);
  const along = Math.hypot(fp.corners[2][0] - fp.corners[1][0], fp.corners[2][1] - fp.corners[1][1]);
  assert.ok(Math.abs(across - want.across) < 0.01 && Math.abs(along - want.along) < 0.01, `${across} × ${along}`);
  // facing north, the top of the picture is north and its right edge east
  assert.ok(fp.corners[0][1] > 0 && fp.corners[1][0] > 0);
  // a ray onto a slope
  const h = rayGround([0, 0, 50], [0, Math.SQRT1_2, -Math.SQRT1_2], (x, y) => y * 0.5);
  assert.ok(Math.abs(h[2] - h[1] * 0.5) < 1e-3 && h[3] === true);
});

test('your own map: its heights lined up with the elevation tiles by the open ground, not the trees', async () => {
  const { fitOffset } = await import('../js/mission/site.js');
  // the tiles at about 100 m; the map in a height system 45 m lower, with trees 15 m tall over 30% of it
  const s = [];
  for (let i = 0; i < 1000; i++) s.push([100 + (i % 7) * 0.1, 55 + (i % 10 < 3 ? 15 : 0) + (i % 5) * 0.05]);
  const f = fitOffset(s);
  assert.ok(Math.abs(f.offset - 45) < 0.8, `offset ${f.offset}`);
  assert.ok(f.spread < 1);
  assert.equal(f.n, 1000);
  assert.deepEqual(fitOffset([]), { offset: 0, spread: null, n: 0 });
});

test('a flight as flown: from its photos, split at a battery change, at the times they were taken', async () => {
  const { flownMissions, replay } = await import('../js/mission/flightsim.js');
  const shots = [];
  // 20 photos 3 s apart going north at 60 m, then (10 minutes later) 10 more
  for (let i = 0; i < 30; i++) shots.push({ t: 1e6 + i * 3000 + (i >= 20 ? 600000 : 0), lat: 52.4 + i * 0.0001, lon: 0.1, z: 60, yaw: 0, pitch: i < 10 ? -90 : -45, name: `P${i}` });
  const ms = flownMissions(shots.slice().reverse());
  assert.deepEqual(ms.map((m) => [m.name, m.M.shots.length]), [['Flight 1', 20], ['Flight 2', 10]]);
  assert.equal(ms[0].M.shots[0].name, 'P0', 'in the order taken');
  const F = replay(ms[0].M, { drone: { maxSpeed: 15, battery: 31 } });
  assert.equal(F.photos.length, 20);
  assert.ok(Math.abs(F.stats.missionTime - 57) < 1e-6, 'first to last photo: as taken');
  for (let i = 1; i < 20; i++) assert.ok(Math.abs(F.photos[i].t - F.photos[i - 1].t - 3) < 1e-6);
  const p = F.at((F.photos[4].t + F.photos[5].t) / 2);
  assert.ok(Math.abs(p.z - 60) < 1e-6 && Math.abs(p.v - 11.13 / 3) < 0.05, `between photos: ${p.v} m/s`);
  assert.equal(F.photos[15].pitch, -45);
  assert.deepEqual(F.phases.map((x) => x.name), ['Take-off', 'To the first photo', 'Mission', 'Return home', 'Landing']);
  assert.ok(F.at(F.stats.duration).z < 0.01, 'lands');
  // heights moved to the ground's (dz)
  assert.ok(Math.abs(replay(ms[0].M, { dz: -5 }).photos[0].z - 55) < 1e-9);
});
