import test from 'node:test';
import assert from 'node:assert/strict';
import { planMission, planFlights, bestAngle } from '../js/mission/planner.js';
import { DRONES, footprintAt, heightForGsd } from '../js/mission/drones.js';
import { buildMissionKmz, readMissionKmz, areaKml, readFlyPlaceholders, flyFolderZip, SHOT_SNAP, onePlacemark, newMissionId } from '../js/mission/wpml.js';
import { readZip, writeZip } from '../js/zip.js';

const area = [[51.5000, -0.1000], [51.5000, -0.0950], [51.5030, -0.0950], [51.5030, -0.1000]]; // ~350 × 335 m

test('Mini 5 Pro footprint and GSD follow the 24 mm-equivalent geometry', () => {
  const f = footprintAt(DRONES.mini5pro, 100);
  assert.ok(Math.abs(f.across - 144.2) < 1, `across ${f.across}`);
  assert.ok(Math.abs(f.gsd * 100 - 1.76) < 0.02, `gsd ${f.gsd}`);
  assert.ok(Math.abs(heightForGsd(DRONES.mini5pro, f.gsd) - 100) < 1e-6);
});

test('auto angle runs lines along the long side', () => {
  assert.equal(bestAngle([[0, 0], [100, 0], [100, 400], [0, 400]]), 0);
  assert.equal(bestAngle([[0, 0], [400, 0], [400, 100], [0, 100]]), 90);
});

test('plan covers the area with the requested overlaps and respects the waypoint cap', () => {
  const p = planMission(area, { drone: DRONES.mini5pro, height: 60, front: 0.8, side: 0.7, margin: 10, trigger: 'waypoint', pitch: -90 });
  const fp = footprintAt(DRONES.mini5pro, 60);
  assert.ok(Math.abs(p.lineSpacing - fp.across * 0.3) < 1e-9);
  assert.ok(Math.abs(p.photoSpacing - fp.along * 0.2) < 1e-9);
  // lines span the 350 m width
  assert.ok(p.lineCoords.length * p.lineSpacing >= 340, `lines ${p.lineCoords.length}`);
  for (const m of p.missions) assert.ok(m.waypoints <= 200);
  assert.equal(p.total.waypoints, p.missions.reduce((s, m) => s + m.waypointsLL.length, 0));
  assert.ok(p.missions.length >= 2, 'large area must be split for the 200-waypoint limit');
});

test('distance-trigger plan uses only line ends as waypoints', () => {
  const p = planMission(area, { drone: DRONES.m3e, height: 80, front: 0.75, side: 0.65, margin: 0, trigger: 'distance', pitch: -90 });
  assert.equal(p.total.waypoints, 2 * p.lineCoords.length);
  assert.ok(p.speed <= DRONES.m3e.maxSpeed && p.photoSpacing / p.speed >= DRONES.m3e.minInterval);
});

test('KMZ has template.kml and waylines.wpml with matching waypoints, and a placeholder round trip keeps its codes', async () => {
  const p = planMission(area, { drone: DRONES.mini5pro, height: 60, front: 0.8, side: 0.7, margin: 0, trigger: 'waypoint', pitch: -90, maxWaypoints: 60 });
  const m = p.missions[0];
  const k = await buildMissionKmz(m, p, DRONES.mini5pro);
  const files = await readZip(await k.blob.arrayBuffer());
  const tpl = new TextDecoder().decode(files.get('wpmz/template.kml'));
  const wl = new TextDecoder().decode(files.get('wpmz/waylines.wpml'));
  // DJI Fly's own layout: the template holds only the settings, the waypoints are in the waylines
  assert.equal((tpl.match(/<Placemark>/g) || []).length, 0);
  assert.doesNotMatch(tpl, /<Folder>/);
  assert.match(tpl, /<wpml:droneEnumValue>68</);
  assert.equal((wl.match(/<Placemark>/g) || []).length, m.waypointsLL.length);
  assert.doesNotMatch(wl, /DiscontinuityCurvature|globalRTHHeight|takeOffSecurityHeight/);
  assert.equal((wl.match(/<wpml:waypointGimbalPitchAngle>-90</g) || []).length, m.waypointsLL.length);
  assert.ok(!files.has('wpmz/res/'));
  // one action per group, actions numbered through the file
  for (const g of wl.match(/<wpml:actionGroup>[\s\S]*?<\/wpml:actionGroup>/g)) assert.equal((g.match(/<wpml:action>/g) || []).length, 1);
  const ids = [...wl.matchAll(/<wpml:actionId>(\d+)</g)].map((x) => +x[1]);
  assert.equal(new Set(ids).size, ids.length);
  assert.match(tpl, /xmlns:wpml="http:\/\/www\.uav\.com\/wpmz\/1\.0\.2"/);
  assert.equal((wl.match(/takePhoto/g) || []).length, m.waypointsLL.length);
  // pretend this is a DJI Fly placeholder with different model codes
  const fake = tpl.replace('<wpml:droneEnumValue>68<', '<wpml:droneEnumValue>91<');
  const { writeZip } = await import('../js/zip.js');
  const ph = await writeZip([{ name: 'wpmz/template.kml', data: fake }, { name: 'wpmz/waylines.wpml', data: wl.replace('<wpml:droneEnumValue>68<', '<wpml:droneEnumValue>91<') }]);
  const info = await readMissionKmz(await ph.arrayBuffer(), '0D1A6E2C-1B2C-4D5E-8F90-123456789ABC.kmz');
  assert.equal(info.drone.drone, 91);
  assert.equal(info.uuid, '0D1A6E2C-1B2C-4D5E-8F90-123456789ABC');
  const m2 = p.missions[1];
  const k2 = await buildMissionKmz(m2, p, DRONES.mini5pro, info);
  assert.match(k2.template, /<wpml:droneEnumValue>91</);
  assert.equal((k2.waylines.match(/<Placemark>/g) || []).length, m2.waypointsLL.length);
  assert.equal((k2.waylines.match(/<wpml:index>/g) || []).length, m2.waypointsLL.length);
});

test('area KML is a closed polygon', () => {
  const kml = areaKml(area);
  assert.match(kml, /<Polygon>/);
  const coords = /<coordinates>([^<]+)</.exec(kml)[1].trim().split(' ');
  assert.equal(coords.length, area.length + 1);
  assert.equal(coords[0], coords[coords.length - 1]);
});

test('double and oblique grids fly a second pass at 90°; the oblique one runs past the area', () => {
  const base = { drone: DRONES.m3e, height: 60, front: 0.8, side: 0.7, margin: 0, trigger: 'distance', pitch: -90, angle: 0 };
  const g = planMission(area, base), d = planMission(area, { ...base, pattern: 'double' }), o = planMission(area, { ...base, pattern: 'oblique' });
  const dir = (L) => Math.abs(Math.round(Math.atan2(L[1][1] - L[0][1], L[1][0] - L[0][0]) * 180 / Math.PI)) % 180;
  assert.ok(g.lineCoords.every((L) => dir(L) === 0), 'single grid: north–south lines');
  const dirs = new Set(d.lineCoords.map(dir));
  assert.ok(dirs.has(0) && dirs.has(90) && dirs.size === 2, `double grid directions ${[...dirs]}`);
  assert.equal(o.pitch, -60, 'oblique tilts the camera when it was straight down');
  // lines extend by about h·tan(30°) = 35 m at each end
  const len = (p) => Math.max(...p.lineCoords.map((L) => Math.hypot((L[1][0] - L[0][0]) * 111320, (L[1][1] - L[0][1]) * 111320 * Math.cos(51.5 * Math.PI / 180))));
  assert.ok(len(o) - len(d) > 60 && len(o) - len(d) < 80, `${len(o) - len(d)}`);
});

test('orbit circles the outline with the camera turned to the centre', async () => {
  const p = planMission(area, { drone: DRONES.mini5pro, height: 40, front: 0.85, side: 0.7, margin: 15, trigger: 'distance', pitch: -90, hover: 1 });
  const p2 = planMission(area, { drone: DRONES.mini5pro, height: 40, front: 0.85, side: 0.7, margin: 15, trigger: 'distance', pitch: -90, hover: 1, pattern: 'orbit' });
  assert.equal(p.pattern, 'grid');
  assert.equal(p2.trigger, 'waypoint', 'an orbit stops at each photo');
  const w = p2.missions[0].waypointsLL;
  assert.equal(w.length, Math.ceil(360 / 9), 'a photo every 9° at 85% overlap');
  const c = p2.orbit.center;
  for (const q of w) {
    const dn = (c[0] - q.lat) * 111320, de = (c[1] - q.lon) * 111320 * Math.cos(q.lat * Math.PI / 180);
    assert.ok(Math.abs(Math.hypot(de, dn) - p2.orbit.radius) < 0.003 * p2.orbit.radius, 'on the circle'); // rough metres per degree here
    const toCentre = Math.atan2(de, dn) * 180 / Math.PI;
    assert.ok(Math.abs(((toCentre - q.heading + 540) % 360) - 180) < 0.2, `heading ${q.heading} vs ${toCentre}`);
  }
  // the radius clears the outline (half-diagonal ≈ 242 m) by the margin
  assert.ok(Math.abs(p2.orbit.radius - (Math.hypot(175, 167) + 15)) < 3, `radius ${p2.orbit.radius}`);
  assert.equal(p2.pitch, -Math.round(Math.atan2(40, p2.orbit.radius) * 180 / Math.PI));
  const k = await buildMissionKmz(p2.missions[0], p2, DRONES.mini5pro);
  assert.equal((k.waylines.match(/smoothTransition/g) || []).length, w.length);
  assert.equal((k.waylines.match(/<wpml:actionActuatorFunc>hover</g) || []).length, w.length, 'a pause before each photo');
  assert.match(k.waylines, /<wpml:hoverTime>1</);
});

test('following the ground: waypoint heights track a slope, measured from the take-off point', async () => {
  // ground rises 1 m per 10 m northwards; take off 50 m south of the area at 5 m below its edge
  const lat0 = 51.5;
  const at = (lat) => (lat - lat0) * 111320 / 10;
  const takeoff = [lat0 - 50 / 111320, -0.0975];
  const p = planMission(area, { drone: DRONES.m3e, height: 60, front: 0.8, side: 0.7, margin: 0, trigger: 'waypoint', pitch: -90, angle: 90, terrain: { at, takeoff, source: 'test' } });
  const t0 = at(takeoff[0]);
  for (const m of p.missions) for (const w of m.waypointsLL) assert.ok(Math.abs(w.height - (60 + at(w.lat) - t0)) < 0.06, `${w.height}`);
  assert.ok(p.maxHeight > 60 + 30 && p.maxHeight < 60 + 45);
  assert.ok(p.advice.some((a) => /surface model \(DSM\)/.test(a.text)), 'a height map file may include trees and buildings');
  const k = await buildMissionKmz(p.missions[0], p, DRONES.m3e);
  const hs = [...k.waylines.matchAll(/<wpml:executeHeight>([\d.]+)</g)].map((x) => +x[1]);
  assert.equal(hs.length, p.missions[0].waypointsLL.length);
  assert.ok(Math.max(...hs) - Math.min(...hs) > 5, 'heights differ along the route');
  assert.match(k.template, /<wpml:useGlobalHeight>0</);
  const rth = +/<wpml:globalRTHHeight>(\d+)</.exec(k.template)[1];
  assert.ok(rth >= Math.max(...hs) + 10 - 1);
});

test('following the ground on a flying line adds pass-through points where the ground bends', async () => {
  // flat, then a 30 m ridge in the middle of the area
  const at = (lat, lon) => { const n = (lat - 51.5015) * 111320; return Math.max(0, 30 - Math.abs(n) * 0.5); };
  const p = planMission(area, { drone: DRONES.m3e, height: 80, front: 0.8, side: 0.7, margin: 0, trigger: 'distance', pitch: -90, angle: 0, terrain: { at, takeoff: area[0], source: 'test' } });
  const w = p.missions[0].waypointsLL;
  assert.ok(w.some((q) => q.pass), 'extra points on the lines');
  // between a line's ends, the points include the ridge top (≈ +30 m)
  const firstLine = w.slice(0, w.findIndex((q) => q.lineEnd) + 1);
  assert.ok(firstLine.length >= 4 && firstLine.length <= 8, `${firstLine.length} points`);
  assert.ok(Math.max(...firstLine.map((q) => q.height)) > 80 + 27);
  const k = await buildMissionKmz(p.missions[0], p, DRONES.m3e);
  assert.ok((k.waylines.match(/toPointAndPassWithContinuityCurvature/g) || []).length === w.filter((q) => q.pass).length);
  // photos are still taken along whole lines (one interval action group per line)
  assert.equal((k.waylines.match(/multipleDistance/g) || []).length, w.filter((q) => q.lineStart).length);
});

test('terrain tools: Terrarium heights, tile zoom and profile simplification', async () => {
  const { terrariumHeight, terrariumZoom, terrariumDem, profileBreaks } = await import('../js/mission/terrain.js');
  assert.equal(terrariumHeight(128, 0, 0), 0);
  assert.equal(terrariumHeight(128, 100, 128), 100.5);
  const box = [[51.5, -0.1], [51.503, -0.095]];
  assert.equal(terrariumZoom(box), 15);
  assert.ok(terrariumZoom([[51, -1], [52, 0]]) < 12);
  // a fake tile server: height = 0.5 m per pixel row of the whole zoom level, so it rises southwards
  const urls = [];
  const dem = await terrariumDem(box, async (url) => {
    urls.push(url);
    const ty = +/\/(\d+)\.png$/.exec(url)[1], data = new Uint8Array(256 * 256 * 4);
    for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
      const v = 0.5 * (ty * 256 + y) - 1394850 + 32768;
      data.set([Math.floor(v / 256), Math.floor(v) % 256, Math.round((v % 1) * 256), 255], (y * 256 + x) * 4);
    }
    return { width: 256, height: 256, data };
  });
  assert.ok(urls.length >= 2 && urls.length <= 36 && urls.every((u) => /terrarium\/15\/\d+\/\d+\.png$/.test(u)), urls[0]);
  const a = dem.at(51.502, -0.097), b = dem.at(51.501, -0.097);
  assert.ok(a != null && b > a, 'heights rise southwards');
  // 0.001° north is 111 m: that many tile pixels, 0.5 m each
  assert.ok(Math.abs((b - a) / 0.5 - 111.3 / dem.resolution) < 1, `${(b - a) / 0.5} rows over 111 m (${dem.resolution} m/px)`);
  assert.equal(dem.at(40, 0), null, 'outside the tiles');
  // a straight slope needs no extra points; a bump needs its top
  assert.deepEqual(profileBreaks([0, 0], [100, 0], (e) => e * 0.3, { step: 5, tol: 1 }), []);
  const br = profileBreaks([0, 0], [100, 0], (e) => (e > 40 && e < 60 ? 10 - Math.abs(e - 50) : 0), { step: 5, tol: 1 });
  assert.ok(br.some((t) => Math.abs(t - 0.5) < 0.01) && br.length <= 4, `${br}`);
});

test('a plan of several flights: orbit, a higher orbit, then a grid, one route that climbs between them', async () => {
  const small = [[51.5000, -0.1000], [51.5000, -0.0995], [51.5003, -0.0995], [51.5003, -0.1000]]; // ~35 × 33 m
  const base = { front: 0.85, side: 0.7, margin: 15, trigger: 'waypoint', pitch: -90, hover: 0 };
  const p = planFlights(small, [{ ...base, pattern: 'orbit', height: 30 }, { ...base, pattern: 'orbit', height: 50 }, { ...base, pattern: 'grid', height: 70, margin: 5 }],
    { drone: DRONES.m3e, end: 'autoLand' });
  assert.equal(p.flights.length, 3);
  assert.deepEqual(p.flights.map((f) => f.name), ['Orbit at 30 m', 'Orbit at 50 m', 'Grid at 70 m']);
  assert.equal(p.missions.length, 1, 'one mission: few waypoints, short');
  const w = p.missions[0].waypointsLL;
  // in order, each at its own height and pitch; a climb point between flights, no photos there
  const order = w.filter((q) => !q.transit).map((q) => q.flight);
  assert.deepEqual(order, [...order].sort((a, b) => a - b), 'flights flown in turn');
  for (const q of w.filter((x) => !x.transit)) assert.equal(q.height, [30, 50, 70][q.flight]);
  const tr = w.filter((q) => q.transit);
  assert.equal(tr.length, 2, 'a climb before each higher flight');
  for (const t of tr) {
    const i = w.indexOf(t), before = w[i - 1], after = w[i + 1];
    assert.ok(Math.abs(t.lat - before.lat) < 1e-9 && Math.abs(t.lon - before.lon) < 1e-9, 'climbs where it is');
    assert.equal(t.height, after.height, 'to the next flight\'s height, then moves');
  }
  assert.notEqual(p.flights[0].pitch, p.flights[1].pitch, 'the higher orbit looks down more steeply');
  assert.equal(p.flights[2].pitch, -90);
  assert.equal(p.total.photos, p.flights.reduce((a, f) => a + f.photos, 0));
  const k = await buildMissionKmz(p.missions[0], p, DRONES.m3e);
  assert.equal((k.waylines.match(/<wpml:actionActuatorFunc>takePhoto</g) || []).length, p.total.photos, 'a photo at each photo point, none on the climbs');
  assert.equal((k.waylines.match(/<wpml:actionActuatorFunc>gimbalRotate</g) || []).length, 3, 'the gimbal set as each flight starts');
  assert.match(k.template, /<wpml:finishAction>autoLand</);
  assert.equal((k.template.match(/<wpml:useGlobalHeight>0</g) || []).length, w.length, 'each waypoint its own height');
  // an orbit flies slower than the grid: each waypoint its own speed
  if (p.flights[0].speed !== p.flights[2].speed) assert.match(k.template, /<wpml:useGlobalSpeed>0<\/wpml:useGlobalSpeed><wpml:waypointSpeed>/);
  // coming down: moves first, then descends
  const q = planFlights(small, [{ ...base, pattern: 'grid', height: 70, margin: 5 }, { ...base, pattern: 'orbit', height: 30 }], { drone: DRONES.m3e });
  const wq = q.missions[0].waypointsLL, t = wq.find((x) => x.transit), i = wq.indexOf(t);
  assert.equal(t.height, 70, 'stays up while it moves');
  assert.ok(Math.abs(t.lat - wq[i + 1].lat) < 1e-9 && wq[i + 1].height === 30, 'then descends onto the orbit');
  assert.equal(q.end, 'goHome');
});

test('a plan too big to make is refused before it is made, with how many photos it would take', async () => {
  const { MAX_PLAN_PHOTOS } = await import('../js/mission/planner.js');
  const sq = (d) => [[52.40, 0.10], [52.40, 0.10 + d * 1.6], [52.40 + d, 0.10 + d * 1.6], [52.40 + d, 0.10]];
  const f = { pattern: 'double', height: 30, front: 0.8, side: 0.7, margin: 15, trigger: 'waypoint', pitch: -90, hover: 1 };
  const t0 = performance.now();
  assert.throws(() => planFlights(sq(0.2), [f], { drone: DRONES.mini5pro }), (e) => e.tooBig && e.photos > MAX_PLAN_PHOTOS && /photos/.test(e.message));
  assert.ok(performance.now() - t0 < 200, 'refused straight away');
  // several flights that are each fine but too many together
  const g = { ...f, pattern: 'grid', height: 60 };
  const one = planFlights(sq(0.012), [g], { drone: DRONES.mini5pro });
  assert.ok(one.total.photos < MAX_PLAN_PHOTOS);
  const k = Math.ceil(MAX_PLAN_PHOTOS / one.total.photos) + 1;
  assert.throws(() => planFlights(sq(0.012), Array.from({ length: k }, () => g), { drone: DRONES.mini5pro }), (e) => e.tooBig);
});

test('3D / splats flights: orbits a photo every 6–8°, heights that join up, and the camera advice', () => {
  const house = [[51.5000, -0.1000], [51.5000, -0.09975], [51.50015, -0.09975], [51.50015, -0.1000]]; // ~17 × 17 m
  const f = { trigger: 'waypoint', hover: 1, side: 0.7 };
  const p = planFlights(house, [
    { ...f, pattern: 'orbit', height: 25, pitch: -30, front: 0.9, margin: 15 },
    { ...f, pattern: 'orbit', height: 45, pitch: -50, front: 0.88, margin: 25 },
    { ...f, pattern: 'oblique', height: 60, pitch: -60, front: 0.8, margin: 10 },
  ], { drone: DRONES.mini5pro, battery: 31 });
  assert.deepEqual(p.flights.map((x) => x.pitch), [-30, -50, -60]);
  for (const x of p.flights.slice(0, 2)) assert.ok(360 / x.photos <= 8, `a photo every ${360 / x.photos}°`);
  assert.ok(p.flights[1].radius > p.flights[0].radius, 'the higher orbit is wider');
  assert.equal(p.missions.length, 1, 'a house: one battery');
  assert.ok(p.advice.some((a) => /fixed exposure/.test(a.text)), 'camera advice');
  assert.ok(!p.advice.some((a) => /far apart|too far apart/.test(a.text)), 'nothing to warn of');
  // orbits too far apart in height, or too few photos round: said
  const q = planFlights(house, [{ ...f, pattern: 'orbit', height: 25, front: 0.7, margin: 15 }, { ...f, pattern: 'orbit', height: 70, front: 0.9, margin: 15 }], { drone: DRONES.mini5pro });
  assert.ok(q.advice.some((a) => a.level === 'warn' && /25 m and 70 m are far apart/.test(a.text)));
  assert.ok(q.advice.some((a) => a.level === 'warn' && /Flight 1.*every 18°/.test(a.text)));
  // a straight-down grid alone: no 3D camera advice
  assert.ok(!planFlights(house, [{ ...f, pattern: 'grid', height: 60, front: 0.8, pitch: -90, margin: 5 }], { drone: DRONES.mini5pro }).advice.some((a) => /fixed exposure/.test(a.text)));
});

test('DJI Fly mission folders: placeholders read from a zipped waypoint folder, missions written as the same folder', async () => {
  const ids = ['D99695CF-8139-491D-B9E2-FFA42D8DE788', '0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d'];
  const kml = (ns) => `<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="${ns}"><Document><wpml:missionConfig><wpml:droneInfo><wpml:droneEnumValue>68</wpml:droneEnumValue><wpml:droneSubEnumValue>0</wpml:droneSubEnumValue></wpml:droneInfo></wpml:missionConfig><Folder><Placemark><Point><coordinates>-0.1,51.5</coordinates></Point></Placemark></Folder></Document></kml>`;
  const kmz = async (ns = 'http://www.uav.com/wpmz/1.0.2') => new Uint8Array(await (await writeZip([{ name: 'wpmz/template.kml', data: kml(ns) }, { name: 'wpmz/waylines.wpml', data: kml(ns) }])).arrayBuffer());
  // a zip of the waypoint folder, as a Mac makes it (with its __MACOSX extras)
  const zip = await writeZip([
    ...(await Promise.all(ids.map(async (id) => [
      { name: `waypoint/${id}/${id}.kmz`, data: await kmz() },
      { name: `waypoint/${id}/image/ShotSnap.json`, data: SHOT_SNAP },
    ]))).flat(),
    { name: `__MACOSX/waypoint/${ids[0]}/._${ids[0]}.kmz`, data: new Uint8Array(10) },
  ]);
  const found = await readFlyPlaceholders(await zip.arrayBuffer(), 'waypoint.zip');
  assert.deepEqual(found.map((p) => p.uuid).sort(), [...ids].sort());
  assert.ok(found.every((p) => p.app === 'fly' && p.drone.drone === 68));
  // one mission's own .kmz still works
  const one = await readFlyPlaceholders(await kmz(), `${ids[0]}.kmz`);
  assert.equal(one.length, 1); assert.equal(one[0].uuid, ids[0]);
  await assert.rejects(readFlyPlaceholders(await (await writeZip([{ name: 'notes.txt', data: 'x' }])).arrayBuffer(), 'x.zip'), /no DJI Fly mission/);

  // a mission written as its folder: <ID>/<ID>.kmz + <ID>/image/ShotSnap.json
  const plan = planMission(area, { drone: DRONES.mini5pro, height: 60, front: 0.8, side: 0.7, margin: 10, trigger: 'waypoint', pitch: -90 });
  const r = await buildMissionKmz(plan.missions[0], plan, DRONES.mini5pro, { prefix: 'wpml', ns: 'http://www.uav.com/wpmz/1.0.2', app: 'fly' });
  const jpg = new Blob([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])], { type: 'image/jpeg' });
  const folder = await readZip(await (await flyFolderZip([{ uuid: ids[0], kmz: r.blob, preview: jpg }])).arrayBuffer());
  assert.deepEqual([...folder.keys()].sort(), [`${ids[0]}/${ids[0]}.kmz`, `${ids[0]}/image/ShotSnap.json`, `map_preview/${ids[0]}/${ids[0]}.jpg`]);
  const two = await readZip(await (await flyFolderZip([{ uuid: ids[0], kmz: r.blob }, { uuid: ids[1], kmz: r.blob }], { root: 'waypoint/' })).arrayBuffer());
  assert.equal([...two.keys()].filter((k) => /^waypoint\/[^/]+\/[^/]+\.kmz$/.test(k)).length, 2);
  assert.match(newMissionId(), /^[0-9A-F]{8}-[0-9A-F]{4}-4[0-9A-F]{3}-[89AB][0-9A-F]{3}-[0-9A-F]{12}$/);
  assert.equal(new TextDecoder().decode(folder.get(`${ids[0]}/image/ShotSnap.json`)), SHOT_SNAP);
  const back = await readMissionKmz(folder.get(`${ids[0]}/${ids[0]}.kmz`), `${ids[0]}.kmz`);
  assert.equal(back.app, 'fly'); assert.equal(back.uuid, ids[0]);
  assert.ok(back.waypoints > 3);
});

test('a mission made from a DJI Fly placeholder keeps DJI Fly’s own documents, only the waypoints change', async () => {
  const head = '<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="http://www.uav.com/wpmz/1.0.2">\n  <Document>\n';
  const cfg = '    <wpml:missionConfig><wpml:flyToWaylineMode>safely</wpml:flyToWaylineMode><wpml:finishAction>goHome</wpml:finishAction><wpml:globalTransitionalSpeed>2.5</wpml:globalTransitionalSpeed><wpml:droneInfo><wpml:droneEnumValue>68</wpml:droneEnumValue><wpml:droneSubEnumValue>0</wpml:droneSubEnumValue></wpml:droneInfo></wpml:missionConfig>\n';
  const template = `${head}    <wpml:author>fly</wpml:author>\n    <wpml:createTime>1797000000000</wpml:createTime>\n    <wpml:updateTime>1797000000000</wpml:updateTime>\n${cfg}  </Document>\n</kml>\n`;
  const pm = (i, lon) => `      <Placemark><Point><coordinates>${lon},51.5</coordinates></Point><wpml:index>${i}</wpml:index><wpml:executeHeight>50</wpml:executeHeight><wpml:waypointSpeed>2.5</wpml:waypointSpeed>` +
    '<wpml:waypointTurnParam><wpml:waypointTurnMode>toPointAndStopWithContinuityCurvature</wpml:waypointTurnMode><wpml:waypointTurnDampingDist>0</wpml:waypointTurnDampingDist></wpml:waypointTurnParam><wpml:useStraightLine>0</wpml:useStraightLine>' +
    '<wpml:actionGroup><wpml:actionGroupId>1</wpml:actionGroupId><wpml:action><wpml:actionId>1</wpml:actionId><wpml:actionActuatorFunc>gimbalRotate</wpml:actionActuatorFunc></wpml:action></wpml:actionGroup>' +
    '<wpml:waypointGimbalHeadingParam><wpml:waypointGimbalPitchAngle>0</wpml:waypointGimbalPitchAngle><wpml:waypointGimbalYawAngle>0</wpml:waypointGimbalYawAngle></wpml:waypointGimbalHeadingParam></Placemark>\n';
  const waylines = `${head}${cfg}    <Folder><wpml:templateId>0</wpml:templateId><wpml:executeHeightMode>relativeToStartPoint</wpml:executeHeightMode><wpml:distance>0</wpml:distance><wpml:duration>0</wpml:duration><wpml:autoFlightSpeed>2.5</wpml:autoFlightSpeed>\n${pm(0, -0.1)}${pm(1, -0.099)}${pm(2, -0.098)}    </Folder>\n  </Document>\n</kml>\n`;
  const zip = await writeZip([{ name: 'wpmz/template.kml', data: template }, { name: 'wpmz/waylines.wpml', data: waylines }]);
  const ph = await readMissionKmz(await zip.arrayBuffer(), '0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d.kmz');
  assert.equal(ph.waypoints, 3);
  const plan = planMission(area, { drone: DRONES.mini5pro, height: 60, front: 0.8, side: 0.7, margin: 10, trigger: 'waypoint', pitch: -90 });
  const m = plan.missions[0];
  const r = await buildMissionKmz(m, plan, DRONES.mini5pro, { ...ph, template: onePlacemark(ph.template), waylines: onePlacemark(ph.waylines) });
  assert.equal(r.template.replace(/<wpml:updateTime>\d+</, ''), template.replace(/<wpml:updateTime>\d+</, ''), 'their template, only the time changed');
  const pms = r.waylines.match(/<Placemark>[\s\S]*?<\/Placemark>/g);
  assert.equal(pms.length, m.waypointsLL.length);
  for (const q of pms) {
    assert.ok(q.indexOf('takePhoto') < q.indexOf('<wpml:waypointGimbalHeadingParam>'), 'actions before the gimbal block, as DJI Fly writes them');
    assert.match(q, /<wpml:waypointGimbalPitchAngle>-90</);
    assert.match(q, /<wpml:executeHeight>60</);
    assert.doesNotMatch(q, /<wpml:actionGroupId>1<\/wpml:actionGroupId><wpml:action><wpml:actionId>1<\/wpml:actionId><wpml:actionActuatorFunc>gimbalRotate<\/wpml:actionActuatorFunc><\/wpml:action>/, 'their own actions dropped');
  }
  assert.match(r.waylines, /<wpml:distance>[1-9]/);
});
