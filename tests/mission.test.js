import test from 'node:test';
import assert from 'node:assert/strict';
import { planMission, bestAngle } from '../js/mission/planner.js';
import { DRONES, footprintAt, heightForGsd } from '../js/mission/drones.js';
import { buildMissionKmz, readMissionKmz, areaKml } from '../js/mission/wpml.js';
import { readZip } from '../js/zip.js';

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
  assert.equal((tpl.match(/<Placemark>/g) || []).length, m.waypointsLL.length);
  assert.equal((wl.match(/<Placemark>/g) || []).length, m.waypointsLL.length);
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
