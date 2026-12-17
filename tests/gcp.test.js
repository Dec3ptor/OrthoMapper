import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseGcpFile, resolveGcps, fitSimilarity3D, applySim, jacobiEigen, writeOdmGcpList, toLatLon, crsFromEpsg } from '../js/gcp.js';
import { projectionFor } from '../js/proj.js';
import { toUTM } from '../js/geo.js';
import { expSO3 } from '../js/linalg.js';

test('GCP files: OpenDroneMap list with marks, and tables with or without a header', () => {
  const odm = parseGcpFile('WGS84 UTM 30N\n699800.123 5710100.5 45.2 1520.5 980.25 DJI_0010.JPG gcp1\n699800.123 5710100.5 45.2 3010 1200 DJI_0011.JPG gcp1\n699850 5710150 46 100 200 DJI_0011.JPG gcp2\n');
  assert.equal(odm.format, 'odm');
  assert.equal(odm.crs.epsg, 32630);
  assert.equal(odm.points.length, 2);
  assert.deepEqual(odm.points[0].marks.map((m) => m.image), ['DJI_0010.JPG', 'DJI_0011.JPG']);
  const epsg = parseGcpFile('EPSG:4326\n-0.1 51.5 10 1 2 a.jpg p\n');
  assert.equal(epsg.order, 'lonlat');
  const proj = parseGcpFile('+proj=utm +zone=17 +south +datum=WGS84 +units=m +no_defs\n500000 9000000 10 1 2 a.jpg p\n');
  assert.equal(proj.crs.epsg, 32717);

  const csv = parseGcpFile('Name,Latitude,Longitude,Ellipsoidal height,Antenna height,RMS\nT1,51.50,-0.12,45.1,1.8,0.01\nT2,51.51,-0.11,46.2,1.8,0.01\n');
  assert.equal(csv.order, 'latlon');
  assert.deepEqual(csv.points.map((p) => [p.name, p.a, p.b, p.c]), [['T1', 51.5, -0.12, 45.1], ['T2', 51.51, -0.11, 46.2]]);
  const bare = parseGcpFile('1 530000.0 180000.0 12.5\n2 530050.0 180020.0 13.0\n3 530010.0 180060.0 12.0\n');
  assert.deepEqual(bare.points.map((p) => p.name), ['1', '2', '3']);
  assert.equal(bare.points[1].a, 530050);
});

test('GCP coordinates: the system that puts them by the photos is chosen, and inverted exactly', () => {
  // British National Grid points near London, photos at about 51.51, -0.12
  const bng = projectionFor(27700).fwd;
  const truth = [[51.5101, -0.1201], [51.5105, -0.1195], [51.5099, -0.119]];
  const lines = truth.map(([la, lo], k) => { const [e, n] = bng(la, lo); return `P${k} ${e.toFixed(4)} ${n.toFixed(4)} 20`; }).join('\n');
  const r = resolveGcps(parseGcpFile(lines), [51.51, -0.12]);
  assert.equal(r.crs.epsg, 27700);
  r.points.forEach((p, k) => { assert.ok(Math.abs(p.lat - truth[k][0]) < 1e-8 && Math.abs(p.lon - truth[k][1]) < 1e-8, `point ${k}`); });
  // UTM written northing first
  const utm = truth.map(([la, lo], k) => { const u = toUTM(la, lo); return `Q${k},${u.n.toFixed(3)},${u.e.toFixed(3)},20`; }).join('\n');
  const r2 = resolveGcps(parseGcpFile(utm), [51.51, -0.12]);
  assert.equal(r2.crs.epsg, 32630); assert.equal(r2.order, 'ne');
  assert.ok(Math.abs(r2.points[0].lat - truth[0][0]) < 1e-7);
  // lon, lat without a header
  const ll = parseGcpFile(truth.map(([la, lo], k) => `R${k}\t${lo}\t${la}\t20`).join('\n'));
  const r3 = resolveGcps(ll, [51.51, -0.12]);
  assert.equal(r3.crs.epsg, 4326); assert.equal(r3.order, 'lonlat');
  // a transverse Mercator grid without a closed-form inverse here (Irish TM), by Newton's method
  const itm = projectionFor(2157).fwd, [x, y] = itm(53.35, -6.26);
  const back = toLatLon(crsFromEpsg(2157), 'en', x, y, [53, -6]);
  assert.ok(Math.abs(back[0] - 53.35) < 1e-9 && Math.abs(back[1] + 6.26) < 1e-9);
});

test('similarity fit recovers a known shift, turn and scale', () => {
  const T0 = { s: 1.003, Q: expSO3([0.01, -0.02, 0.3]), t: [12.5, -7, 30] };
  const src = [[0, 0, 0], [100, 0, 2], [0, 80, -1], [90, 70, 3], [40, 30, 10]];
  const dst = src.map((p) => applySim(T0, p));
  const T = fitSimilarity3D(src, dst);
  assert.equal(T.kind, 'similarity');
  assert.ok(Math.abs(T.s - T0.s) < 1e-9);
  for (let a = 0; a < 9; a++) assert.ok(Math.abs(T.Q[a] - T0.Q[a]) < 1e-9);
  for (let a = 0; a < 3; a++) assert.ok(Math.abs(T.t[a] - T0.t[a]) < 1e-6);
  // points in a line: only the shift
  assert.equal(fitSimilarity3D([[0, 0, 0], [10, 0, 0], [20, 0, 0]], [[1, 1, 1], [11, 1, 1], [21, 1, 1]]).kind, 'shift');
  // eigenvectors
  const A = [4, 1, 0, 1, 3, 1, 0, 1, 2], E = jacobiEigen(A, 3);
  for (let k = 0; k < 3; k++) for (let i = 0; i < 3; i++) {
    const Av = A[i * 3] * E.vectors[k] + A[i * 3 + 1] * E.vectors[3 + k] + A[i * 3 + 2] * E.vectors[6 + k];
    assert.ok(Math.abs(Av - E.values[k] * E.vectors[i * 3 + k]) < 1e-9);
  }
});

test('marks are written as an OpenDroneMap gcp_list.txt and read back', () => {
  const gcps = [{ name: 'gcp 1', lat: 51.5, lon: -0.12, h: 45.1, marks: new Map([[3, [1520.5, 980.25]], [4, [10, 20]]]) }];
  const txt = writeOdmGcpList(gcps, (id) => `DJI_00${id}.JPG`);
  const back = parseGcpFile(txt);
  assert.equal(back.format, 'odm');
  assert.equal(back.points[0].name, 'gcp_1');
  assert.deepEqual(back.points[0].marks, [{ image: 'DJI_003.JPG', u: 1520.5, v: 980.25 }, { image: 'DJI_004.JPG', u: 10, v: 20 }]);
  assert.ok(Math.abs(back.points[0].b - 51.5) < 1e-9);
});
