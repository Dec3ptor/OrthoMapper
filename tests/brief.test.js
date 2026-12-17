import { test } from 'node:test';
import assert from 'node:assert/strict';
import { gcpAgreement, parseGcpFile, compass } from '../js/gcp.js';
import { gcpBrief, conversionNote } from '../js/brief.js';

// five points around a 200 m site, in local east/north/up metres
const X = [[0, 0, 10], [100, 0, 12], [0, 100, 11], [-100, -20, 9], [40, -100, 13]];
let seed = 7;
const noise = (s) => { seed = (seed * 16807) % 2147483647; return ((seed / 2147483647) * 2 - 1) * s; };
const pts = (fn) => X.map((x, i) => ({ name: `GCP${i + 1}`, check: i === 4, X: x, d: fn(x, i) }));

test('compass words', () => {
  assert.equal(compass(0, 1), 'north'); assert.equal(compass(1, 1), 'north-east'); assert.equal(compass(-1, -1), 'south-west'); assert.equal(compass(-1, 0.1), 'west');
});

test('RTK and a survey in another datum: a constant shift, and the heights in another system', () => {
  // the photos put every target 1.2 m east and 0.8 m south of the survey, and 47 m higher
  const A = gcpAgreement(pts(() => [1.2 + noise(0.02), -0.8 + noise(0.02), 47 + noise(0.03)]), 1);
  assert.ok(A.rtk);
  assert.ok(Math.abs(A.shift[0] + 1.2) < 0.02 && Math.abs(A.shift[1] - 0.8) < 0.02, 'survey minus photos');
  assert.ok(A.spread.xy < 0.04);
  const t = A.notes.map((n) => `${n.level}: ${n.text}`).join('\n');
  assert.match(t, /^warn: The GCPs are 1\.4\d m north-west of where the RTK photos put the targets, by about the same at every point/m);
  assert.match(t, /different coordinate system or datum/);
  assert.match(t, /^info: The GCP heights are 47\.0\d m below the RTK photo heights at every point/m);
  assert.doesNotMatch(t, /disagree with each other|parts per million|turned/);
});

test('RTK and a matching survey agree; one mis-marked point stands out', () => {
  const ok = gcpAgreement(pts(() => [noise(0.02), noise(0.02), noise(0.03)]), 0.9);
  assert.equal(ok.notes.length, 1); assert.equal(ok.notes[0].level, 'good');
  const bad = gcpAgreement(pts((x, i) => (i === 2 ? [0.45, 0.3, 0.02] : [noise(0.02), noise(0.02), noise(0.03)])), 0.9);
  const w = bad.notes.find((n) => /disagree with each other/.test(n.text));
  assert.ok(w && /GCP3 is furthest out/.test(w.text), JSON.stringify(bad.notes));
});

test('site coordinates scaled against the grid show as parts per million', () => {
  // photos (grid) 400 ppm larger than the survey (ground), e.g. a site grid at scale factor 1
  const A = gcpAgreement(pts((x) => [x[0] * 400e-6, x[1] * 400e-6, 0]), 1);
  const w = A.notes.find((n) => /parts per million/.test(n.text));
  assert.ok(w, JSON.stringify(A.notes));
  assert.match(w.text, /400 parts per million \(0\.040%\) closer together/);
  assert.match(w.text, /ground/);
});

test('without RTK: metres are normal, tens of metres are not', () => {
  const a = gcpAgreement(pts(() => [2 + noise(0.3), 1 + noise(0.3), 5]), 0);
  assert.equal(a.notes[0].level, 'info'); assert.match(a.notes[0].text, /normal without RTK/);
  const b = gcpAgreement(pts(() => [30, 0, 0]), 0);
  assert.equal(b.notes[0].level, 'warn'); assert.match(b.notes[0].text, /Check the coordinate system/);
  assert.equal(gcpAgreement([], 1), null);
});

test('a type column marks check points', () => {
  const p = parseGcpFile('# ETRS89 lat/lon, heights ODN\nname,lat,lon,height,type\nA,51.1,-1.2,10.5,control\nB,51.2,-1.3,11,check\nC,51.3,-1.1,12,CHECK POINT\n');
  assert.equal(p.order, 'latlon');
  assert.deepEqual(p.points.map((x) => x.check), [false, true, true]);
  // without the column, check is left unset (the app keeps the choice made in it)
  assert.equal(parseGcpFile('name,lat,lon,height\nA,51.1,-1.2,10').points[0].check, undefined);
});

test('conversion notes', () => {
  assert.match(conversionNote(27700), /Helmert.*OSTN15/);
  assert.match(conversionNote(25830), /same as WGS 84/);
  assert.match(conversionNote(4258), /same as WGS 84/);
  assert.equal(conversionNote(32630), null);
  assert.equal(conversionNote(4326), null);
});

test('the brief: task, file format, site, the GCP file as read, the comparison, photo positions', () => {
  const before = pts(() => [1.2, -0.8, 47]);
  const md = gcpBrief({
    now: new Date('2026-12-09T10:00:00Z'),
    site: { lat: 51.5, lon: -1.2, width: 240, height: 180, utm: '30N (EPSG:32630)', date: '2026-11-30', cameras: ['M3E'], drones: ['Mavic 3E'], photos: 3, located: 3, flights: 1 },
    positioning: { mrk: 0, xmp: 3, rtk: { fixed: 3, float: 0, single: 0, none: 0, unknown: 0 }, std: [0.01, 0.012, 0.02], absAlt: 132.4, relAlt: 80, logs: [] },
    photos: [
      { name: 'DJI_0001.JPG', time: Date.parse('2026-11-30T10:00:00Z'), lat: 51.5, lon: -1.2, absAlt: 132.4, relAlt: 80, rtk: 50 },
      { name: 'DJI_0002.JPG', time: Date.parse('2026-11-30T10:00:03Z'), lat: 51.5001, lon: -1.2, absAlt: 132.5, relAlt: 80, rtk: 50 },
      { name: 'DJI_0003.JPG', time: null, lat: 51.5002, lon: -1.2, absAlt: 132.3, relAlt: 80, rtk: 50 },
    ],
    gcp: {
      fileName: 'gcps.csv', text: 'GCP1,445000.123,200000.456,10.0\nnote ```quoted```\n', format: 'table', order: 'en', override: false,
      crs: { name: 'British National Grid (EPSG:27700)', epsg: 27700, guessed: true, distance: 42 }, warnings: [],
      points: [{ name: 'GCP1', a: 445000.123, b: 200000.456, c: 10, lat: 51.5, lon: -1.2, h: 10, nearest: 12.3, marks: 4, check: false }],
    },
    result: { stale: false, rtkShare: 1, gcp: { before, transform: { kind: 'similarity', shift: [-1.2, 0.8, -47], angle: 0.01, scale: 1.00002 }, control: { n: 4, xy: 0.012, z: 0.02 }, check: { n: 1, xy: 0.02, z: 0.03 } } },
  });
  for (const s of ['## What I need from you', '## The file to give back', 'name,lat,lon,height,type', '## Site', '## Positioning', '## The GCP file as the app read it', '## How well the GCPs agreed with the photos', '## Coordinate systems OrthoMapper converts itself', '## Photo positions']) assert.ok(md.includes(s), s);
  assert.match(md, /RTK-fixed/);
  assert.match(md, /OSTN15/);
  assert.match(md, /fixed 3, float 0/);
  assert.match(md, /1\.44 m north-west \(east -1\.20 m, north 80\.0 cm\), height -47\.00 m/);
  assert.match(md, /GCP1,445000\.123,200000\.456,10,51\.500000000,-1\.200000000,10\.000,12\.3,4,control/);
  assert.match(md, /DJI_0002\.JPG,2026-11-30T10:00:03Z,51\.500100000,-1\.200000000,132\.500,80\.00,50/);
  // the raw file holds ``` itself: the fence around it is longer, so the block stays whole
  assert.ok(md.includes('````\nGCP1,445000.123,200000.456,10.0\nnote ```quoted```\n````'));
});

test('with a lens worked out from the photos, a small even shift is put down to the lens, not the survey', () => {
  // 34 m up, self-calibrated: the lens alone can move the ground ~0.5 m sideways and ~0.7 m in height
  const d = () => [-0.22 + noise(0.02), -0.34 + noise(0.02), -0.54 + noise(0.02)];
  const self = gcpAgreement(pts(d), 1, { agl: 34, calibrated: false });
  const t = self.notes.map((n) => `${n.level}: ${n.text}`).join('\n');
  assert.ok(!self.notes.some((n) => n.level === 'warn'), t);
  assert.match(t, /^info: The GCPs are 4\d cm north-east of where the RTK photos put the targets\. That is within what the lens alone can account for/m);
  assert.match(t, /^info: The GCP heights are 5\d cm above the RTK photo heights\. That is within what the focal length alone/m);
  assert.ok(Math.abs(self.lens.xy - 0.51) < 0.01 && Math.abs(self.lens.z - 0.68) < 0.01);
  // a factory-calibrated lens fixes its centre: the same shift is then a coordinate problem
  const cal = gcpAgreement(pts(d), 1, { agl: 34, calibrated: true });
  assert.equal(cal.notes[0].level, 'warn');
  assert.match(cal.notes[0].text, /different coordinate system or datum/);
  // and a 1.4 m shift is more than any lens
  const big = gcpAgreement(pts(() => [1.2, -0.8, 0]), 1, { agl: 34, calibrated: false });
  assert.equal(big.notes[0].level, 'warn');
});

test('scale and turn are only reported when they stand out from the point-to-point differences', () => {
  // a small site: 5 points within 15 m, 3 cm of noise and no real scale; a chance fit of a few
  // thousand ppm must not read as a coordinate problem
  const small = [[0, 0, 0], [12, 1, 0], [-1, 13, 0], [-11, -3, 0], [3, -12, 0]];
  let flagged = 0;
  for (let k = 0; k < 40; k++) {
    const A = gcpAgreement(small.map((x, i) => ({ name: `P${i}`, X: x, d: [noise(0.03), noise(0.03), noise(0.03)] })), 1);
    if (A.notes.some((n) => /parts per million|turned/.test(n.text))) flagged++;
  }
  assert.ok(flagged <= 1, `${flagged} of 40 noise-only cases flagged`);
  // a real turn: the survey 0.2° anticlockwise of the photos
  const a = (0.2 * Math.PI) / 180;
  const T = gcpAgreement(pts((x) => [x[0] * Math.cos(a) + x[1] * Math.sin(a) - x[0], -x[0] * Math.sin(a) + x[1] * Math.cos(a) - x[1], 0]), 1);
  assert.match(T.notes.map((n) => n.text).join('\n'), /turned 0\.20° anticlockwise/);
});

test('a lens worked out from the photos can stretch the ground a few tenths of a percent; a calibrated one cannot', () => {
  const d = (x) => [x[0] * -3000e-6, x[1] * -3000e-6, 0];
  assert.ok(!gcpAgreement(pts(d), 1, { agl: 40, calibrated: false }).notes.some((n) => /parts per million/.test(n.text)));
  assert.ok(gcpAgreement(pts(d), 1, { agl: 40, calibrated: true }).notes.some((n) => /3009 parts per million \(0\.301%\) further apart/.test(n.text)));
  assert.ok(gcpAgreement(pts((x) => [x[0] * -400e-6, x[1] * -400e-6, 0]), 1, { agl: 80, calibrated: true }).notes.some((n) => /parts per million/.test(n.text)));
});
