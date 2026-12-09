import { test } from 'node:test';
import assert from 'node:assert/strict';
import { PdfDoc, textWidth, wrapText, winAnsi } from '../js/pdf.js';
import { sheetLayout, panelParts, titleCells, fitScale, windowAt, gridStep, scaleBar, SCALES, convergenceNote } from '../js/sheet.js';
import * as Q from '../js/qgis.js';
import { wktFor, projectionFor } from '../js/proj.js';
import { invert } from '../js/gcp.js';

test('text widths follow the Helvetica metrics', () => {
  // 'Hello' in Helvetica: H 722, e 556, l 222, l 222, o 556 = 2278/1000 em
  assert.ok(Math.abs(textWidth('Hello', 10) - (2.278 * 10 * 25.4) / 72) < 1e-9);
  assert.ok(textWidth('Hello', 10, true) > textWidth('Hello', 10));
  assert.deepEqual(winAnsi('m² – 5°'), [109, 178, 32, 150, 32, 53, 176]);
  assert.deepEqual(winAnsi('−1'), [45, 49]); // the minus sign becomes a hyphen
  const lines = wrapText('one two three four five six seven', 8, 20);
  assert.ok(lines.length > 1 && lines.every((l) => textWidth(l, 8) <= 20 || !l.includes(' ')));
  assert.deepEqual(wrapText('a\nb', 8, 100), ['a', 'b']);
});

test('a PDF has a consistent cross-reference table', async () => {
  const doc = new PdfDoc({ title: 'Test – plan' });
  const p = doc.page(420, 297);
  p.rect(10, 10, 400, 277, { stroke: '#000000', width: 0.5 });
  p.path([[20, 20], [60, 40], [20, 60]], { fill: '#2c7bb6', fillAlpha: 0.3, stroke: '#2c7bb6' }, true);
  p.text('Area 1 – 725.3 m²', 30, 30, { size: 9, bold: true, halo: 0.5, angle: 30 });
  // a 1×1 JPEG
  const jpeg = Uint8Array.from(Buffer.from('/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA=', 'base64'));
  p.image(doc.jpeg(jpeg, 1, 1), 100, 100, 50, 50);
  doc.page(297, 210).text('Sheet 2', 20, 20);
  const bytes = new Uint8Array(await (await doc.finish()).arrayBuffer());
  const s = Buffer.from(bytes).toString('latin1');
  assert.ok(s.startsWith('%PDF-1.4\n'));
  const xref = +/startxref\n(\d+)/.exec(s)[1];
  assert.equal(s.slice(xref, xref + 4), 'xref');
  const n = +/xref\n0 (\d+)/.exec(s)[1];
  const offs = s.slice(xref).split('\n').slice(3, 2 + n).map((l) => +l.slice(0, 10));
  offs.forEach((o, i) => assert.equal(s.slice(o, o + `${i + 1} 0 obj`.length), `${i + 1} 0 obj`, `object ${i + 1}`));
  assert.match(s, /\/Count 2/);
  assert.match(s, /\/ExtGState << \/GS1 \d+ 0 R >>/);
  assert.match(s, /\/Subtype \/Image \/Width 1 \/Height 1/);
  // landscape A3 in points
  assert.match(s, /\/MediaBox \[0 0 1190\.551 841\.89\]/);
});

test('sheets, scales and the title block', () => {
  for (const [paper, orient] of [['A4', 'landscape'], ['A3', 'landscape'], ['A1', 'landscape'], ['A3', 'portrait'], ['A4', 'portrait']]) {
    const L = sheetLayout(paper, orient), P = panelParts(L);
    const inside = ([x, y, w, h], [X, Y, W, H]) => x >= X - 1e-6 && y >= Y - 1e-6 && x + w <= X + W + 1e-6 && y + h <= Y + H + 1e-6;
    assert.ok(inside(L.map, L.mapBox) && inside(L.mapBox, L.border) && inside(L.panel, L.border), `${paper} ${orient}`);
    for (const [k, b] of Object.entries(P)) assert.ok(inside(b, L.panel), `${paper} ${orient} ${k}`);
    const cells = titleCells(P.title, L.text);
    assert.ok(Math.abs(cells.reduce((m, c) => Math.max(m, c.y + c.h), 0) - (P.title[1] + P.title[3])) < 1e-6);
    assert.deepEqual(new Set(cells.map((c) => c.key)).size, 12);
  }
  // 180 × 120 m in a 288 × 264 mm frame: 1:625 needed, so 1:1000
  assert.equal(fitScale([0, 0, 180, 120], 288, 264), 1000);
  assert.equal(fitScale([0, 0, 140, 120], 288, 264), 500);
  const w = windowAt([0, 0, 140, 120], 500, 288, 264);
  assert.deepEqual(w.map((v) => +v.toFixed(6)), [-2, -6, 142, 126]); // 144 × 132 m round the centre (70, 60)
  assert.equal(gridStep(500, 288), 25); // lines every 50 mm
  for (const s of SCALES) { const b = scaleBar(s, 80); assert.ok(b.mm <= 80 + 1e-9 && b.mm >= 30 && b.n >= 2, `1:${s}`); }
});

test('grid convergence: in Kent true north is west of British National Grid north', () => {
  const bng = projectionFor(27700), lat0 = 51.2, lon0 = 1.0;
  const grid = { fwd: bng.fwd, inv: (x, y) => invert(bng.fwd, x, y, [lat0, lon0]) };
  const [x, y] = bng.fwd(lat0, lon0);
  // east of the central meridian (2° W) the meridians lean back towards it: true north is west of grid
  // north, by about Δλ·sin φ ≈ 2.3°
  assert.match(convergenceNote({ grid }, [x - 50, y - 50, x + 50, y + 50]), /True north is 2\.\d\d° west of grid north/);
});

test('QGIS project XML is well formed and names the EPSG system', () => {
  const l = Q.layer({ kind: 'vector', name: 'Measured lines', source: './s.gpkg|layername=measure_lines', epsg: 27700, geometry: 'Line', wkbType: 'LineStringZ', renderer: Q.singleSymbol('line', [Q.lineLayer({ color: '#d7191c', width: 0.5 })]), labeling: Q.labels('"name" || \' – \' || "length_m"', { placement: 'line' }) });
  const r = Q.layer({ kind: 'raster', name: 'Height', source: './s_dsm.tif', epsg: 27700, pipe: Q.rampPipe([[0, '#cce3fd'], [10, '#0e3d7e']]) });
  const mu = '{00000000-0000-4000-8000-000000000001}';
  const lay = Q.layoutXml({ name: 'Plan', width: 420, height: 297, items: [Q.layoutMap('Main map', mu, 10, 10, 300, 277, [0, 0, 100, 100], 20), Q.layoutLabel('[% @site %] & co', 320, 10, 80, 10), Q.layoutLegend(mu, 320, 30, 80, 80, 'Key', [l])] });
  const xml = Q.projectXml({ title: 'Site <1>', epsg: 27700, groups: [{ name: 'Survey', layers: [l, r] }], layouts: [lay], extent: [0, 0, 100, 100], variables: { site: 'A & B' } });
  // balanced tags (a small check without a parser)
  const stack = [];
  for (const m of xml.matchAll(/<(\/?)([A-Za-z][\w-]*)[^>]*?(\/?)>/g)) {
    if (m[3]) continue;
    if (m[1]) assert.equal(stack.pop(), m[2]); else stack.push(m[2]);
  }
  assert.equal(stack.length, 0);
  assert.ok(!/[<>]1>|& co|A & B/.test(xml.replace(/<!DOCTYPE[^>]*>/, '')), 'text is escaped');
  assert.match(xml, /<authid>EPSG:27700<\/authid>/);
  assert.match(xml, /<ProjectionsEnabled type="int">1<\/ProjectionsEnabled>/);
  // QGIS recognises the system only without the datum shift
  assert.ok(!xml.includes('TOWGS84') && wktFor(27700).includes('TOWGS84'));
  assert.match(l.qml, /^<!DOCTYPE qgis/);
});
