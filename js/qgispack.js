// The survey for QGIS: a zip with a GeoPackage (orthophoto tiles and every vector layer, in the survey's
// grid), the elevation model as a GeoTIFF in the same grid, a styled QGIS project with a plan layout, the
// profiles as SVG and CSV, and a README. Everything is in one projected grid so QGIS never has to
// reproject the photo map (which would bring in its own datum shift and move it).
import { GeoPackage } from './gpkg.js';
import * as Q from './qgis.js';
import { renderOrtho, closeCache, lattice } from './gridmap.js';
import { writeTiff, deflateFloatTile } from './tiff.js';
import { writeZip } from './zip.js';
import { mercPixelSize } from './geo.js';
import * as M from './measure.js';
import { sheetLayout, panelParts, titleCells, fitScale, windowAt, gridStep, scaleBar, bboxOf, surveyNotes, convergenceNote, gridLabel } from './sheet.js';

const NODATA = -9999;
const RES = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1, 1.5, 2, 2.5, 5, 10];

const makeCanvas = (w, h) => {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
  const c = document.createElement('canvas'); c.width = w; c.height = h; return c;
};
const encode = (c, type, quality) => (c.convertToBlob ? c.convertToBlob({ type, quality }) : new Promise((res) => c.toBlob(res, type, quality)));
const yieldUI = () => new Promise((r) => setTimeout(r, 0));

/** The survey's extent in the grid: the map's edge, the measurements and the ground control. */
export function surveyExtent(sd, project) {
  const lists = [...sd.outline, ...sd.measures.map((m) => m.pts), sd.gcps.map((g) => g.xy)];
  let ext = bboxOf(lists);
  if (!ext) {
    const b = project.mapBounds();
    ext = bboxOf([[b[0], [b[0][0], b[1][1]], b[1], [b[1][0], b[0][1]]].map(([la, lo]) => sd.grid.fwd(la, lo))]);
  }
  const pad = Math.max(1, 0.02 * Math.max(ext[2] - ext[0], ext[3] - ext[1]));
  return [ext[0] - pad, ext[1] - pad, ext[2] + pad, ext[3] + pad];
}

/** The pixel size for the orthophoto in the grid: the map's own, rounded to a tidy value, within maxMP. */
export function orthoRes(project, sd, ext, maxMP) {
  const [lat] = sd.grid.inv((ext[0] + ext[2]) / 2, (ext[1] + ext[3]) / 2);
  const native = mercPixelSize(project.map.z, lat);
  let res = RES.find((r) => r >= native * 0.97) ?? 10;
  const area = (ext[2] - ext[0]) * (ext[3] - ext[1]);
  while (area / (res * res) > maxMP * 1e6) res = RES.find((r) => r > res) ?? res * 2;
  return { res, native };
}

/**
 * The orthophoto as GeoPackage tiles in the grid: { x0, y1, cols, rows, res0, zooms, tiles, bounds, res }.
 * Zoom 0 is the coarsest (one or two tiles across); the last zoom is at `res`. Opaque tiles are JPEG,
 * tiles at the map's edge PNG (they keep its transparency).
 */
export async function orthoPyramid(project, sd, ext, { res, onProgress = () => {} }) {
  const Wm = ext[2] - ext[0], Hm = ext[3] - ext[1];
  let L = 0;
  while (Math.ceil(Wm / (256 * res * 2 ** L)) > 2 || Math.ceil(Hm / (256 * res * 2 ** L)) > 2) L++;
  const res0 = res * 2 ** L, cols = Math.ceil(Wm / (256 * res0)), rows = Math.ceil(Hm / (256 * res0));
  const x0 = ext[0], y1 = ext[3];
  const levels = Array.from({ length: L + 1 }, (_, z) => { const rz = res0 / 2 ** z; return { z, rz, nc: Math.ceil(Wm / (256 * rz)), nr: Math.ceil(Hm / (256 * rz)) }; });
  const total = levels.reduce((s, l) => s + l.nc * l.nr, 0);
  const BW = 8, BH = 4, cache = new Map(), win = makeCanvas(BW * 256, BH * 256);
  const tile = makeCanvas(256, 256), tg = tile.getContext('2d', { willReadFrequently: true });
  const tiles = [], src = { store: project.store, z: project.map.z, minZ: project.map.minZ };
  let done = 0;
  try {
    for (const { z, rz, nc, nr } of levels) {
      for (let r0 = 0; r0 < nr; r0 += BH) for (let c0 = 0; c0 < nc; c0 += BW) {
        const tw = Math.min(BW, nc - c0), th = Math.min(BH, nr - r0);
        await renderOrtho(src, sd.grid.inv, { x0: x0 + c0 * 256 * rz, y1: y1 - r0 * 256 * rz, res: rz, w: tw * 256, h: th * 256 }, win, { cache });
        for (let j = 0; j < th; j++) for (let i = 0; i < tw; i++) {
          tg.clearRect(0, 0, 256, 256);
          tg.drawImage(win, i * 256, j * 256, 256, 256, 0, 0, 256, 256);
          const a = tg.getImageData(0, 0, 256, 256).data;
          let any = false, all = true;
          for (let k = 3; k < a.length; k += 4) { if (a[k]) any = true; if (a[k] !== 255) all = false; }
          done++;
          if (!any) continue;
          const b = await encode(tile, all ? 'image/jpeg' : 'image/png', 0.88);
          tiles.push({ zoom: z, col: c0 + i, row: r0 + j, data: new Uint8Array(await b.arrayBuffer()) });
        }
        onProgress(done / total);
        await yieldUI();
      }
    }
  } finally { closeCache(cache); }
  return { x0, y1, cols, rows, res0, zooms: levels.map((l) => l.z), tiles, bounds: ext, res };
}

/** The elevation model as a GeoTIFF in the grid (float32, deflate, nodata -9999). Returns { blob, x0, y1, res, w, h }. */
export async function dsmTiff(sd, ext, res, onProgress = () => {}) {
  const x0 = Math.floor(ext[0] / res) * res, y1 = Math.ceil(ext[3] / res) * res;
  const w = Math.ceil((ext[2] - x0) / res), h = Math.ceil((y1 - ext[1]) / res);
  const tx = Math.ceil(w / 256), ty = Math.ceil(h / 256), tiles = [];
  for (let j = 0; j < ty; j++) {
    for (let i = 0; i < tx; i++) {
      const at = lattice(sd.fromG, { x0: x0 + i * 256 * res, y1: y1 - j * 256 * res, res, w: 256, h: 256 });
      const t = new Float32Array(256 * 256).fill(NODATA);
      for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
        if (i * 256 + x >= w || j * 256 + y >= h) continue;
        const [E, N] = at(x, y);
        if (sd.inside(E, N)) t[y * 256 + x] = sd.hf(E, N);
      }
      tiles.push(await deflateFloatTile(t, 256, 256));
    }
    onProgress((j + 1) / ty);
    await yieldUI();
  }
  const blob = writeTiff({
    width: w, height: h, tile: 256, samples: 1, bits: 32, sampleFormat: 3, photometric: 1, predictor: 3,
    levels: [{ width: w, height: h, tiles }], geo: { epsg: sd.grid.epsg, x0, y0: y1, res }, nodata: NODATA, software: 'OrthoMapper',
  });
  return { blob, x0, y1, res, w, h };
}

// ---------------- vector layers ----------------
const R = 'REAL', T = 'TEXT', I = 'INTEGER';
const FIELDS = {
  measure_points: [['name', T], ['easting', R], ['northing', R], ['height_m', R], ['latitude', R], ['longitude', R]],
  measure_lines: [['name', T], ['kind', T], ['length_m', R], ['length_3d_m', R], ['height_change_m', R], ['climb_m', R], ['descent_m', R], ['min_height_m', R], ['max_height_m', R], ['steepest_slope_pct', R], ['sections', T]],
  measure_areas: [['name', T], ['area_m2', R], ['perimeter_m', R], ['surface_area_m2', R], ['min_height_m', R], ['max_height_m', R], ['mean_height_m', R], ['volume_base', T], ['cut_m3', R], ['fill_m3', R], ['net_m3', R], ['sections', T]],
  sections: [['code', T], ['kind', T], ['of_measure', T], ['chainage_m', R], ['length_m', R], ['min_height_m', R], ['max_height_m', R]],
  gcps: [['name', T], ['role', T], ['easting', R], ['northing', R], ['height_m', R], ['photos', I], ['err_east_m', R], ['err_north_m', R], ['err_up_m', R], ['err_xy_m', R]],
  photo_positions: [['name', T], ['height_m', R], ['aligned', I], ['time', T], ['reproj_px', R], ['gps_shift_m', R]],
  map_outline: [['area_m2', R]],
  contours: [['height_m', R], ['major', I]],
  profile_samples: [['line', T], ['distance_m', R], ['height_m', R], ['easting', R], ['northing', R]],
};
const r3 = (v) => (v == null || !Number.isFinite(v) ? null : Math.round(v * 1000) / 1000);
const ringArea = (r) => { let a = 0; for (let i = 0, j = r.length - 1; i < r.length; j = i++) a += (r[j][0] + r[i][0]) * (r[j][1] - r[i][1]); return Math.abs(a / 2); };

/** The vector layers: { name: { type, z, rows } }, and the profile samples. */
export function vectorLayers(sd) {
  const L = {};
  const add = (name, type, z, rows) => { L[name] = { type, z, rows }; };
  const pts = sd.measures.filter((m) => m.type === 'point'), lines = sd.measures.filter((m) => m.type === 'line' || m.type === 'profile'), areas = sd.measures.filter((m) => m.type === 'area');
  add('measure_points', 'POINT', true, pts.map((m) => ({ geom: m.pts[0], attrs: m.attrs })));
  add('measure_lines', 'LINESTRING', true, lines.map((m) => ({ geom: m.pts, attrs: { ...m.attrs, sections: m.letter || null } })));
  add('measure_areas', 'POLYGON', true, areas.map((m) => ({ geom: [[...m.pts, m.pts[0]]], attrs: { ...m.attrs, sections: m.letter || null } })));
  const secs = sd.measures.flatMap((m) => m.sections);
  add('sections', 'LINESTRING', false, secs.map((s) => ({
    geom: [s.a, s.b],
    attrs: { code: s.code, kind: s.kind, of_measure: s.of, chainage_m: r3(s.chainage), length_m: r3(s.length), min_height_m: r3(Math.min(...s.z.filter(Number.isFinite))), max_height_m: r3(Math.max(...s.z.filter(Number.isFinite))) },
  })));
  add('gcps', 'POINT', true, sd.gcps.map((g) => ({
    geom: [g.xy[0], g.xy[1], g.h],
    attrs: { name: g.name, role: g.check ? 'check' : 'control', easting: r3(g.xy[0]), northing: r3(g.xy[1]), height_m: r3(g.h), photos: g.marks, err_east_m: r3(g.err?.[0]), err_north_m: r3(g.err?.[1]), err_up_m: r3(g.err?.[2]), err_xy_m: g.err ? r3(Math.hypot(g.err[0], g.err[1])) : null },
  })));
  add('photo_positions', 'POINT', true, sd.photos.map((p) => ({
    geom: [p.xy[0], p.xy[1], p.z],
    attrs: { name: p.name, height_m: r3(p.z), aligned: p.aligned, time: p.time ? new Date(p.time).toISOString() : null, reproj_px: r3(p.reproj), gps_shift_m: r3(p.gpsShift) },
  })));
  add('map_outline', 'POLYGON', false, sd.outline.map((r) => ({ geom: [[...r, r[0]]], attrs: { area_m2: Math.round(ringArea(r) * 10) / 10 } })));
  add('contours', 'LINESTRING', true, sd.contours().flatMap((c) => c.lines.map((l) => ({ geom: (l.closed ? [...l.pts, l.pts[0]] : l.pts).map(([x, y]) => [x, y, c.level]), attrs: { height_m: r3(c.level), major: c.major } }))));
  // heights along the profiles and the sections, for charts in QGIS or a spreadsheet
  const samples = [];
  for (const m of sd.measures) {
    if (m.profile) m.profile.d.forEach((d, i) => samples.push({ attrs: { line: m.name, distance_m: r3(d), height_m: r3(m.profile.z[i]), easting: r3(m.profile.xy[i][0]), northing: r3(m.profile.xy[i][1]) } }));
    for (const s of m.sections) {
      s.x.forEach((x, i) => {
        const f = s.length ? (x + s.offset) / s.length : 0;
        samples.push({ attrs: { line: s.code, distance_m: r3(x), height_m: r3(s.z[i]), easting: r3(s.a[0] + f * (s.b[0] - s.a[0])), northing: r3(s.a[1] + f * (s.b[1] - s.a[1])) } });
      });
    }
  }
  return { layers: L, samples };
}

// ---------------- styles ----------------
const RED = '#d7191c', BLUE = '#2c7bb6', ORANGE = '#f07f09', BROWN = '#7a4a21', WHITE = '#ffffff';
const cased = (color, width, opts = {}) => [Q.lineLayer({ color: WHITE, width: width + 0.5, alpha: 0.85 }), Q.lineLayer({ color, width, ...opts })];

/** Project layers, styled: { order: [{ group, layers }], byTable } */
function styledLayers({ base, epsg, sd, has, rampStops }) {
  const gp = `./${base}.gpkg`;
  const v = (table, title, geometry, wkbType, renderer, labeling = '', visible = true) => (has[table] ? Q.layer({ kind: 'vector', name: title, source: `${gp}|layername=${table}`, epsg, geometry, wkbType, renderer, labeling, visible }) : null);
  const H = (f) => `format_number(${f}, 2) || ' m'`;
  const layers = {
    measure_points: v('measure_points', 'Measured points', 'Point', 'PointZ',
      Q.singleSymbol('marker', [Q.markerLayer({ shape: 'cross2', size: 3.2, color: WHITE, outline: WHITE, width: 0.9 }), Q.markerLayer({ shape: 'cross2', size: 3, color: RED, outline: RED, width: 0.45 })]),
      Q.labels(`"name" || coalesce('\\n' || ${H('"height_m"')}, '')`, { size: 7 })),
    measure_lines: v('measure_lines', 'Measured lines and profiles', 'Line', 'LineStringZ', Q.singleSymbol('line', cased(RED, 0.5)),
      Q.labels(`"name" || ' – ' || ${H('"length_m"')}`, { placement: 'line', size: 7, bold: true })),
    measure_areas: v('measure_areas', 'Measured areas', 'Polygon', 'PolygonZ',
      Q.singleSymbol('fill', [Q.fillLayer({ color: BLUE, alpha: 0.12, noOutline: true }), Q.fillLayer({ noFill: true, outline: WHITE, width: 1 }), Q.fillLayer({ noFill: true, outline: BLUE, width: 0.5 })]),
      Q.labels(`"name" || '\\n' || format_number("area_m2", 1) || ' m²' || coalesce('\\nnet ' || format_number("net_m3", 1) || ' m³', '')`, { placement: 'polygon', size: 7, bold: true })),
    sections: v('sections', 'Sections and transects', 'Line', 'LineString', Q.singleSymbol('line', cased(ORANGE, 0.35, { dash: '3;1.5' })),
      Q.labels('"code"', { placement: 'line', size: 7.5, bold: true, color: '#7a3d00' })),
    gcps: v('gcps', 'Ground control', 'Point', 'PointZ', Q.categorized('marker', 'role', [
      { value: 'control', label: 'Control point', layers: [Q.markerLayer({ shape: 'triangle', size: 3.6, color: '#ffd400', outline: '#000000', width: 0.35 })] },
      { value: 'check', label: 'Check point', layers: [Q.markerLayer({ shape: 'diamond', size: 3.4, color: WHITE, outline: '#1a4f8b', width: 0.45 })] },
    ]), Q.labels('"name"', { size: 7, bold: true })),
    contours: v('contours', 'Contours', 'Line', 'LineStringZ', Q.ruleBased('line', [
      { filter: '"major" = 1', label: `Contour, every ${fmtStep(sd.contourStep * 5)} m`, layers: [Q.lineLayer({ color: BROWN, width: 0.3 })] },
      { filter: 'ELSE', label: `Contour, every ${fmtStep(sd.contourStep)} m`, layers: [Q.lineLayer({ color: BROWN, width: 0.13, alpha: 0.75 })] },
    ]), Q.labels(`if("major" = 1, format_number("height_m", ${sd.contourStep < 1 ? 1 : 0}), '')`, { placement: 'line', size: 6, color: BROWN })),
    map_outline: v('map_outline', 'Survey boundary', 'Polygon', 'Polygon', Q.singleSymbol('fill', [Q.fillLayer({ noFill: true, outline: '#222222', width: 0.3 })])),
    photo_positions: v('photo_positions', 'Photo positions', 'Point', 'PointZ', Q.singleSymbol('marker', [Q.markerLayer({ shape: 'circle', size: 1.4, color: '#5b5b5b', outline: WHITE, width: 0.2 })]), '', false),
    ortho: Q.layer({ kind: 'raster', name: 'Orthophoto', source: `GPKG:${gp}:orthophoto`, epsg, pipe: Q.rgbPipe() }),
    dsm: has.dsm ? Q.layer({ kind: 'raster', name: 'Height (DSM)', source: `./${base}_dsm.tif`, epsg, pipe: Q.rampPipe(rampStops), visible: false }) : null,
    shade: has.dsm ? Q.layer({ kind: 'raster', name: 'Hillshade', source: `./${base}_dsm.tif`, epsg, pipe: Q.hillshadePipe(1), visible: false }) : null,
  };
  const pick = (...k) => k.map((x) => layers[x]).filter(Boolean);
  return {
    layers,
    groups: [
      { name: 'Survey', layers: pick('measure_points', 'sections', 'measure_lines', 'measure_areas', 'gcps') },
      { name: 'Terrain', layers: pick('contours', 'dsm', 'shade') },
      { name: 'Site', layers: pick('map_outline', 'photo_positions') },
      { name: 'Imagery', layers: pick('ortho') },
    ].filter((g) => g.layers.length),
  };
}
const fmtStep = (s) => String(+s.toFixed(2));

// ---------------- the print layout ----------------
const MAP_ID = 'Main map';
function layoutFor({ ext, plan, legendLayers, conv }) {
  const L = sheetLayout(plan.paper, plan.orient), P = panelParts(L), t = L.text;
  const [mx, my, mw, mh] = L.map;
  const scale = plan.scale || fitScale(ext, mw, mh);
  const win = windowAt(ext, scale, mw, mh);
  const mapU = `{${crypto.randomUUID ? crypto.randomUUID() : '00000000-0000-4000-8000-000000000001'}}`;
  const items = [Q.layoutBox(...L.border, { width: 0.5 }), Q.layoutBox(...L.panel, { width: 0.35 })];
  items.push(Q.layoutMap(MAP_ID, mapU, mx, my, mw, mh, win, gridStep(scale, mw)));
  // north arrow and its note
  const [nx, ny, nw, nh] = P.north, na = Math.min(nh * 0.78, 16);
  items.push(Q.layoutNorthArrow(mapU, nx + 3, ny + (nh - na) / 2, na));
  items.push(Q.layoutLabel(`Grid north${conv ? `\n${conv}` : ''}`, nx + na + 6, ny + 2, nw - na - 8, nh - 3, { size: t - 1.5, valign: 128 }));
  // legend
  const [lx, ly, lw, lh] = P.legend;
  items.push(Q.layoutLegend(mapU, lx + 1.5, ly + 1, lw - 3, lh - 2, 'Key', legendLayers));
  // scale bar and the scale in words
  const [sx, sy, sw, sh] = P.scale, sb = scaleBar(scale, Math.min(sw - 12, 80));
  items.push(Q.layoutScaleBar(mapU, sx + 3, sy + 1, sb.unit, sb.n));
  items.push(Q.layoutLabel(`Scale 1:[% format_number(item_variables('${MAP_ID}')['map_scale'], 0) %] at ${L.paper}`, sx + 3, sy + sh * 0.62, sw - 6, sh * 0.36, { size: t - 0.5 }));
  // notes
  const [ox, oy, ow, oh] = P.notes;
  items.push(Q.layoutBox(ox, oy, ow, oh, { width: 0.2 }));
  items.push(Q.layoutLabel('Notes', ox + 0.5, oy + 0.3, ow - 1, t * 0.6, { size: t - 1.5, bold: true }));
  items.push(Q.layoutLabel('[% @notes %]', ox + 0.5, oy + t * 0.55, ow - 1, oh - t * 0.6, { size: t - 1.5 }));
  // title block
  for (const c of titleCells(P.title, t)) {
    items.push(Q.layoutBox(c.x, c.y, c.w, c.h, { width: c.big ? 0.35 : 0.2 }));
    items.push(Q.layoutLabel(c.caption, c.x + 0.4, c.y + 0.2, c.w - 0.8, t * 0.5, { size: Math.max(4.5, t - 2.5) }));
    const value = { title: '[% @project_title %]', scale: `1:[% format_number(item_variables('${MAP_ID}')['map_scale'], 0) %] at ${L.paper}`, sheet: '1 of 1', crs: '[% @project_crs_description %] ([% @project_crs %])' }[c.key] || `[% @${c.key} %]`;
    items.push(Q.layoutLabel(value, c.x + 0.4, c.y + t * 0.38, c.w - 0.8, c.h - t * 0.4, { size: c.big ? t + 3 : t, bold: c.big, valign: c.big ? 128 : 32 }));
  }
  return { xml: Q.layoutXml({ name: `Plan ${L.paper} ${L.orient}`, width: L.W, height: L.H, items }), scale, win };
}

// ---------------- README ----------------
function readme({ base, sd, ortho, dsm, scale, plan, vars, counts }) {
  const lines = [
    `${vars.project_title || base} – survey package for QGIS`,
    '',
    'Open the .qgs file in QGIS (3.28 or later). Keep the files together: the project finds them next to itself.',
    '',
    'Files',
    `  ${base}.qgs            QGIS project: styled layers and a plan layout (Project > Layouts > “Plan …”)`,
    `  ${base}.gpkg           GeoPackage: the orthophoto (${ortho ? `${fmtStep(ortho.res * 100)} cm pixels` : 'none'}) and the vector layers below`,
    dsm ? `  ${base}_dsm.tif        Elevation model, float32 GeoTIFF, ${fmtStep(dsm.res)} m cells, nodata ${NODATA}` : null,
    counts.profiles ? '  profiles/              Each profile and section as a drawing (SVG) and a table (CSV)' : null,
    '',
    `Coordinate system: ${gridLabel(sd.grid)}. Every layer is in it, so nothing is reprojected.`,
    `Heights: ${sd.heightNote}`,
    sd.grid.epsg === 27700 ? 'British National Grid: the GCPs’ coordinates are kept as they are. Points placed without ground control were converted from GPS with the 7-parameter shift (about 2 m), not OSTN15.' : null,
    '',
    'Layers in the GeoPackage',
    '  measure_points, measure_lines, measure_areas   what you measured, with the results as attributes',
    '  sections            cross-sections and transects (codes A1, A2 …), drawn under profiles/',
    '  profile_samples     heights along every profile and section (table: line, distance_m, height_m, easting, northing)',
    '  gcps                ground control and check points, with how far the map put each one from its survey (err_*)',
    '  contours            contour lines (major = 1 every fifth)',
    '  map_outline         the edge of the mapped area',
    '  photo_positions     where each photo was taken, as aligned',
    '  orthophoto          the photo map (raster tiles)',
    '  layer_styles        default styles, used when you add a layer from the GeoPackage on its own',
    '',
    'Your own plan templates',
    '  Project > Layout Manager > “Specific” template > your .qpt, then point its map at these layers.',
    '  The title-block text comes from project variables (Project > Properties > Variables), so a template',
    '  can use the same ones:',
    ...Object.entries(vars).map(([k, v]) => `    @${k.padEnd(18)} ${String(v).split('\n')[0]}`),
    '',
    `The layout opens at 1:${scale.toLocaleString('en-GB')} on ${plan.paper} ${plan.orient}. Change the scale on the map item; the scale text follows it.`,
    '',
    'Made with OrthoMapper. Measurements from a drone survey are only as good as its ground control: check against known points before relying on them.',
  ];
  return lines.filter((l) => l != null).join('\n') + '\n';
}

// ---------------- profiles ----------------
function profileFiles(sd) {
  const files = [];
  const csv = (rows) => rows.map((r) => r.join(',')).join('\n') + '\n';
  const safe = (s) => String(s).replace(/[^\w.-]+/g, '_');
  for (const m of sd.measures) {
    if (m.profile) {
      const { svg } = M.profileSVG({ x: m.profile.d, y: m.profile.z, title: m.name, yLabel: `Height (m)`, width: 900, height: 300 });
      files.push({ name: `profiles/${safe(m.name)}.svg`, data: svg });
      files.push({ name: `profiles/${safe(m.name)}.csv`, data: csv([['distance_m', 'height_m', 'easting', 'northing'], ...m.profile.d.map((d, i) => [r3(d), r3(m.profile.z[i]), r3(m.profile.xy[i][0]), r3(m.profile.xy[i][1])])]) });
    }
    for (const s of m.sections) {
      const { svg } = M.profileSVG({ x: s.x, y: s.z, title: `${s.code} – ${s.kind} of ${s.of}${s.chainage != null ? ` at ${fmtStep(s.chainage)} m` : ''}`, yLabel: 'Height (m)', xLabel: s.kind === 'cross-section' ? 'Offset from the line (m)' : 'Distance (m)', width: 900, height: 300 });
      files.push({ name: `profiles/${safe(s.code)}.svg`, data: svg });
      files.push({ name: `profiles/${safe(s.code)}.csv`, data: csv([['distance_m', 'height_m'], ...s.x.map((x, i) => [r3(x), r3(s.z[i])])]) });
    }
  }
  return files;
}

/**
 * Build the package. plan: { paper, orient, scale (0 = fit), fields: { title, site, client, … } }.
 * Returns { blob, name, sizes }.
 */
export async function buildQgisPackage(project, tools, { plan, base, onProgress = () => {}, maxMP = 200 }) {
  const sd = tools.surveyData();
  if (!sd) throw new Error('Build a map first.');
  const epsg = sd.grid.epsg, ext = surveyExtent(sd, project);
  const step = (label, a, b) => (f) => onProgress({ label, f: a + (b - a) * f });
  // vectors
  step('Collecting the layers', 0, 0.02)(0);
  const { layers, samples } = vectorLayers(sd);
  const g = new GeoPackage();
  const has = {};
  for (const [name, l] of Object.entries(layers)) {
    if (!l.rows.length && !['measure_points', 'measure_lines', 'measure_areas'].includes(name)) continue;
    g.features(name, { type: l.type, z: l.z, epsg, fields: FIELDS[name], rows: l.rows });
    has[name] = true;
  }
  if (samples.length) g.attributes('profile_samples', { fields: FIELDS.profile_samples, rows: samples });
  // orthophoto
  const { res } = orthoRes(project, sd, ext, maxMP);
  const ortho = await orthoPyramid(project, sd, ext, { res, onProgress: step('Drawing the orthophoto in the grid', 0.02, 0.8) });
  g.tiles('orthophoto', { epsg, ...ortho, identifier: 'Orthophoto', description: `Orthophoto, ${fmtStep(res * 100)} cm pixels` });
  // elevation
  let dsm = null;
  if (!sd.flat) {
    // half the height grid's cell (the heights between are interpolated, so this loses nothing), within 25 MP
    const area = (ext[2] - ext[0]) * (ext[3] - ext[1]);
    let dres = [...RES].reverse().find((r) => r <= sd.cell / 2) ?? RES[0];
    while (area / (dres * dres) > 25e6) dres = RES.find((r) => r > dres) ?? dres * 2;
    dres = Math.max(dres, 0.05);
    dsm = await dsmTiff(sd, ext, dres, step('Writing the elevation model', 0.8, 0.9));
    has.dsm = true;
  }
  // project
  step('Writing the project', 0.9, 1)(0);
  const st = sd.stats, ramp = M.RAMPS.height;
  const rampStops = st ? ramp.map((c, i) => [+(st.lo + ((st.hi - st.lo) * i) / (ramp.length - 1)).toFixed(3), c, `${(st.lo + ((st.hi - st.lo) * i) / (ramp.length - 1)).toFixed(2)} m`]) : [[0, ramp[0]], [1, ramp[6]]];
  const { layers: styled, groups } = styledLayers({ base, epsg, sd, has, rampStops });
  for (const [table, l] of Object.entries(styled)) if (l && has[table]) g.style(table, l.qml, `${l.name} (OrthoMapper)`);
  const legendLayers = ['measure_points', 'measure_lines', 'sections', 'measure_areas', 'gcps', 'contours', 'map_outline'].map((k) => has[k] && styled[k]).filter(Boolean);
  const L0 = sheetLayout(plan.paper, plan.orient), win0 = windowAt(ext, plan.scale || fitScale(ext, L0.map[2], L0.map[3]), L0.map[2], L0.map[3]);
  const conv = convergenceNote(sd, win0);
  const { xml: layout, scale } = layoutFor({ ext, plan, legendLayers, conv });
  const f = plan.fields || {};
  const vars = {
    project_title: f.title || base, site: f.site || '', client: f.client || '', drawing_no: f.drawing_no || '', revision: f.revision || '',
    drawn_by: f.drawn_by || '', checked_by: f.checked_by || '', date: f.date || new Date().toISOString().slice(0, 10),
    heights: sd.abs ? `GCP heights (${f.datum || 'as surveyed'})` : sd.seaRef ? `Above sea level, fitted to ${sd.seaRef.source}` : 'Above the take-off point (no ground control)',
    notes: [plan.notes, surveyNotes(project, sd)].filter(Boolean).join('\n'), grid_convergence: conv,
  };
  const projVars = Object.fromEntries(Object.entries(vars).filter(([k]) => k !== 'project_title'));
  const qgs = Q.projectXml({ title: vars.project_title, epsg, groups, layouts: [layout], extent: ext, variables: projVars });
  const gpkg = new Uint8Array(await g.finish().arrayBuffer());
  const files = [
    { name: `${base}/${base}.qgs`, data: qgs },
    { name: `${base}/${base}.gpkg`, data: gpkg },
  ];
  if (dsm) files.push({ name: `${base}/${base}_dsm.tif`, data: new Uint8Array(await dsm.blob.arrayBuffer()) });
  const prof = profileFiles(sd);
  for (const p of prof) files.push({ name: `${base}/${p.name}`, data: p.data });
  files.push({ name: `${base}/README.txt`, data: readme({ base, sd, ortho, dsm, scale, plan, vars, counts: { profiles: prof.length } }) });
  // the GeoPackage and GeoTIFF are already compressed inside
  const blob = await writeZip(files, { compress: true });
  onProgress({ label: 'Done', f: 1 });
  return { blob, name: `${base}_qgis.zip`, sizes: { gpkg: gpkg.length, dsm: dsm?.blob.size || 0, tiles: ortho.tiles.length, res: ortho.res, scale } };
}

export const _test = { styledLayers, layoutFor, readme, vectorLayers };
