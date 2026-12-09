// Drawing sheets: paper sizes, standard scales and where the map, the side panel and the title block go.
// Shared by the PDF plan and the QGIS print layout, so both look alike. Millimetres, y down from the top.
import { niceStep } from './measure.js';

export const PAPERS = { A4: [297, 210], A3: [420, 297], A2: [594, 420], A1: [841, 594], A0: [1189, 841] };
export const SCALES = [50, 100, 200, 250, 500, 1000, 1250, 2000, 2500, 5000, 10000, 20000, 25000, 50000, 100000];

/** Sheet size in mm, [width, height]. */
export function paperSize(paper = 'A3', orient = 'landscape') {
  const [a, b] = PAPERS[paper] || PAPERS.A3;
  return orient === 'portrait' ? [b, a] : [a, b];
}

/**
 * The parts of a sheet: { W, H, border: [x, y, w, h], mapBox (map and its grid labels), map (the map
 * frame), panel, text (body text size in pt) }. Landscape sheets have the panel on the right; portrait
 * ones along the bottom.
 */
export function sheetLayout(paper = 'A3', orient = 'landscape') {
  const [W, H] = paperSize(paper, orient), m = 10;
  const big = Math.sqrt((W * H) / (420 * 297));
  const text = Math.max(6.5, Math.min(10, 7.5 * Math.sqrt(big)));
  const lab = Math.max(5, (text / 7.5) * 6.5); // room for the grid labels round the map
  const border = [m, m, W - 2 * m, H - 2 * m];
  let mapBox, panel;
  if (orient === 'portrait') {
    const ph = Math.round(Math.max(62, Math.min(150, 0.26 * H)));
    mapBox = [m, m, W - 2 * m, H - 2 * m - ph];
    panel = [m, H - m - ph, W - 2 * m, ph];
  } else {
    const pw = Math.round(Math.max(72, Math.min(150, 0.235 * W)));
    mapBox = [m, m, W - 2 * m - pw, H - 2 * m];
    panel = [W - m - pw, m, pw, H - 2 * m];
  }
  const map = [mapBox[0] + lab, mapBox[1] + lab, mapBox[2] - 2 * lab, mapBox[3] - 2 * lab];
  return { W, H, paper, orient, border, mapBox, map, panel, text, lab };
}

/** The smallest standard scale (1:n) at which an extent [x0, y0, x1, y1] (m) fits a frame of w × h mm. */
export function fitScale(ext, w, h) {
  const need = Math.max((ext[2] - ext[0]) / w, (ext[3] - ext[1]) / h) * 1000;
  return SCALES.find((s) => s >= need * 0.999) || Math.ceil(need / 100000) * 100000;
}

/** The map window at a scale: the extent's centre, the frame's size. Returns [x0, y0, x1, y1]. */
export function windowAt(ext, scale, w, h) {
  const cx = (ext[0] + ext[2]) / 2, cy = (ext[1] + ext[3]) / 2, hw = (w * scale) / 2000, hh = (h * scale) / 2000;
  return [cx - hw, cy - hh, cx + hw, cy + hh];
}

/** Grid line spacing (m) for a map frame w mm wide at 1:scale: lines every 30–80 mm or so. */
export function gridStep(scale, w) {
  return niceStep((w * scale) / 1000, Math.max(3, Math.round(w / 45)));
}

/** A scale bar: { unit (m per segment), n (segments), mm (total length) } close to `mm` long. */
export function scaleBar(scale, mm = 60) {
  const metres = (mm * scale) / 1000;
  const unit = niceStep(metres, 5), n = Math.max(2, Math.min(6, Math.floor(metres / unit)));
  return { unit, n, mm: (n * unit * 1000) / scale };
}

/** Bounding box of point lists [[x, y], …] (several lists), grown by `pad` metres; null when empty. */
export function bboxOf(lists, pad = 0) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const l of lists) for (const p of l) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); }
  return x0 <= x1 ? [x0 - pad, y0 - pad, x1 + pad, y1 + pad] : null;
}

// ---------------- the panel and the title block ----------------
// rows of the title block: [key, share of the width]; the title row is taller
const TB_ROWS = [
  [['title', 1]],
  [['site', 0.5], ['client', 0.5]],
  [['drawing_no', 0.65], ['revision', 0.35]],
  [['drawn_by', 1 / 3], ['checked_by', 1 / 3], ['date', 1 / 3]],
  [['scale', 0.6], ['sheet', 0.4]],
  [['crs', 1]],
  [['heights', 1]],
];
export const TB_CAPTIONS = { title: 'Title', site: 'Site', client: 'Client', drawing_no: 'Drawing no.', revision: 'Rev.', drawn_by: 'Drawn', checked_by: 'Checked', date: 'Date', scale: 'Scale', sheet: 'Sheet', crs: 'Coordinate system', heights: 'Heights' };
const rowUnit = (text) => text * 0.95; // mm per ordinary row for body text of `text` pt
const titleNatural = (text) => rowUnit(text) * (TB_ROWS.length - 1 + 1.7);

/** Title block cells in a box [x, y, w, h]: [{ key, caption, x, y, w, h, big }]. */
export function titleCells([x, y, w, h], text) {
  const u = h / (TB_ROWS.length - 1 + 1.7), cells = [];
  let yy = y;
  for (const row of TB_ROWS) {
    const big = row[0][0] === 'title', rh = big ? 1.7 * u : u;
    let xx = x;
    for (const [key, share] of row) { cells.push({ key, caption: TB_CAPTIONS[key], x: xx, y: yy, w: w * share, h: rh, big }); xx += w * share; }
    yy += rh;
  }
  return cells;
}

/**
 * Where things go in the panel: { north, legend, scale, notes, title } boxes [x, y, w, h]. Landscape
 * panels stack them; portrait ones (a band under the map) put them side by side, title block right.
 */
export function panelParts(L) {
  const [px, py, pw, ph] = L.panel, t = L.text;
  if (L.orient === 'portrait') {
    const tw = Math.min(pw * 0.42, 190), cw = (pw - tw) / 3;
    return {
      north: [px, py, cw, ph * 0.5], scale: [px, py + ph * 0.5, cw, ph * 0.5],
      legend: [px + cw, py, cw, ph], notes: [px + 2 * cw, py, cw, ph],
      title: [px + pw - tw, py, tw, ph],
    };
  }
  const th = Math.min(titleNatural(t), ph * 0.42), nh = t * 3.4, sh = t * 2.6;
  const free = ph - th - nh - sh, lh = free * 0.62;
  return {
    north: [px, py, pw, nh], legend: [px, py + nh, pw, lh], scale: [px, py + nh + lh, pw, sh],
    notes: [px, py + nh + lh + sh, pw, free - lh], title: [px, py + ph - th, pw, th],
  };
}

// ---------------- words for the sheet ----------------
const fx = (v, d = 2) => (v == null || !Number.isFinite(v) ? '–' : (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d));

/** Notes about the survey for the notes box. */
/** The grid's name with its EPSG code, once. */
export const gridLabel = (g) => (String(g.name).includes(`EPSG:${g.epsg}`) ? g.name : `${g.name} (EPSG:${g.epsg})`);

export function surveyNotes(project, sd) {
  const ds = project.ds, ims = ds.images.filter((im) => im.enabled !== false && !im.outside);
  const times = ims.map((im) => im.meta.time).filter(Number.isFinite);
  const cams = [...new Set(Object.values(ds.cameras).map((c) => c.info?.name || c.model).filter(Boolean))].join(', ');
  const out = [];
  out.push(`Drone survey${times.length ? ` flown ${new Date(Math.min(...times)).toISOString().slice(0, 10)}` : ''}: ${ims.length} photos${cams ? ` (${cams})` : ''}, map pixel ${fx(project.map.pixel * 100, 1)} cm.`);
  out.push(`Coordinates: ${gridLabel(sd.grid)}.`);
  out.push(sd.heightNote);
  const G = sd.gcpResult;
  if (G?.control?.n) out.push(`Control points: ${fx(G.control.xy * 100, 1)} cm across, ${fx(G.control.z * 100, 1)} cm in height (RMS of ${G.control.n}).`);
  if (G?.check?.n) out.push(`Check points: ${fx(G.check.xy * 100, 1)} cm across, ${fx(G.check.z * 100, 1)} cm in height (RMS of ${G.check.n}).`);
  if (!G) out.push('No ground control: positions are from the drone’s GPS (typically within a few metres); distances and areas are still to scale.');
  return out.join('\n');
}

/** Grid north to true north at the middle of the window, as words. */
export function convergenceNote(sd, win) {
  const cx = (win[0] + win[2]) / 2, cy = (win[1] + win[3]) / 2;
  const [lat, lon] = sd.grid.inv(cx, cy), a = sd.grid.fwd(lat, lon), b = sd.grid.fwd(lat + 0.001, lon);
  const ang = (Math.atan2(b[0] - a[0], b[1] - a[1]) * 180) / Math.PI;
  if (Math.abs(ang) < 0.005) return 'True north is the same as grid north here.';
  return `True north is ${fx(Math.abs(ang), 2)}° ${ang > 0 ? 'east' : 'west'} of grid north here.`;
}

