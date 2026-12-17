// Engineering-style plan sheets as PDF: the map in the survey's grid at a standard scale, with a
// coordinate grid, north arrow, scale bar, key, notes and title block; then the measurements as a table and
// every profile, cross-section and transect drawn to scale. The same drawing code paints the on-screen
// preview (CanvasPage), so what you see is what you get.
import { PdfDoc, textWidth, wrapText } from './pdf.js';
import { renderOrtho, closeCache, lattice } from './gridmap.js';
import * as M from './measure.js';
import { sheetLayout, panelParts, titleCells, fitScale, windowAt, gridStep, scaleBar, SCALES, surveyNotes, convergenceNote, gridLabel } from './sheet.js';
import { surveyExtent } from './qgispack.js';

const PT = 25.4 / 72;
const C = { red: '#d7191c', blue: '#2c7bb6', orange: '#f07f09', orangeText: '#7a3d00', brown: '#7a4a21', ink: '#1a1a1a', grey: '#6b6b6b', light: '#d9d9d9', white: '#ffffff', gcp: '#ffd400', check: '#1a4f8b', ground: '#e9dfcc' };
const makeCanvas = (w, h) => {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
  const c = document.createElement('canvas'); c.width = w; c.height = h; return c;
};
const encode = (c, type, quality) => (c.convertToBlob ? c.convertToBlob({ type, quality }) : new Promise((res) => c.toBlob(res, type, quality)));
const yieldUI = () => new Promise((r) => setTimeout(r, 0));
const f = (v, d = 2) => (v == null || !Number.isFinite(v) ? '–' : (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d));
const fT = (v, d = 2) => (v == null || !Number.isFinite(v) ? '–' : Number(v.toFixed(d)).toLocaleString('en-GB', { minimumFractionDigits: d, maximumFractionDigits: d }));

/** Drawing on a canvas with the same calls as PdfPage (mm, y down), for the preview. */
export class CanvasPage {
  constructor(ctx, pxPerMm) { this.g = ctx; this.k = pxPerMm; ctx.setTransform(pxPerMm, 0, 0, pxPerMm, 0, 0); ctx.lineJoin = 'round'; }
  save() { this.g.save(); }
  restore() { this.g.restore(); }
  clipRect(x, y, w, h) { this.g.beginPath(); this.g.rect(x, y, w, h); this.g.clip(); }
  apply(s) {
    const g = this.g;
    if (s.stroke) { g.strokeStyle = s.stroke; g.lineWidth = s.width ?? 0.25; g.setLineDash(s.dash || []); g.lineCap = ['butt', 'round', 'square'][s.cap ?? 0]; g.lineJoin = ['miter', 'round', 'bevel'][s.join ?? 1]; }
    if (s.fill) g.fillStyle = s.fill;
  }
  draw(s, closed) {
    const g = this.g;
    if (s.fill && closed) { g.globalAlpha = s.fillAlpha ?? s.alpha ?? 1; g.fill(s.evenOdd ? 'evenodd' : 'nonzero'); }
    if (s.stroke) { g.globalAlpha = s.alpha ?? 1; g.stroke(); }
    g.globalAlpha = 1;
  }
  path(pts, s = {}, close = false) {
    if (pts.length < 2) return;
    const g = this.g; g.save(); this.apply(s); g.beginPath();
    g.moveTo(pts[0][0], pts[0][1]); for (let i = 1; i < pts.length; i++) g.lineTo(pts[i][0], pts[i][1]);
    if (close) g.closePath();
    this.draw(s, close); g.restore();
  }
  line(x0, y0, x1, y1, s) { this.path([[x0, y0], [x1, y1]], s); }
  rect(x, y, w, h, s = {}) { const g = this.g; g.save(); this.apply(s); g.beginPath(); g.rect(x, y, w, h); this.draw(s, true); g.restore(); }
  circle(cx, cy, r, s = {}) { const g = this.g; g.save(); this.apply(s); g.beginPath(); g.arc(cx, cy, r, 0, 2 * Math.PI); this.draw(s, true); g.restore(); }
  text(str, x, y, o = {}) {
    const g = this.g, size = (o.size ?? 8) * PT, w = textWidth(str, o.size ?? 8, o.bold);
    g.save();
    g.translate(x, y); g.rotate((-(o.angle || 0) * Math.PI) / 180);
    g.font = `${o.bold ? 'bold ' : ''}${size}px Helvetica, Arial, sans-serif`;
    g.textBaseline = 'alphabetic';
    const dx = o.align === 'center' ? -w / 2 : o.align === 'right' ? -w : 0;
    const dy = o.valign === 'middle' ? 0.35 * size : o.valign === 'top' ? 0.75 * size : o.valign === 'bottom' ? -0.22 * size : 0;
    if (o.alpha != null) g.globalAlpha = o.alpha;
    if (o.halo) { g.strokeStyle = o.haloColor || '#ffffff'; g.lineWidth = o.halo * 2; g.lineJoin = 'round'; g.strokeText(str, dx, dy); }
    g.fillStyle = o.color || '#000000'; g.fillText(str, dx, dy);
    g.restore();
    return w;
  }
  async raster(c, x, y, w, h) { this.g.drawImage(c, x, y, w, h); }
}

/** The PDF page gets the same raster call: the canvas goes in as a JPEG. */
function pdfRaster(doc, page) {
  page.raster = async (c, x, y, w, h) => {
    const b = await encode(c, 'image/jpeg', 0.86);
    page.image(doc.jpeg(new Uint8Array(await b.arrayBuffer()), c.width, c.height), x, y, w, h);
  };
  return page;
}

// ---------------- the map picture ----------------
/**
 * Paint the background of the map frame: the photo map, height or slope colours, or nothing, as canvases
 * of at most 2048 px placed side by side. win: the grid window; frame: [x, y, w, h] mm; dpi.
 */
async function mapRaster(D, { project, sd, win, frame, dpi, background, opacity = 0.55, onProgress }) {
  if (background === 'none' || D.skip) return;
  const k = dpi / 25.4, W = Math.ceil(frame[2] * k), H = Math.ceil(frame[3] * k);
  const res = (win[2] - win[0]) / W, T = 2048;
  const ortho = background === 'ortho' || background === 'ortho-height' || background === 'ortho-slope';
  const colour = background === 'height' || background === 'ortho-height' ? 'height' : background === 'slope' || background === 'ortho-slope' ? 'slope' : null;
  const st = sd.stats, lut = colour ? M.rampLUT(M.RAMPS[colour]) : null;
  const lo = colour === 'slope' ? 0 : st?.lo, span = colour === 'slope' ? st?.shi : st ? st.hi - st.lo : 1;
  const alpha = ortho ? opacity : 1;
  const cache = new Map(), src = { store: project.store, z: project.map.z, minZ: project.map.minZ };
  const nx = Math.ceil(W / T), ny = Math.ceil(H / T);
  let done = 0;
  try {
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      // one pixel of overlap with the next piece, so no hairline shows between them
      const px0 = i * T, py0 = j * T, tw = Math.min(T, W - px0) + (i < nx - 1 ? 1 : 0), th = Math.min(T, H - py0) + (j < ny - 1 ? 1 : 0);
      const c = makeCanvas(tw, th), g = c.getContext('2d', { willReadFrequently: !!colour });
      g.fillStyle = '#ffffff'; g.fillRect(0, 0, tw, th);
      const w = { x0: win[0] + px0 * res, y1: win[3] - py0 * res, res, w: tw, h: th };
      if (ortho) { const o = await renderOrtho(src, sd.grid.inv, w, null, { cache }); g.drawImage(o, 0, 0); }
      if (colour && st && !sd.flat) {
        const img = g.getImageData(0, 0, tw, th), d = img.data, at = lattice(sd.fromG, w);
        for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) {
          const [E, N] = at(x, y);
          if (!sd.inside(E, N)) continue;
          const v = colour === 'slope' ? sd.slopeF(E, N) : sd.hf(E, N);
          const t = Math.max(0, Math.min(255, Math.round(((v - lo) / span) * 255)));
          const sh = colour === 'slope' ? 1 : 0.55 + 0.45 * (sd.shadeF(E, N) / 0.7071);
          const o = (y * tw + x) * 4;
          for (let ch = 0; ch < 3; ch++) d[o + ch] = d[o + ch] * (1 - alpha) + Math.min(255, lut[t * 3 + ch] * sh) * alpha;
        }
        g.putImageData(img, 0, 0);
      }
      await D.raster(c, frame[0] + px0 / k, frame[1] + py0 / k, tw / k, th / k);
      onProgress?.(++done / (nx * ny));
      await yieldUI();
    }
  } finally { closeCache(cache); }
}

// ---------------- the map's vectors ----------------
const halo = (D, pts, width, close = false) => D.path(pts, { stroke: C.white, width: width + 0.45, alpha: 0.9, cap: 1 }, close);
function along(pts) {
  let best = 0, k = 0;
  for (let i = 1; i < pts.length; i++) { const l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); if (l > best) { best = l; k = i; } }
  const a = pts[k - 1], b = pts[k];
  let ang = (Math.atan2(-(b[1] - a[1]), b[0] - a[0]) * 180) / Math.PI;
  if (ang > 90) ang -= 180; if (ang < -90) ang += 180;
  return { x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2, ang, len: best };
}
function centroid(pts) {
  let A = 0, cx = 0, cy = 0;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) { const a = pts[j][0] * pts[i][1] - pts[i][0] * pts[j][1]; A += a; cx += (pts[j][0] + pts[i][0]) * a; cy += (pts[j][1] + pts[i][1]) * a; }
  return Math.abs(A) < 1e-9 ? pts[0] : [cx / (3 * A), cy / (3 * A)];
}
/** Labels along a line in mm: every `gap` mm, upright, where the line is straight enough. */
function lineLabels(pts, gap, first, minLen) {
  const out = [];
  let total = 0;
  for (let i = 1; i < pts.length; i++) total += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
  if (total < minLen) return out;
  let next = Math.min(first, total / 2), run = 0;
  for (let i = 1; i < pts.length && out.length < 50; i++) {
    const a = pts[i - 1], b = pts[i], l = Math.hypot(b[0] - a[0], b[1] - a[1]);
    while (next <= run + l && l > 0) {
      const t = (next - run) / l;
      let ang = (Math.atan2(-(b[1] - a[1]), b[0] - a[0]) * 180) / Math.PI;
      if (ang > 90) ang -= 180; if (ang < -90) ang += 180;
      out.push({ x: a[0] + t * (b[0] - a[0]), y: a[1] + t * (b[1] - a[1]), ang });
      next += gap;
    }
    run += l;
  }
  return out;
}

/** What the map shows, for the key. */
function drawMapVectors(D, ctx) {
  const { sd, toMM, frame, show, t, contours } = ctx, used = new Set();
  const inFrame = ([x, y], m = 0) => x >= frame[0] + m && x <= frame[0] + frame[2] - m && y >= frame[1] + m && y <= frame[1] + frame[3] - m;
  D.save();
  D.clipRect(...frame);
  // contours
  if (contours?.length) {
    for (const c of contours) for (const l of c.lines) {
      const pts = (l.closed ? [...l.pts, l.pts[0]] : l.pts).map(toMM);
      D.path(pts, c.major ? { stroke: C.brown, width: 0.28, alpha: 0.95 } : { stroke: C.brown, width: 0.12, alpha: 0.75 });
    }
    used.add('contours');
    for (const c of contours) if (c.major) for (const l of c.lines) {
      const pts = (l.closed ? [...l.pts, l.pts[0]] : l.pts).map(toMM);
      for (const p of lineLabels(pts, 90, 25, 22)) if (inFrame([p.x, p.y], 4)) D.text(f(c.level, ctx.contourDec), p.x, p.y, { size: t - 2, color: C.brown, align: 'center', valign: 'middle', angle: p.ang, halo: 0.5 });
    }
  }
  // the map's edge
  if (show.outline && sd.outline.length) { for (const r of sd.outline) D.path(r.map(toMM), { stroke: '#333333', width: 0.25 }, true); used.add('outline'); }
  // photo positions
  if (show.photos && sd.photos.length) { for (const p of sd.photos) D.circle(...toMM(p.xy), 0.45, { fill: '#555555', stroke: C.white, width: 0.12 }); used.add('photos'); }
  const ms = show.measures ? sd.measures : [];
  // areas, lines, sections, points, in that order (points on top)
  for (const m of ms.filter((m) => m.type === 'area')) {
    const pts = m.pts.map(toMM);
    D.path(pts, { fill: C.blue, fillAlpha: 0.12 }, true);
    halo(D, [...pts, pts[0]], 0.45); D.path(pts, { stroke: C.blue, width: 0.45 }, true);
    used.add('area');
  }
  for (const m of ms.filter((m) => m.type === 'line' || m.type === 'profile')) {
    const pts = m.pts.map(toMM);
    halo(D, pts, 0.45); D.path(pts, { stroke: C.red, width: 0.45, cap: 1 });
    for (const p of [pts[0], pts[pts.length - 1]]) D.circle(p[0], p[1], 0.55, { fill: C.red, stroke: C.white, width: 0.15 });
    used.add(m.type === 'profile' ? 'profile' : 'line');
  }
  if (show.sections) for (const m of ms) for (const s of m.sections) {
    const a = toMM(s.a), b = toMM(s.b);
    halo(D, [a, b], 0.32); D.path([a, b], { stroke: C.orange, width: 0.32, dash: [1.8, 0.9] });
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, ux = (b[0] - a[0]) / L, uy = (b[1] - a[1]) / L;
    for (const [p, sg] of [[a, -1], [b, 1]]) D.text(s.code, p[0] + sg * ux * 2.4, p[1] + sg * uy * 2.4, { size: t - 1.5, bold: true, color: C.orangeText, align: 'center', valign: 'middle', halo: 0.45 });
    used.add(m.type === 'area' ? 'transect' : 'section');
  }
  for (const m of ms.filter((m) => m.type === 'point')) {
    const [x, y] = toMM(m.pts[0]), r = 1.3;
    for (const [w, col] of [[0.85, C.white], [0.35, C.red]]) { D.line(x - r, y - r, x + r, y + r, { stroke: col, width: w, cap: 1 }); D.line(x - r, y + r, x + r, y - r, { stroke: col, width: w, cap: 1 }); }
    used.add('point');
  }
  // ground control
  if (show.gcps) for (const g of sd.gcps) {
    const [x, y] = toMM(g.xy), s = 1.9;
    if (g.check) D.path([[x, y - s], [x + s, y], [x, y + s], [x - s, y]], { fill: C.white, stroke: C.check, width: 0.3 }, true);
    else D.path([[x, y - s], [x + s * 0.95, y + s * 0.65], [x - s * 0.95, y + s * 0.65]], { fill: C.gcp, stroke: '#000000', width: 0.25 }, true);
    D.text(g.name, x + 2.4, y - 1.2, { size: t - 1.5, bold: true, halo: 0.45 });
    used.add(g.check ? 'check' : 'control');
  }
  // labels last, over everything
  if (show.labels) {
    for (const m of ms) {
      if (m.type === 'point') {
        const [x, y] = toMM(m.pts[0]);
        D.text(m.name, x + 2, y - 1.6, { size: t - 1, bold: true, halo: 0.5 });
        if (m.attrs.height_m != null) D.text(`${f(m.attrs.height_m)} m`, x + 2, y + 1.6, { size: t - 1.5, valign: 'top', halo: 0.5 });
      } else if (m.type === 'area') {
        const c = centroid(m.pts.map(toMM)), lines = [[m.name, true], [`${fT(m.attrs.area_m2, 1)} m²`, false]];
        if (m.attrs.net_m3 != null) lines.push([`net ${fT(m.attrs.net_m3, 1)} m³`, false]);
        lines.forEach(([s, b], i) => D.text(s, c[0], c[1] + (i - (lines.length - 1) / 2) * (t - 0.5) * PT * 1.25, { size: t - 1, bold: b, align: 'center', valign: 'middle', halo: 0.5 }));
      } else {
        const a = along(m.pts.map(toMM)), label = `${m.name} – ${fT(m.attrs.length_m)} m`;
        if (a.len > textWidth(label, t - 1, true) * 0.6) {
          const r = (a.ang * Math.PI) / 180;
          D.text(label, a.x - Math.sin(r) * 1.2, a.y - Math.cos(r) * 1.2, { size: t - 1, bold: true, align: 'center', valign: 'bottom', angle: a.ang, halo: 0.5 });
        }
      }
    }
  }
  D.restore();
  return used;
}

/** The coordinate grid: crosses inside, ticks on the frame and the values round the edge. */
function drawGrid(D, { win, frame, toMM, step, t, lines }) {
  const [mx, my, mw, mh] = frame, dec = step < 1 ? 1 : 0;
  const xs = [], ys = [];
  for (let x = Math.ceil(win[0] / step) * step; x <= win[2] + 1e-9; x += step) xs.push(x);
  for (let y = Math.ceil(win[1] / step) * step; y <= win[3] + 1e-9; y += step) ys.push(y);
  D.save(); D.clipRect(mx, my, mw, mh);
  if (lines) {
    for (const x of xs) { const X = toMM([x, 0])[0]; D.line(X, my, X, my + mh, { stroke: C.white, width: 0.12, alpha: 0.7 }); }
    for (const y of ys) { const Y = toMM([0, y])[1]; D.line(mx, Y, mx + mw, Y, { stroke: C.white, width: 0.12, alpha: 0.7 }); }
  }
  for (const x of xs) for (const y of ys) {
    const [X, Y] = toMM([x, y]), a = 1.8;
    for (const [w, col] of [[0.5, C.white], [0.16, C.ink]]) { D.line(X - a, Y, X + a, Y, { stroke: col, width: w }); D.line(X, Y - a, X, Y + a, { stroke: col, width: w }); }
  }
  D.restore();
  const tick = 1.6, s = t - 1.8;
  for (const x of xs) {
    const X = toMM([x, 0])[0];
    if (X < mx + 3 || X > mx + mw - 3) continue;
    D.line(X, my, X, my + tick, { stroke: C.ink, width: 0.2 }); D.line(X, my + mh - tick, X, my + mh, { stroke: C.ink, width: 0.2 });
    D.text(`${f(x, dec)} E`, X, my - 1, { size: s, align: 'center' });
    D.text(`${f(x, dec)} E`, X, my + mh + 1, { size: s, align: 'center', valign: 'top' });
  }
  for (const y of ys) {
    const Y = toMM([0, y])[1];
    if (Y < my + 3 || Y > my + mh - 3) continue;
    D.line(mx, Y, mx + tick, Y, { stroke: C.ink, width: 0.2 }); D.line(mx + mw - tick, Y, mx + mw, Y, { stroke: C.ink, width: 0.2 });
    D.text(`${f(y, dec)} N`, mx - 1, Y, { size: s, align: 'center', angle: 90 });
    D.text(`${f(y, dec)} N`, mx + mw + 1, Y, { size: s, align: 'center', valign: 'top', angle: 90 });
  }
}

// ---------------- the panel ----------------
function drawNorth(D, [x, y, w, h], t, note) {
  const ah = Math.min(h * 0.72, 15), aw = ah * 0.5, cx = x + 4 + aw / 2, top = y + (h - ah) / 2 + 2.5, base = top + ah;
  D.text('N', cx, top - 0.8, { size: t + 1, bold: true, align: 'center' });
  D.path([[cx, top], [cx - aw / 2, base], [cx, base - ah * 0.28]], { fill: C.ink }, true);
  D.path([[cx, top], [cx + aw / 2, base], [cx, base - ah * 0.28]], { fill: C.white, stroke: C.ink, width: 0.25 }, true);
  D.path([[cx, top], [cx - aw / 2, base], [cx, base - ah * 0.28], [cx + aw / 2, base]], { stroke: C.ink, width: 0.25 }, true);
  const tx = x + aw + 9, tw = x + w - tx - 2;
  D.text('Grid north', tx, y + h / 2 - (note ? 2.5 : 0), { size: t, bold: true, valign: 'middle' });
  if (note) wrapText(note, t - 2, tw).slice(0, 3).forEach((l, i) => D.text(l, tx, y + h / 2 + 1.2 + i * (t - 2) * PT * 1.2, { size: t - 2, color: C.grey, valign: 'top' }));
}

function drawKey(D, [x, y, w, h], t, items) {
  D.text('Key', x + 3, y + 4.5, { size: t + 1, bold: true });
  const row = Math.max(3.6, t * 0.6), sw = 8;
  let yy = y + 8.5;
  for (const it of items) {
    if (yy + row > y + h) break;
    const cy = yy + row / 2 - 0.4, sx = x + 3;
    it.draw(D, sx, cy, sw);
    const lines = wrapText(it.label, t - 1, w - sw - 9);
    lines.forEach((l, i) => D.text(l, sx + sw + 2.5, cy + i * (t - 1) * PT * 1.15, { size: t - 1, valign: 'middle' }));
    yy += row + (lines.length - 1) * (t - 1) * PT * 1.15;
  }
  return yy;
}

function keyItems(used, { sd, background, contourStep }) {
  const items = [];
  const sym = (fn) => fn;
  if (background === 'height' || background === 'ortho-height' || background === 'slope' || background === 'ortho-slope') {
    const slope = background.endsWith('slope'), st = sd.stats, lut = M.RAMPS[slope ? 'slope' : 'height'];
    if (st) items.push({ label: slope ? `Slope, 0 to ${f(st.shi, 0)}°` : `Height ${f(st.lo)} to ${f(st.hi)} m`, draw: sym((D, x, y, w) => { const n = lut.length; for (let i = 0; i < n; i++) D.rect(x + (i * w) / n, y - 1.4, w / n + 0.05, 2.8, { fill: lut[i] }); D.rect(x, y - 1.4, w, 2.8, { stroke: C.grey, width: 0.1 }); }) });
  }
  const line = (stroke, width, dash, cased = true) => (D, x, y, w) => { if (cased) D.line(x, y, x + w, y, { stroke: C.white, width: width + 0.45 }); D.line(x, y, x + w, y, { stroke, width, dash }); };
  if (used.has('point')) items.push({ label: 'Measured point (height)', draw: (D, x, y, w) => { const c = x + w / 2, r = 1.2; D.line(c - r, y - r, c + r, y + r, { stroke: C.red, width: 0.35 }); D.line(c - r, y + r, c + r, y - r, { stroke: C.red, width: 0.35 }); } });
  if (used.has('line')) items.push({ label: 'Measured distance', draw: line(C.red, 0.45) });
  if (used.has('profile')) items.push({ label: 'Height profile', draw: line(C.red, 0.45) });
  if (used.has('area')) items.push({ label: 'Measured area / volume', draw: (D, x, y, w) => D.rect(x, y - 1.5, w, 3, { fill: C.blue, fillAlpha: 0.15, stroke: C.blue, width: 0.4 }) });
  if (used.has('section')) items.push({ label: 'Cross-section (see sections sheet)', draw: line(C.orange, 0.32, [1.8, 0.9]) });
  if (used.has('transect')) items.push({ label: 'Transect (see sections sheet)', draw: line(C.orange, 0.32, [1.8, 0.9]) });
  if (used.has('control')) items.push({ label: 'Ground control point', draw: (D, x, y, w) => { const c = x + w / 2, s = 1.7; D.path([[c, y - s], [c + s * 0.95, y + s * 0.65], [c - s * 0.95, y + s * 0.65]], { fill: C.gcp, stroke: '#000000', width: 0.25 }, true); } });
  if (used.has('check')) items.push({ label: 'Check point', draw: (D, x, y, w) => { const c = x + w / 2, s = 1.6; D.path([[c, y - s], [c + s, y], [c, y + s], [c - s, y]], { fill: C.white, stroke: C.check, width: 0.3 }, true); } });
  if (used.has('contours')) {
    items.push({ label: `Contour, every ${+(contourStep * 5).toFixed(2)} m (labelled)`, draw: line(C.brown, 0.28, null, false) });
    items.push({ label: `Contour, every ${+contourStep.toFixed(2)} m`, draw: line(C.brown, 0.12, null, false) });
  }
  if (used.has('outline')) items.push({ label: 'Edge of the survey', draw: line('#333333', 0.25, null, false) });
  if (used.has('photos')) items.push({ label: 'Photo position', draw: (D, x, y, w) => D.circle(x + w / 2, y, 0.5, { fill: '#555555' }) });
  return items;
}

function drawScale(D, [x, y, w, h], t, scale, paper) {
  const sb = scaleBar(scale, Math.min(w - 14, 90)), seg = sb.mm / sb.n, bx = x + 4, by = y + h * 0.42, bh = 1.8;
  for (let i = 0; i < sb.n; i++) D.rect(bx + i * seg, by, seg, bh, { fill: i % 2 ? C.white : C.ink, stroke: C.ink, width: 0.18 });
  for (let i = 0; i <= sb.n; i++) D.text(`${+(i * sb.unit).toFixed(3)}${i === sb.n ? ' m' : ''}`, bx + i * seg, by - 1, { size: t - 2, align: i === sb.n ? 'left' : 'center' });
  D.text(`Scale 1:${scale.toLocaleString('en-GB')} at ${paper}`, bx, by + bh + 3.8, { size: t - 0.5, bold: true });
  D.text('If printed at another size, use the bar.', bx, by + bh + 3.8 + t * PT * 1.25, { size: t - 2.5, color: C.grey });
}

function drawNotes(D, [x, y, w, h], t, text) {
  D.rect(x, y, w, h, { stroke: C.ink, width: 0.2 });
  D.text('Notes', x + 1.5, y + 3.6, { size: t - 1, bold: true });
  const size = t - 1.8, lh = size * PT * 1.25;
  let lines = wrapText(text, size, w - 3);
  const max = Math.floor((h - 6) / lh);
  if (lines.length > max) { lines = lines.slice(0, max); lines[max - 1] += ' …'; }
  lines.forEach((l, i) => D.text(l, x + 1.5, y + 7 + i * lh, { size }));
}

function drawTitle(D, box, t, values) {
  for (const c of titleCells(box, t)) {
    D.rect(c.x, c.y, c.w, c.h, { stroke: C.ink, width: c.big ? 0.35 : 0.2 });
    D.text(c.caption, c.x + 1, c.y + 2.3, { size: Math.max(4.5, t - 2.8), color: C.grey });
    const v = values[c.key] ?? '';
    if (c.big) {
      const size = t + 3.5, lines = wrapText(v, size, c.w - 2, true).slice(0, 2), lh = size * PT * 1.1;
      lines.forEach((l, i) => D.text(l, c.x + 1, c.y + c.h / 2 + 1.2 + (i - (lines.length - 1) / 2) * lh, { size, bold: true, valign: 'middle' }));
    } else {
      let s = t - 0.5;
      while (s > 5 && textWidth(v, s) > c.w - 2) s -= 0.25;
      D.text(v, c.x + 1, c.y + c.h - 1.5, { size: s });
    }
  }
}

function frameAndPanel(D, L) {
  D.rect(...L.border, { stroke: C.ink, width: 0.5 });
  D.rect(...L.panel, { stroke: C.ink, width: 0.35 });
}

// ---------------- the measurements table ----------------
function tableRows(sd) {
  const hs = (a) => (a.min_height_m != null ? `${f(a.min_height_m)} to ${f(a.max_height_m)}` : '–');
  return sd.measures.map((m) => {
    const a = m.attrs, secs = m.sections.length ? `${m.sections[0].code}${m.sections.length > 1 ? `–${m.sections[m.sections.length - 1].code}` : ''}` : '';
    if (m.type === 'point') return [m.name, 'Point', `${fT(a.easting)} E, ${fT(a.northing)} N`, a.height_m != null ? f(a.height_m) : '–', '', secs];
    if (m.type === 'area') return [m.name, 'Area', `${fT(a.area_m2, 1)} m² (edge ${fT(a.perimeter_m, 1)} m)`, a.min_height_m != null ? `${hs(a)}, mean ${f(a.mean_height_m)}` : '–', a.net_m3 != null ? `above ${fT(a.cut_m3, 1)}, below ${fT(a.fill_m3, 1)}, net ${fT(a.net_m3, 1)} (${a.volume_base})` : '', secs];
    const extra = a.length_3d_m != null ? ` (over ground ${fT(a.length_3d_m)} m)` : '';
    return [m.name, m.type === 'profile' ? 'Profile' : 'Distance', `${fT(a.length_m)} m${extra}`, a.min_height_m != null ? `${hs(a)}, change ${f(a.height_change_m)}` : '–', a.steepest_slope_pct != null ? `steepest ${f(a.steepest_slope_pct, 1)}%` : '', secs];
  });
}
const TABLE_HEAD = ['Name', 'Type', 'Position / size', 'Heights (m)', 'Volume (m³) / slope', 'Sections'];
const TABLE_W = [0.14, 0.08, 0.25, 0.2, 0.25, 0.08];

function drawTable(D, x, y, w, rows, t) {
  const size = t - 1.2, rh = size * PT * 1.9, ws = TABLE_W.map((k) => k * w);
  const cell = (vals, yy, bold, fill) => {
    let xx = x;
    if (fill) D.rect(x, yy, w, rh, { fill });
    vals.forEach((v, i) => {
      let s = size;
      while (s > 4.5 && textWidth(v, s, bold) > ws[i] - 2) s -= 0.25;
      D.text(v, xx + 1, yy + rh / 2, { size: s, bold, valign: 'middle' });
      D.line(xx, yy, xx, yy + rh, { stroke: C.grey, width: 0.12 });
      xx += ws[i];
    });
    D.line(x + w, yy, x + w, yy + rh, { stroke: C.grey, width: 0.12 });
    D.line(x, yy + rh, x + w, yy + rh, { stroke: C.grey, width: 0.12 });
  };
  D.line(x, y, x + w, y, { stroke: C.grey, width: 0.12 });
  cell(TABLE_HEAD, y, true, '#eeeeee');
  rows.forEach((r, i) => cell(r, y + (i + 1) * rh, false, null));
  return y + (rows.length + 1) * rh;
}

// ---------------- section drawings ----------------
/** Every profile and section to draw: { title, code, x, z, refs: [{ x, label }], length }. */
function sectionList(sd) {
  const out = [];
  for (const m of sd.measures) {
    if (m.profile) out.push({ title: `${m.name} – long section`, x: m.profile.d, z: m.profile.z, refs: m.sections.map((s) => ({ x: s.chainage, label: s.code })), long: true });
    for (const s of m.sections) out.push({ title: `${s.code} – ${s.kind} of ${s.of}${s.chainage != null ? `, ${f(s.chainage, 1)} m along` : ''}`, code: s.code, of: s.of, x: s.x, z: s.z, refs: s.kind === 'cross-section' ? [{ x: 0, label: 'CL' }] : [], cross: s.kind === 'cross-section' });
  }
  return out;
}

/**
 * Common scales for drawings of these lines w mm wide: horizontal 1:h, vertical 1:v (v = h / exaggeration,
 * chosen so the relief shows clearly, no more than ×10), and the drawing's height ch (mm).
 */
function sectionScale(items, w, t, tall = 26) {
  const span = (s) => s.x[s.x.length - 1] - s.x[0];
  const relief = (s) => { const z = s.z.filter(Number.isFinite); return z.length ? Math.max(...z) - Math.min(...z) : 0; };
  const L = Math.max(1, ...items.map(span));
  const h = SCALES.find((s) => (L * 1000) / s <= w - 22) || SCALES[SCALES.length - 1];
  const R = Math.max(0.2, ...items.map(relief)), target = (tall * t) / 7.5;
  const ve = [10, 5, 2, 1].find((e) => (R * 1000 * e) / h <= target) || 1;
  return { h, v: h / ve, ve, ch: Math.max(32, (R * 1000 * ve) / h + 26) };
}

function drawSection(D, s, [x, y, w, h], sc, t, heightName) {
  const z = s.z, xs = s.x, ok = z.map(Number.isFinite);
  const zs = z.filter(Number.isFinite);
  D.text(s.title, x, y + 3.2, { size: t - 0.5, bold: true });
  if (!zs.length) { D.text('No heights here (outside the map).', x, y + 9, { size: t - 1.5, color: C.grey }); return; }
  const kx = 1000 / sc.h, kz = 1000 / sc.v;
  const zmin = Math.min(...zs), zmax = Math.max(...zs);
  const plotH = h - 14, plotW = (xs[xs.length - 1] - xs[0]) * kx;
  const hstep = M.niceStep(Math.max(0.2, (plotH / kz) * 0.9), Math.max(2, Math.round(plotH / 9)));
  const datum = Math.floor((zmin - hstep * 0.3) / hstep) * hstep;
  const ox = x + 14, oy = y + 8 + plotH; // origin: x[0], datum
  const dec = (st) => (Number.isInteger(st) ? 0 : st >= 0.1 ? 1 : 2);
  const X = (v) => ox + (v - xs[0]) * kx, Y = (v) => oy - (v - datum) * kz;
  const top = Math.max(zmax, datum + plotH / kz);
  // grid: heights across, distances up
  for (let v = datum; v <= top + 1e-9; v += hstep) { D.line(ox, Y(v), ox + plotW, Y(v), { stroke: C.light, width: 0.12 }); D.text(f(v, dec(hstep)), ox - 1.2, Y(v), { size: t - 2.5, align: 'right', valign: 'middle' }); }
  const xt = M.ticks(xs[0], xs[xs.length - 1], Math.max(3, Math.round(plotW / 18)));
  for (const v of xt.values) { D.line(X(v), oy, X(v), Y(top), { stroke: C.light, width: 0.12 }); D.text(f(v, dec(xt.step)), X(v), oy + 1, { size: t - 2.5, align: 'center', valign: 'top' }); }
  // ground: shaded down to the datum
  const runs = [];
  let cur = [];
  for (let i = 0; i < xs.length; i++) { if (ok[i]) cur.push([X(xs[i]), Y(z[i])]); else if (cur.length) { runs.push(cur); cur = []; } }
  if (cur.length) runs.push(cur);
  for (const r of runs) {
    D.path([...r, [r[r.length - 1][0], oy], [r[0][0], oy]], { fill: C.ground }, true);
    D.path(r, { stroke: C.ink, width: 0.35, join: 1 });
  }
  D.line(ox, oy, ox + plotW, oy, { stroke: C.ink, width: 0.25 });
  D.line(ox, oy, ox, Y(top), { stroke: C.ink, width: 0.18 });
  for (const r of s.refs || []) {
    if (r.x == null || r.x < xs[0] || r.x > xs[xs.length - 1]) continue;
    D.line(X(r.x), oy, X(r.x), Y(top), { stroke: C.orange, width: 0.25, dash: [1.2, 0.8] });
    D.text(r.label, X(r.x), Y(top) - 1.2, { size: t - 2.5, bold: true, color: C.orangeText, align: 'center', halo: 0.3 });
  }
  D.text(`Datum ${f(datum, dec(hstep))} m`, ox + 1, oy - 1, { size: t - 2.8, color: C.grey });
  const info = `Length ${f(xs[xs.length - 1] - xs[0])} m · ${f(zmin)} to ${f(zmax)} m · 1:${sc.h} across, 1:${sc.v} up${sc.ve > 1 ? ` (×${sc.ve})` : ''}`;
  D.text(info, x + w, y + 3.2, { size: t - 2.5, color: C.grey, align: 'right' });
  D.text(s.cross ? 'Offset from the line (m)' : 'Distance (m)', ox + plotW / 2, oy + 4.6, { size: t - 2.5, color: C.grey, align: 'center', valign: 'top' });
  D.text(`${heightName} (m)`, x + 2, Y((datum + top) / 2), { size: t - 2.5, color: C.grey, align: 'center', angle: 90 });
}

// ---------------- the whole document ----------------
/**
 * Lay out and draw the sheets. opts: { paper, orient, scale (0 = fit), background, opacity, contours (bool),
 * contourStep, show: { measures, sections, gcps, photos, outline, labels, grid, gridLines }, fields, notes,
 * dpi, sheets: 'all' | 'plan' }. target(page index, w, h) → a page to draw on (PdfPage or CanvasPage).
 */
export async function drawPlan(project, sd, opts, target, onProgress = () => {}) {
  const L = sheetLayout(opts.paper, opts.orient), P = panelParts(L), t = L.text;
  const ext = surveyExtent(sd, project);
  const scale = opts.scale || fitScale(ext, L.map[2], L.map[3]);
  const win = windowAt(ext, scale, L.map[2], L.map[3]);
  const [mx, my] = L.map, k = 1000 / scale;
  const toMM = ([x, y]) => [mx + (x - win[0]) * k, my + (win[3] - y) * k];
  const step = opts.contourStep || sd.contourStep;
  const contours = opts.contours && !sd.flat && step ? sd.contours(step) : [];
  const fields = opts.fields || {};
  const conv = convergenceNote(sd, win);
  // the later sheets: the table, then the drawings, as many sheets as they need
  const later = [];
  if (opts.sheets !== 'plan' && sd.measures.length) {
    const area = [L.mapBox[0] + 5, L.mapBox[1] + 5, L.mapBox[2] - 10, L.mapBox[3] - 10];
    const rows = tableRows(sd), rh = (t - 1.2) * PT * 1.9;
    let sheet = { items: [] }, y = area[1];
    const room = (need) => { if (y + need > area[1] + area[3]) { later.push(sheet); sheet = { items: [] }; y = area[1]; } };
    // table, split over sheets if long
    let i = 0;
    while (i < rows.length) {
      room(8 + rh * 2);
      const fit = Math.max(1, Math.floor((area[1] + area[3] - y - 8) / rh) - 1), part = rows.slice(i, i + fit);
      sheet.items.push({ kind: 'table', y, rows: part, heading: i ? 'Measurements (continued)' : 'Measurements' });
      y += 8 + (part.length + 1) * rh + 6; i += fit;
    }
    const secs = opts.show?.sections === false ? [] : sectionList(sd);
    if (secs.length) {
      const cols = area[2] > 250 ? 2 : 1, cw = (area[2] - (cols - 1) * 8) / cols;
      const longs = secs.filter((s) => s.long), shorts = secs.filter((s) => !s.long);
      const first = longs.length ? sectionScale([longs[0]], area[2], t, 40).ch : sectionScale(shorts, cw, t).ch;
      room(8 + first);
      sheet.items.push({ kind: 'heading', y, text: 'Profiles and sections' }); y += 8;
      for (const s of longs) {
        const sc = sectionScale([s], area[2], t, 40);
        room(sc.ch + 4);
        sheet.items.push({ kind: 'section', s, box: [area[0], y, area[2], sc.ch], sc }); y += sc.ch + 4;
      }
      // the cross-sections and transects of each line share one scale
      for (const group of Object.values(Object.groupBy ? Object.groupBy(shorts, (s) => s.of) : shorts.reduce((g, s) => ((g[s.of] ||= []).push(s), g), {}))) {
        const sc = sectionScale(group, cw, t);
        for (let j = 0; j < group.length; j += cols) {
          room(sc.ch + 4);
          for (let c = 0; c < cols && j + c < group.length; c++) sheet.items.push({ kind: 'section', s: group[j + c], box: [area[0] + c * (cw + 8), y, cw, sc.ch], sc });
          y += sc.ch + 4;
        }
      }
    }
    if (sheet.items.length) later.push(sheet);
  }
  const total = 1 + later.length;
  const values = (n, scaleText) => ({
    title: fields.title || 'Drone survey', site: fields.site || '', client: fields.client || '', drawing_no: fields.drawing_no || '', revision: fields.revision || '',
    drawn_by: fields.drawn_by || '', checked_by: fields.checked_by || '', date: fields.date || new Date().toISOString().slice(0, 10),
    scale: scaleText, sheet: `${n} of ${total}`, crs: gridLabel(sd.grid),
    heights: sd.abs ? `GCP heights${fields.datum ? ` (${fields.datum})` : ''}` : 'Above the take-off point',
  });
  const notes = [opts.notes, surveyNotes(project, sd)].filter(Boolean).join('\n');
  // sheet 1: the plan
  const D = await target(0, L.W, L.H);
  frameAndPanel(D, L);
  const dpi = Math.min(opts.dpi || 200, Math.sqrt(150e6 / (L.map[2] * L.map[3])) * 25.4);
  await mapRaster(D, { project, sd, win, frame: L.map, dpi, background: opts.background || 'ortho', opacity: opts.opacity ?? 0.55, onProgress: (p) => onProgress({ label: 'Drawing the map', f: p * 0.85 }) });
  const used = drawMapVectors(D, { sd, toMM, frame: L.map, show: { measures: true, sections: true, gcps: true, labels: true, outline: true, photos: false, ...opts.show }, t, contours, contourDec: step < 1 ? 1 : 0 });
  if (opts.show?.grid !== false) drawGrid(D, { win, frame: L.map, toMM, step: gridStep(scale, L.map[2]), t, lines: !!opts.show?.gridLines });
  D.rect(...L.map, { stroke: C.ink, width: 0.35 });
  drawNorth(D, P.north, t, conv);
  drawKey(D, P.legend, t, keyItems(used, { sd, background: opts.background, contourStep: step }));
  drawScale(D, P.scale, t, scale, L.paper);
  drawNotes(D, P.notes, t, notes);
  drawTitle(D, P.title, t, values(1, `1:${scale.toLocaleString('en-GB')} at ${L.paper}`));
  // later sheets
  const heightName = sd.abs ? 'Height' : 'Height above take-off';
  for (let n = 0; n < later.length; n++) {
    onProgress({ label: 'Drawing the sections', f: 0.85 + (0.15 * n) / later.length });
    const S = await target(n + 1, L.W, L.H);
    frameAndPanel(S, L);
    const ax = L.mapBox[0] + 5, aw = L.mapBox[2] - 10;
    for (const it of later[n].items) {
      if (it.kind === 'heading') S.text(it.text, ax, it.y + 5, { size: t + 2, bold: true });
      else if (it.kind === 'table') { S.text(it.heading, ax, it.y + 5, { size: t + 2, bold: true }); drawTable(S, ax, it.y + 8, aw, it.rows, t); }
      else drawSection(S, it.s, it.box, it.sc, t, heightName);
    }
    // the panel: notes on the drawings, then the title block
    const secNote = 'Sections are drawn looking along the line, from its start (left) to its end (right). Cross-sections run from left of the profile line (−) to its right (+); transects across the area as drawn on the plan. Heights are exaggerated where the drawing says ×.';
    const [px, py, pw, ph] = L.panel;
    if (L.orient === 'portrait') drawNotes(S, [px, py, pw - P.title[2], ph], t, `${secNote}\n${sd.heightNote}`);
    else drawNotes(S, [px, py, pw, P.title[1] - py], t, `${secNote}\n${sd.heightNote}`);
    drawTitle(S, P.title, t, values(n + 2, 'As shown'));
  }
  onProgress({ label: 'Done', f: 1 });
  return { pages: total, scale, win, L };
}

/** The PDF. Returns { blob, pages, scale }. */
export async function buildPlanPDF(project, tools, opts, onProgress) {
  const sd = tools.surveyData();
  if (!sd) throw new Error('Build a map first.');
  const doc = new PdfDoc({ title: opts.fields?.title || 'Drone survey', author: opts.fields?.drawn_by || '', subject: 'Survey plan' });
  const r = await drawPlan(project, sd, opts, async (i, w, h) => pdfRaster(doc, doc.page(w, h)), onProgress);
  return { blob: await doc.finish(), pages: r.pages, scale: r.scale };
}

/** Draw the preview of sheet `n` (0 = the plan) onto a canvas at pxPerMm. */
export async function previewPlan(project, tools, opts, canvas, pxPerMm, n = 0) {
  const sd = tools.surveyData();
  if (!sd) return null;
  const L = sheetLayout(opts.paper, opts.orient);
  canvas.width = Math.round(L.W * pxPerMm); canvas.height = Math.round(L.H * pxPerMm);
  const g = canvas.getContext('2d');
  g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = '#ffffff'; g.fillRect(0, 0, canvas.width, canvas.height);
  // only sheet n is drawn; the others go to a canvas that is thrown away
  const scratch = makeCanvas(4, 4);
  return drawPlan(project, sd, { ...opts, dpi: Math.max(40, pxPerMm * 25.4) }, async (i) => (i === n ? new CanvasPage(g, pxPerMm) : nullPage(scratch)));
}
// a page that draws nothing (not a thenable: it is awaited)
const nullPage = () => new Proxy({}, { get: (o, k) => (k === 'then' ? undefined : k === 'skip' ? true : k === 'raster' ? async () => {} : k === 'text' ? () => 0 : () => {}) });

export const _test = { sectionScale, tableRows, sectionList, lineLabels };
