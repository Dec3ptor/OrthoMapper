// Measuring and analysing the finished map: points, distances, areas and volumes, height profiles
// with cross-sections and transects, and layers that colour the map by height, slope or plant
// health, with contours. Heights come from the build's surface model.
import { LocalFrame, toUTM, fromUTM, utmZone, utmEpsg, pxToLonLat } from './geo.js';
import { invert } from './gcp.js';
import { heightFn } from './surface.js';
import { projectDSM } from './meshdsm.js';
import { projectionFor } from './proj.js';
import { decodeTile, storeLayer } from './tiles.js';
import { download, baseName } from './exports.js';
import * as M from './measure.js';

const R_EARTH = 6371000;
const ICON = {
  point: '<path d="M12 21s-6-5.6-6-11a6 6 0 0 1 12 0c0 5.4-6 11-6 11z"/><circle cx="12" cy="10" r="2"/>',
  line: '<path d="M5 19 19 5"/><circle cx="5" cy="19" r="2"/><circle cx="19" cy="5" r="2"/>',
  area: '<path d="M4 9l6-5 10 4-3 12H6z"/>',
  profile: '<path d="M3 17l5-7 4 4 4-8 5 6"/><path d="M3 21h18"/>',
  ruler: '<path d="M3 17 17 3l4 4L7 21z"/><path d="M7 13l2 2M10 10l2 2M13 7l2 2"/>',
};
const svgIcon = (k) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICON[k]}</svg>`;
const TYPES = {
  point: { label: 'Point', name: 'Point', hint: 'Tap the map where you want the position and height.' },
  line: { label: 'Distance', name: 'Distance', hint: 'Tap points along the way, then Finish.' },
  area: { label: 'Area and volume', name: 'Area', hint: 'Tap the corners, then Finish (or tap the first corner again).' },
  profile: { label: 'Height profile', name: 'Profile', hint: 'Tap points along the line, then Finish.' },
};
const YELLOW = '#ffd600', INK = '#191919';

export function initTools({ L, map, getProject, fmt, esc, toast, report, beforeOpen = () => {}, onDrawing = () => {} }) {
  let H = null; // heights and frame for the current build
  let mode = null; // null | 'menu' | 'draw' | 'view'
  let draw = null; // { type, ll: [[lat, lng], ...] }
  let sel = null; // the measure shown in the panel
  let enabled = true, sheetWas = null;
  const layer = L.layerGroup().addTo(map); // every measure
  const edit = L.layerGroup().addTo(map); // handles, rubber band, sections, hover marker
  const panel = document.createElement('div');
  panel.className = 'pick-panel tool-panel';
  panel.hidden = true;
  map.getContainer().appendChild(panel);
  L.DomEvent.disableClickPropagation(panel);
  L.DomEvent.disableScrollPropagation(panel);
  // the panel redraws itself on a click, which detaches the clicked button: Leaflet would then not
  // see that the click came from the panel and would treat it as a tap on the map
  L.DomEvent.on(panel, 'click', L.DomEvent.stopPropagation);
  const charts = {};

  // ---------------- the button on the map ----------------
  const Ctl = L.Control.extend({
    options: { position: 'topleft' },
    onAdd() {
      const d = L.DomUtil.create('div', 'leaflet-bar tool-ctl');
      d.innerHTML = `<a href="#" role="button" title="Measure and analyse" aria-label="Measure and analyse">${svgIcon('ruler')}</a>`;
      L.DomEvent.disableClickPropagation(d);
      d.firstChild.addEventListener('click', (e) => { e.preventDefault(); if (mode) close(); else openMenu(); });
      return d;
    },
  });
  const ctl = new Ctl();

  // ---------------- heights ----------------
  function ctx() {
    const p = getProject(), r = p?.recon;
    if (!r?.surface || !p.ds?.frame || !p.map) return null;
    const S = projectDSM(p) || r.dense?.surface || r.surface;
    // heights above sea level from a fit to online lidar, when switched on (and no ground control)
    const ref = !r.gcp?.transform && p.heightRef?.on && p.heightRef.r === r ? p.heightRef : null;
    if (H && H.r === r && H.S === S && H.ref === ref) return H;
    const f = p.ds.frame, frame = new LocalFrame(f.lat0, f.lon0, f.h0);
    const hz = heightFn(S), abs = !!r.gcp?.transform;
    // with ground control, heights in the GCPs' system (the local frame's up, plus the earth's curve)
    const disp = abs ? (E, N, z) => f.h0 + z + (E * E + N * N) / (2 * R_EARTH)
      : ref ? (E, N, z) => z + ref.a + ref.b * E + ref.c * N : (E, N, z) => z;
    const cov = r.coverage ? heightFn(r.coverage) : null;
    const zone = utmZone(f.lat0, f.lon0), south = f.lat0 < 0;
    let grid = { epsg: utmEpsg(zone, south), name: `WGS 84 / UTM ${zone}${south ? 'S' : 'N'}`, fwd: (lat, lon) => { const u = toUTM(lat, lon, zone, south); return [u.e, u.n]; }, inv: (x, y) => fromUTM(x, y, zone, south) };
    const gp = p.gcps?.length && p.gcpCrs ? projectionFor(p.gcpCrs.epsg) : null;
    if (gp && !gp.geographic) grid = { epsg: p.gcpCrs.epsg, name: gp.name, fwd: gp.fwd, inv: (x, y) => invert(gp.fwd, x, y, [f.lat0, f.lon0]) };
    H = {
      r, p, frame, S, hz, abs, disp, grid, ref, sea: abs || !!ref,
      hf: (E, N) => disp(E, N, hz(E, N)),
      inside: (E, N) => !cov || cov(E, N) >= 0.5,
      kind: S.plane ? 'plane' : S.fromModel ? 'model' : S.mode === 'terrain' ? 'terrain' : S.mode === 'dense' ? 'dense' : 'surface',
      cell: S.cell || 1,
    };
    return H;
  }
  const toEN = (ll) => { const e = H.frame.toENU(ll[0], ll[1], H.frame.h0); return [e[0], e[1]]; };
  const toLL = (E, N) => { const g = H.frame.toGeodetic(E, N, 0); return [g[0], g[1]]; };
  const S_filled = (S) => (S.filled > 0.02 ? `, the map’s own heights where the model has no surface (${fmt(100 * S.filled, 0)}% of it)` : '');
  const heightName = () => (H.abs ? 'height (GCP heights)' : H.ref ? 'height above sea level (lidar fit)' : 'height above take-off');
  const heightsIn = () => (H.abs ? 'GCP height system' : H.ref ? `metres above sea level (fitted to ${H.ref.short})` : 'metres above the take-off point');
  function heightNote() {
    const pts = H.r.points?.n;
    const what = H.kind === 'plane'
      ? 'This Draft map treats the ground as flat, so heights, slopes and volumes are not measured: build at Standard or above.'
      : H.kind === 'model'
        ? `Heights come from the full 3D model (the top of its surface on a ${fmt(100 * H.cell, 0)} cm grid)${S_filled(H.S)}.`
      : H.kind === 'terrain'
        ? 'Standard builds smooth heights into the ground (trees and buildings are flattened): build at High or Max to measure piles and objects.'
        : H.kind === 'dense'
          ? `Heights come from the dense point cloud (${fmt(H.r.dense?.n || 0)} points on a ${fmt(100 * H.cell, 1)} cm grid), filled in smoothly where the photos could not measure them (water, deep shadow, some tree crowns).`
          : `Heights come from ${pts ? fmt(pts) + ' ' : ''}tie points on a ${fmt(H.cell, H.cell < 1 ? 2 : 1)} m grid: shapes wider than about ${fmt(Math.max(1, 2 * H.cell), 0)} m show; smaller things (kerbs, pipes, posts) do not.`;
    return `${what} ${H.abs ? 'Heights are in the GCPs’ height system.' : H.ref ? `Heights are above sea level: the map’s heights lined up with ${H.ref.short} (typically within ${fmt(H.ref.spread, 2)} m).` : 'Heights are above the take-off point (no ground control).'}`;
  }
  /** Statistics of the height grid inside the map, slope and shading grids (once per build). */
  function gridStats() {
    if (H.stats) return H.stats;
    const S = H.S;
    if (S.plane) return (H.stats = null);
    const { slope, shade } = M.slopeShade(S);
    const hv = [], sv = [];
    const stride = Math.max(1, Math.floor((S.w * S.h) / 200000));
    for (let k = 0; k < S.w * S.h; k += stride) {
      const E = S.x0 + (k % S.w) * S.cell, N = S.y0 + Math.floor(k / S.w) * S.cell;
      if (!H.inside(E, N)) continue;
      hv.push(H.disp(E, N, S.z[k])); sv.push(slope[k]);
    }
    hv.sort((a, b) => a - b); sv.sort((a, b) => a - b);
    const q = (a, f) => (a.length ? a[Math.min(a.length - 1, Math.floor(f * a.length))] : 0);
    H.slopeF = heightFn({ ...S, z: slope });
    H.shadeF = heightFn({ ...S, z: shade });
    H.stats = { lo: q(hv, 0.02), hi: q(hv, 0.98), zmin: hv[0], zmax: hv[hv.length - 1], shi: Math.max(5, q(sv, 0.98)) };
    if (H.stats.hi - H.stats.lo < 0.5) { const m = (H.stats.hi + H.stats.lo) / 2; H.stats.lo = m - 0.25; H.stats.hi = m + 0.25; }
    return H.stats;
  }

  // ---------------- formatting ----------------
  const fN = (v, d) => fmt(v, d).replace('-', '−');
  const fLen = (m) => (m >= 1000 ? `${fmt(m / 1000, 3)} km` : `${fmt(m, m < 100 ? 2 : 1)} m`);
  const fArea = (a) => (a >= 10000 ? `${fmt(a / 10000, 3)} ha` : `${fmt(a, a < 100 ? 2 : 1)} m²`);
  const fVol = (v) => `${fN(v, Math.abs(v) < 100 ? 2 : Math.abs(v) < 10000 ? 1 : 0)} m³`;
  const fH = (h) => `${fN(h, 2)} m`;
  const fRange = (a, b) => `${fN(a, 2)} to ${fH(b)}`;
  const fSigned = (h) => `${h > 0 ? '+' : h < 0 ? '−' : ''}${fmt(Math.abs(h), 2)} m`;
  const fSlope = (s) => `${fmt(s * 100, 1)}% (${fmt((Math.atan(s) * 180) / Math.PI, 1)}°)`;
  const vals = (list) => `<div class="mvals">${list.filter(Boolean).map(([v, k]) => `<div><b>${v}</b><span>${esc(k)}</span></div>`).join('')}</div>`;
  const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '') || 'measure';

  // ---------------- measures ----------------
  const list = () => { const p = getProject(); return p ? (p.measures ||= []) : []; };
  function compute(m) {
    if (!ctx()) { m.res = null; return; }
    const pts = m.ll.map(toEN);
    if (m.type === 'point') {
      const [E, N] = pts[0];
      m.res = { E, N, h: H.hf(E, N), inside: H.inside(E, N), H };
      return;
    }
    let outside = 0;
    if (m.type === 'area') {
      const A = M.areaStats(pts, H.hf, { base: m.base || 'fit', baseZ: m.baseZ ?? 0 });
      for (const [E, N] of pts) if (!H.inside(E, N)) outside++;
      m.res = { pts, A, outside: outside / pts.length };
    } else {
      const len = M.lineLength(pts);
      const P = M.profile(pts, H.hf, { step: Math.max(0.05, Math.min(H.cell / 4, len / 800)) });
      for (let i = 0; i < P.n; i++) if (!H.inside(P.E[i], P.N[i])) outside++;
      m.res = { pts, P, outside: outside / P.n };
    }
    m.res.sections = sectionLines(m);
    m.res.H = H;
  }
  const fresh = (m) => { if (!m.res || m.res.H !== H) compute(m); return m.res; };
  function summary(m) {
    const r = m.res;
    if (!r) return '';
    if (m.type === 'point') return fH(r.h);
    if (m.type === 'area') return fArea(r.A.area) + (H?.kind !== 'plane' && r.A.cut > 0.005 ? ` · ${fVol(r.A.cut)} above base` : '');
    if (m.type === 'profile') return `${fLen(r.P.length)} · ${fSigned(r.P.end - r.P.start)}`;
    return fLen(r.P.length);
  }
  function sectionLines(m) {
    const s = m.sec, r = m.res;
    if (!s?.on || !r) return [];
    if (m.type === 'profile') return M.crossSections(r.pts, s.spacing, s.width).map((c) => ({ a: c.a, b: c.b, chainage: c.chainage, label: `${fmt(c.chainage, c.chainage % 1 ? 1 : 0)} m along` }));
    if (m.type === 'area') {
      const T = M.transects(r.pts, s.spacing, s.auto ? null : s.bearing);
      s.used = T.bearing;
      return T.lines.map((l) => ({ ...l, label: `Transect ${l.label}` }));
    }
    return [];
  }
  function sectionProfile(m, k) {
    const s = m.res.sections[k];
    const len = Math.hypot(s.b[0] - s.a[0], s.b[1] - s.a[1]);
    const P = M.profile([s.a, s.b], H.hf, { step: Math.max(0.05, Math.min(H.cell / 4, len / 400)) });
    const off = m.type === 'profile' ? m.sec.width / 2 : 0; // cross-sections: offset from the centre line
    return { P, off, x: Array.from(P.d, (d) => d - off) };
  }

  // ---------------- drawing on the map ----------------
  function shape(m) {
    const g = L.layerGroup();
    const click = () => { if (!draw) open(m); };
    if (m.type === 'point') {
      L.circleMarker(m.ll[0], { radius: 6, color: INK, weight: 2, fillColor: YELLOW, fillOpacity: 1, className: 'meas-shape' }).on('click', click).addTo(g);
    } else {
      const area = m.type === 'area';
      const halo = area ? L.polygon(m.ll, { color: INK, weight: 5, opacity: 0.45, fill: false, interactive: false }) : L.polyline(m.ll, { color: INK, weight: 5, opacity: 0.45, interactive: false });
      const main = area
        ? L.polygon(m.ll, { color: YELLOW, weight: 2.5, fillColor: YELLOW, fillOpacity: 0.12, className: 'meas-shape' })
        : L.polyline(m.ll, { color: YELLOW, weight: 2.5, className: 'meas-shape' });
      halo.addTo(g); main.on('click', click).addTo(g);
    }
    const at = m.type === 'area' ? L.polygon(m.ll).getBounds().getCenter() : m.ll[m.ll.length - 1];
    if (m.res) labels.push(L.tooltip({ permanent: true, direction: 'right', offset: [8, 0], className: 'meas-label', interactive: false }).setLatLng(at).setContent(`${esc(m.name)}: ${summary(m)}`).addTo(g));
    return g;
  }
  let labels = []; // the labels on the map now, the open measure's last
  function redrawAll() {
    layer.clearLayers();
    labels = [];
    for (const m of list()) if (m !== sel || mode !== 'view') shape(m).addTo(layer);
    if (mode === 'view' && sel) shape(sel).addTo(layer);
    declutter();
  }
  /** Hide a label that would cover another (the open measure's label wins, then the older ones). */
  function declutter() {
    const els = labels.map((t) => t.getElement()).filter(Boolean);
    if (mode === 'view' && sel && els.length) els.unshift(els.pop());
    const kept = [];
    for (const el of els) {
      el.style.visibility = '';
      const r = el.getBoundingClientRect();
      if (kept.some((k) => r.left < k.right + 2 && r.right > k.left - 2 && r.top < k.bottom + 2 && r.bottom > k.top - 2)) el.style.visibility = 'hidden';
      else kept.push(r);
    }
  }
  map.on('zoomend', declutter);
  function handles(ll, { draggable, onMove, onEnd, first }) {
    return ll.map((p, i) => {
      const h = L.marker(p, { draggable, keyboard: false, zIndexOffset: 2000, icon: L.divIcon({ className: `meas-vtx${first && i === 0 ? ' first' : ''}`, iconSize: [26, 26] }) });
      if (onMove) h.on('drag', (e) => onMove(i, e.target.getLatLng()));
      if (onEnd) h.on('dragend', () => onEnd(i));
      return h;
    });
  }
  function drawEdit() {
    edit.clearLayers();
    if (mode === 'draw' && draw) {
      const ll = draw.ll;
      if (ll.length > 1) {
        (draw.type === 'area' && ll.length > 2 ? L.polygon(ll, { color: YELLOW, weight: 2.5, fillOpacity: 0.1, interactive: false }) : L.polyline(ll, { color: YELLOW, weight: 2.5, interactive: false })).addTo(edit);
      }
      handles(ll, { draggable: true, first: draw.type === 'area', onMove: (i, p) => { ll[i] = [p.lat, p.lng]; drawPanel(); }, onEnd: () => drawEdit() }).forEach((h, i) => {
        if (i === 0) h.on('click', () => { if (draw?.type === 'area' && draw.ll.length >= 3) finish(); });
        h.addTo(edit);
      });
      return;
    }
    if (mode !== 'view' || !sel) return;
    const m = sel;
    {
      let raf = 0;
      handles(m.ll, {
        draggable: true,
        onMove: (i, p) => {
          m.ll[i] = [p.lat, p.lng];
          if (!raf) raf = requestAnimationFrame(() => { raf = 0; if (m.type !== 'area') { compute(m); renderView(); } redrawAll(); });
        },
        onEnd: () => { compute(m); renderView(); redrawAll(); drawEdit(); },
      }).forEach((h) => h.addTo(edit));
    }
    const secs = m.res?.sections || [];
    secs.forEach((s, k) => {
      const on = k === (m.sec?.i ?? 0);
      const ll = [toLL(...s.a), toLL(...s.b)];
      L.polyline(ll, { color: INK, weight: on ? 6 : 4, opacity: 0.4, interactive: false }).addTo(edit);
      L.polyline(ll, { color: on ? '#00e5ff' : '#ffffff', weight: on ? 3 : 1.5, className: 'meas-shape' }).on('click', () => { m.sec.i = k; renderView(); drawEdit(); }).addTo(edit);
    });
  }
  let rubber = null;
  function rubberTo(latlng) {
    if (!draw?.ll.length || draw.type === 'point') return;
    const a = draw.ll[draw.ll.length - 1], pts = [a, [latlng.lat, latlng.lng]];
    if (draw.type === 'area' && draw.ll.length > 1) pts.push(draw.ll[0]);
    if (!rubber) rubber = L.polyline(pts, { color: YELLOW, weight: 1.5, dashArray: '4 5', interactive: false }).addTo(map);
    else rubber.setLatLngs(pts);
  }
  function clearRubber() { if (rubber) { map.removeLayer(rubber); rubber = null; } }

  // ---------------- the panel ----------------
  const phone = () => matchMedia('(max-width: 800px)').matches;
  function showPanel(html) {
    panel.innerHTML = html;
    panel.hidden = false;
    ctl.getContainer()?.firstChild.classList.add('on');
    if (phone()) {
      const main = document.querySelector('main');
      if (sheetWas == null) sheetWas = !main.classList.contains('sheet-hidden');
      if (!main.classList.contains('sheet-hidden')) { main.classList.add('sheet-hidden'); setTimeout(() => map.invalidateSize(), 50); }
    }
  }
  const header = (title) => `<header><span>${title}</span><button data-act="close" aria-label="Close" title="Close">✕</button></header>`;

  function openMenu() {
    if (!ctx()) { toast('Build the map first.'); return; }
    beforeOpen();
    stopDraw();
    sel = null; mode = 'menu';
    const ms = list();
    let h = header('Measure and analyse');
    h += `<div class="tools">${Object.entries(TYPES).map(([k, t]) => `<button data-tool="${k}">${svgIcon(k === 'line' ? 'line' : k)}<span>${t.label}</span></button>`).join('')}</div>`;
    if (ms.length) h += `<div class="mlist">${ms.map((m, i) => `<button data-open="${i}">${svgIcon(m.type)}<span>${esc(m.name)}</span><b>${summary(m)}</b></button>`).join('')}</div>`;
    h += `<p class="pick-status">${esc(heightNote())} Colour the map by height or plant health, and add contours, under <i>Measure and analyse</i> in the panel.</p>`;
    showPanel(h);
    redrawAll(); drawEdit();
  }

  function startDraw(type) {
    if (!ctx()) return;
    beforeOpen();
    sel = null; mode = 'draw';
    draw = { type, ll: [] };
    map.getContainer().classList.add('measuring');
    map.doubleClickZoom.disable();
    onDrawing(true);
    drawPanel();
    redrawAll(); drawEdit();
  }
  function stopDraw() {
    if (!draw) return;
    draw = null;
    clearRubber();
    map.getContainer().classList.remove('measuring');
    map.doubleClickZoom.enable();
    onDrawing(false);
  }
  function drawPanel() {
    if (!draw) return;
    const t = TYPES[draw.type], ll = draw.ll;
    let live = '';
    if (ll.length >= 2 && draw.type !== 'point') {
      const pts = ll.map(toEN);
      live = draw.type === 'area' && ll.length >= 3
        ? vals([[fArea(M.polygonArea(pts)), 'area'], [fLen(M.perimeter(pts)), 'perimeter']])
        : vals([[fLen(M.lineLength(pts)), 'length']]);
    }
    const need = draw.type === 'area' ? 3 : 2;
    panel.hidden = false;
    showPanel(header(t.label) + `<p class="pick-status">${esc(t.hint)}</p>${live}` +
      `<div class="row wrap"><button class="btn" data-act="undoPt" ${ll.length ? '' : 'disabled'}>Undo point</button>` +
      (draw.type === 'point' ? '' : `<button class="btn primary" data-act="finish" ${ll.length >= need ? '' : 'disabled'}>Finish</button>`) +
      '<button class="btn" data-act="cancel">Cancel</button></div>');
  }
  function addPoint(latlng) {
    if (!draw) return;
    const p = [latlng.lat, latlng.lng], last = draw.ll[draw.ll.length - 1];
    if (last && Math.abs(last[0] - p[0]) < 1e-10 && Math.abs(last[1] - p[1]) < 1e-10) return;
    draw.ll.push(p);
    if (draw.type === 'point') { finish(); return; }
    clearRubber();
    drawPanel(); drawEdit();
  }
  function finish() {
    if (!draw) return;
    const need = draw.type === 'area' ? 3 : draw.type === 'point' ? 1 : 2;
    if (draw.ll.length < need) return;
    const n = list().filter((m) => m.type === draw.type).length + 1;
    const m = { type: draw.type, name: `${TYPES[draw.type].name} ${n}`, ll: draw.ll.slice() };
    if (m.type === 'area') m.base = 'fit';
    list().push(m);
    stopDraw();
    compute(m);
    open(m);
  }

  function open(m) {
    if (!ctx()) return;
    beforeOpen();
    stopDraw();
    sel = m; mode = 'view';
    fresh(m);
    renderView();
    redrawAll(); drawEdit();
    zoomTo(m);
  }

  function renderView() {
    const m = sel;
    if (!m) return;
    const r = m.res;
    let h = header(`${svgIcon(m.type)}<span>${esc(m.name)}</span>`);
    const flat = H.kind === 'plane';
    if (!r) { showPanel(h + '<p class="pick-status">Build the map to measure.</p>'); return; }
    if (m.type === 'point') {
      const [lat, lon] = m.ll[0], [ge, gn] = H.grid.fwd(lat, lon);
      h += vals([
        !flat && [fH(r.h), heightName()],
        [`${lat.toFixed(7)}, ${lon.toFixed(7)}`, 'latitude, longitude (WGS 84)'],
        [`${fmt(ge, 2)} E, ${fmt(gn, 2)} N`, H.grid.name],
      ]);
      if (!r.inside) h += '<p class="pick-status warn">This point is outside the mapped area: its height is a guess.</p>';
    } else if (m.type === 'area') {
      const A = r.A;
      h += vals([[fArea(A.area), 'area (flat)'], [fLen(A.perimeter), 'perimeter'], !flat && [fArea(A.surfaceArea), 'area along the ground'],
        !flat && [fRange(A.zmin, A.zmax), `lowest to highest (${heightName()})`]]);
      if (!flat) {
        h += '<h4>Volume</h4>';
        h += `<label class="field">Measured from <select data-k="base"><option value="fit"${m.base === 'fit' ? ' selected' : ''}>a plane through the edge (pile on sloping ground)</option><option value="lowest"${m.base === 'lowest' ? ' selected' : ''}>level, at the lowest point of the edge</option><option value="custom"${m.base === 'custom' ? ' selected' : ''}>level, at a height I set</option></select></label>`;
        if (m.base === 'custom') h += `<label class="field">Base height (m)<input type="number" step="0.01" data-k="baseZ" value="${(m.baseZ ?? 0).toFixed(2)}"></label>`;
        h += vals([[fVol(A.cut), 'above the base (cut)'], [fVol(A.fill), 'below the base (fill)'], [fVol(A.net), 'net (cut − fill)']]);
        h += sectionControls(m, 'Transects across the area');
      }
    } else {
      const P = r.P;
      h += vals([[fLen(P.length), 'length (flat)'], !flat && [fLen(P.length3d), 'along the ground'],
        !flat && [fSigned(P.end - P.start), 'height change, start to end'], !flat && [fSlope(P.maxSlope), 'steepest slope']]);
      if (m.type === 'profile' && !flat) {
        h += vals([[`${fH(P.climb)} / ${fH(P.descent)}`, 'total climb / descent'], [fRange(P.zmin, P.zmax), `lowest to highest (${heightName()})`]]);
        h += chartBlock('main', m.name);
        h += sectionControls(m, 'Cross-sections');
      }
    }
    if (r.outside > 0.05) h += '<p class="pick-status warn">Part of this is outside the mapped area, where heights are guessed.</p>';
    if (m.type !== 'point' || !flat) h += `<p class="pick-status">${esc(heightNote())}${m.type === 'area' && !flat ? ' Draw the edge on the ground just outside the pile; the volume depends on the base.' : ''}</p>`;
    const btns = [];
    if (m.type === 'line' && !flat) btns.push('<button class="btn" data-act="toProfile">Height profile</button>');
    if (m.type === 'point') btns.push('<button class="btn" data-act="copy">Copy</button>');
    if (m.type === 'profile' && !flat) btns.push('<button class="btn" data-act="csv">Download CSV</button>');
    if (m.res.sections?.length) btns.push(`<button class="btn" data-act="csvSec">${m.type === 'area' ? 'Transects' : 'Sections'} CSV</button>`);
    btns.push('<button class="btn" data-act="delete">Delete</button>', '<button class="btn" data-act="menu">All tools</button>', '<button class="btn primary" data-act="close">Done</button>');
    h += `<div class="row wrap">${btns.join('')}</div>`;
    showPanel(h);
    // charts
    if (m.type === 'profile' && !flat) {
      const dots = cloudNear(r.pts);
      mountChart('main', { x: Array.from(r.P.d), P: r.P, dots, xLabel: 'Distance along the line (m)', kind: 'main' });
    }
    if (r.sections?.length) {
      const k = Math.min(m.sec.i ?? 0, r.sections.length - 1);
      m.sec.i = k;
      const S = sectionProfile(m, k), s = r.sections[k];
      const dots = cloudNear([s.a, s.b], S.off);
      const cross = m.type === 'profile';
      mountChart('sec', { x: S.x, P: S.P, dots, refs: cross ? [{ x: 0, label: 'centre line' }] : [], xLabel: cross ? 'Left (−) and right (+) of the line (m)' : 'Distance across (m)', kind: cross ? 'cross' : 'transect' });
    }
  }

  function sectionControls(m, label) {
    const s = m.sec || {};
    let h = `<label class="check"><input type="checkbox" data-sec="on"${s.on ? ' checked' : ''}> ${label}</label>`;
    if (!s.on) return h;
    h += '<div class="grid2">';
    h += `<label class="field">Every (m)<input type="number" min="0.5" step="0.5" data-sec="spacing" value="${s.spacing}"></label>`;
    if (m.type === 'profile') h += `<label class="field">Width (m)<input type="number" min="1" step="1" data-sec="width" value="${s.width}"></label>`;
    else h += `<label class="field" title="Degrees clockwise from north; leave empty to run across the longest side">Direction (°)<input type="number" min="0" max="179" step="1" data-sec="bearing" placeholder="auto" value="${s.auto ? '' : Math.round(s.bearing)}"></label>`;
    h += '</div>';
    const n = m.res.sections.length;
    if (!n) return h + '<p class="pick-status">No line fits: make the spacing smaller.</p>';
    const k = Math.min(s.i ?? 0, n - 1), sec = m.res.sections[k];
    h += `<div class="sec-nav"><button class="btn" data-act="secPrev" ${k ? '' : 'disabled'} aria-label="Previous">‹</button><span>${esc(sec.label)} <small class="muted">(${k + 1} of ${n})</small></span><button class="btn" data-act="secNext" ${k < n - 1 ? '' : 'disabled'} aria-label="Next">›</button></div>`;
    if (m.type === 'area' && s.auto) h += `<p class="pick-status">Running ${fmt(s.used, 0)}° from north, across the longest side; tap a line on the map to see it.</p>`;
    h += chartBlock('sec', sec.label);
    return h;
  }
  const chartBlock = (id) => `<div class="chart-key"><span class="k-line"></span>surface <span class="k-dot"></span>tie points nearby</div><div class="chart" data-chart="${id}"></div><p class="chart-read" data-read="${id}">Move along the chart to read heights; the spot shows on the map.</p>`;
  function cloudNear(pts, shift = 0) {
    const c = H.r.points;
    if (!c?.n) return null;
    const w = Math.max(0.3, Math.min(1.5, H.cell / 2));
    const near = M.pointsNearLine(pts, c.xyz, c.n, w, 2500);
    return { x: near.d.map((d) => d - shift), y: near.z.map((z, i) => H.disp(near.e[i], near.n[i], z)), width: w, total: near.total };
  }
  function mountChart(id, { x, P, dots, refs = [], xLabel, kind }) {
    const el = panel.querySelector(`[data-chart="${id}"]`);
    if (!el) return;
    const y = Array.from(P.z);
    const width = Math.max(260, Math.round(el.clientWidth || 360)), height = Math.max(150, Math.min(200, Math.round(width * 0.45)));
    const { svg, frame } = M.profileSVG({ x, y, dots, refs, xLabel, width, height, yLabel: `${heightName()[0].toUpperCase()}${heightName().slice(1)} (m)` });
    el.innerHTML = svg;
    const key = el.previousElementSibling;
    if (key?.classList.contains('chart-key')) {
      if (dots?.x.length) key.lastChild.textContent = ` tie points within ${fmt(dots.width, 1)} m (${fmt(dots.total)})`;
      else { key.querySelector('.k-dot').remove(); key.lastChild.textContent = ''; }
    }
    charts[id] = { x, P, frame, kind };
    const svgEl = el.firstChild, xh = svgEl.querySelector('.xh'), read = panel.querySelector(`[data-read="${id}"]`);
    const at = (clientX) => {
      const b = svgEl.getBoundingClientRect(), X = ((clientX - b.left) / b.width) * frame.width;
      const v = frame.x0 + ((X - frame.L) / (frame.R - frame.L)) * (frame.x1 - frame.x0);
      let lo = 0, hi = x.length - 1;
      while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (x[mid] < v) lo = mid; else hi = mid; }
      const i = Math.abs(x[lo] - v) <= Math.abs(x[hi] - v) ? lo : hi;
      const px = frame.L + ((x[i] - frame.x0) / (frame.x1 - frame.x0)) * (frame.R - frame.L);
      const py = frame.B - ((y[i] - frame.y0) / (frame.y1 - frame.y0)) * (frame.B - frame.T);
      xh.setAttribute('visibility', 'visible');
      xh.firstChild.setAttribute('x1', px); xh.firstChild.setAttribute('x2', px);
      xh.lastChild.setAttribute('cx', px); xh.lastChild.setAttribute('cy', py);
      // local slope over about a metre
      const run = Math.max(0.5, H.cell / 2);
      let a = i, c = i;
      while (a > 0 && x[i] - x[a] < run) a--;
      while (c < x.length - 1 && x[c] - x[i] < run) c++;
      const sl = c > a ? Math.abs(y[c] - y[a]) / (x[c] - x[a]) : 0;
      const where = kind === 'cross' ? `${fmt(Math.abs(x[i]), 1)} m ${x[i] < 0 ? 'left' : 'right'}` : `${fmt(x[i], 1)} m along`;
      read.innerHTML = `<b>${fH(y[i])}</b> ${esc(heightName())} · ${where} · slope ${fSlope(sl)}`;
      hover(P.E[i], P.N[i]);
    };
    svgEl.addEventListener('pointerdown', (e) => { svgEl.setPointerCapture?.(e.pointerId); at(e.clientX); });
    svgEl.addEventListener('pointermove', (e) => at(e.clientX));
    svgEl.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') { xh.setAttribute('visibility', 'hidden'); hover(null); } });
  }
  let hoverMk = null;
  function hover(E, N) {
    if (E == null) { if (hoverMk) { map.removeLayer(hoverMk); hoverMk = null; } return; }
    const ll = toLL(E, N);
    if (!hoverMk) hoverMk = L.circleMarker(ll, { radius: 6, color: '#ffffff', weight: 2, fillColor: '#257de0', fillOpacity: 1, interactive: false }).addTo(map);
    else hoverMk.setLatLng(ll);
  }

  function close() {
    stopDraw();
    mode = null; sel = null;
    panel.hidden = true; panel.innerHTML = '';
    edit.clearLayers();
    hover(null);
    ctl.getContainer()?.firstChild.classList.remove('on');
    if (sheetWas) { document.querySelector('main').classList.remove('sheet-hidden'); setTimeout(() => map.invalidateSize(), 50); }
    sheetWas = null;
    redrawAll();
    renderList();
  }

  // panel events
  panel.addEventListener('click', (e) => {
    const t = e.target.closest('[data-tool],[data-open],[data-act]');
    if (!t) return;
    if (t.dataset.tool) { startDraw(t.dataset.tool); return; }
    if (t.dataset.open != null) { const m = list()[+t.dataset.open]; if (m) open(m); return; }
    const act = t.dataset.act, m = sel;
    if (act === 'close') close();
    else if (act === 'menu') openMenu();
    else if (act === 'cancel') { stopDraw(); openMenu(); }
    else if (act === 'finish') finish();
    else if (act === 'undoPt' && draw) { draw.ll.pop(); clearRubber(); drawPanel(); drawEdit(); }
    else if (act === 'delete' && m) { list().splice(list().indexOf(m), 1); sel = null; openMenu(); }
    else if (act === 'toProfile' && m) { m.type = 'profile'; m.name = m.name.replace(/^Distance/, 'Profile'); compute(m); renderView(); redrawAll(); }
    else if (act === 'copy' && m) {
      const [lat, lon] = m.ll[0], txt = `${lat.toFixed(7)}, ${lon.toFixed(7)}${H.kind !== 'plane' ? `, ${m.res.h.toFixed(2)}` : ''}`;
      navigator.clipboard?.writeText(txt).then(() => toast('Copied: ' + txt), () => toast(txt, 8000));
    } else if (act === 'csv' && m) download(new Blob([profileCSV(m)], { type: 'text/csv' }), `${baseName(H.p)}_${slug(m.name)}.csv`);
    else if (act === 'csvSec' && m) download(new Blob([sectionsCSV(m)], { type: 'text/csv' }), `${baseName(H.p)}_${slug(m.name)}_${m.type === 'area' ? 'transects' : 'sections'}.csv`);
    else if ((act === 'secPrev' || act === 'secNext') && m) { m.sec.i = Math.max(0, Math.min(m.res.sections.length - 1, (m.sec.i ?? 0) + (act === 'secNext' ? 1 : -1))); renderView(); drawEdit(); }
  });
  panel.addEventListener('change', (e) => {
    const m = sel, t = e.target;
    if (!m) return;
    if (t.dataset.k === 'base') {
      m.base = t.value;
      if (m.base === 'custom' && m.baseZ == null) m.baseZ = Math.round((m.res?.A?.base?.c ?? 0) * 100) / 100;
    } else if (t.dataset.k === 'baseZ') { const v = parseFloat(t.value); if (isFinite(v)) m.baseZ = v; }
    else if (t.dataset.sec) {
      const s = (m.sec ||= {});
      if (t.dataset.sec === 'on') {
        s.on = t.checked;
        if (s.on && s.spacing == null) {
          if (m.type === 'profile') { s.spacing = M.niceStep(m.res.P.length, 8); s.width = Math.max(2, 2 * s.spacing); }
          else { s.auto = true; s.spacing = M.niceStep(Math.sqrt(m.res.A.area) * 1.2, 8); }
          s.i = 0;
        }
      } else if (t.dataset.sec === 'bearing') {
        const v = parseFloat(t.value);
        s.auto = !isFinite(v);
        if (!s.auto) s.bearing = ((v % 180) + 180) % 180;
      } else {
        const v = parseFloat(t.value);
        if (isFinite(v) && v > 0) s[t.dataset.sec] = v;
      }
      // keep the count sane
      if (s.on && m.type === 'profile') s.spacing = Math.max(s.spacing, m.res.P.length / 200);
    } else return;
    compute(m);
    renderView(); redrawAll(); drawEdit();
  });

  map.on('click', (e) => { if (draw) addPoint(e.latlng); });
  map.on('dblclick', () => { if (draw && draw.type !== 'point') finish(); });
  map.on('mousemove', (e) => { if (draw) rubberTo(e.latlng); });
  document.addEventListener('keydown', (e) => {
    if (!draw || /INPUT|SELECT|TEXTAREA/.test(document.activeElement?.tagName)) return;
    if (e.key === 'Escape') { stopDraw(); openMenu(); }
    else if (e.key === 'Enter') finish();
    else if (e.key === 'Backspace' && draw.ll.length) { e.preventDefault(); draw.ll.pop(); clearRubber(); drawPanel(); drawEdit(); }
  });

  /** The part of the map the panel does not cover, in container pixels. */
  function clearArea() {
    const W = map.getSize().x, Hh = map.getSize().y;
    if (panel.hidden) return { x0: 0, y0: 0, x1: W, y1: Hh };
    const pr = panel.getBoundingClientRect(), mr = map.getContainer().getBoundingClientRect();
    if (phone()) return { x0: 0, y0: 0, x1: W, y1: Math.max(80, pr.top - mr.top) };
    return { x0: 0, y0: 0, x1: Math.max(120, pr.left - mr.left), y1: Hh };
  }
  /** Move the map (zooming out if needed) so a measure is in the clear part of the map. */
  function zoomTo(m, always = false) {
    const lls = m.type === 'point' ? [m.ll[0], m.ll[0]] : m.ll;
    const b = L.latLngBounds(lls), A = clearArea(), pad = 30;
    const a = map.latLngToContainerPoint(b.getNorthWest()), c = map.latLngToContainerPoint(b.getSouthEast());
    const inside = a.x >= A.x0 + pad && a.y >= A.y0 + pad && c.x <= A.x1 - pad && c.y <= A.y1 - pad;
    if (inside && !always) return;
    const W = map.getSize().x, Hh = map.getSize().y;
    map.fitBounds(b, { paddingTopLeft: [A.x0 + pad, A.y0 + pad], paddingBottomRight: [W - A.x1 + pad, Hh - A.y1 + pad], maxZoom: map.getZoom(), animate: false });
  }

  // ---------------- files ----------------
  function sampleRows(P, extra = []) {
    const rows = [];
    for (let i = 0; i < P.n; i++) {
      const [lat, lon] = toLL(P.E[i], P.N[i]), [ge, gn] = H.grid.fwd(lat, lon);
      rows.push([...extra.map((f) => f(i)), +P.d[i].toFixed(3), +lat.toFixed(8), +lon.toFixed(8), +ge.toFixed(3), +gn.toFixed(3), +P.z[i].toFixed(3)]);
    }
    return rows;
  }
  const geoCols = () => ['latitude', 'longitude', `easting_epsg${H.grid.epsg}`, `northing_epsg${H.grid.epsg}`, H.abs ? 'height_gcp_m' : H.ref ? 'height_asl_lidar_fit_m' : 'height_above_takeoff_m'];
  function profileCSV(m) { return M.toCSV(['distance_m', ...geoCols()], sampleRows(m.res.P)); }
  function sectionsCSV(m) {
    const rows = [];
    m.res.sections.forEach((s, k) => {
      const S = sectionProfile(m, k);
      for (const r of sampleRows(S.P, [() => s.label])) { r[1] = +(r[1] - S.off).toFixed(3); rows.push(r); }
    });
    return M.toCSV([m.type === 'area' ? 'transect' : 'section', m.type === 'area' ? 'distance_m' : 'offset_right_m', ...geoCols()], rows);
  }
  function geojson() {
    const feats = [];
    const h3 = (ll) => { const [E, N] = toEN(ll); return [+ll[1].toFixed(8), +ll[0].toFixed(8), +H.hf(E, N).toFixed(3)]; };
    const flat = H.kind === 'plane';
    for (const m of list()) {
      const r = fresh(m), pr = { name: m.name, kind: m.type };
      let geometry;
      if (m.type === 'point') {
        geometry = { type: 'Point', coordinates: flat ? h3(m.ll[0]).slice(0, 2) : h3(m.ll[0]) };
        const [ge, gn] = H.grid.fwd(...m.ll[0]);
        Object.assign(pr, { easting: +ge.toFixed(3), northing: +gn.toFixed(3), grid_epsg: H.grid.epsg }, flat ? {} : { height_m: +r.h.toFixed(3) });
      } else if (m.type === 'area') {
        geometry = { type: 'Polygon', coordinates: [[...m.ll, m.ll[0]].map((p) => (flat ? h3(p).slice(0, 2) : h3(p)))] };
        Object.assign(pr, { area_m2: +r.A.area.toFixed(3), perimeter_m: +r.A.perimeter.toFixed(3) });
        if (!flat) Object.assign(pr, {
          surface_area_m2: +r.A.surfaceArea.toFixed(3), min_height_m: +r.A.zmin.toFixed(3), max_height_m: +r.A.zmax.toFixed(3), mean_height_m: +r.A.zmean.toFixed(3),
          volume_base: r.A.base.kind, volume_above_base_m3: +r.A.cut.toFixed(3), volume_below_base_m3: +r.A.fill.toFixed(3), volume_net_m3: +r.A.net.toFixed(3),
          ...(r.A.base.kind !== 'fit' ? { base_height_m: +r.A.base.c.toFixed(3) } : {}),
        });
      } else {
        geometry = { type: 'LineString', coordinates: m.ll.map((p) => (flat ? h3(p).slice(0, 2) : h3(p))) };
        Object.assign(pr, { length_m: +r.P.length.toFixed(3) });
        if (!flat) Object.assign(pr, { length_along_ground_m: +r.P.length3d.toFixed(3), climb_m: +r.P.climb.toFixed(3), descent_m: +r.P.descent.toFixed(3), min_height_m: +r.P.zmin.toFixed(3), max_height_m: +r.P.zmax.toFixed(3), steepest_slope_pct: +(r.P.maxSlope * 100).toFixed(2) });
      }
      feats.push({ type: 'Feature', properties: pr, geometry });
      for (const s of r.sections || []) {
        feats.push({ type: 'Feature', properties: { name: `${m.name}: ${s.label}`, kind: m.type === 'area' ? 'transect' : 'cross-section', of: m.name, ...(s.chainage != null ? { chainage_m: +s.chainage.toFixed(3) } : {}) }, geometry: { type: 'LineString', coordinates: [s.a, s.b].map((q) => h3(toLL(...q))) } });
      }
    }
    return JSON.stringify({ type: 'FeatureCollection', name: 'measurements', heights: flat ? 'none (Draft build)' : heightsIn(), features: feats }, null, 1);
  }
  /** HTML for the report: a table of the measurements and each profile's chart. */
  function reportHTML() {
    if (!ctx() || !list().length) return '';
    const flat = H.kind === 'plane';
    let h = '<h2>Measurements</h2><table><tr><th>Name</th><td><b>Values</b></td></tr>';
    const figs = [];
    for (const m of list()) {
      const r = fresh(m);
      let v = '';
      if (m.type === 'point') v = `${m.ll[0][0].toFixed(7)}, ${m.ll[0][1].toFixed(7)}${flat ? '' : `; ${heightName()} ${fH(r.h)}`}`;
      else if (m.type === 'area') v = `area ${fArea(r.A.area)}, perimeter ${fLen(r.A.perimeter)}` + (flat ? '' : `, along the ground ${fArea(r.A.surfaceArea)}; volume above the base ${fVol(r.A.cut)}, below ${fVol(r.A.fill)} (base: ${r.A.base.kind === 'fit' ? 'plane through the edge' : `level at ${fH(r.A.base.c)}`})`);
      else v = `length ${fLen(r.P.length)}` + (flat ? '' : `, along the ground ${fLen(r.P.length3d)}, height change ${fSigned(r.P.end - r.P.start)}, steepest ${fSlope(r.P.maxSlope)}`);
      h += `<tr><th>${esc(m.name)}</th><td>${esc(v)}</td></tr>`;
      if (m.type === 'profile' && !flat) figs.push(`<h3>${esc(m.name)}</h3>${M.profileSVG({ x: Array.from(r.P.d), y: Array.from(r.P.z), xLabel: 'Distance along the line (m)', yLabel: `${heightName()} (m)`, title: m.name }).svg}`);
    }
    h += '</table>' + figs.join('');
    if (!flat) h += `<p>${esc(heightNote())}</p>`;
    return h;
  }

  // ---------------- data for the plan sheet and the QGIS export ----------------
  /**
   * The finished map's measurements and surface, in the map's grid (the GCPs' projected system, or
   * UTM), heights as shown in the app. Section letters: each measure with sections gets a letter (A, B…)
   * and its lines a number (A1, A2…).
   */
  function surveyData() {
    if (!ctx()) return null;
    const flat = H.kind === 'plane', g = H.grid, p = H.p, r = H.r;
    const toG = (E, N) => g.fwd(...toLL(E, N));
    const fromG = (x, y) => toEN(g.inv(x, y));
    const hz = (E, N) => (flat ? null : +H.hf(E, N).toFixed(3));
    const G3 = ([E, N]) => { const [x, y] = toG(E, N); return [x, y, hz(E, N) ?? 0]; };
    const st = flat ? null : gridStats();
    let letter = 0;
    const measures = list().map((m) => {
      const res = fresh(m);
      const pts = m.ll.map(toEN);
      const o = { name: m.name, type: m.type, pts: pts.map(G3), attrs: { name: m.name, kind: m.type === 'line' ? 'distance' : m.type }, sections: [], profile: null };
      if (m.type === 'point') {
        const [x, y] = toG(...pts[0]);
        Object.assign(o.attrs, { easting: +x.toFixed(3), northing: +y.toFixed(3), latitude: +m.ll[0][0].toFixed(8), longitude: +m.ll[0][1].toFixed(8), height_m: hz(...pts[0]) });
      } else if (m.type === 'area') {
        const A = res.A;
        Object.assign(o.attrs, { area_m2: +A.area.toFixed(3), perimeter_m: +A.perimeter.toFixed(3) });
        if (!flat) Object.assign(o.attrs, { surface_area_m2: +A.surfaceArea.toFixed(3), min_height_m: +A.zmin.toFixed(3), max_height_m: +A.zmax.toFixed(3), mean_height_m: +A.zmean.toFixed(3), volume_base: A.base.kind === 'fit' ? 'plane through the edge' : `level ${A.base.c.toFixed(3)} m`, cut_m3: +A.cut.toFixed(3), fill_m3: +A.fill.toFixed(3), net_m3: +A.net.toFixed(3) });
      } else {
        const P = res.P;
        Object.assign(o.attrs, { length_m: +P.length.toFixed(3) });
        if (!flat) {
          Object.assign(o.attrs, { length_3d_m: +P.length3d.toFixed(3), height_change_m: +(P.end - P.start).toFixed(3), climb_m: +P.climb.toFixed(3), descent_m: +P.descent.toFixed(3), min_height_m: +P.zmin.toFixed(3), max_height_m: +P.zmax.toFixed(3), steepest_slope_pct: +(P.maxSlope * 100).toFixed(2) });
          if (m.type === 'profile') o.profile = { d: Array.from(P.d), z: Array.from(P.z), xy: Array.from({ length: P.n }, (_, i) => toG(P.E[i], P.N[i])) };
        }
      }
      if (res.sections?.length && !flat) {
        const L = String.fromCharCode(65 + (letter++ % 26));
        o.letter = L;
        res.sections.forEach((s, k) => {
          const S = sectionProfile(m, k);
          o.sections.push({
            code: `${L}${k + 1}`, label: s.label, kind: m.type === 'area' ? 'transect' : 'cross-section', of: m.name,
            a: toG(...s.a), b: toG(...s.b), chainage: s.chainage ?? null, offset: S.off,
            x: S.x, z: Array.from(S.P.z), length: S.P.length,
          });
        });
      }
      return o;
    });
    // ground control: the surveyed position, and how far the map put the point from it
    const rows = new Map((r.gcp?.points || []).map((x) => [x.name, x]));
    const gcps = (p.gcps || []).filter((x) => x.lat != null).map((x) => {
      const q = rows.get(x.name), [gx, gy] = g.fwd(x.lat, x.lon);
      return { name: x.name, check: !!x.check, xy: [gx, gy], h: +x.h, marks: x.marks?.size || 0, err: q?.d || null };
    });
    // photo positions as aligned
    const photos = p.ds.images.filter((im) => im.enabled !== false && !im.outside && im.C).map((im) => ({ name: im.name, xy: toG(im.C[0], im.C[1]), z: H.sea ? H.disp(im.C[0], im.C[1], im.C[2]) : im.C[2], aligned: !!im.aligned, time: im.meta?.time ?? null, reproj: im.reproj ?? null, gpsShift: im.gpsShift ?? null }));
    // the map's edge: where the coverage mask crosses one half
    let outline = [];
    if (r.coverage) outline = M.contourLines(r.coverage, [0.5])[0].lines.filter((l) => l.closed && l.pts.length > 3).map((l) => l.pts.map(([E, N]) => toG(E, N)));
    const step = flat ? 0 : contourStepValue() || M.contourInterval(st.zmin, st.zmax);
    return {
      grid: g, flat, kind: H.kind, abs: H.abs, seaRef: H.ref ? { source: H.ref.source, spread: H.ref.spread } : null, heightName: heightName(), heightNote: heightNote(), stats: st, cell: H.cell,
      toG, fromG, hf: (E, N) => H.hf(E, N), inside: H.inside, slopeF: H.slopeF, shadeF: H.shadeF,
      measures, gcps, photos, outline, colourBy, opacity, contourStep: step, contourAuto: !contourStepValue(),
      contours: (st2 = step) => (flat || !st2 ? [] : contourSets(st2).map((c) => ({ level: c.level, major: isMajor(c.level, st2), lines: c.lines.map((l) => ({ closed: l.closed, pts: l.pts.map(([E, N]) => toG(E, N)) })) }))),
      gcpResult: r.gcp ? { control: r.gcp.control, check: r.gcp.check } : null,
    };
  }

  // ---------------- the list in the side panel ----------------
  const $ = (id) => document.getElementById(id);
  function renderList() {
    const el = $('measList');
    if (!el) return;
    const ms = list();
    el.innerHTML = ms.map((m, i) => `<button class="mrow" data-open="${i}">${svgIcon(m.type)}<span>${esc(m.name)}</span><b>${summary(m)}</b></button>`).join('');
    if ($('btnMeasGeo')) $('btnMeasGeo').disabled = !ms.length;
  }
  $('measList')?.addEventListener('click', (e) => { const b = e.target.closest('[data-open]'); if (b) { const m = list()[+b.dataset.open]; if (m) open(m); } });
  document.querySelectorAll('[data-tool]').forEach((b) => { if (!panel.contains(b)) b.addEventListener('click', () => startDraw(b.dataset.tool)); });
  $('btnMeasGeo')?.addEventListener('click', () => { if (ctx()) download(new Blob([geojson()], { type: 'application/geo+json' }), `${baseName(H.p)}_measurements.geojson`); });

  // ---------------- layers: height, slope, plant health, contours ----------------
  let colourBy = '', contourStep = '', opacity = 0.85, colourLayer = null, contourLayer = null, plant = null;
  const legend = L.control({ position: 'bottomleft' });
  legend.onAdd = () => { const d = L.DomUtil.create('div', 'ana-legend'); d.hidden = true; return d; };
  legend.addTo(map);

  /** Metres east/north of each pixel of a tile, interpolated from a lattice every 16 pixels. */
  function tileENU(coords) {
    const step = 16, cnt = 256 / step + 1;
    const LE = new Float64Array(cnt * cnt), LN = new Float64Array(cnt * cnt);
    for (let j = 0; j < cnt; j++) for (let i = 0; i < cnt; i++) {
      const [lon, lat] = pxToLonLat(coords.x * 256 + i * step, coords.y * 256 + j * step, coords.z);
      const e = H.frame.toENU(lat, lon, H.frame.h0);
      LE[j * cnt + i] = e[0]; LN[j * cnt + i] = e[1];
    }
    const at = (px, py) => {
      const fx = px / step, fy = py / step;
      const i = Math.max(0, Math.min(cnt - 2, Math.floor(fx))), j = Math.max(0, Math.min(cnt - 2, Math.floor(fy)));
      const tx = fx - i, ty = fy - j, k = j * cnt + i;
      const lerp = (A) => (A[k] * (1 - tx) + A[k + 1] * tx) * (1 - ty) + (A[k + cnt] * (1 - tx) + A[k + cnt + 1] * tx) * ty;
      return [lerp(LE), lerp(LN)];
    };
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let k = 0; k < LE.length; k++) { x0 = Math.min(x0, LE[k]); x1 = Math.max(x1, LE[k]); y0 = Math.min(y0, LN[k]); y1 = Math.max(y1, LN[k]); }
    return { at, box: [x0, y0, x1, y1] };
  }
  const offGrid = (box) => { const S = H.S; return box[2] < S.x0 || box[0] > S.x0 + (S.w - 1) * S.cell || box[3] < S.y0 || box[1] > S.y0 + (S.h - 1) * S.cell; };

  const HeightLayer = L.GridLayer.extend({
    createTile(coords) {
      const c = document.createElement('canvas');
      c.width = 256; c.height = 256;
      if (!ctx() || H.kind === 'plane') return c;
      const st = gridStats(), T = tileENU(coords);
      if (offGrid(T.box)) return c;
      const g = c.getContext('2d'), img = g.createImageData(256, 256), d = img.data;
      const slope = this.options.what === 'slope', lut = M.rampLUT(M.RAMPS[slope ? 'slope' : 'height']);
      const lo = slope ? 0 : st.lo, span = slope ? st.shi : st.hi - st.lo;
      for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
        const [E, N] = T.at(x + 0.5, y + 0.5);
        if (!H.inside(E, N)) continue;
        const v = slope ? H.slopeF(E, N) : H.hf(E, N);
        const t = Math.max(0, Math.min(255, Math.round(((v - lo) / span) * 255)));
        // shading makes the shape readable; flat ground keeps the ramp colour
        const f = slope ? 1 : 0.55 + 0.45 * (H.shadeF(E, N) / 0.7071);
        const o = (y * 256 + x) * 4;
        d[o] = Math.min(255, lut[t * 3] * f); d[o + 1] = Math.min(255, lut[t * 3 + 1] * f); d[o + 2] = Math.min(255, lut[t * 3 + 2] * f); d[o + 3] = 255;
      }
      g.putImageData(img, 0, 0);
      return c;
    },
  });

  const ContourLayer = L.GridLayer.extend({
    createTile(coords) {
      const c = document.createElement('canvas');
      c.width = 256; c.height = 256;
      if (!ctx() || H.kind === 'plane') return c;
      const T = tileENU(coords);
      if (offGrid(T.box)) return c;
      const step = this.options.step, sp = 4, pad = 1, cnt = 256 / sp + 1 + 2 * pad;
      const V = new Float64Array(cnt * cnt), ok = new Uint8Array(cnt * cnt);
      let lo = Infinity, hi = -Infinity;
      for (let j = 0; j < cnt; j++) for (let i = 0; i < cnt; i++) {
        const [E, N] = T.at((i - pad) * sp, (j - pad) * sp), k = j * cnt + i;
        V[k] = H.hf(E, N); ok[k] = H.inside(E, N) ? 1 : 0;
        if (ok[k]) { lo = Math.min(lo, V[k]); hi = Math.max(hi, V[k]); }
      }
      if (!(hi > lo)) return c;
      let levels = M.levelsBetween(lo, hi, step);
      const major = (v) => Math.abs(v / (5 * step) - Math.round(v / (5 * step))) < 1e-6;
      if (levels.length > 120) levels = levels.filter(major);
      if (levels.length > 120) return c;
      const g = c.getContext('2d');
      g.lineJoin = 'round'; g.lineCap = 'round';
      const lines = [];
      for (const v of levels) for (const l of M.joinSegments(M.isoSegments(V, cnt, cnt, v, ok))) lines.push({ v, major: major(v), pts: l.pts.map(([i, j]) => [(i - pad) * sp, (j - pad) * sp]), closed: l.closed });
      const path = (l) => { g.beginPath(); l.pts.forEach(([x, y], k) => (k ? g.lineTo(x, y) : g.moveTo(x, y))); if (l.closed) g.closePath(); };
      // a height on each long major line, with a gap cut in the line under it
      g.font = '600 11px system-ui, -apple-system, sans-serif';
      const dec = step < 0.1 ? 2 : step < 1 ? 1 : 0, labels = [];
      for (const l of lines) {
        if (!l.major || l.pts.length < 8) continue;
        let len = 0;
        for (let k = 1; k < l.pts.length; k++) len += Math.hypot(l.pts[k][0] - l.pts[k - 1][0], l.pts[k][1] - l.pts[k - 1][1]);
        if (len < 110) continue;
        const k = l.pts.length >> 1, [ax, ay] = l.pts[k - 1], [bx, by] = l.pts[k + 1] || l.pts[k];
        const mx = l.pts[k][0], my = l.pts[k][1];
        if (mx < 16 || my < 10 || mx > 240 || my > 246) continue;
        let ang = Math.atan2(by - ay, bx - ax);
        if (ang > Math.PI / 2) ang -= Math.PI; else if (ang < -Math.PI / 2) ang += Math.PI;
        const txt = fN(l.v, dec);
        labels.push({ mx, my, ang, txt, w: g.measureText(txt).width + 6 });
      }
      g.save();
      if (labels.length) {
        g.beginPath();
        g.rect(-8, -8, 272, 272);
        for (const b of labels) {
          const c0 = Math.cos(b.ang), s0 = Math.sin(b.ang), hw = b.w / 2, hh = 7;
          const pt = (x, y) => [b.mx + x * c0 - y * s0, b.my + x * s0 + y * c0];
          const q = [pt(-hw, -hh), pt(hw, -hh), pt(hw, hh), pt(-hw, hh)];
          g.moveTo(...q[0]); g.lineTo(...q[1]); g.lineTo(...q[2]); g.lineTo(...q[3]); g.closePath();
        }
        g.clip('evenodd');
      }
      for (const pass of [0, 1]) for (const l of lines) {
        path(l);
        g.strokeStyle = pass ? 'rgba(255,255,255,0.95)' : 'rgba(0,0,0,0.5)';
        g.lineWidth = (l.major ? 1.8 : 0.9) + (pass ? 0 : 1.6);
        g.stroke();
      }
      g.restore();
      g.textAlign = 'center'; g.textBaseline = 'middle';
      for (const b of labels) {
        g.save(); g.translate(b.mx, b.my); g.rotate(b.ang);
        g.lineWidth = 3; g.strokeStyle = 'rgba(0,0,0,0.65)'; g.strokeText(b.txt, 0, 0);
        g.fillStyle = '#ffffff'; g.fillText(b.txt, 0, 0);
        g.restore();
      }
      return c;
    },
  });

  function contourStepValue() {
    if (!contourStep || !ctx() || H.kind === 'plane') return 0;
    const st = gridStats();
    return contourStep === 'auto' ? M.contourInterval(st.zmin, st.zmax) : +contourStep;
  }

  async function plantStretch(kind) {
    const p = H.p, st = p.store, f = M.PLANT[kind].f;
    let z = p.map.z;
    while (z > st.minZ && st.keysAt(z).length > 48) z--;
    const vs = [];
    for (const [x, y] of st.keysAt(z).slice(0, 48)) {
      const blob = st.get(z, x, y);
      if (!blob) continue;
      const d = await decodeTile(blob);
      for (let o = 0; o < d.length; o += 4 * 7) { if (d[o + 3] < 200) continue; const v = f(d[o], d[o + 1], d[o + 2]); if (!Number.isNaN(v)) vs.push(v); }
    }
    vs.sort((a, b) => a - b);
    if (vs.length < 100) return { lo: -0.1, hi: 0.3 };
    const lo = vs[Math.floor(vs.length * 0.02)], hi = vs[Math.floor(vs.length * 0.98)];
    return hi - lo > 0.02 ? { lo, hi } : { lo: lo - 0.05, hi: hi + 0.05 };
  }
  function plantLayer(kind) {
    const p = H.p, lut = M.rampLUT(M.RAMPS.plant), f = M.PLANT[kind].f;
    const b = p.mapBounds();
    const lay = storeLayer(L, p.store, {
      className: 'ana-layer', nativeZoom: p.map.z, minNativeZoom: p.map.minZ, maxZoom: 25, minZoom: 0,
      bounds: b ? L.latLngBounds(b).pad(0.05) : undefined, opacity, zIndex: 6,
      filter: (d) => {
        const { lo, hi } = plant.range;
        for (let o = 0; o < d.length; o += 4) {
          if (!d[o + 3]) continue;
          const v = f(d[o], d[o + 1], d[o + 2]);
          if (Number.isNaN(v)) { d[o] = d[o + 1] = d[o + 2] = 200; continue; }
          const t = Math.max(0, Math.min(255, Math.round(((v - lo) / (hi - lo)) * 255)));
          d[o] = lut[t * 3]; d[o + 1] = lut[t * 3 + 1]; d[o + 2] = lut[t * 3 + 2];
        }
      },
    });
    return lay;
  }

  function updateLayers() {
    if (colourLayer) { map.removeLayer(colourLayer); colourLayer = null; }
    if (contourLayer) { map.removeLayer(contourLayer); contourLayer = null; }
    const c = enabled ? ctx() : null;
    const box = legend.getContainer();
    box.hidden = true;
    const note = $('anaNote');
    if (!c) { if (note) note.textContent = ''; return; }
    const flat = H.kind === 'plane';
    if (note) note.textContent = flat && (colourBy === 'height' || colourBy === 'slope' || contourStep) ? 'Draft builds treat the ground as flat: build at Standard or above to colour by height or slope and draw contours.' : H.kind === 'terrain' && (colourBy === 'height' || colourBy === 'slope' || contourStep) ? 'Standard builds smooth the heights into the ground; High and Max keep piles, trees and buildings.' : '';
    const b = H.p.mapBounds();
    const bounds = b ? L.latLngBounds(b).pad(0.05) : undefined;
    let leg = '';
    if ((colourBy === 'height' || colourBy === 'slope') && !flat) {
      const st = gridStats();
      colourLayer = new HeightLayer({ what: colourBy, tileSize: 256, maxZoom: 25, bounds, opacity, zIndex: 6, className: 'ana-layer', updateWhenZooming: false, keepBuffer: 2 }).addTo(map);
      const ramp = M.RAMPS[colourBy === 'slope' ? 'slope' : 'height'];
      const ends = colourBy === 'slope' ? ['0°', `${fmt(st.shi, 0)}°+`] : [fH(st.lo), fH(st.hi)];
      // (fH already uses a true minus)
      leg += `<b>${colourBy === 'slope' ? 'Slope' : heightName()[0].toUpperCase() + heightName().slice(1)}</b><div class="bar" style="background:linear-gradient(to right,${ramp.join(',')})"></div><div class="ends"><span>${ends[0]}</span><span>${ends[1]}</span></div>`;
    } else if (colourBy === 'vari' || colourBy === 'gli') {
      if (!plant || plant.kind !== colourBy || plant.p !== H.p || plant.z !== H.p.map) {
        plant = { kind: colourBy, p: H.p, z: H.p.map, range: colourBy === 'vari' ? { lo: -0.1, hi: 0.3 } : { lo: -0.05, hi: 0.25 } };
        const pl = plant;
        plantStretch(colourBy).then((r) => { if (plant === pl) { pl.range = r; updateLayers(); } }).catch(() => {});
      }
      colourLayer = plantLayer(colourBy).addTo(map);
      leg += `<b>${M.PLANT[colourBy].name}</b><div class="bar" style="background:linear-gradient(to right,${M.RAMPS.plant.join(',')})"></div><div class="ends"><span>${fN(plant.range.lo, 2)} less</span><span>more ${fN(plant.range.hi, 2)}</span></div><div class="muted">From colour only: compare parts of this map, not other days.</div>`;
    }
    const cs = contourStepValue();
    if (cs) {
      contourLayer = new ContourLayer({ step: cs, tileSize: 256, maxZoom: 25, bounds, zIndex: 7, className: 'ana-contours', updateWhenZooming: false, keepBuffer: 2 }).addTo(map);
      leg += `<div>Contours every ${fmt(cs, cs < 1 ? (cs < 0.1 ? 2 : 1) : cs % 1 ? 1 : 0)} m${cs * 5 < 1000 ? `, bold every ${fmt(cs * 5, cs * 5 < 1 ? 1 : 0)} m` : ''}</div>`;
    }
    if (leg) { box.innerHTML = leg; box.hidden = false; }
    const can = H.kind !== 'plane';
    if ($('btnContDxf')) { $('btnContDxf').disabled = !can; $('btnContGeo').disabled = !can; }
  }

  /** Contour lines over the whole map at `step` m (in the local frame), each level's lines. */
  function contourSets(step) {
    const S = H.S, st = gridStats();
    const D = new Float32Array(S.w * S.h), ok = new Uint8Array(S.w * S.h);
    for (let j = 0; j < S.h; j++) for (let i = 0; i < S.w; i++) {
      const k = j * S.w + i, E = S.x0 + i * S.cell, N = S.y0 + j * S.cell;
      D[k] = H.disp(E, N, S.z[k]); ok[k] = H.inside(E, N) ? 1 : 0;
    }
    return M.contourLines({ ...S, z: D }, M.levelsBetween(st.zmin, st.zmax, step), ok);
  }
  const isMajor = (v, step) => Math.abs(v / (5 * step) - Math.round(v / (5 * step))) < 1e-6;
  function contourFiles(fmtOut) {
    if (!ctx() || H.kind === 'plane') return;
    const st = gridStats();
    const step = contourStepValue() || M.contourInterval(st.zmin, st.zmax);
    const sets = contourSets(step);
    const major = (v) => isMajor(v, step);
    const name = `${baseName(H.p)}_contours_${String(step).replace('.', '_')}m`;
    let n = 0;
    if (fmtOut === 'dxf') {
      const polys = [];
      for (const s of sets) for (const l of s.lines) { n++; polys.push({ layer: major(s.level) ? 'CONTOUR_MAJOR' : 'CONTOUR', closed: l.closed, pts: l.pts.map(([E, N]) => { const [lat, lon] = toLL(E, N); const [x, y] = H.grid.fwd(lat, lon); return [x, y, s.level]; }) }); }
      download(new Blob([M.writeDXF(polys)], { type: 'application/dxf' }), `${name}_epsg${H.grid.epsg}.dxf`);
    } else {
      const feats = [];
      for (const s of sets) for (const l of s.lines) {
        n++;
        const c = l.pts.map(([E, N]) => { const [lat, lon] = toLL(E, N); return [+lon.toFixed(8), +lat.toFixed(8), s.level]; });
        if (l.closed) c.push(c[0]);
        feats.push({ type: 'Feature', properties: { height_m: s.level, major: major(s.level) }, geometry: { type: 'LineString', coordinates: c } });
      }
      download(new Blob([JSON.stringify({ type: 'FeatureCollection', name: 'contours', heights: heightsIn(), features: feats })], { type: 'application/geo+json' }), `${name}.geojson`);
    }
    toast(`${fmt(n)} contour lines every ${fmt(step, step < 1 ? 2 : 1)} m${fmtOut === 'dxf' ? ` (${H.grid.name})` : ''}.`);
  }

  $('anaColour')?.addEventListener('change', (e) => { colourBy = e.target.value; updateLayers(); });
  $('anaContours')?.addEventListener('change', (e) => { contourStep = e.target.value; updateLayers(); });
  $('anaOpacity')?.addEventListener('input', (e) => { opacity = +e.target.value; colourLayer?.setOpacity(opacity); });
  $('btnContDxf')?.addEventListener('click', () => { try { contourFiles('dxf'); } catch (e) { report(e); } });
  $('btnContGeo')?.addEventListener('click', () => { try { contourFiles('geojson'); } catch (e) { report(e); } });

  // ---------------- heights against online lidar ----------------
  let lidBusy = false;
  async function compareLidar() {
    const p = getProject();
    H = null;
    const h = ctx(), info = $('lidInfo');
    if (!h || lidBusy) return;
    if (h.kind === 'plane' || !h.S.w) { info.textContent = 'This Draft map has no heights to compare (it treats the ground as flat): build at Standard or above.'; return; }
    const S = h.S, box = [S.x0, S.y0, S.x0 + (S.w - 1) * S.cell, S.y0 + (S.h - 1) * S.cell];
    const ll = [[box[0], box[1]], [box[2], box[1]], [box[0], box[3]], [box[2], box[3]]].map(([E, N]) => toLL(E, N));
    const bbox = [[Math.min(...ll.map((q) => q[0])), Math.min(...ll.map((q) => q[1]))], [Math.max(...ll.map((q) => q[0])), Math.max(...ll.map((q) => q[1]))]];
    lidBusy = true;
    $('btnLidar').disabled = true;
    info.textContent = 'Looking for online lidar…';
    try {
      const [{ lidarGround }, { lidarFit, bearingWord }] = await Promise.all([import('./lidar.js'), import('./lidarfit.js')]);
      const lid = await lidarGround(bbox, { fallback: null, onStatus: (t) => { info.textContent = t; } });
      info.textContent = 'Lining the heights up…';
      await new Promise((res) => setTimeout(res, 0));
      const fit = lidarFit({ mapAt: h.hz, lidarAt: (E, N) => { const q = toLL(E, N); return lid.at(q[0], q[1]); }, box, inside: h.inside });
      if (!fit) throw new Error(`too little of the map overlaps the ${lid.short}`);
      p.heightRef = { r: h.r, a: fit.a, b: fit.b, c: fit.c, spread: fit.spread, p90: fit.p90, short: lid.short, source: lid.source, datum: lid.datum, fit, on: !h.abs && $('lidUse').checked };
      const lines = [
        `Compared with ${esc(lid.source)} at ${fmt(fit.n)} places (${fmt(fit.block, 0)} m squares, using the open ground in each).`,
        h.abs ? `With ground control, the map’s heights are ${fmt(Math.abs(fit.a), 2)} m ${fit.a > 0 ? 'below' : 'above'} the lidar’s (${esc(lid.datum)}) on average.`
          : `The take-off point (the map’s 0 m) is <b>${fmt(fit.a, 2)} m above sea level</b> (${esc(lid.datum)}), by the lidar.`,
        fit.tiltFitted ? `Tilt: ${fmt(fit.tilt, 2)} m per 100 m${fit.tilt >= 0.05 ? `, the map lower towards the ${bearingWord(fit.towards)} than the lidar (usually the drone’s GPS heights drifting during the flight)` : ' (none to speak of)'}.`
          : 'Tilt: not measured (the map is less than about 60 m across).',
        `Then the map and the lidar differ by ±${fmt(fit.spread, 2)} m typically, and by up to ±${fmt(fit.p90, 2)} m at 9 places in 10.` +
          (fit.p90 > 0.5 ? ' Larger differences are where the map’s heights are off (or the ground has changed since the lidar was flown).' : ''),
      ];
      info.innerHTML = lines.join('<br>');
      $('lidUseRow').hidden = !!h.abs;
    } catch (e) {
      info.textContent = `Could not compare: ${e.message}.`;
    } finally {
      lidBusy = false;
      $('btnLidar').disabled = false;
    }
  }
  $('btnLidar')?.addEventListener('click', () => compareLidar().catch(report));
  $('lidUse')?.addEventListener('change', (e) => {
    const p = getProject();
    if (!p?.heightRef) return;
    p.heightRef.on = e.target.checked;
    refresh();
  });

  // ---------------- life cycle ----------------
  /** After a build (or when switching back to the map tab): heights from the new build. */
  function refresh() {
    H = null;
    const ok = enabled && !!ctx();
    if (ok && !ctl._map) ctl.addTo(map);
    if (!ok && ctl._map) ctl.remove();
    if (!ok) { close(); layer.clearLayers(); }
    else {
      for (const m of list()) compute(m);
      if (mode === 'view' && sel) open(sel); else if (mode === 'menu') openMenu();
      redrawAll();
    }
    renderList();
    updateLayers();
    const p = getProject();
    if (p) p.measureReport = reportHTML;
    const card = $('cardTools');
    if (card) card.hidden = !ok;
    // the lidar comparison belongs to the build it was made for
    const ref = p?.heightRef && p.heightRef.r === p.recon ? p.heightRef : null;
    if ($('lidUseRow')) {
      $('lidUseRow').hidden = !ref || !!p.recon?.gcp?.transform;
      $('lidUse').checked = !!ref?.on;
      if (!ref) $('lidInfo').textContent = '';
    }
  }
  function setEnabled(on) { enabled = on; if (!on) close(); refresh(); }

  return {
    refresh, close, setEnabled, surveyData,
    get drawing() { return !!draw; },
    addPoint: (ll) => addPoint(ll),
    get open() { return !!mode; },
    /** for tests and the console */
    _state: () => ({ mode, draw, sel, H }),
  };
}
