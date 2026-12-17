// OrthoMapper page controller: inputs, quality report, processing, map layers, exports, tabs.
import { Project, PRESETS } from './pipeline.js';
import { storeLayer } from './tiles.js';
import { LocalFrame, mercPixelSize } from './geo.js';
import { timeOrder, enabledImages } from './dataset.js';
import * as X from './exports.js';
import { initPlanner } from './mission/ui.js';

const L = window.L;
const $ = (id) => document.getElementById(id);
const fmt = (n, d = 0) => (n == null || !isFinite(n) ? '–' : Number(n).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

// ---------------- map ----------------
const map = L.map('map', { zoomControl: true, maxZoom: 25, zoomSnap: 0.25, zoomDelta: 0.5, wheelPxPerZoomLevel: 90 }).setView([30, 0], 2);
const esri = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
  maxZoom: 25, maxNativeZoom: 19, attribution: 'Imagery © Esri, Maxar, Earthstar Geographics',
});
const osm = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 25, maxNativeZoom: 19, attribution: '© OpenStreetMap contributors' });
esri.addTo(map);
L.control.layers({ 'Satellite (Esri)': esri, 'Streets (OpenStreetMap)': osm, 'No background': L.layerGroup() }, {}, { position: 'topright' }).addTo(map);
L.control.scale({ imperial: false, maxWidth: 160 }).addTo(map);

// ---------------- state ----------------
const logLines = [];
let project = newProject();
let preset = localStorage.getItem('om.preset') || 'high';
if (!PRESETS[preset]) preset = 'high';
let busy = false;
let orthoLayer = null;
const procLayers = L.layerGroup().addTo(map);
const layers = { foot: L.layerGroup(), cams: L.layerGroup(), path: L.layerGroup(), cover: L.layerGroup() };
layers.cams.addTo(procLayers);

function newProject() {
  const p = new Project({ log: addLog, progress: onProgress });
  p.logLines = logLines;
  $('workerCount').textContent = p.poolSize;
  return p;
}

// ---------------- log / progress / toast ----------------
function addLog(msg, level = 'info') {
  logLines.push(msg);
  const li = document.createElement('li');
  li.textContent = msg;
  li.className = level;
  $('log').appendChild(li);
  $('log').scrollTop = $('log').scrollHeight;
}
let toastTimer;
function toast(msg, ms = 4000) {
  const t = $('toast');
  t.textContent = msg; t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, ms);
}
const STAGES = { metadata: 'Reading photo details', prep: 'Checking photos', match: 'Matching overlapping photos', adjust: 'Aligning photos', render: 'Rendering the map', pyramid: 'Building zoom levels' };
function onProgress({ stage, f }) {
  $('prog').hidden = false;
  $('progLabel').textContent = STAGES[stage] || stage;
  $('progPct').textContent = f != null ? `${Math.round(f * 100)}%` : '';
  $('progFill').style.width = `${Math.round((f || 0) * 100)}%`;
}
function setBusy(b, label = 'Working…') {
  busy = b;
  $('btnBuild').disabled = b; $('btnAnalyse').disabled = b; $('btnClear').disabled = b;
  $('btnCancel').hidden = !b;
  $('workProgress').hidden = !b;
  $('prog').hidden = !b;
  if (b) { $('progLabel').textContent = label; $('progPct').textContent = ''; $('progFill').style.width = '0%'; }
  document.querySelectorAll('[data-export]').forEach((el) => { el.disabled = b; });
}
window.addEventListener('beforeunload', (e) => { if (busy) { e.preventDefault(); e.returnValue = ''; } });

// ---------------- inputs ----------------
$('pickDir').addEventListener('change', (e) => { addFiles([...e.target.files]); e.target.value = ''; });
$('pickFiles').addEventListener('change', (e) => { addFiles([...e.target.files]); e.target.value = ''; });
const drop = $('drop');
['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove('over')));
document.addEventListener('dragover', (e) => e.preventDefault());
document.addEventListener('drop', async (e) => {
  e.preventDefault();
  drop.classList.remove('over');
  const items = [...(e.dataTransfer.items || [])];
  const files = [];
  const entries = items.map((it) => it.webkitGetAsEntry && it.webkitGetAsEntry()).filter(Boolean);
  if (entries.length) await Promise.all(entries.map((en) => walkEntry(en, files)));
  else files.push(...e.dataTransfer.files);
  addFiles(files);
});
async function walkEntry(entry, out) {
  if (entry.isFile) {
    await new Promise((res) => entry.file((f) => { f.relPath = entry.fullPath.replace(/^\//, ''); out.push(f); res(); }, () => res()));
  } else if (entry.isDirectory) {
    const reader = entry.createReader();
    for (;;) {
      const batch = await new Promise((res) => reader.readEntries(res, () => res([])));
      if (!batch.length) break;
      await Promise.all(batch.map((b) => walkEntry(b, out)));
    }
  }
}

async function addFiles(files) {
  if (busy || !files.length) return;
  if (project.stage !== 'empty' && project.stage !== 'files' && project.stage !== 'metadata') resetResults();
  const r = project.addFiles(files);
  if (!r.photos && !r.logs) { toast('No JPEG photos or flight logs found there.'); return; }
  addLog(`Added ${r.photos} photo(s) and ${r.logs} log file(s)${r.skipped ? `, skipped ${r.skipped} other file(s)` : ''}.`);
  setBusy(true, 'Reading photo details…');
  try {
    await project.readMetadata();
    showInputSummary();
    drawPhotoLayers();
    fitToPhotos();
    $('inputActions').hidden = false;
    $('cardBuild').hidden = !project.ds.ok;
    fillZoomOptions();
  } catch (e) { report(e); } finally { setBusy(false); }
}

function resetResults() {
  for (const p of project.prep.values()) if (p.thumbURL) URL.revokeObjectURL(p.thumbURL);
  project.prep.clear();
  project.analysis = null; project.recon = null; project.map = null; project.store.clear();
  project.stage = 'files';
  $('cardQuality').hidden = true; $('cardResult').hidden = true;
}

function showInputSummary() {
  const ds = project.ds;
  const n = project.photoFiles.length, ok = ds.images.filter((im) => im.enabled).length;
  const cams = [...new Set(Object.values(ds.cameras).map((c) => c.info?.name || c.model))].join(', ');
  const times = ds.images.map((im) => im.meta.time).filter(isFinite);
  const when = times.length ? new Date(Math.min(...times)).toLocaleString() : 'unknown date';
  const rtk = ds.images.filter((im) => im.rtk === 'fixed').length;
  $('inputSummary').innerHTML = `<b>${n}</b> photos (${ok} with GPS), <b>${project.logFiles.length}</b> log file(s).<br>${esc(cams || 'Unknown camera')} · ${esc(when)}${rtk ? ` · <b>${rtk}</b> RTK-fixed` : ''}` +
    (ds.ok ? '' : '<br><b class="bad">Need at least two photos with GPS positions.</b>');
}

$('btnClear').addEventListener('click', () => {
  if (busy) return;
  resetResults();
  project.destroy();
  project = newProject();
  for (const g of Object.values(layers)) g.clearLayers();
  if (orthoLayer) { procLayers.removeLayer(orthoLayer); orthoLayer = null; }
  $('inputSummary').textContent = ''; $('inputActions').hidden = true; $('cardBuild').hidden = true; $('log').innerHTML = '';
  logLines.length = 0;
});

// ---------------- quality ----------------
$('btnAnalyse').addEventListener('click', async () => {
  if (busy) return;
  setBusy(true, 'Checking photos…');
  try { await project.preparePhotos(preset); renderQuality(); drawPhotoLayers(); if (workspace.dataset.view !== 'map') goToStep('cardQuality'); }
  catch (e) { report(e); } finally { setBusy(false); }
});

function stat(label, value, cls = '') { return `<div class="stat ${cls}"><b>${value}</b><span>${label}</span></div>`; }

function renderQuality() {
  const a = project.analysis;
  if (!a) return;
  const s = a.summary;
  const ov = (x, good, ok) => (x == null ? '' : x >= good ? 'good' : x >= ok ? 'warn' : 'bad');
  $('qualityStats').innerHTML =
    stat('photo resolution', s.gsd ? `${fmt(s.gsd * 100, 2)} cm` : '–') +
    stat('height above ground', s.agl ? `${fmt(s.agl, 0)} m` : '–') +
    stat('area', s.area ? `${fmt(s.area / 10000, 2)} ha` : '–') +
    stat('front overlap', a.overlap.front != null ? `${fmt(a.overlap.front * 100)}%` : '–', ov(a.overlap.front, 0.7, 0.6)) +
    stat('side overlap', a.overlap.side != null ? `${fmt(a.overlap.side * 100)}%` : '–', ov(a.overlap.side, 0.6, 0.5)) +
    stat('photos per point', a.coverage.median || '–', ov(a.coverage.median, 5, 3)) +
    stat('usable photos', `${s.usable}/${s.photos}`) +
    stat('flight lines', s.lines || '–') +
    stat('flagged photos', s.badPhotos, s.badPhotos ? 'warn' : 'good');
  $('advice').innerHTML = a.advice.map((x) => `<li class="${x.level}">${esc(x.text)}</li>`).join('');
  renderPhotoGrid();
  $('cardQuality').hidden = false;
}

function renderPhotoGrid() {
  const a = project.analysis, ds = project.ds;
  const grid = $('photoGrid');
  grid.innerHTML = '';
  $('photoCount').textContent = `(${ds.images.filter((im) => im.enabled).length}/${ds.images.length} used)`;
  for (const im of timeOrder(ds).concat(ds.images.filter((x) => !x.C0))) {
    const p = a?.photos.get(im.id), pr = project.prep.get(im.id);
    const worst = p?.flags.some((f) => f.level === 'bad') ? 'bad' : p?.flags.some((f) => f.level === 'warn') ? 'warn' : '';
    const el = document.createElement('div');
    el.className = `ph ${worst} ${im.enabled ? '' : 'off'}`;
    el.title = [im.name, ...(p?.flags || []).map((f) => f.text)].join('\n');
    el.innerHTML = `${pr?.thumbURL ? `<img src="${pr.thumbURL}" alt="" loading="lazy">` : '<img alt="">'}<input type="checkbox" ${im.enabled ? 'checked' : ''} ${im.C0 ? '' : 'disabled'} aria-label="Use ${esc(im.name)}">` +
      `<div class="nm">${esc(im.name)}</div>${p?.flags.length ? `<span class="fl">${p.flags.length}</span>` : ''}`;
    el.querySelector('input').addEventListener('change', (e) => { setEnabled(im, e.target.checked); el.classList.toggle('off', !e.target.checked); });
    const name = el.querySelector('.nm');
    const focus = document.createElement('button');
    focus.type = 'button';
    focus.className = 'photo-focus';
    focus.textContent = im.name;
    focus.setAttribute('aria-label', 'Locate ' + im.name + ' on the map');
    name.replaceChildren(focus);
    const flags = (p?.flags || []).map(f => f.text);
    if (flags.length) {
      const note = document.createElement('div');
      note.className = 'photo-flags';
      note.textContent = flags.join(' · ');
      el.appendChild(note);
    }
    el.addEventListener('click', (e) => {
      if (e.target.tagName === 'INPUT') return;
      if (workspace.dataset.view === 'tools') setView('split');
      focusPhoto(im);
    });
    grid.appendChild(el);
  }
}

function setEnabled(im, on) {
  im.enabled = on && !!im.C0;
  if (project.stage === 'aligned' || project.stage === 'rendered') project.stage = 'analysed';
  $('photoCount').textContent = `(${project.ds.images.filter((x) => x.enabled).length}/${project.ds.images.length} used)`;
  drawPhotoLayers();
}
$('selBad').addEventListener('click', () => {
  for (const [id, p] of project.analysis?.photos || []) if (p.flags.some((f) => f.level === 'bad')) setEnabled(project.ds.images[id], false);
  renderPhotoGrid();
});
$('selAll').addEventListener('click', () => { for (const im of project.ds.images) setEnabled(im, true); renderPhotoGrid(); });

// ---------------- map layers for photos ----------------
function frame() { const f = project.ds.frame; return new LocalFrame(f.lat0, f.lon0, f.h0); }
function camLatLng(im, fr) {
  if (im.aligned) { const g = fr.toGeodetic(im.C[0], im.C[1], fr.h0); return [g[0], g[1]]; }
  return [im.mrk?.lat ?? im.meta.lat, im.mrk?.lon ?? im.meta.lon];
}
const camMarkers = new Map();
function drawPhotoLayers() {
  const ds = project.ds;
  if (!ds?.ok) return;
  const fr = frame();
  for (const g of Object.values(layers)) g.clearLayers();
  camMarkers.clear();
  const a = project.analysis;
  for (const im of ds.images) {
    if (im.meta.lat == null) continue;
    const p = a?.photos.get(im.id);
    const bad = p?.flags.some((f) => f.level === 'bad');
    const color = !im.enabled ? '#888' : bad ? '#c62828' : im.aligned === false ? '#e08a00' : im.aligned ? '#1a8f3c' : '#0b7a75';
    const m = L.circleMarker(camLatLng(im, fr), { radius: 5, color: '#fff', weight: 1.5, fillColor: color, fillOpacity: 1 });
    m.bindPopup(() => photoPopup(im));
    m.addTo(layers.cams);
    camMarkers.set(im.id, m);
    if (im.footprint && im.enabled) {
      L.polygon(im.footprint.map((q) => { const g = fr.toGeodetic(q[0], q[1], 0); return [g[0], g[1]]; }), { color: color, weight: 1, fillOpacity: 0.04, interactive: false }).addTo(layers.foot);
    }
  }
  const path = timeOrder(ds).map((im) => camLatLng(im, fr));
  L.polyline(path, { color: '#ffeb3b', weight: 2, opacity: 0.9, interactive: false }).addTo(layers.path);
  if (a?.coverage?.count) drawCoverage(a.coverage, fr);
}
function photoPopup(im) {
  const p = project.analysis?.photos.get(im.id), pr = project.prep.get(im.id);
  const rows = [];
  if (im.gsd) rows.push(`Resolution ${fmt(im.gsd * 100, 2)} cm/px`);
  if (im.meta.relAlt != null) rows.push(`Height ${fmt(im.meta.relAlt, 1)} m`);
  if (im.ypr0) rows.push(`Gimbal ${fmt(im.ypr0.pitch, 0)}°, heading ${fmt(im.ypr0.yaw, 0)}°`);
  if (im.meta.exposure) rows.push(`1/${Math.round(1 / im.meta.exposure)} s, f/${im.meta.fnumber}, ISO ${im.meta.iso}`);
  if (im.rtk) rows.push(`RTK: ${im.rtk}`);
  if (im.aligned) rows.push(`Aligned: ${fmt(im.reproj, 2)} px error, moved ${fmt(im.gpsShift, 2)} m from GPS`);
  else if (im.aligned === false) rows.push('<b>Not aligned</b> (too few tie points): placed by GPS');
  return `<div style="max-width:240px">${pr?.thumbURL ? `<img src="${pr.thumbURL}" style="width:100%;border-radius:6px" alt="">` : ''}<b>${esc(im.name)}</b><br><small>${rows.join('<br>')}</small>` +
    `${p?.flags.length ? `<ul style="padding-left:16px;margin:4px 0">${p.flags.map((f) => `<li>${esc(f.text)}</li>`).join('')}</ul>` : ''}</div>`;
}
function focusPhoto(im) {
  const m = camMarkers.get(im.id);
  if (!m) return;
  map.setView(m.getLatLng(), Math.max(map.getZoom(), 18));
  m.openPopup();
}
function fitToPhotos() {
  const pts = project.ds.images.filter((im) => im.meta.lat != null).map((im) => [im.meta.lat, im.meta.lon]);
  if (pts.length) map.fitBounds(L.latLngBounds(pts).pad(0.3), { maxZoom: 19 });
}
function drawCoverage(c, fr) {
  const cv = document.createElement('canvas');
  cv.width = c.w; cv.height = c.h;
  const ctx = cv.getContext('2d');
  const img = ctx.createImageData(c.w, c.h);
  const ramp = (n) => (n <= 0 ? [0, 0, 0, 0] : n === 1 ? [198, 40, 40, 170] : n === 2 ? [239, 108, 0, 160] : n <= 4 ? [251, 192, 45, 150] : n <= 8 ? [124, 179, 66, 140] : [27, 94, 32, 140]);
  for (let y = 0; y < c.h; y++) for (let x = 0; x < c.w; x++) {
    const col = ramp(c.count[y * c.w + x]);
    img.data.set(col, ((c.h - 1 - y) * c.w + x) * 4); // grid rows go north; canvas rows go south
  }
  ctx.putImageData(img, 0, 0);
  const sw = fr.toGeodetic(c.x0, c.y0, 0), ne = fr.toGeodetic(c.x0 + c.w * c.cell, c.y0 + c.h * c.cell, 0);
  L.imageOverlay(cv.toDataURL(), [[sw[0], sw[1]], [ne[0], ne[1]]], { opacity: 0.8, className: 'pixelated-overlay', interactive: false }).addTo(layers.cover);
}
const layerToggle = (id, g) => $(id).addEventListener('change', (e) => { if (e.target.checked) g.addTo(procLayers); else procLayers.removeLayer(g); });
layerToggle('lyrFoot', layers.foot); layerToggle('lyrCams', layers.cams); layerToggle('lyrPath', layers.path); layerToggle('lyrCover', layers.cover);
$('lyrOrtho').addEventListener('change', (e) => { if (!orthoLayer) return; if (e.target.checked) orthoLayer.addTo(procLayers); else procLayers.removeLayer(orthoLayer); });
$('optPixel').addEventListener('change', (e) => { $('map').classList.toggle('pixelated', e.target.checked); orthoLayer?.setPixelated(e.target.checked); });
$('orthoOpacity').addEventListener('input', (e) => orthoLayer?.setOpacity(+e.target.value));

// ---------------- presets & building ----------------
function setPreset(p) {
  preset = p;
  localStorage.setItem('om.preset', p);
  document.querySelectorAll('#presetSeg button').forEach((b) => { const active = b.dataset.p === p; b.classList.toggle('on', active); b.setAttribute('aria-pressed', String(active)); });
  $('presetNote').textContent = PRESETS[p].note + estimateText();
  fillZoomOptions();
}
document.querySelectorAll('#presetSeg button').forEach((b) => b.addEventListener('click', () => setPreset(b.dataset.p)));

function estimateText() {
  if (!project.ds?.ok) return '';
  try {
    const { z, pixel } = project.zoomFor(preset);
    const a = project.analysis?.summary.area || 0;
    const mp = a / (pixel * pixel) / 1e6;
    return ` Map pixel ≈ ${fmt(pixel * 100, 1)} cm (zoom ${z})${a ? `, ≈ ${fmt(mp, mp < 10 ? 1 : 0)} megapixels` : ''}.`;
  } catch { return ''; }
}
function fillZoomOptions() {
  const sel = $('zoomSel');
  if (!project.ds?.ok) return;
  const prev = sel.value;
  const { z } = project.zoomFor(preset);
  const lat = project.ds.frame.lat0;
  sel.innerHTML = '<option value="">Automatic (from quality)</option>' +
    [z - 3, z - 2, z - 1, z, z + 1].filter((q) => q >= 12 && q <= 24).map((q) => `<option value="${q}">${fmt(mercPixelSize(q, lat) * 100, 1)} cm/px (zoom ${q})</option>`).join('');
  if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
  $('presetNote').textContent = PRESETS[preset].note + estimateText();
}

$('btnBuild').addEventListener('click', build);
$('btnCancel').addEventListener('click', () => { project.cancel(); addLog('Cancelled.', 'warn'); setBusy(false); });

// ---- map edge and gap options (kept between visits) ----
const MAPOPTS = 'om.mapopts';
function mapOpts() { return { edges: $('optEdges').value, gaps: $('optGaps').value, gapColor: $('optGapColor').value }; }
function mapOptsChanged() {
  const o = mapOpts();
  $('gapColorRow').hidden = o.gaps !== 'color';
  $('edgeNote').textContent = o.edges === 'trim'
    ? 'Trimming removes the outer ring that only one or two photos see at a steep angle, where features can double up or bend. Open water at the edge has no tie points and is trimmed too.'
    : 'Everything the photos see is kept. The outer ring is seen by one oblique photo edge with no 3D information, so features there can double up, smear or bend.';
  localStorage.setItem(MAPOPTS, JSON.stringify(o));
}
try { const o = JSON.parse(localStorage.getItem(MAPOPTS) || '{}'); if (o.edges) $('optEdges').value = o.edges; if (o.gaps) $('optGaps').value = o.gaps; if (o.gapColor) $('optGapColor').value = o.gapColor; } catch {}
for (const id of ['optEdges', 'optGaps', 'optGapColor']) $(id).addEventListener('input', mapOptsChanged);
mapOptsChanged();

async function build() {
  if (busy || !project.ds?.ok) return;
  setBusy(true, 'Building map…');
  const t0 = performance.now();
  try {
    const P = PRESETS[preset];
    const needPrep = enabledImages(project.ds).some((im) => project.prep.get(im.id)?.matchSize !== P.matchSize);
    if (needPrep || !project.analysis) { await project.preparePhotos(preset); renderQuality(); }
    const key = preset + ':' + enabledImages(project.ds).map((im) => im.id).join(',');
    if (!project.recon || project.alignKey !== key || $('optRealign').checked) {
      await project.align(preset);
      project.alignKey = key;
      drawPhotoLayers();
    }
    const zOverride = $('zoomSel').value ? +$('zoomSel').value : undefined;
    project.renderOpts = mapOpts();
    showOrtho(project.zoomFor(preset, zOverride).z, true);
    await project.render(preset, zOverride);
    showOrtho(project.map.z, false);
    showResult();
    if (workspace.dataset.view !== 'map') goToStep('cardResult');
    addLog(`Done in ${fmt((performance.now() - t0) / 1000)} s.`, 'ok');
    toast('Map ready. Zoom in to check the detail.');
  } catch (e) { report(e); } finally { setBusy(false); }
}

function showOrtho(z, during) {
  if (orthoLayer) procLayers.removeLayer(orthoLayer);
  const minZ = during ? z - 2 : project.map.minZ;
  const b = project.mapBounds && project.map ? project.mapBounds() : null;
  orthoLayer = storeLayer(L, project.store, { className: 'ortho-layer', nativeZoom: z, pixelated: $('optPixel').checked, minNativeZoom: minZ, maxZoom: 25, minZoom: 0, bounds: b ? L.latLngBounds(b).pad(0.05) : undefined, opacity: +$('orthoOpacity').value, zIndex: 5 });
  if ($('lyrOrtho').checked) orthoLayer.addTo(procLayers);
  if (!during && b) map.fitBounds(b);
}

function showResult() {
  const r = project.recon, m = project.map;
  $('resultStats').innerHTML =
    stat('aligned photos', `${r.aligned}/${enabledImages(project.ds).length}`, r.unconnected ? 'warn' : 'good') +
    stat('alignment error', `${fmt(r.rms, 2)} px`, r.rms < 1.5 ? 'good' : r.rms < 3 ? 'warn' : 'bad') +
    stat('GPS correction', `${fmt(r.gpsResidualMedian, 1)} m`) +
    stat('map pixel', `${fmt(m.pixel * 100, 2)} cm`) +
    stat('tiles', fmt(project.store.count)) +
    stat('size', `${fmt(project.store.bytes / 1048576, 1)} MB`);
  $('cardResult').hidden = false;
}

function report(e) {
  if (e?.cancelled) return;
  console.error(e);
  addLog(`Error: ${e.message || e}`, 'bad');
  toast(`Something went wrong: ${e.message || e}`, 8000);
}

// ---------------- exports ----------------
document.querySelectorAll('[data-export]').forEach((btn) => btn.addEventListener('click', async () => {
  if (busy) return;
  const kind = btn.dataset.export;
  if (kind !== 'report' && kind !== 'cameras' && !project.map) { toast('Build the map first.'); return; }
  if (kind === 'report' && !project.analysis) { toast('Check the photos first.'); return; }
  const st = $('exportStatus');
  setBusy(true, 'Preparing download…');
  st.textContent = 'Preparing download…';
  try {
    let msg = '';
    if (kind === 'geotiff') { const size = await X.exportGeoTIFF(project, (f) => { st.textContent = `Writing GeoTIFF… ${Math.round(f * 100)}%`; }); msg = `GeoTIFF ${fmt(size / 1048576, 1)} MB (EPSG:3857 with overviews).`; }
    if (kind === 'png') { const r = await X.exportPNG(project); msg = `PNG ${r.w}×${r.h} px (zoom ${r.z}) with world file.`; }
    if (kind === 'kmz') { const r = await X.exportKMZ(project); msg = `KMZ ${fmt(r.size / 1048576, 1)} MB (zoom ${r.z}).`; }
    if (kind === 'dsm') { const r = await X.exportDSM(project); msg = `Elevation model ${fmt(r.res, 2)} m grid, UTM zone ${r.zone}; heights relative to take-off.`; }
    if (kind === 'tiles') { const r = await X.exportTiles(project); msg = `${fmt(r.count)} tiles, ${fmt(r.size / 1048576, 1)} MB.`; }
    if (kind === 'cameras') X.exportCameras(project);
    if (kind === 'report') await X.exportReport(project);
    st.textContent = msg || 'Downloaded.';
  } catch (e) { report(e); st.textContent = ''; } finally { setBusy(false); }
}));

// ---------------- tabs & layout ----------------
let planner = null;
function setTab(tab) {
  document.querySelectorAll('.tabs button').forEach((b) => { const on = b.dataset.tab === tab; b.classList.toggle('on', on); b.setAttribute('aria-selected', on); });
  $('process').hidden = tab !== 'process';
  $('plan').hidden = tab !== 'plan';
  if (tab === 'plan') {
    if (workspace.dataset.view === 'tools') setView('split');
    map.removeLayer(procLayers);
    if (!planner) planner = initPlanner(map, L, { toast });
    planner.show();
  } else {
    planner?.hide();
    procLayers.addTo(map);
  }
  localStorage.setItem('om.tab', tab);
  syncSteps();
  $('side').scrollTop = 0;
  syncDrawing();
}
document.querySelectorAll('.tabs button').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.tab)));
const workspace = document.querySelector('main');
const side = $('side');
const mapElement = $('map');
const narrow = () => matchMedia('(max-width: 800px)').matches;
function resizeMap() {
  if (mapElement.clientWidth && mapElement.clientHeight) map.invalidateSize({ debounceMoveend: true });
}
function setView(view) {
  if (!['tools','split','map'].includes(view)) return;
  workspace.dataset.view = view;
  document.querySelectorAll('.view-switch button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === view)));
  resizeMap();
  requestAnimationFrame(resizeMap);
}
document.querySelectorAll('.view-switch button').forEach(b => b.addEventListener('click', () => setView(b.dataset.view)));
if ('ResizeObserver' in window) new ResizeObserver(resizeMap).observe(mapElement);
window.addEventListener('resize', resizeMap);
function syncSteps() {
  const pane = $('process').hidden ? $('plan') : $('process');
  const buttons = [...pane.querySelectorAll('[data-step]')];
  const visible = buttons.filter(b => { b.disabled = $(b.dataset.step).hidden; return !b.disabled; });
  const edge = side.getBoundingClientRect().top + 115;
  let active = visible[0];
  for (const b of visible) if ($(b.dataset.step).getBoundingClientRect().top <= edge) active = b;
  for (const b of buttons) {
    if (b === active) b.setAttribute('aria-current','step');
    else b.removeAttribute('aria-current');
  }
}
function goToStep(id) {
  const target = $(id);
  if (!target || target.hidden || target.closest('.tabpane').hidden) return;
  if (workspace.dataset.view === 'map') setView('split');
  target.scrollIntoView({ block:'start', behavior:'auto' });
  syncSteps();
}
document.querySelectorAll('[data-step]').forEach(b => b.addEventListener('click', () => goToStep(b.dataset.step)));
side.addEventListener('scroll', syncSteps, { passive:true });
const stepObserver = new MutationObserver(syncSteps);
for (const id of ['cardInput','cardQuality','cardBuild','cardResult']) stepObserver.observe($(id), { attributes:true, attributeFilter:['hidden'] });
function syncDrawing() {
  const active = !$('plan').hidden && $('mDraw').getAttribute('aria-pressed') === 'true';
  $('drawTools').hidden = !active;
}
$('mDraw').addEventListener('click', () => {
  queueMicrotask(() => {
    syncDrawing();
    if (!$('drawTools').hidden && (narrow() || workspace.dataset.view === 'tools')) setView(narrow() ? 'map' : 'split');
  });
});
$('mLocate').addEventListener('click', () => {
  if (workspace.dataset.view === 'tools') setView('split');
}, true);
$('mImport').addEventListener('change', () => {
  if ($('mImport').files.length && workspace.dataset.view === 'tools') setView('split');
}, true);
$('finishDrawing').addEventListener('click', () => {
  $('mDraw').click();
  if (workspace.dataset.view === 'map') setView('split');
});
new MutationObserver(syncDrawing).observe($('plan'), { attributes:true, attributeFilter:['hidden'] });


setPreset(preset);
setTab(localStorage.getItem('om.tab') === 'plan' ? 'plan' : 'process');

if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost')) {
  navigator.serviceWorker.register('sw.js').catch(() => {});
}

// test hook for automated end-to-end runs
window.__om = { get project() { return project; }, build, setPreset, addFiles, map };
