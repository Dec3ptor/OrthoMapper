// OrthoMapper page controller: inputs, quality report, processing, map layers, exports, tabs.
import { Project, PRESETS } from './pipeline.js';
import { storeLayer } from './tiles.js';
import { LocalFrame, mercPixelSize } from './geo.js';
import { timeOrder, enabledImages, inUse } from './dataset.js';
import * as X from './exports.js';
import { initPlanner } from './mission/ui.js';
import { gcpCrsChoices, parseGcpFile } from './gcp.js';
import { conversionNote } from './brief.js';
import { initTools } from './tools.js';
import { initPlanDialog } from './plandialog.js';
import { initAreaDraw } from './areadraw.js';
import { geojsonArea } from './aoi.js';
import { readAreaFile } from './mission/wpml.js';
import { initViewer3d } from './viewer3d.js';
import { dropModel, resolveMethod, fullCloud, stayAwake, splatKeyName, splatModel, splatMade, splatKey as splatKeyOf } from './model3d.js';
import { scanOf, readStrayScan } from './scanio.js';
import { projectKey, recoveryInfo, readRecovery, clearRecovery } from './splatRecovery.js';
import { writeSplatPLY } from './splat.js';
import { saveProject, loadProject } from './projectfile.js';
import { galleryURL, shareDialog } from './gallery.js';
import { canRemember, recentProjects, rememberProject, forgetProject, fileOf } from './recent.js';

const L = window.L;
const $ = (id) => document.getElementById(id);
const fmt = (n, d = 0) => (n == null || !isFinite(n) ? '–' : Number(n).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

// ---------------- map ----------------
const map = L.map('map', { zoomControl: true, minZoom: 0, maxZoom: 25, zoomSnap: 0.25, zoomDelta: 0.5, wheelPxPerZoomLevel: 90 }).setView([30, 0], 2);
const esri = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
  maxZoom: 25, maxNativeZoom: 19, attribution: 'Imagery © Esri, Maxar, Earthstar Geographics',
});
const osm = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 25, maxNativeZoom: 19, attribution: '© OpenStreetMap contributors' });
esri.addTo(map);
L.control.layers({ 'Satellite (Esri)': esri, 'Streets (OpenStreetMap)': osm, 'No background': L.layerGroup() }, {}, { position: 'topright' }).addTo(map);
L.control.scale({ imperial: false, maxWidth: 160 }).addTo(map);

// ---------------- state ----------------
const logLines = [];
const CRUMB = 'om.buildRunning', LOWMEM = 'om.lowMem', PROC = 'om.processing', PHOTOCAP = 'om.photoCap'; // see crumbCheck
// shown in each build's log and in the report after a crash, to tell which version of the app ran
const APP_VERSION = '2026-12-21-super';
let project = newProject();
let viewer3d = null; // the 3D view (set up further down)
let preset = localStorage.getItem('om.preset') || 'high';
if (!PRESETS[preset]) preset = 'high';
let busy = false;
let orthoLayer = null;
const procLayers = L.layerGroup().addTo(map);
const layers = { foot: L.layerGroup(), cams: L.layerGroup(), path: L.layerGroup(), cover: L.layerGroup() };
layers.cams.addTo(procLayers);

function newProject() {
  const p = new Project({ log: addLog, progress: onProgress, event: onEvent });
  p.logLines = logLines;
  if (localStorage.getItem(LOWMEM) === '1') p.setLowMemory(true);
  p.processing = localStorage.getItem(PROC) || 'auto';
  p.photoCap = +(localStorage.getItem(PHOTOCAP) || 0) || 0;
  p.splatShorten = false;
  $('workerCount').textContent = p.poolSize;
  return p;
}

// ---------------- when the browser ends the page during a build ----------------
// A phone's browser reloads a page that takes more memory than it allows, and the page hears
// nothing. So while a build runs, what it is doing is noted in localStorage; leaving the page
// normally clears the note. A note found when the page opens means the browser ended it: the app
// says where, and the next build runs in low-memory mode (see Project.setLowMemory).
let crumb = null;
function crumbSave() { try { if (crumb) localStorage.setItem(CRUMB, JSON.stringify(crumb)); } catch { /* full or private */ } }
function crumbStart(what) {
  crumb = { what, preset, photos: enabledImages(project.ds).length, lowMem: !!project.lowMem, version: APP_VERSION, stage: '', log: [], trace: [], t0: performance.now() };
  crumbSave();
}
function crumbEnd(ok) {
  crumb = null;
  try { localStorage.removeItem(CRUMB); if (ok) localStorage.removeItem(LOWMEM); } catch { /* ignore */ }
}
window.addEventListener('pagehide', () => crumbEnd(false));
function crumbCheck() {
  let c = null;
  try { c = JSON.parse(localStorage.getItem(CRUMB) || 'null'); localStorage.removeItem(CRUMB); } catch { /* ignore */ }
  if (!c) return;
  const stage = STAGES[c.stage] || c.stage || 'getting ready', last = c.log[c.log.length - 1];
  addLog(`The last ${c.what} (${PRESETS[c.preset]?.label || c.preset}, ${c.photos} photos${c.lowMem ? ', low-memory mode' : ''}, app version ${c.version || 'before 2026-12-09c'}) stopped while ${stage.toLowerCase()}${last ? ` (last step: “${last}”)` : ''}. The browser reloaded the page, which on a phone means it ran out of memory.`, 'warn');
  if (c.trace?.length) addLog(`Its last steps (time since the start): ${c.trace.join(' · ')}`, 'warn');
  try { localStorage.setItem(LOWMEM, '1'); } catch { /* ignore */ }
  project.setLowMemory(true);
  addLog('Low-memory mode is on until a build finishes: one step at a time, slower, the same map. Load the photos again to start.', 'warn');
  toast('The last build ran out of memory. Low-memory mode is on: load the photos again.', 10000);
}

// ---------------- log / progress / toast ----------------
function addLog(msg, level = 'info') {
  logLines.push(msg);
  if (crumb) { crumb.log.push(String(msg).slice(0, 200)); if (crumb.log.length > 5) crumb.log.shift(); crumbSave(); }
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
const STAGES = { metadata: 'Reading photos', prep: 'Checking photos', match: 'Matching overlapping photos', adjust: 'Aligning photos', seams: 'Placing seams between photos', dense: 'Making the dense surface', render: 'Drawing the map', pyramid: 'Building zoom levels' };
const UNITS = { metadata: 'photos', prep: 'photos', match: 'photo pairs', render: 'map blocks' };

// ---------------- progress: in the panel and over the map ----------------
const hud = document.createElement('div');
hud.className = 'map-hud';
hud.hidden = true;
hud.innerHTML = '<img class="hud-thumb" alt="" hidden><div class="hud-text"><b class="hud-stage"></b><span class="hud-detail"></span></div><span class="hud-pct"></span><button class="hud-cancel" type="button">Cancel</button><div class="hud-bar"><i></i></div>';
$('map').appendChild(hud);
window.L.DomEvent.disableClickPropagation(hud);
hud.querySelector('.hud-cancel').addEventListener('click', () => { if (wait) endWait('dismissed'); else $('btnCancel').click(); });
let prog = null, progFrame = 0, stageName = null, stageT0 = 0;
function onProgress(p) {
  if (crumb && p.stage && p.stage !== crumb.stage) { crumb.stage = p.stage; crumbSave(); }
  if (p.stage !== stageName) { stageName = p.stage; stageT0 = performance.now(); prog = { ...p }; }
  else prog = { ...prog, ...p };
  if (!progFrame) progFrame = requestAnimationFrame(paintProgress);
}
function fmtDuration(s) {
  if (s < 50) return `${Math.max(5, Math.round(s / 5) * 5)} s`;
  if (s < 3600) return `${Math.round(s / 60)} min`;
  return `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`;
}
function paintProgress() {
  progFrame = 0;
  if (!prog || !busy) return;
  const { stage, f, done, total, id } = prog;
  const pct = f != null ? `${Math.round(f * 100)}%` : '';
  const el = (performance.now() - stageT0) / 1000;
  const left = f > 0.03 && f < 1 && el > 4 ? ` · about ${fmtDuration((el * (1 - f)) / f)} left` : '';
  const detail = (done != null ? `${fmt(done)} of ${fmt(total)} ${UNITS[stage] || ''}` : '') + left;
  $('workProgress').hidden = false;
  $('prog').hidden = false;
  $('progLabel').textContent = STAGES[stage] || stage;
  $('progPct').textContent = pct;
  $('progFill').style.width = `${Math.round((f || 0) * 100)}%`;
  hud.hidden = false;
  hud.classList.remove('wait'); hud.querySelector('.hud-cancel').textContent = 'Cancel';
  hud.querySelector('.hud-stage').textContent = STAGES[stage] || stage;
  hud.querySelector('.hud-detail').textContent = detail.replace(/^ · /, '');
  hud.querySelector('.hud-pct').textContent = pct;
  hud.querySelector('.hud-bar i').style.width = `${Math.round((f || 0) * 100)}%`;
  const th = hud.querySelector('.hud-thumb'), url = id != null ? project.prep.get(id)?.thumbURL : null;
  th.hidden = !url;
  if (url && th.getAttribute('src') !== url) th.src = url;
}
function hideProgress() {
  prog = null; stageName = null;
  hud.hidden = true;
  $('workProgress').hidden = true;
  $('prog').hidden = true;
}

// ---------------- waiting for the browser to hand the files over ----------------
// After a folder is chosen the browser lists every file in it (on phones it may copy them from cloud
// storage first) and only then tells the page, which hears nothing until it is done: minutes for a
// big folder. So the wait is shown from the moment the picker opens, with the time it has taken.
let wait = null; // { kind: 'folder'|'files'|'drop', phase: 'picker'|'reading', t0, found, timer }
function startWait(kind, phase = 'picker') {
  if (wait) clearInterval(wait.timer);
  wait = { kind, phase, t0: performance.now(), found: 0, timer: setInterval(paintWait, 1000) };
  paintWait();
}
function waitReading() {
  if (!wait || wait.phase === 'reading') return;
  wait.phase = 'reading'; wait.t0 = performance.now();
  clearInterval(wait.timer); wait.timer = setInterval(paintWait, 1000);
  addLog(`Waiting for the browser to hand over the ${wait.kind === 'folder' ? 'folder' : 'files'}…`);
  paintWait();
}
function endWait(outcome, n = 0) {
  if (!wait) return;
  const s = (performance.now() - wait.t0) / 1000, kind = wait.kind;
  clearInterval(wait.timer);
  wait = null;
  hud.classList.remove('wait'); hud.querySelector('.hud-bar').classList.remove('indet'); $('prog').querySelector('.progbar').classList.remove('indet');
  if (!busy) hideProgress();
  if (outcome === 'got') { if (s >= 3 || kind === 'drop') addLog(`Got ${fmt(n)} file(s) from the browser in ${fmtElapsed(s)}.`); }
  else if (outcome === 'cancel') addLog('No files chosen.');
}
function fmtElapsed(s) { return s < 60 ? `${Math.floor(s)} s` : `${Math.floor(s / 60)} min ${String(Math.floor(s % 60)).padStart(2, '0')} s`; }
function paintWait() {
  if (!wait || busy) return;
  const el = (performance.now() - wait.t0) / 1000;
  const time = el >= 1 ? fmtElapsed(el) : '';
  const what = wait.kind === 'folder' ? 'folder' : 'files';
  let stage, detail;
  if (wait.phase === 'picker') {
    stage = `Waiting for you to choose the ${what}`;
    detail = 'The browser then reads them all before the app sees any; big folders take a few minutes.';
  } else if (wait.kind === 'drop') {
    stage = 'Reading the dropped folder';
    detail = wait.found ? `${fmt(wait.found)} files found so far` : 'Listing the files…';
  } else {
    stage = `The browser is reading the ${what}`;
    detail = wait.kind === 'folder'
      ? 'Big folders take a few minutes. If it asks to “upload”, that only lets this page read them: nothing leaves this device.'
      : 'Many files take a few minutes. Nothing leaves this device.';
  }
  hud.hidden = false; hud.classList.add('wait');
  hud.querySelector('.hud-thumb').hidden = true;
  hud.querySelector('.hud-stage').textContent = stage;
  hud.querySelector('.hud-detail').textContent = detail;
  hud.querySelector('.hud-pct').textContent = wait.phase === 'picker' ? '' : time;
  hud.querySelector('.hud-cancel').textContent = 'Hide';
  hud.querySelector('.hud-bar').classList.toggle('indet', wait.phase !== 'picker');
  hud.querySelector('.hud-bar i').style.width = '';
  $('workProgress').hidden = false;
  $('prog').hidden = false;
  $('progLabel').textContent = stage;
  $('progPct').textContent = wait.phase === 'picker' ? '' : time;
  $('progFill').style.width = '';
  $('prog').querySelector('.progbar').classList.toggle('indet', wait.phase !== 'picker');
}
// the picker is closed once the page has the focus again (desktop) or is shown again (phones)
window.addEventListener('focus', () => { if (wait?.phase === 'picker') setTimeout(waitReading, 300); });
document.addEventListener('visibilitychange', () => { if (!document.hidden && wait?.phase === 'picker') setTimeout(waitReading, 300); });

// ---------------- the work, drawn live on the map ----------------
// photos as they are read, photos as they are checked, links between photos as they are matched,
// cameras moving into place while they are aligned, the 3D tie points, and the map blocks being drawn
const liveRenderer = L.canvas({ padding: 0.3 });
const live = { dots: L.layerGroup(), links: L.layerGroup(), blocks: L.layerGroup() };
let liveBounds = null, blockRects = [], pointsLayer = null, pointsShownByBuild = false;
let areaDraw = null, areaPreview = null; // the area to map (see the end of this file)
function onEvent(type, d) {
  if (type === 'trace') {
    // steps inside a stage, kept only for the report after a crash
    if (crumb) { (crumb.trace ||= []).push(`${((performance.now() - crumb.t0) / 1000).toFixed(1)} s ${d.text}`); if (crumb.trace.length > 12) crumb.trace.shift(); crumbSave(); }
    return;
  }
  if (type === 'photoRead') {
    const ll = L.latLng(d.lat, d.lon);
    L.circleMarker(ll, { renderer: liveRenderer, radius: 3.5, color: '#fff', weight: 1, fillColor: '#0b7a75', fillOpacity: 0.9, interactive: false }).addTo(live.dots);
    if (!live.dots._map) live.dots.addTo(procLayers);
    const n = live.dots.getLayers().length;
    liveBounds = liveBounds ? liveBounds.extend(ll) : L.latLngBounds(ll, ll);
    if (n === 1) map.setView(ll, Math.max(map.getZoom(), 16));
    else if (n % 15 === 0 && !map.getBounds().pad(-0.1).contains(liveBounds)) map.fitBounds(liveBounds.pad(0.3), { maxZoom: 19, animate: false });
  } else if (type === 'prepStart') {
    for (const id of d.ids) camMarkers.get(id)?.setStyle({ fillOpacity: 0.15 });
  } else if (type === 'prepDone') {
    camMarkers.get(d.id)?.setStyle({ fillOpacity: 1 });
  } else if (type === 'pairs') {
    live.links.clearLayers();
    live.links.addTo(procLayers);
  } else if (type === 'pairDone') {
    const a = camMarkers.get(d.i), b = camMarkers.get(d.j);
    if (!a || !b || !d.n) return;
    L.polyline([a.getLatLng(), b.getLatLng()], { renderer: liveRenderer, color: '#00e5ff', weight: 0.7 + Math.min(2.3, d.n / 250), opacity: 0.8, interactive: false }).addTo(live.links);
  } else if (type === 'cams') {
    // the links no longer meet the moving cameras
    live.links.clearLayers();
    const fr = frame(), c = d.cams;
    for (let k = 0; k < c.length; k += 3) {
      const g = fr.toGeodetic(c[k + 1], c[k + 2], 0);
      camMarkers.get(c[k])?.setLatLng([g[0], g[1]]);
    }
  } else if (type === 'aligned') {
    if (pointsLayer) procLayers.removeLayer(pointsLayer);
    pointsLayer = d.points?.n ? makePointLayer(d.points, frame()) : null;
    if (pointsLayer && !$('lyrPoints').checked) { pointsLayer.addTo(procLayers); pointsShownByBuild = true; }
    else if (pointsLayer) pointsLayer.addTo(procLayers);
    onEvent('trace', { text: `tie points drawn: ${(pointsLayer?.n ?? 0).toLocaleString()}` });
  } else if (type === 'blocks') {
    live.blocks.clearLayers();
    live.blocks.addTo(procLayers);
    blockRects = d.blocks.map(([bx, by]) => L.rectangle(
      [map.unproject([bx * d.size, (by + 1) * d.size], d.z), map.unproject([(bx + 1) * d.size, by * d.size], d.z)],
      { renderer: liveRenderer, color: '#ffffff', weight: 1, dashArray: '3 4', opacity: 0.7, fill: false, interactive: false },
    ).addTo(live.blocks));
  } else if (type === 'block') {
    const r = blockRects[d.k];
    if (!r) return;
    if (d.state === 'start') r.setStyle({ color: '#ffd600', weight: 2.5, dashArray: null, opacity: 1 });
    else { r.done = true; styleDoneBlocks([r]); }
  }
}
/** A drawn block: shown by its tiles when the map is close enough for them (see showOrtho), else filled. */
function styleDoneBlocks(rects = blockRects) {
  const near = !!orthoLayer?._map && Math.round(map.getZoom()) >= (orthoLayer.options.minZoom ?? 0);
  for (const r of rects) if (r.done) r.setStyle(near ? { opacity: 0, fill: false } : { color: '#1a8f3c', weight: 1, dashArray: null, opacity: 0.9, fill: true, fillColor: '#1a8f3c', fillOpacity: 0.35 });
}
map.on('zoomend', () => { if (blockRects.length) styleDoneBlocks(); });
/** Clear what was drawn while working (called when the work ends). */
function endLive() {
  live.dots.clearLayers(); live.links.clearLayers(); live.blocks.clearLayers();
  for (const g of Object.values(live)) procLayers.removeLayer(g);
  blockRects = []; liveBounds = null;
  if (pointsLayer && pointsShownByBuild && !$('lyrPoints').checked) procLayers.removeLayer(pointsLayer);
  pointsShownByBuild = false;
}

/** The sparse 3D points as dots coloured by height (at most ~120k drawn). */
function makePointLayer(pts, fr) {
  const step = Math.max(1, Math.ceil(pts.n / 120000)), m = Math.ceil(pts.n / step);
  const wx = new Float32Array(m), wy = new Float32Array(m), z = new Float32Array(m);
  for (let i = 0, k = 0; i < pts.n; i += step, k++) {
    const g = fr.toGeodetic(pts.xyz[3 * i], pts.xyz[3 * i + 1], pts.xyz[3 * i + 2]);
    const p = map.project([g[0], g[1]], 0);
    wx[k] = p.x; wy[k] = p.y; z[k] = pts.xyz[3 * i + 2];
  }
  const sorted = Float32Array.from(z).sort();
  const z0 = sorted[Math.floor(m * 0.02)], z1 = sorted[Math.floor(m * 0.98)] + 1e-3;
  // blue (low) → green → yellow → red (high)
  const ramp = ['#2c7bb6', '#00a6ca', '#00ccbc', '#90eb9d', '#ffff8c', '#f9d057', '#f29e2e', '#e76818', '#d7191c'];
  const bin = new Uint8Array(m);
  for (let k = 0; k < m; k++) bin[k] = Math.max(0, Math.min(ramp.length - 1, Math.floor(((z[k] - z0) / (z1 - z0)) * ramp.length)));
  const Layer = L.Layer.extend({
    onAdd(mp) {
      this._c = L.DomUtil.create('canvas', 'leaflet-zoom-hide point-layer');
      mp.getPanes().overlayPane.appendChild(this._c);
      mp.on('moveend zoomend resize', this._draw, this);
      this._draw();
    },
    onRemove(mp) { this._c.remove(); mp.off('moveend zoomend resize', this._draw, this); },
    _draw() {
      const mp = this._map, size = mp.getSize(), c = this._c, dpr = Math.min(2, window.devicePixelRatio || 1);
      const tl = mp.containerPointToLayerPoint([0, 0]);
      L.DomUtil.setPosition(c, tl);
      c.width = size.x * dpr; c.height = size.y * dpr; c.style.width = size.x + 'px'; c.style.height = size.y + 'px';
      const ctx = c.getContext('2d');
      ctx.scale(dpr, dpr);
      const sc = 2 ** mp.getZoom(), o = mp.getPixelOrigin(), ox = o.x + tl.x, oy = o.y + tl.y;
      const r = Math.max(1.2, Math.min(3, sc / 2 ** 18 * 1.5));
      for (let b = 0; b < ramp.length; b++) {
        ctx.fillStyle = ramp[b];
        for (let k = 0; k < m; k++) {
          if (bin[k] !== b) continue;
          const x = wx[k] * sc - ox, y = wy[k] * sc - oy;
          if (x < -2 || y < -2 || x > size.x + 2 || y > size.y + 2) continue;
          ctx.fillRect(x - r / 2, y - r / 2, r, r);
        }
      }
    },
  });
  const layer = new Layer({ pane: 'overlayPane' });
  layer.n = m;
  return layer;
}
function setBusy(b, label = 'Working…') {
  busy = b;
  $('btnBuild').disabled = b; $('btnAnalyse').disabled = b; $('btnClear').disabled = b; $('btnGcpAi').disabled = b;
  $('btnCancel').hidden = !b;
  $('workProgress').hidden = !b;
  $('prog').hidden = !b;
  if (b) { $('progLabel').textContent = label; $('progPct').textContent = ''; $('progFill').style.width = '0%'; }
  if (!b) { hideProgress(); endLive(); }
  document.querySelectorAll('[data-export]').forEach((el) => { el.disabled = b; });
  if ($('btnPlan')) $('btnPlan').disabled = b;
  if ($('btn3d')) $('btn3d').disabled = b;
  document.querySelectorAll('[data-save-project]').forEach((el) => { el.disabled = b; });
  for (const id of ['pickProject', 'pickSplats']) if ($(id)) { $(id).disabled = b; $(id).closest('label')?.classList.toggle('disabled', b); }
  for (const id of ['btnArea', 'btnAreaClear', 'pickArea']) $(id).disabled = b;
  $('pickArea').closest('label').classList.toggle('disabled', b);
  if (b) areaDraw?.close();
  updatePickButtons();
}
window.addEventListener('beforeunload', (e) => { if (busy) { e.preventDefault(); e.returnValue = ''; } });

// ---------------- inputs ----------------
for (const [id, kind] of [['pickDir', 'folder'], ['pickFiles', 'files']]) {
  const input = $(id);
  input.addEventListener('click', () => { if (!busy) startWait(kind); });
  input.addEventListener('cancel', () => endWait('cancel'));
  input.addEventListener('change', (e) => {
    const files = [...e.target.files];
    e.target.value = '';
    endWait('got', files.length);
    if (!files.length) { toast(kind === 'folder' ? 'That folder has no files in it.' : 'No files came through.'); return; }
    addFiles(files);
  });
}
const drop = $('drop');
['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove('over')));
document.addEventListener('dragover', (e) => e.preventDefault());
document.addEventListener('drop', async (e) => {
  e.preventDefault();
  drop.classList.remove('over');
  if (busy) { toast('Wait for the current step to finish, or cancel it.'); return; }
  const items = [...(e.dataTransfer.items || [])];
  const files = [];
  const entries = items.map((it) => it.webkitGetAsEntry && it.webkitGetAsEntry()).filter(Boolean);
  if (entries.some((en) => en.isDirectory)) {
    startWait('drop', 'reading');
    try { await Promise.all(entries.map((en) => walkEntry(en, files))); } finally { endWait('got', files.length); }
  } else if (entries.length) await Promise.all(entries.map((en) => walkEntry(en, files)));
  else files.push(...e.dataTransfer.files);
  addFiles(files);
});
async function walkEntry(entry, out) {
  if (entry.isFile) {
    await new Promise((res) => entry.file((f) => { f.relPath = entry.fullPath.replace(/^\//, ''); out.push(f); if (wait) wait.found = out.length; res(); }, () => res()));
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
  if (!files.length) return;
  if (busy) { toast('Wait for the current step to finish, or cancel it.'); return; }
  const pf = files.find(isProjectFile);
  if (pf) { openProjectFile(pf); return; }
  // (a splat file: on its own, or the only one among other files)
  const sfs = files.filter(isSplatFile);
  if (sfs.length && !files.some((f) => /\.jpe?g$/i.test(f.name))) { openSplatFile(sfs[0]); return; }
  // (a phone scan: Stray Scanner's folder, or a zip of it)
  const sc = await scanOf(files).catch(() => null);
  if (sc) { openScan(sc); return; }
  if (project.scan || project.splatFile) startOver();
  if (project.opened && project.ds) { photosBack(files); return; }
  if (project.stage !== 'empty' && project.stage !== 'files' && project.stage !== 'metadata') resetResults();
  const r = project.addFiles(files);
  if (!r.photos && !r.logs) { toast('No JPEG photos or flight logs found there.'); return; }
  addLog(`Added ${r.photos} photo(s) and ${r.logs} log file(s)${r.skipped ? `, skipped ${r.skipped} other file(s)` : ''}.`);
  setBusy(true, 'Reading photo details…');
  try {
    await project.readMetadata();
    showInputSummary();
    photoNote();
    drawPhotoLayers();
    fitToPhotos();
    $('inputActions').hidden = false;
    $('cardBuild').hidden = !project.ds.ok;
    $('areaBox').hidden = !project.ds.ok;
    showAreaInfo();
    areaDraw.redraw();
    fillZoomOptions();
    showGcpCard();
    if (project.gcps.length) $('cardGcp').open = true;
  } catch (e) { report(e); } finally { setBusy(false); }
}

function resetResults() {
  for (const p of project.prep.values()) if (p.thumbURL) URL.revokeObjectURL(p.thumbURL);
  project.prep.clear();
  setPicking(false);
  closeGcp();
  if (pointsLayer) { procLayers.removeLayer(pointsLayer); pointsLayer = null; }
  viewer3d?.close(); viewer3d?.forget(); dropModel(project);
  project.analysis = null; project.recon = null; project.map = null; project.store.clear();
  project.seams = null; project.seamEdits = []; project.seamUndo = [];
  project.stage = 'files';
  $('cardQuality').hidden = true; $('cardResult').hidden = true;
  tools.refresh();
}

function showInputSummary() {
  const ds = project.ds;
  const n = project.opened ? ds.images.length : project.photoFiles.length, ok = ds.images.filter((im) => im.enabled).length;
  const cams = [...new Set(Object.values(ds.cameras).map((c) => c.info?.name || c.model))].join(', ');
  const times = ds.images.map((im) => im.meta.time).filter(isFinite);
  const when = times.length ? new Date(Math.min(...times)).toLocaleString() : 'unknown date';
  const rtk = ds.images.filter((im) => im.rtk === 'fixed').length;
  $('inputSummary').innerHTML = `<b>${n}</b> photos (${ok} with GPS)${project.opened ? '' : `, <b>${project.logFiles.length}</b> log file(s)`}.<br>${esc(cams || 'Unknown camera')} · ${esc(when)}${rtk ? ` · <b>${rtk}</b> RTK-fixed` : ''}` +
    (ds.ok ? '' : '<br><b class="bad">Need at least two photos with GPS positions.</b>') +
    (project.opened ? `<br>Opened from <b>${esc(project.opened.name)}</b>. ${photosNote()}` : '');
}
/** For a project opened from a file: whether its photos are here too. */
function photosNote() {
  const ims = project.ds.images, have = ims.filter((im) => project.files.get(im.id)).length;
  return have === ims.length ? 'Its photos are here too.' : have ? `${have} of ${ims.length} of its photos are here: add the rest to process more.`
    : 'The photos are not in a project file: to process more (build again, other 3D models or splats), add the photo folder again.';
}

$('btnClear').addEventListener('click', () => { if (!busy) startOver(); });
// ---------------- phone scans ----------------
// A LiDAR iPhone's recording from the Stray Scanner app (scanio.js): its steadiest frames, the
// phone's own camera positions and the LiDAR points, made into splats in the 3D view.
const SCANFRAMES = 'om.scanFrames';
let scanSrc = null; // (the recording, kept to read again with another number of frames)
try { const v = localStorage.getItem(SCANFRAMES); if (v && [...$('scanFrames').options].some((o) => o.value === v)) $('scanFrames').value = v; } catch { /* ignore */ }
async function openScan(sc) {
  if (busy) return;
  if (project.map || project.ds || project.scan) startOver();
  scanSrc = sc;
  setBusy(true);
  project.cancelled = false;
  const awake = stayAwake();
  try {
    addLog(`Reading the phone scan "${sc.name}" (${fmt(sc.size / 1048576, 0)} MB).`);
    project.scan = await readStrayScan(sc, {
      frames: +$('scanFrames').value || 150, small: project.mobile || project.lowMem, log: addLog,
      progress: (what, f) => onProgress({ stage: what, f }), check: () => project.checkCancel(),
    });
    dropModel(project); viewer3d?.forget();
    showScan();
    viewer3d.open();
  } catch (e) { project.scan = null; report(e); showScan(); } finally { awake(); setBusy(false); }
}
function showScan() {
  const sc = project.scan;
  $('cardScan').hidden = !sc && !scanSrc;
  if (scanSrc) goToStep('cardScan');
  if (!sc) { $('scanSummary').textContent = scanSrc ? 'The scan could not be read: see the processing log.' : ''; return; }
  const i = sc.info;
  $('scanSummary').innerHTML = `<b>${esc(sc.name)}</b>: ${fmt(sc.views.length)} frames of ${fmt(i.frames)} (${fmt(i.span, 0)} s, ${i.w} × ${i.h}), ${fmt(sc.cloud.n)} LiDAR points. The camera moved ${fmt(i.moved, 1)} m and turned ${fmt((i.turned * 180) / Math.PI, 0)}°.`;
}
$('btnScan3d').addEventListener('click', () => { if (!busy && project.scan) viewer3d.open(); });
$('btnScanPly').addEventListener('click', async () => {
  if (busy || !project.scan) return;
  // (not made yet: the 3D view, where Photoreal offers to make them)
  if (!splatMade(project, activeQuality())) { toast('Make the splats first: the 3D view opens on Photoreal, with Make splats.'); viewer3d.open(); return; }
  setBusy(true);
  const st = $('scanStatus');
  try { st.textContent = await exportScanSplats((t) => { st.textContent = t; }); } catch (e) { report(e); st.textContent = ''; } finally { setBusy(false); }
});
$('scanFrames').addEventListener('change', (e) => {
  try { localStorage.setItem(SCANFRAMES, e.target.value); } catch { /* ignore */ }
  if (scanSrc && !busy) openScan(scanSrc);
});
/** The scan's splats as a .ply (metres, z up, from where the recording started). */
async function exportScanSplats(say) {
  const { S, n, H } = await splatModel(project, activeQuality(), (what, f) => say(`${what}… ${Math.round(f * 100)}%`));
  const blob = writeSplatPLY(S, n, { H: H || null, comments: ['Gaussian splats from OrthoMapper (phone scan)', 'axes: metres, x and y level, z up, from where the scan started'] });
  X.download(blob, `${project.scan.name.replace(/[^\w.-]+/g, '_')}_gaussian_splats.ply`);
  return `Gaussian splats (.ply): ${fmt(n)} splats, ${fmt(blob.size / 1048576, 1)} MB. Metres, z up, from where the scan started.`;
}
// ---------------- splat files ----------------
// Gaussian splats saved before (splatfile.js: .glb with KHR_gaussian_splatting, .ply, .splat),
// opened as their own kind of project: placed on the map (by hand, unless this app placed them),
// then viewed in 3D, and used as the site for the planner (its site model) and the simulator.
const SFPLACE = 'om.splatPlace:';
const isSplatFile = (f) => /\.(glb|splat|spz|ply)$/i.test(f.name);
let sfLayer = null, sfPlacing = null; // (the map's picture of the splats; the placing going on: { upright, top, canvas })
const sfKey = (sf) => SFPLACE + sf.name + '|' + sf.n;
async function openSplatFile(file, recovered = null) {
  if (busy) { toast('Wait for the current step to finish, or cancel it.'); return; }
  if ((project.map || project.ds) && !confirm(`Open ${file.name}? The project open now is closed (save it first to keep it).`)) return;
  startOver();
  setBusy(true);
  setTab('process');
  $('cardSplatFile').hidden = false;
  if (workspace.dataset.view !== 'split') setView('split');
  goToStep('cardSplatFile');
  const st = $('sfStatus');
  try {
    st.textContent = `Reading ${file.name} (${fmt(file.size / 1048576, 0)} MB)…`;
    await new Promise((r) => setTimeout(r, 30));
    const { read3DFile } = await import('./splatfile.js');
    const raw = recovered || read3DFile(await file.arrayBuffer(), file.name), mesh = raw.kind === 'mesh';
    if (mesh ? !raw.mesh.nt : !raw.n) throw new Error(`There are no ${mesh ? 'triangles' : 'splats'} in this file`);
    const sf = { name: file.name, file, raw, kind: raw.kind, n: mesh ? raw.mesh.nt : raw.n, sh: !!raw.H, own: !!raw.frame, frame: raw.frame || null, placed: null, place: null };
    project.splatFile = sf;
    $('sfTitle').textContent = mesh ? '3D model file' : 'Splat file';
    $('sfPly').hidden = mesh;
    addLog(`Opened ${file.name}: ${mesh ? `a 3D model, ${fmt(sf.n)} triangles${raw.texBlob ? ', textured' : ''}` : `${fmt(raw.n)} Gaussian splats${raw.H ? ' with angle-dependent colour' : ''}`}${raw.frame ? ', placed on the map by this app' : ''}.`, 'ok');
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(sfKey(sf)) || 'null'); } catch { /* ignore */ }
    if (sf.own) await placeSplatFile({ lat: raw.frame.lat0, lon: raw.frame.lon0, turn: 0, scale: 1, flip: false });
    else if (saved && Number.isFinite(saved.lat)) { await placeSplatFile(saved); toast('Placed where you put it last time: Place again to move it.', 6000); }
    else await startPlacing({ turn: 0, scale: 1, flip: false });
  } catch (e) {
    report(e);
    project.splatFile = null; st.textContent = ''; $('cardSplatFile').hidden = true;
  } finally { setBusy(false); }
}
function sfSummary() {
  const sf = project.splatFile;
  if (!sf) return;
  const P = sf.placed, v = P?.top;
  $('sfSummary').innerHTML = `<b>${esc(sf.name)}</b>: ${sf.kind === 'mesh' ? `a 3D model of ${fmt(sf.n)} triangles` : `${fmt(sf.n)} splats${sf.sh ? ', with angle-dependent colour' : ''}`}.` +
    (v ? ` About ${fmt(v.x1 - v.x0, 0)} × ${fmt(v.y1 - v.y0, 0)} m, up to ${fmt(Math.max(0, ...topHeights(v)), 1)} m above its ground.` : '') +
    (sf.own ? ' Placed by this app when saved.' : P ? ` Placed by hand${sf.place.turn ? `, turned ${sf.place.turn}°` : ''}${sf.place.scale !== 1 ? `, size × ${sf.place.scale}` : ''}.` : '');
}
function topHeights(v) { const out = []; for (let k = 0; k < v.z.length; k += 97) if (Number.isFinite(v.z[k])) out.push(v.z[k]); return out.sort((a, b) => a - b).slice(-Math.max(1, out.length >> 6)); }
/** The upright splats at this flip and size, and their picture from above (not turned): for placing. */
async function sfUpright(o) {
  const sf = project.splatFile, L3 = await import('./splatfile.js');
  if (!sf.raw) sf.raw = L3.read3DFile(await sf.file.arrayBuffer(), sf.name);
  if (sfPlacing?.flip === o.flip && sfPlacing?.scale === o.scale) return sfPlacing;
  let u, top;
  if (sf.kind === 'mesh') { u = L3.uprightMesh(sf.raw, { flip: o.flip, scale: o.scale }); top = L3.meshTopView(u.mesh, await sfTexture(sf), { maxCells: 6e5 }); }
  else { u = L3.uprightSplats(sf.raw, { flip: o.flip, scale: o.scale }); top = L3.topView(u.S, u.n, { maxCells: 6e5 }); }
  sfPlacing = { flip: o.flip, scale: o.scale, upright: u, top, canvas: L3.topCanvas(top) };
  return sfPlacing;
}
/** A model's texture: { canvas (for the 3D view and simulator), data, w, h (at most 2048 a side, for pictures from above) }, or null. */
async function sfTexture(sf) {
  if (sf.tex !== undefined) return sf.tex;
  sf.tex = null;
  if (!sf.raw?.texBlob) return null;
  const bm = await createImageBitmap(sf.raw.texBlob);
  const canvas = document.createElement('canvas');
  canvas.width = bm.width; canvas.height = bm.height;
  canvas.getContext('2d').drawImage(bm, 0, 0);
  const k = Math.min(1, 2048 / Math.max(bm.width, bm.height)), w = Math.max(1, Math.round(bm.width * k)), h = Math.max(1, Math.round(bm.height * k));
  const c2 = document.createElement('canvas');
  c2.width = w; c2.height = h;
  const g = c2.getContext('2d', { willReadFrequently: true });
  g.drawImage(bm, 0, 0, w, h);
  sf.tex = { canvas, data: g.getImageData(0, 0, w, h).data, w, h };
  c2.width = c2.height = 0; bm.close?.();
  return sf.tex;
}
/** The picture from above on the map: centred on lat, lon, turned clockwise by turn degrees. */
function sfOverlay(canvas, v, lat, lon, turn, opacity = 0.85) {
  // (the box of the turned picture, in metres about the middle; drawn turned into it)
  const t = (turn * Math.PI) / 180, c = Math.cos(t), s = Math.sin(t);
  const xs = [v.x0 - v.cell / 2, v.x1 + v.cell / 2], ys = [v.y0 - v.cell / 2, v.y1 + v.cell / 2];
  const pts = xs.flatMap((x) => ys.map((y) => [x * c + y * s, -x * s + y * c]));
  const X0 = Math.min(...pts.map((p) => p[0])), X1 = Math.max(...pts.map((p) => p[0])), Y0 = Math.min(...pts.map((p) => p[1])), Y1 = Math.max(...pts.map((p) => p[1]));
  const k = Math.min(1, 1600 / Math.max(canvas.width, canvas.height)), px = k / v.cell;
  const out = document.createElement('canvas');
  out.width = Math.max(1, Math.ceil((X1 - X0) * px)); out.height = Math.max(1, Math.ceil((Y1 - Y0) * px));
  const g = out.getContext('2d');
  g.translate(-X0 * px, Y1 * px); g.rotate(t); g.drawImage(canvas, xs[0] * px, -ys[1] * px, canvas.width * k, canvas.height * k);
  const F = new LocalFrame(lat, lon, 0), a = F.toGeodetic(X0, Y0, 0), b = F.toGeodetic(X1, Y1, 0);
  const url = out.toDataURL('image/png');
  out.width = out.height = 0;
  if (sfLayer) { sfLayer.setUrl(url); sfLayer.setBounds(L.latLngBounds([a[0], a[1]], [b[0], b[1]])); sfLayer.setOpacity(opacity); }
  else sfLayer = L.imageOverlay(url, [[a[0], a[1]], [b[0], b[1]]], { opacity, interactive: false }).addTo(map);
  return [[a[0], a[1]], [b[0], b[1]]];
}
async function startPlacing(o) {
  const sf = project.splatFile;
  sf.place = { ...o };
  if (!Number.isFinite(sf.place.lat)) { const c = map.getCenter(); sf.place.lat = c.lat; sf.place.lon = c.lng; }
  $('sfPlace').hidden = false; $('sfActions').hidden = true;
  $('sfTurn').value = String(sf.place.turn); $('sfTurnVal').textContent = `${sf.place.turn}°`;
  $('sfScale').value = String(sf.place.scale); $('sfFlip').checked = !!sf.place.flip;
  $('sfStatus').textContent = 'Making a picture of it from above…';
  await new Promise((r) => setTimeout(r, 30));
  const p = await sfUpright(sf.place);
  const bb = sfOverlay(p.canvas, p.top, sf.place.lat, sf.place.lon, sf.place.turn, 0.75);
  // (zoomed in on a place already: there; else the user finds the site first)
  const far = map.getZoom() < 12;
  if (!far) map.fitBounds(bb, { padding: [30, 30], maxZoom: 21 });
  $('sfStatus').textContent = far ? 'Find the site on the map (or My location), then tap where its middle goes.' : 'Tap the map where its middle goes; turn it to line up with the satellite picture; then Done.';
  sfSummary();
}
let sfDraw = 0;
function sfRedraw() {
  cancelAnimationFrame(sfDraw);
  sfDraw = requestAnimationFrame(() => { const sf = project.splatFile; if (sf?.place && sfPlacing) sfOverlay(sfPlacing.canvas, sfPlacing.top, sf.place.lat, sf.place.lon, sf.place.turn, 0.75); });
}
map.on('click', (e) => {
  const sf = project.splatFile;
  if (!sf || $('sfPlace').hidden || busy) return;
  sfMoveTo(e.latlng.lat, e.latlng.lng);
});
function sfMoveTo(lat, lon) {
  const sf = project.splatFile;
  sf.place.lat = lat; sf.place.lon = lon;
  sfRedraw();
  if (map.getZoom() < 15 && sfPlacing) { const v = sfPlacing.top, r = Math.max(v.x1 - v.x0, v.y1 - v.y0), F = new LocalFrame(lat, lon, 0), a = F.toGeodetic(-r, -r, 0), b = F.toGeodetic(r, r, 0); map.fitBounds([[a[0], a[1]], [b[0], b[1]]], { maxZoom: 21 }); }
  $('sfStatus').textContent = 'Turn it to line up with the satellite picture (tap again to move it), then Done.';
}
$('sfHere').addEventListener('click', () => {
  if (!navigator.geolocation) { toast('This browser cannot tell where you are.'); return; }
  $('sfStatus').textContent = 'Finding where you are…';
  navigator.geolocation.getCurrentPosition((p) => { if (project.splatFile?.place) sfMoveTo(p.coords.latitude, p.coords.longitude); }, (e) => { $('sfStatus').textContent = ''; toast(`Could not tell where you are (${e.message}).`); }, { enableHighAccuracy: true, timeout: 20000 });
});
$('sfTurn').addEventListener('input', (e) => { const sf = project.splatFile; if (!sf?.place) return; sf.place.turn = +e.target.value; $('sfTurnVal').textContent = `${sf.place.turn}°`; sfRedraw(); });
for (const id of ['sfScale', 'sfFlip']) $(id).addEventListener('change', async () => {
  const sf = project.splatFile;
  if (!sf?.place || busy) return;
  const sc = +$('sfScale').value;
  sf.place.scale = sc > 0 ? sc : 1; sf.place.flip = $('sfFlip').checked;
  setBusy(true);
  try { await startPlacing(sf.place); } catch (e) { report(e); } finally { setBusy(false); }
});
$('sfDone').addEventListener('click', async () => {
  const sf = project.splatFile;
  if (!sf?.place || busy) return;
  setBusy(true);
  try {
    await placeSplatFile(sf.place);
    try { localStorage.setItem(sfKey(sf), JSON.stringify(sf.place)); } catch { /* ignore */ }
  } catch (e) { report(e); } finally { setBusy(false); }
});
/** Place the splats (place: { lat, lon, turn, scale, flip }): the splats in the map's frame there, their picture and heights. */
async function placeSplatFile(place) {
  const sf = project.splatFile, st = $('sfStatus'), small = project.mobile || project.lowMem;
  st.textContent = 'Placing the splats…';
  await new Promise((r) => setTimeout(r, 30));
  const L3 = await import('./splatfile.js');
  let S, H, mesh = null, n = sf.n;
  if (sf.kind === 'mesh') {
    mesh = sf.own ? sf.raw.mesh : L3.turnMesh((await sfUpright(place)).upright.mesh, place.turn);
    sf.frame = sf.own ? sf.raw.frame : { lat0: place.lat, lon0: place.lon, h0: 0 };
  } else if (sf.own) { ({ S, H } = sf.raw); sf.frame = sf.raw.frame; }
  else {
    const p = await sfUpright(place), t = L3.turnSplats(p.upright, place.turn);
    S = t.S; H = t.H;
    sf.frame = { lat0: place.lat, lon0: place.lon, h0: 0 };
  }
  st.textContent = 'Making its picture from above and its heights…';
  await new Promise((r) => setTimeout(r, 30));
  const tex = mesh ? await sfTexture(sf) : null;
  const top = mesh ? L3.meshTopView(mesh, tex, { maxCells: small ? 1.5e6 : 4e6 }) : L3.topView(S, n, { maxCells: small ? 1.5e6 : 4e6 });
  sf.place = { ...place };
  sf.placed = mesh ? { mesh, tex: tex?.canvas || null, n, top, canvas: null, surface: L3.surfaceOfTop(top) } : { S, H, n, top, canvas: null };
  sf.scan = mesh ? null : { name: sf.name, file: true, views: [], cloud: L3.splatCloud(S, n, small ? 1e6 : 3e6), info: {} };
  // (only the placed copy kept: the file is read again to place it again)
  sf.raw = sf.own ? sf.raw : null; sfPlacing = null;
  dropModel(project); viewer3d?.forget();
  sf.placed.canvas = L3.topCanvas(top);
  const bb = sfOverlay(sf.placed.canvas, top, sf.frame.lat0, sf.frame.lon0, 0, 1);
  if (!$('sfShow').checked && sfLayer) map.removeLayer(sfLayer);
  map.fitBounds(bb, { padding: [30, 30], maxZoom: 21 });
  $('sfPlace').hidden = true; $('sfActions').hidden = false;
  st.textContent = '';
  sfSummary();
  addLog(`Placed ${sf.name} at ${place.lat.toFixed(6)}, ${place.lon.toFixed(6)}${place.turn ? `, turned ${place.turn}°` : ''}: ${fmt(top.x1 - top.x0, 0)} × ${fmt(top.y1 - top.y0, 0)} m.`);
}
$('sfAgain').addEventListener('click', async () => {
  const sf = project.splatFile;
  if (!sf || busy) return;
  if (sf.own && !confirm('This app placed these splats when they were saved. Place them by hand anyway?')) return;
  setBusy(true);
  try { sf.own = false; if (sf.raw?.frame) { sf.raw = { ...sf.raw, frame: null }; } await startPlacing({ ...sf.place, flip: !!sf.place?.flip, scale: sf.place?.scale || 1, turn: sf.place?.turn || 0 }); } catch (e) { report(e); } finally { setBusy(false); }
});
$('sfView3d').addEventListener('click', () => { if (!busy && project.splatFile?.placed) viewer3d.open(); });
$('sfPlan').addEventListener('click', () => {
  if (busy || !project.splatFile?.placed) return;
  setTab('plan');
  toast('Draw the area to plan on the splats, or open the 3D site (3D planning) to place flights around what stands there.', 7000);
});
$('sfShow').addEventListener('change', (e) => { if (!sfLayer) return; if (e.target.checked) sfLayer.addTo(map); else map.removeLayer(sfLayer); });
$('sfPly').addEventListener('click', async () => {
  if (busy || !project.splatFile?.placed) return;
  setBusy(true);
  try { const r = await X.exportSplats(project); $('sfStatus').textContent = `Downloaded ${fmt(r.n)} splats, ${fmt(r.size / 1048576, 1)} MB (UTM zone ${r.zone}${r.south ? 'S' : 'N'}): it opens placed next time.`; } catch (e) { report(e); } finally { setBusy(false); }
});
$('pickSplats').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) openSplatFile(f); });
$('btnCopyLog').addEventListener('click', async (e) => {
  e.preventDefault();
  const text = `OrthoMapper ${APP_VERSION} · ${navigator.userAgent}\n` + logLines.join('\n');
  try { await navigator.clipboard.writeText(text); toast('Log copied.'); } catch { X.download(new Blob([text], { type: 'text/plain' }), 'orthomapper-log.txt'); }
});

function startOver() {
  scanSrc = null; $('cardScan').hidden = true;
  $('cardSplatFile').hidden = true; $('sfPlace').hidden = true; $('sfActions').hidden = true; sfPlacing = null; $('sfStatus').textContent = ''; $('sfSummary').textContent = '';
  if (sfLayer) { map.removeLayer(sfLayer); sfLayer = null; }
  resetResults();
  setPicking(false);
  closeGcp();
  project.destroy();
  project = newProject();
  for (const g of Object.values(layers)) g.clearLayers();
  if (orthoLayer) { procLayers.removeLayer(orthoLayer); orthoLayer = null; }
  areaDraw.close(); areaDraw.redraw(); areaPreview = null;
  $('inputSummary').textContent = ''; $('inputActions').hidden = true; $('cardBuild').hidden = true; $('areaBox').hidden = true; $('log').innerHTML = '';
  showGcpCard();
  tools.refresh();
  logLines.length = 0;
  setProjectStatus('');
}

// ---------------- quality ----------------
$('btnAnalyse').addEventListener('click', async () => {
  if (busy || !photosHere('Checking the photos')) return;
  setBusy(true, 'Checking photos…');
  crumbStart('photo check');
  try { await project.preparePhotos(preset); renderQuality(); drawPhotoLayers(); if (workspace.dataset.view !== 'map') goToStep('cardQuality'); }
  catch (e) { report(e); } finally { crumbEnd(false); setBusy(false); }
});

function stat(label, value, cls = '') { return `<div class="stat ${cls}"><b>${value}</b><span>${label}</span></div>`; }

function renderQuality() {
  const a = project.analysis;
  if (!a) return;
  showAreaInfo(); // the photos the area takes are checked again once the flying height is measured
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
  $('photoCount').textContent = photoCountText();
  for (const im of timeOrder(ds).concat(ds.images.filter((x) => !inUse(x)).sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true })))) {
    const p = a?.photos.get(im.id), pr = project.prep.get(im.id);
    const worst = p?.flags.some((f) => f.level === 'bad') ? 'bad' : p?.flags.some((f) => f.level === 'warn') ? 'warn' : '';
    const el = document.createElement('div');
    el.className = `ph ${worst} ${im.enabled ? '' : 'off'} ${im.outside ? 'out' : ''}`;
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
  $('photoCount').textContent = photoCountText();
  drawPhotoLayers();
  showAreaInfo();
}
function photoCountText() {
  const ims = project.ds.images, out = ims.filter((x) => x.outside).length;
  return `(${ims.filter(inUse).length}/${ims.length} used${out ? `, ${out} outside the area` : ''})`;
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
    // while the area is drawn, the photos it takes are bright and the others faint
    const out = areaPreview ? !areaPreview.ids.has(im.id) : im.outside;
    const color = !im.enabled ? '#888' : out ? '#9fb3b5' : bad ? '#c62828' : im.aligned === false ? '#e08a00' : im.aligned ? '#1a8f3c' : '#0b7a75';
    const m = L.circleMarker(camLatLng(im, fr), { radius: out ? 4 : 5, color: '#fff', weight: out ? 1 : 1.5, opacity: out ? 0.6 : 1, fillColor: color, fillOpacity: out ? 0.45 : 1, interactive: !areaPreview });
    m.bindPopup(() => photoPopup(im));
    m.addTo(layers.cams);
    camMarkers.set(im.id, m);
    if (im.footprint && inUse(im) && !areaPreview) {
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
$('lyrPoints').addEventListener('change', (e) => {
  pointsShownByBuild = false;
  if (!pointsLayer) return;
  if (e.target.checked) pointsLayer.addTo(procLayers); else procLayers.removeLayer(pointsLayer);
});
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
    if (!Number.isFinite(z)) return '';
    const aoi = project.area ? project.areaSelection()?.areaM2 || 0 : 0;
    const a = aoi ? Math.min(aoi, project.analysis?.summary.area || Infinity) : project.analysis?.summary.area || 0;
    const mp = a / (pixel * pixel) / 1e6;
    const heavy = project.mobile && mp > 120
      ? ` That is a lot for a phone browser, which may run out of memory and reload the page: High, or a coarser output resolution under Advanced, is safer here.` : '';
    return ` Map pixel ≈ ${fmt(pixel * 100, 1)} cm (zoom ${z})${a ? `, ≈ ${fmt(mp, mp < 10 ? 1 : 0)} megapixels` : ''}.${heavy}`;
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
function mapOpts() { return { edges: $('optEdges').value, gaps: $('optGaps').value, gapColor: $('optGapColor').value, seams: $('optSeams').checked, dense: $('optDense').value, filter: $('optFilter').value, drawOn: $('optDrawOn').value, trueOrtho: $('optTrueOrtho').checked }; }
function mapOptsChanged() {
  const o = mapOpts();
  $('gapColorRow').hidden = o.gaps !== 'color';
  $('edgeNote').textContent = o.edges === 'trim'
    ? 'Trimming removes the outer ring that only one or two photos see at a steep angle, where features can double up or bend. Open water at the edge has no tie points and is trimmed too.'
    : 'Everything the photos see is kept. The outer ring is seen by one oblique photo edge with no 3D information, so features there can double up, smear or bend.';
  const px = { low: 8, medium: 4, high: 2, ultra: 1 }[o.dense];
  $('denseNote').textContent = !o.dense
    ? 'The map is drawn on a smooth surface from the tie points, so things that stand up (walls, kerbs, fences, roof edges) can lean, double or break at seams.'
    : `Measures a height for ${px > 1 ? `every ${px} × ${px} photo pixels` : 'every photo pixel'} where the overlapping photos agree, and (unless you choose otherwise below) draws the map on that surface, so straight edges stay straight across seams. Adds a dense point cloud (LAS) and a finer elevation model to the exports.${px <= 2 ? ' Slow without a GPU.' : ''}`;
  $('filterRow').hidden = $('drawOnRow').hidden = !o.dense;
  $('trueOrthoRow').hidden = !o.dense || o.drawOn === 'sparse';
  localStorage.setItem(MAPOPTS, JSON.stringify(o));
}
try { const o = JSON.parse(localStorage.getItem(MAPOPTS) || '{}'); if (o.edges) $('optEdges').value = o.edges; if (o.gaps) $('optGaps').value = o.gaps; if (o.gapColor) $('optGapColor').value = o.gapColor; if (o.seams === false) $('optSeams').checked = false; if (o.dense != null) $('optDense').value = o.dense; if (o.trueOrtho === false) $('optTrueOrtho').checked = false; if (o.filter) $('optFilter').value = o.filter; if (o.drawOn) $('optDrawOn').value = o.drawOn; } catch {}
for (const id of ['optEdges', 'optGaps', 'optGapColor', 'optSeams', 'optDense', 'optFilter', 'optDrawOn', 'optTrueOrtho']) $(id).addEventListener('input', mapOptsChanged);
mapOptsChanged();

// ---- photo size: the longest side the photos are used at (kept between visits) ----
$('optPhotoSize').value = String(project.photoCap || 0);
function photoNote() {
  const im = (project.ds?.images || []).find((x) => x.meta?.width > 0), cap = project.photoCap || 0;
  let t = cap
    ? `Every step uses the photos at most ${cap} px across: the map, the matching, the 3D model's texture and the splats. Quicker and lighter on memory, with less fine detail.`
    : "Each step scales the photos to what it needs: the matching to 1000–2400 px, the 3D model's depth maps to 640–1280 px, the splats to 960–2800 px. Only the map (High and Max) and the 3D model's texture use them whole. Large photos cost loading time, not much else.";
  if (im) {
    const w = im.meta.width, h = im.meta.height, big = Math.max(w, h);
    t = `These photos: ${w} × ${h} px (${Math.round((w * h) / 1e6)} MP). ${t}`;
    if (cap && big > cap) t += ` The map's finest detail is ${(big / cap).toFixed(1)} times coarser than the photos'.`;
    else if (cap) t += ' These photos are already smaller than that: nothing changes.';
  }
  $('photoNote').textContent = t;
}
$('optPhotoSize').addEventListener('input', () => {
  project.photoCap = +$('optPhotoSize').value || 0;
  try { localStorage.setItem(PHOTOCAP, String(project.photoCap)); } catch { /* ignore */ }
  photoNote();
  fillZoomOptions(); // (the map's pixel and size estimate follow the cap)
});
photoNote();

// ---- processing: GPU or CPU (kept between visits) ----
$('optProc').value = project.processing;
async function procNote() {
  const v = $('optProc').value, st = await project.gpuStatus();
  $('procNote').textContent = !st.ok
    ? `No GPU here (${st.why}): the work runs on the CPU.`
    : v === 'cpu' ? `Everything runs on the CPU. GPU found: ${st.name}.`
      : st.software && v === 'auto' ? `Only a software GPU (${st.name}), which is slower than the CPU code: Auto uses the CPU.`
        : `The map is drawn on the GPU (${st.name}), with the CPU taking over if the GPU can't. The result is the same.${v === 'auto' && project.lowMem ? ' In low-memory mode Auto uses the CPU.' : ''}`;
  // the built-in graphics: say how to use the graphics card instead
  const fix = st.ok && v !== 'cpu' ? st.fix || '' : '';
  $('procFix').hidden = !fix;
  $('procFixText').textContent = fix ? `This is the processor's built-in graphics. ${fix}` : '';
  $('procFixCopy').dataset.link = /edge:\/\//.test(fix) ? 'edge://flags/#force-high-performance-gpu' : 'chrome://flags/#force-high-performance-gpu';
  if (fix) $('optProc').closest('details')?.setAttribute('open', '');
}
$('procFixCopy').addEventListener('click', async (e) => {
  const link = e.currentTarget.dataset.link;
  try { await navigator.clipboard.writeText(link); toast('Copied: paste it into the address bar.'); } catch { toast(link); }
});
$('optProc').addEventListener('input', () => {
  project.processing = $('optProc').value;
  try { localStorage.setItem(PROC, project.processing); } catch { /* ignore */ }
  procNote();
});
procNote();

async function build() {
  if (busy || !project.ds?.ok) return;
  if (!photosHere('Building the map')) return;
  setPicking(false);
  tools.close();
  viewer3d?.forget(); dropModel(project);
  setBusy(true, 'Building map…');
  crumbStart('build');
  addLog(`${PRESETS[preset].label} build, app version ${APP_VERSION}${project.lowMem ? ', low-memory mode' : ''}.`);
  let ok = false;
  const t0 = performance.now(), awake = stayAwake(); // (a phone that locks itself stops the GPU work)
  try {
    const P = PRESETS[preset];
    const needPrep = enabledImages(project.ds).some((im) => project.prep.get(im.id)?.matchSize !== P.matchSize);
    if (needPrep || !project.analysis) { await project.preparePhotos(preset); renderQuality(); }
    const key = preset + ':' + enabledImages(project.ds).map((im) => im.id).join(',') + '|' + project.gcpKey();
    if (!project.recon || project.alignKey !== key || $('optRealign').checked) {
      await project.align(preset);
      project.alignKey = key;
      drawPhotoLayers();
      onEvent('trace', { text: 'photo outlines drawn' });
      // let the screen show the alignment's result before the map is started
      await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));
    }
    await project.densify($('optDense').value || null, $('optFilter').value, $('optDrawOn').value);
    const zOverride = $('zoomSel').value ? +$('zoomSel').value : undefined;
    project.renderOpts = mapOpts();
    showOrtho(project.zoomFor(preset, zOverride).z, true);
    await project.render(preset, zOverride);
    showOrtho(project.map.z, false);
    showResult();
    if (workspace.dataset.view !== 'map') goToStep('cardResult');
    showGcpCard();
    addLog(`Done in ${fmt((performance.now() - t0) / 1000)} s.`, 'ok');
    toast('Map ready. Zoom in to check the detail.');
    ok = true;
  } catch (e) { report(e); } finally { awake(); crumbEnd(ok); setBusy(false); }
}

// While a map is drawn only its three finest zoom levels exist (the overviews come at the end).
// Shown with the map zoomed further out, each screen pixel would need many tiles: at Max on a
// phone, thousands of them, each a picture and a layer of its own, more than the browser can
// hold. So the tiles show from two levels out (at most ~100 on a phone screen) and only over the
// photos; further out the blocks' outlines show the progress (see styleDoneBlocks).
const LIVE_OUT = 2;
function showOrtho(z, during) {
  if (orthoLayer) procLayers.removeLayer(orthoLayer);
  const minZ = during ? z - 2 : project.map.minZ;
  const b = !during && project.mapBounds && project.map ? project.mapBounds() : null;
  const bounds = b ? L.latLngBounds(b).pad(0.05) : during ? photoBounds()?.pad(0.05) : undefined;
  orthoLayer = storeLayer(L, project.store, { className: 'ortho-layer', nativeZoom: z, pixelated: $('optPixel').checked, minNativeZoom: minZ, maxZoom: 25, minZoom: during ? minZ - LIVE_OUT : 0, bounds, opacity: +$('orthoOpacity').value, zIndex: 5 });
  if ($('lyrOrtho').checked) orthoLayer.addTo(procLayers);
  if (during) onEvent('trace', { text: `map view at zoom ${fmt(map.getZoom(), 2)}, live tiles from zoom ${minZ - LIVE_OUT}: ${Object.keys(orthoLayer._tiles || {}).length} on screen` });
  if (!during && b) map.fitBounds(b);
}
/** What the photos in use cover, as map bounds (null before the footprints are known). */
function photoBounds() {
  const fr = frame();
  let b = null;
  for (const im of enabledImages(project.ds)) for (const q of im.footprint || []) {
    const g = fr.toGeodetic(q[0], q[1], 0);
    if (b) b.extend([g[0], g[1]]); else b = L.latLngBounds([g[0], g[1]], [g[0], g[1]]);
  }
  return b;
}

function showResult() {
  const r = project.recon, m = project.map;
  $('resultStats').innerHTML =
    stat('aligned photos', `${r.aligned}/${enabledImages(project.ds).length}`, r.unconnected ? 'warn' : 'good') +
    stat('alignment error', `${fmt(r.rms, 2)} px`, r.rms < 1.5 ? 'good' : r.rms < 3 ? 'warn' : 'bad') +
    stat('GPS correction', `${fmt(r.gpsResidualMedian, 1)} m`) +
    stat('map pixel', `${fmt(m.pixel * 100, 2)} cm`) +
    stat('tiles', fmt(project.store.count)) +
    stat('size', `${fmt(project.store.bytes / 1048576, 1)} MB`) +
    (r.gcp?.control?.n ? stat(`control point error (${r.gcp.control.n})`, `${fmt(r.gcp.control.xy * 100, 1)} / ${fmt(r.gcp.control.z * 100, 1)} cm`, r.gcp.control.xy < 0.05 ? 'good' : r.gcp.control.xy < 0.15 ? 'warn' : 'bad') : '') +
    (r.gcp?.check?.n ? stat(`check point error (${r.gcp.check.n})`, `${fmt(r.gcp.check.xy * 100, 1)} / ${fmt(r.gcp.check.z * 100, 1)} cm`, r.gcp.check.xy < 0.05 ? 'good' : r.gcp.check.xy < 0.15 ? 'warn' : 'bad') : '');
  $('cardResult').hidden = false;
  updatePickButtons();
  tools.refresh();
}

// ---------------- choosing the photo for a spot ----------------
// Tap a spot, see it from each photo that covers it, and pick one: the photo is used inside a
// circle there and the join to the photos around is placed again (see Project.applySeamEdit).
const PICK_SIZES = [['Small', 1.5], ['Medium', 4], ['Large', 10]];
let pickR = +localStorage.getItem('om.pickR');
if (!PICK_SIZES.some(([, r]) => r === pickR)) pickR = 4;
let picking = false, pickBusy = false, pickSpot = null, pickCircle = null, pickSeq = 0, camsHidden = false;
let pickURLs = [];
const pickNoteText = $('pickNote').textContent;
const pickPanel = document.createElement('div');
pickPanel.className = 'pick-panel';
pickPanel.hidden = true;
map.getContainer().appendChild(pickPanel);
L.DomEvent.disableClickPropagation(pickPanel);
L.DomEvent.disableScrollPropagation(pickPanel);
// panels redraw on a click (detaching the button), so stop clicks here or Leaflet sees a map tap
L.DomEvent.on(pickPanel, 'click', L.DomEvent.stopPropagation);

function updatePickButtons() {
  const ok = project.canEditSeams;
  $('btnPick').disabled = !ok || busy;
  $('btnPick').textContent = picking ? 'Done choosing' : 'Choose photo for a spot';
  $('btnPickUndo').disabled = !ok || busy || pickBusy || !project.seamUndo?.length;
  $('pickNote').textContent = project.map && !project.seams
    ? project.opened && !project.rctx
      ? 'Opened from a project file: choosing photos for spots needs the photos added again and a build (the spots chosen before are already in the map).'
      : 'Needs seams placed between the photos: build again with “Place seams where the photos agree” ticked (under Advanced).'
    : pickNoteText;
  const u = pickPanel.querySelector('[data-act="undo"]');
  if (u) u.disabled = busy || pickBusy || !project.seamUndo?.length;
}

function setPicking(on) {
  on = !!on && project.canEditSeams;
  if (on === picking) { if (!on) closePickSpot(); return; }
  picking = on;
  $('map').classList.toggle('picking', on);
  if (on) {
    if (workspace.dataset.view === 'tools') setView('split');
    tools.close();
    areaDraw?.close();
    // camera dots would catch the taps
    camsHidden = procLayers.hasLayer(layers.cams);
    if (camsHidden) procLayers.removeLayer(layers.cams);
    if (matchMedia('(max-width: 800px)').matches) { document.querySelector('main').classList.add('sheet-hidden'); setTimeout(() => map.invalidateSize(), 50); }
    pickSpot = null;
    renderPickPanel();
  } else {
    closePickSpot();
    pickPanel.hidden = true;
    if (camsHidden && $('lyrCams').checked) layers.cams.addTo(procLayers);
    camsHidden = false;
  }
  updatePickButtons();
}

function closePickSpot() {
  pickSeq++;
  pickSpot = null;
  if (pickCircle) { map.removeLayer(pickCircle); pickCircle = null; }
  for (const u of pickURLs) URL.revokeObjectURL(u);
  pickURLs = [];
}

function renderPickPanel(status) {
  const s = pickSpot;
  for (const u of pickURLs) URL.revokeObjectURL(u);
  pickURLs = [];
  let h = `<header><span>${s ? 'Choose the photo for this spot' : 'Tap the map where the photo should change'}</span><button data-act="close" aria-label="Close" title="Close">✕</button></header>`;
  h += `<div class="seg" role="group" aria-label="Size of the spot">${PICK_SIZES.map(([l, r]) => `<button data-r="${r}" class="${r === pickR ? 'on' : ''}">${l} · ${fmt(r * 2)} m</button>`).join('')}</div>`;
  if (s?.photos?.length) {
    h += '<div class="pick-grid">';
    h += '<div class="now"><span class="img" data-pv="now">…</span><span class="name">Map now</span></div>';
    for (const p of s.photos) {
      const cur = p.id === s.current;
      h += `<button data-id="${p.id}" class="${cur ? 'current' : ''}" title="${esc(p.name)}"><span class="img" data-pv="${p.id}">…</span><span class="name">${cur ? '✓ ' : ''}${esc(p.name)}</span></button>`;
    }
    h += '</div>';
  }
  h += `<p class="pick-status">${esc(status || (s?.photos?.length
    ? 'Each preview shows the spot in one photo alone (the circle is in the middle). Tap the one where it looks right; the ✓ marks the photo used now.'
    : 'The circle shows the size of the spot; a larger one moves the join further away.'))}</p>`;
  h += '<div class="row"><button class="btn" data-act="undo">Undo last choice</button><button class="btn" data-act="close">Done</button></div>';
  pickPanel.innerHTML = h;
  pickPanel.hidden = false;
  updatePickButtons();
}

/** Pan the map so the spot is not under the panel. */
function keepSpotVisible() {
  if (!pickSpot || pickPanel.hidden) return;
  const p = map.latLngToContainerPoint(pickSpot.latlng);
  const e = map.latLngToContainerPoint(pickCircle.getBounds().getNorthEast());
  const r = Math.max(8, p.y - e.y) + 12, top = pickPanel.offsetTop;
  const y = Math.max(r, Math.min(p.y, top - r));
  if (Math.abs(y - p.y) > 2) map.panBy([0, p.y - y]);
}

function pickStatus(msg) { const el = pickPanel.querySelector('.pick-status'); if (el) el.textContent = msg; }

async function loadPreviews(ids) {
  const s = pickSpot, seq = pickSeq;
  if (!s) return;
  try {
    await project.spotPreviews(s.E, s.N, pickR, ids, (key, blob) => {
      if (seq !== pickSeq) return;
      const el = pickPanel.querySelector(`[data-pv="${key}"]`);
      if (!el) return;
      if (!blob) { el.textContent = '–'; return; }
      const url = URL.createObjectURL(blob);
      pickURLs.push(url);
      el.style.backgroundImage = `url(${url})`;
      el.textContent = '';
    });
  } catch (e) { report(e); }
}

async function pickAt(latlng) {
  if (!picking || pickBusy || busy) return;
  closePickSpot();
  const F = project.rctx.frame;
  const [E, N] = F.toENU(latlng.lat, latlng.lng, F.h0);
  const { photos, current } = project.spotCandidates(E, N);
  pickSpot = { E, N, latlng, photos, current };
  pickCircle = L.circle(latlng, { radius: pickR, color: '#ffd600', weight: 2, fill: false, interactive: false }).addTo(map);
  if (!photos.length) { renderPickPanel('No photo sees that spot well. Tap inside the map.'); return; }
  renderPickPanel();
  keepSpotVisible();
  await loadPreviews(photos.map((p) => p.id));
}

async function choosePhoto(id) {
  const s = pickSpot;
  if (!s || pickBusy || busy) return;
  pickBusy = true;
  setBusy(true);
  pickPanel.querySelectorAll('.pick-grid button').forEach((b) => { b.disabled = true; });
  pickStatus('Moving the join and drawing this part of the map again…');
  const t0 = performance.now();
  try {
    const { changed } = await project.applySeamEdit({ E: s.E, N: s.N, R: pickR, id });
    if (s !== pickSpot) return;
    s.current = project.spotCandidates(s.E, s.N).current;
    pickPanel.querySelectorAll('.pick-grid button').forEach((b) => {
      const cur = +b.dataset.id === s.current;
      b.classList.toggle('current', cur);
      const n = b.querySelector('.name');
      n.textContent = (cur ? '✓ ' : '') + n.textContent.replace(/^✓ /, '');
    });
    pickStatus(changed
      ? `Done in ${fmt((performance.now() - t0) / 1000, 1)} s. Check the map; Undo puts it back. Tap another spot or another photo to carry on.`
      : 'Nothing changed: that photo is already used there, or it does not see the spot.');
    if (changed) await loadPreviews([]);
  } catch (e) { report(e); pickStatus('That did not work; see the log.'); }
  finally {
    pickBusy = false;
    setBusy(false);
    pickPanel.querySelectorAll('.pick-grid button').forEach((b) => { b.disabled = false; });
    updatePickButtons();
  }
}

async function undoPick() {
  if (pickBusy || busy || !project.seamUndo?.length) return;
  pickBusy = true;
  setBusy(true);
  pickStatus('Undoing…');
  try {
    await project.undoSeamEdit();
    addLog('Undid the last photo choice.');
    const s = pickSpot;
    if (s?.photos?.length) {
      s.current = project.spotCandidates(s.E, s.N).current;
      pickPanel.querySelectorAll('.pick-grid button').forEach((b) => {
        const cur = +b.dataset.id === s.current;
        b.classList.toggle('current', cur);
        const n = b.querySelector('.name');
        n.textContent = (cur ? '✓ ' : '') + n.textContent.replace(/^✓ /, '');
      });
      await loadPreviews([]);
    }
    pickStatus('Undone.');
  } catch (e) { report(e); } finally { pickBusy = false; setBusy(false); updatePickButtons(); }
}

// ---------------- ground control points ----------------
// Load the surveyed coordinates, mark each target in a few photos (the app shows where it should
// be), and the next build places the map on them.
const gcpLayer = L.layerGroup().addTo(procLayers);
const gcpPanel = document.createElement('div');
gcpPanel.className = 'pick-panel gcp-panel';
gcpPanel.hidden = true;
map.getContainer().appendChild(gcpPanel);
L.DomEvent.disableClickPropagation(gcpPanel);
L.DomEvent.disableScrollPropagation(gcpPanel);
L.DomEvent.on(gcpPanel, 'click', L.DomEvent.stopPropagation);
let gcpOpen = null; // { g, pred, sel, zoom, view, seq, urls, thumbs }

function gcpResults() { return new Map((project.recon?.gcp?.points || []).map((p) => [p.name, p])); }
function gcpStale() { return project.recon && project.alignKey && !project.alignKey.endsWith('|' + project.gcpKey()); }

function showGcpCard() {
  const ok = !!project.ds?.ok;
  $('cardGcp').hidden = !ok;
  drawGcpMarkers();
  if (!ok) return;
  const gs = project.gcps, n = gs.length;
  $('gcpSettings').hidden = !n;
  $('btnGcpMarks').disabled = !gs.some((g) => g.marks.size);
  const ready = gs.filter((g) => g.marks.size >= 2).length;
  $('gcpBadge').textContent = n ? `· ${ready} of ${n} marked` : '';
  if (!n) return;
  const c = project.gcpCrs;
  $('gcpInfo').innerHTML = `<b>${n}</b> point(s) from ${esc(project.gcpFileName || 'the file')}: ${esc(c.name)}${c.guessed ? ', worked out from where the photos are' : ''}.`;
  // the app's own conversion is not exact for some systems: say so, and how to avoid it
  const conv = conversionNote(c.epsg);
  const rtkPhotos = project.rtkShare() >= 0.5;
  $('gcpConv').hidden = !conv || (c.epsg !== 27700 && !rtkPhotos);
  $('gcpConv').innerHTML = conv ? `<li class="${c.epsg === 27700 ? 'warn' : 'info'}">${esc(conv)} <i>Ask an AI…</i> can convert the survey for you.</li>` : '';
  const near = [project.ds.frame.lat0, project.ds.frame.lon0];
  $('gcpCrs').innerHTML = `<option value="">Automatic (${esc(c.name)})</option>` + gcpCrsChoices(near).map((x) => `<option value="${x.epsg}">${esc(x.name)}</option>`).join('');
  $('gcpCrs').value = project.gcpOverride?.epsg ? String(project.gcpOverride.epsg) : '';
  $('gcpAcc').value = String(project.gcpAccuracy);
  const res = gcpResults(), stale = gcpStale();
  $('gcpList').innerHTML = gs.map((g) => {
    const r = stale ? null : res.get(g.name);
    const e = r?.d ? Math.hypot(r.d[0], r.d[1]) : null;
    const cls = e == null ? '' : e < 0.05 ? 'good' : e < 0.15 ? 'warn' : 'bad';
    const k = g.marks.size;
    return `<div class="gcp-row"><b title="${esc(g.name)}">${esc(g.name)}<small>${k ? `marked in ${k} photo${k > 1 ? 's' : ''}` : 'not marked yet'}</small></b>` +
      `<span class="gcp-err ${cls}" title="Where the marks put it, against where it was surveyed: horizontal / vertical">${e == null ? '' : `${fmt(e * 100, 1)} / ${fmt(Math.abs(r.d[2]) * 100, 1)} cm`}</span>` +
      `<select data-check="${g.id}" aria-label="Use of ${esc(g.name)}"><option value="0"${g.check ? '' : ' selected'}>Control</option><option value="1"${g.check ? ' selected' : ''}>Check</option></select>` +
      `<button class="btn" data-mark="${g.id}">Mark</button></div>`;
  }).join('');
  const aligned = project.ds.images.some((im) => im.aligned);
  const G = project.recon?.gcp;
  // the photos' own positions (RTK or GPS) against the survey, before the survey moved them
  const A = stale ? null : project.gcpAgreement();
  $('gcpCheck').hidden = !A;
  $('gcpCheck').innerHTML = A ? A.notes.map((x) => `<li class="${x.level === 'good' ? 'ok' : x.level}">${esc(x.text)}</li>`).join('') : '';
  $('gcpHint').innerHTML = !aligned
    ? 'Next: <b>build a map</b> (Draft is quickest). The photos are then aligned, so the app can show where each target should be in each photo. Mark every target in 3 or more photos, then build again at the quality you want.'
    : stale ? `<b>Marks changed:</b> build the map again to place it on them. ${ready < 3 ? 'Three or more control points, spread around the area, work best.' : ''}`
    : G?.control?.n ? `The map is placed on ${G.control.n} control point(s): ${fmt(G.control.xy * 100, 1)} cm horizontal, ${fmt(G.control.z * 100, 1)} cm vertical (RMS)${G.check.n ? `; check points ${fmt(G.check.xy * 100, 1)} / ${fmt(G.check.z * 100, 1)} cm` : ''}. Control points place the map; check points are only measured, to show the accuracy.`
    : 'Tap <b>Mark</b> (or a GCP on the map), then tap the centre of the target in each photo. Control points place the map; check points are only measured, to show the accuracy.';
}

function drawGcpMarkers() {
  gcpLayer.clearLayers();
  if (!project.ds?.ok) return;
  const res = gcpStale() ? new Map() : gcpResults();
  for (const g of project.gcps) {
    const st = g.marks.size >= 3 ? 'done' : g.marks.size ? 'some' : '';
    const m = L.marker([g.lat, g.lon], {
      icon: L.divIcon({ className: '', html: `<div class="gcp-pin ${st} ${g.check ? 'check' : ''}"><i></i><span>${esc(g.name)}</span></div>`, iconSize: [18, 18], iconAnchor: [9, 9] }),
      keyboard: false, zIndexOffset: 1000, title: `${g.name}: tap to mark it in the photos`,
    });
    const r = res.get(g.name);
    if (r?.d) m.bindTooltip(`${esc(g.name)}${g.check ? ' (check)' : ''}: ${fmt(Math.hypot(r.d[0], r.d[1]) * 100, 1)} cm horizontal, ${fmt(r.d[2] * 100, 1)} cm vertical`, { direction: 'top', offset: [0, -8] });
    // while measuring, a tap on a GCP puts the point exactly on it
    m.on('click', () => { if (tools.drawing) tools.addPoint(m.getLatLng()); else openGcp(g); });
    m.addTo(gcpLayer);
  }
}

$('pickGcp').addEventListener('change', async (e) => {
  const f = e.target.files[0];
  e.target.value = '';
  if (!f || busy || !project.ds?.ok) return;
  try {
    await project.loadGcps(f);
    $('cardGcp').open = true;
    showGcpCard();
    const b = L.latLngBounds(project.gcps.map((g) => [g.lat, g.lon]));
    if (b.isValid()) map.fitBounds(b.extend(map.getBounds()).pad(0.05), { maxZoom: 19 });
  } catch (err) { report(err); }
});
$('gcpCrs').addEventListener('change', (e) => {
  try { project.resolveGcps(e.target.value ? { epsg: +e.target.value } : null); } catch (err) { toast(err.message); }
  showGcpCard();
});
$('gcpAcc').addEventListener('change', (e) => { project.gcpAccuracy = +e.target.value; showGcpCard(); });
$('gcpList').addEventListener('change', (e) => {
  const id = e.target.dataset.check;
  if (id == null) return;
  project.gcps[+id].check = e.target.value === '1';
  showGcpCard();
});
$('gcpList').addEventListener('click', (e) => { const b = e.target.closest('[data-mark]'); if (b) openGcp(project.gcps[+b.dataset.mark]); });
$('btnGcpMarks').addEventListener('click', () => X.download(new Blob([project.gcpMarksFile()], { type: 'text/plain' }), 'gcp_list.txt'));

// ---------------- Ask an AI: a brief to paste into an AI chat with the survey files ----------------
const aiDialog = $('aiDialog');
let aiBrief = '';
$('btnGcpAi').addEventListener('click', () => {
  if (busy || !project.ds?.ok) return;
  try { aiBrief = project.aiBrief(); } catch (e) { report(e); return; }
  $('aiText').value = aiBrief;
  $('aiSize').textContent = `${fmt(aiBrief.split('\n').length)} lines, ${fmt(Math.round(aiBrief.length / 1024))} KB`;
  $('aiPasteMsg').textContent = ''; $('aiPasteMsg').className = 'small';
  $('aiUse').disabled = !parsedPaste();
  aiDialog.showModal();
});
aiDialog.querySelector('.ai-close').addEventListener('click', () => aiDialog.close());
aiDialog.addEventListener('click', (e) => { if (e.target === aiDialog) aiDialog.close(); }); // the backdrop
$('aiCopy').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText(aiBrief); toast('Brief copied: paste it into an AI chat, with your survey files.'); }
  catch {
    // no clipboard permission: select the text so it can be copied by hand
    aiDialog.querySelector('.ai-preview').open = true;
    $('aiText').focus(); $('aiText').select();
    toast('Select all and copy the brief below.');
  }
});
$('aiDownload').addEventListener('click', () => X.download(new Blob([aiBrief], { type: 'text/markdown' }), `${X.baseName(project)}_gcp_brief.md`));
function parsedPaste() {
  const t = $('aiPaste').value.trim();
  if (!t) return null;
  // an AI often wraps the file in a code block
  const body = (t.match(/```[a-z]*\n([\s\S]*?)```/i)?.[1] ?? t).trim();
  const p = parseGcpFile(body);
  return p.points.length ? { body, p } : { body: null, p };
}
$('aiPaste').addEventListener('input', () => {
  const r = parsedPaste(), msg = $('aiPasteMsg');
  $('aiUse').disabled = !r?.body;
  if (!r) { msg.textContent = ''; msg.className = 'small'; return; }
  const axes = { latlon: 'latitude, longitude', en: 'easting, northing' }[r.p.order] || 'coordinates';
  msg.textContent = r.body ? `${r.p.points.length} point(s) read (${axes}${r.p.points.some((x) => x.check) ? `, ${r.p.points.filter((x) => x.check).length} check` : ''}).` : (r.p.warnings[0] || 'No points found.');
  msg.className = `small ${r.body ? 'ok' : 'bad'}`;
});
$('aiUse').addEventListener('click', () => {
  const r = parsedPaste();
  if (!r?.body || busy) return;
  try {
    const kept = project.gcps.filter((g) => g.marks.size).map((g) => g.name);
    project.loadGcpText(r.body, 'points from the AI');
    const still = project.gcps.filter((g) => g.marks.size).length;
    addLog(`Loaded ${project.gcps.length} point(s) from the AI's file${kept.length ? `; marks kept for ${still} of ${kept.length} marked point(s)` : ''}.`);
    if (kept.length && still < kept.length) toast(`Marks kept for ${still} of ${kept.length} points: the others have new names.`, 6000);
    aiDialog.close();
    $('aiPaste').value = '';
    $('cardGcp').open = true;
    showGcpCard();
    const b = L.latLngBounds(project.gcps.map((g) => [g.lat, g.lon]));
    if (b.isValid()) map.fitBounds(b.extend(map.getBounds()).pad(0.05), { maxZoom: 19 });
  } catch (err) { $('aiPasteMsg').textContent = err.message; $('aiPasteMsg').className = 'small bad'; }
});

/** Photo pixel size (m) of a photo, for sizing crops. */
function photoGsd(id) {
  const im = project.ds.images[id], K = project.ds.cameras[im.cam].K;
  return im.gsd > 0 ? im.gsd : Math.max(5, im.C[2] - (project.ds.groundZ ?? 0)) / K.f;
}
/** How much of a photo (full-resolution pixels across) to show around a predicted point. */
function gcpRegion(id, source) {
  const aligned = project.ds.images[id].aligned;
  const m = source === 'survey' ? (aligned ? 8 : 16) : 2;
  return Math.max(96, Math.min(3200, m / photoGsd(id)));
}

function openGcp(g) {
  if (!g || busy) { if (busy) toast('Wait for the current job to finish.'); return; }
  setPicking(false);
  tools.close();
  areaDraw?.close();
  const main = document.querySelector('main');
  // on phones the panel goes away while marking and comes back after, as it was
  if (workspace.dataset.view === 'tools') setView('split');
  const sheet = gcpOpen ? gcpOpen.sheet : !main.classList.contains('sheet-hidden');
  closeGcp(true);
  const pred = project.gcpPredict(g);
  if (!pred.photos.length) { restoreSheet(sheet); toast(`No photo sees ${g.name}. Check the coordinate system of the GCP file.`); return; }
  gcpOpen = { g, pred, sel: (pred.photos.find((p) => !p.marked) || pred.photos[0]).id, zoom: null, view: null, seq: 0, urls: [], thumbs: new Map(), sheet };
  if (matchMedia('(max-width: 800px)').matches) { main.classList.add('sheet-hidden'); setTimeout(() => map.invalidateSize(), 50); }
  map.panTo([g.lat, g.lon]);
  renderGcpPanel();
  showGcpView();
  loadGcpThumbs();
}

function closeGcp(reopening = false) {
  if (!gcpOpen) return;
  const o = gcpOpen;
  for (const u of o.urls) URL.revokeObjectURL(u);
  gcpOpen = null;
  gcpPanel.hidden = true;
  gcpPanel.innerHTML = '';
  showGcpCard();
  if (!reopening) restoreSheet(o.sheet);
}

function restoreSheet(show) {
  const main = document.querySelector('main');
  if (!show || !main.classList.contains('sheet-hidden')) return;
  main.classList.remove('sheet-hidden');
  setTimeout(() => map.invalidateSize(), 50);
}

function renderGcpPanel() {
  const o = gcpOpen, g = o.g;
  gcpPanel.innerHTML = `<header><span>Mark ${esc(g.name)}${g.check ? ' (check point)' : ''}</span><button data-act="close" aria-label="Close" title="Close">✕</button></header>` +
    '<div class="gcp-view"><img alt=""><i class="guess" hidden></i><i class="mark" hidden></i><span class="msg">Loading the photo…</span></div>' +
    '<div class="row wrap"><button class="btn" data-act="out" title="Show more of the photo" aria-label="Zoom out">−</button><button class="btn" data-act="in" title="Zoom in" aria-label="Zoom in">+</button>' +
    '<button class="btn" data-act="unmark">Remove mark</button><button class="btn primary" data-act="next">Next photo ›</button></div>' +
    `<div class="gcp-thumbs">${o.pred.photos.map((p) => { const t = o.thumbs.get(p.id); return `<button data-photo="${p.id}" class="${p.id === o.sel ? 'on' : ''}${g.marks.has(p.id) ? ' marked' : ''}" title="${esc(p.name)}"><span class="img" data-th="${p.id}"${t ? ` style="background-image:url(${t.url})"` : ''}></span><span>${esc(p.name)}</span></button>`; }).join('')}</div>` +
    '<p class="pick-status"></p><div class="row"><button class="btn" data-act="close">Done</button></div>';
  gcpPanel.hidden = false;
  // keep showing the photo while the panel is redrawn
  if (o.viewUrl) { gcpPanel.querySelector('.gcp-view img').src = o.viewUrl; gcpPanel.querySelector('.gcp-view .msg').hidden = true; }
  gcpStatus();
}

function gcpStatus() {
  const o = gcpOpen, n = o.g.marks.size, el = gcpPanel.querySelector('.pick-status');
  if (!el) return;
  el.textContent = `Marked in ${n} of ${o.pred.photos.length} photo${o.pred.photos.length > 1 ? 's' : ''}. ` + (n === 0
    ? 'Tap the centre of the target in the big picture; + and − zoom. The dashed circle is where the app expects it.'
    : n < 3 ? 'Mark it in at least 3 photos, ideally from different flight lines. The guesses in the other photos now come from your marks.'
    : 'That is enough for this point; checking a few more photos does no harm.');
}

async function showGcpView() {
  const o = gcpOpen;
  if (!o) return;
  const p = o.pred.photos.find((x) => x.id === o.sel);
  const mk = o.g.marks.get(p.id);
  o.zoom ??= gcpRegion(p.id, o.pred.source);
  const cu = o.centre?.id === p.id ? o.centre.u : mk ? mk[0] : p.u, cv = o.centre?.id === p.id ? o.centre.v : mk ? mk[1] : p.v;
  o.centre = { id: p.id, u: cu, v: cv };
  const box = gcpPanel.querySelector('.gcp-view');
  const out = Math.round(Math.min(800, Math.max(200, box.clientWidth * Math.min(2, window.devicePixelRatio || 1))));
  const seq = ++o.seq;
  box.querySelector('.msg').hidden = false;
  try {
    const c = await project.photoCrop(p.id, cu, cv, o.zoom, out);
    if (seq !== o.seq || gcpOpen !== o) return;
    const url = URL.createObjectURL(c.blob);
    o.urls.push(url);
    const img = box.querySelector('img');
    img.src = url;
    o.viewUrl = url;
    box.querySelector('.msg').hidden = true;
    o.view = { id: p.id, sx: c.sx, sy: c.sy, size: c.size };
    placeGcpOverlays();
  } catch (e) { report(e); }
}

function placeGcpOverlays() {
  const o = gcpOpen, v = o?.view;
  if (!v) return;
  const box = gcpPanel.querySelector('.gcp-view'), W = box.clientWidth;
  const put = (el, u, vv) => {
    const x = ((u - v.sx) / v.size) * W, y = ((vv - v.sy) / v.size) * W;
    el.hidden = !(x >= 0 && y >= 0 && x <= W && y <= W);
    el.style.left = `${x}px`; el.style.top = `${y}px`;
  };
  const p = o.pred.photos.find((x) => x.id === v.id), mk = o.g.marks.get(v.id);
  const guess = box.querySelector('.guess'), mark = box.querySelector('.mark');
  if (p && !mk) put(guess, p.u, p.v); else guess.hidden = true;
  if (mk) put(mark, mk[0], mk[1]); else mark.hidden = true;
}

/** Thumbnails of the photos around the point (cropped again only when the guess moves). */
async function loadGcpThumbs() {
  const o = gcpOpen;
  if (!o) return;
  // the pool runs a few crops at a time
  await Promise.all(o.pred.photos.map(async (p) => {
    const mk = o.g.marks.get(p.id), u = mk ? mk[0] : p.u, v = mk ? mk[1] : p.v;
    const size = mk ? gcpRegion(p.id, 'marks') * 2 : gcpRegion(p.id, o.pred.source);
    const old = o.thumbs.get(p.id);
    if (old && Math.hypot(old.u - u, old.v - v) < 0.15 * old.size && Math.abs(old.size - size) < 0.3 * size) return;
    try {
      const c = await project.photoCrop(p.id, u, v, size, 144);
      if (gcpOpen !== o) return;
      const url = URL.createObjectURL(c.blob);
      o.urls.push(url);
      o.thumbs.set(p.id, { u, v, size, url });
      const el = gcpPanel.querySelector(`[data-th="${p.id}"]`);
      if (el) el.style.backgroundImage = `url(${url})`;
    } catch { /* a photo that cannot be read: leave it blank */ }
  }));
}

/** After a mark changes: new guesses for the other photos. */
function gcpMarksChanged() {
  const o = gcpOpen;
  const pred = project.gcpPredict(o.g);
  // keep the order the user is working through; add photos that now see it
  const ids = new Set(o.pred.photos.map((p) => p.id));
  const byId = new Map(pred.photos.map((p) => [p.id, p]));
  o.pred = { ...pred, photos: [...o.pred.photos.map((p) => byId.get(p.id) || p), ...pred.photos.filter((p) => !ids.has(p.id))] };
  gcpPanel.querySelectorAll('.gcp-thumbs button').forEach((b) => b.classList.toggle('marked', o.g.marks.has(+b.dataset.photo)));
  if (pred.photos.some((p) => !ids.has(p.id))) { renderGcpPanel(); showGcpView(); }
  placeGcpOverlays();
  gcpStatus();
  loadGcpThumbs();
  drawGcpMarkers();
}

gcpPanel.addEventListener('click', (e) => {
  const o = gcpOpen;
  if (!o) return;
  const view = e.target.closest('.gcp-view');
  if (view && o.view) {
    const r = view.getBoundingClientRect();
    const u = o.view.sx + ((e.clientX - r.left) / r.width) * o.view.size, v = o.view.sy + ((e.clientY - r.top) / r.height) * o.view.size;
    o.g.marks.set(o.view.id, [u, v]);
    gcpMarksChanged();
    return;
  }
  const b = e.target.closest('button');
  if (!b) return;
  if (b.dataset.photo) {
    o.sel = +b.dataset.photo; o.centre = null;
    if (o.g.marks.has(o.sel)) o.zoom = Math.min(o.zoom || 9999, gcpRegion(o.sel, 'marks'));
    gcpPanel.querySelectorAll('.gcp-thumbs button').forEach((x) => x.classList.toggle('on', +x.dataset.photo === o.sel));
    showGcpView();
    return;
  }
  const act = b.dataset.act;
  if (act === 'close') closeGcp();
  else if (act === 'in' || act === 'out') {
    o.zoom = Math.max(48, Math.min(4000, (o.zoom || 400) * (act === 'in' ? 0.5 : 2)));
    // zoom in on the mark, or on the middle of what is shown
    const mk = o.g.marks.get(o.sel);
    if (mk) o.centre = { id: o.sel, u: mk[0], v: mk[1] };
    showGcpView();
  } else if (act === 'unmark') {
    o.g.marks.delete(o.sel);
    gcpMarksChanged();
  } else if (act === 'next') {
    const ps = o.pred.photos, k = ps.findIndex((p) => p.id === o.sel);
    const next = ps.slice(k + 1).find((p) => !o.g.marks.has(p.id)) || ps.slice(0, k).find((p) => !o.g.marks.has(p.id)) || ps[(k + 1) % ps.length];
    o.sel = next.id; o.centre = null;
    o.zoom = o.pred.source === 'survey' ? null : gcpRegion(o.sel, 'marks');
    gcpPanel.querySelectorAll('.gcp-thumbs button').forEach((x) => x.classList.toggle('on', +x.dataset.photo === o.sel));
    gcpPanel.querySelector(`.gcp-thumbs [data-photo="${o.sel}"]`)?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    showGcpView();
  }
});

pickPanel.addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b || b.disabled) return;
  if (b.dataset.act === 'close') setPicking(false);
  else if (b.dataset.act === 'undo') undoPick();
  else if (b.dataset.r) {
    pickR = +b.dataset.r;
    localStorage.setItem('om.pickR', pickR);
    if (pickSpot && !pickBusy) pickAt(pickSpot.latlng);
    else { pickPanel.querySelectorAll('.seg button').forEach((x) => x.classList.toggle('on', +x.dataset.r === pickR)); pickCircle?.setRadius(pickR); }
  } else if (b.dataset.id) choosePhoto(+b.dataset.id);
});
map.on('click', (e) => { if (picking) pickAt(e.latlng); });
$('btnPick').addEventListener('click', () => setPicking(!picking));
$('btnPickUndo').addEventListener('click', undoPick);

function report(e) {
  if (e?.cancelled) return;
  console.error(e);
  addLog(`Error: ${e.message || e}`, 'bad');
  toast(`Something went wrong: ${e.message || e}`, 8000);
}

// ---------------- exports ----------------
const FORMAT3D = { glb: 'glTF', obj: 'OBJ', ply: 'PLY', stl: 'STL' };
async function runExport(kind, say) {
  let msg = '';
  if (kind === 'geotiff') { const size = await X.exportGeoTIFF(project, (f) => { say(`Writing GeoTIFF… ${Math.round(f * 100)}%`); }); msg = `GeoTIFF ${fmt(size / 1048576, 1)} MB (EPSG:3857 with overviews).`; }
  if (kind === 'png') { const r = await X.exportPNG(project); msg = `PNG ${r.w}×${r.h} px (zoom ${r.z}) with world file.`; }
  if (kind === 'kmz') { const r = await X.exportKMZ(project); msg = `KMZ ${fmt(r.size / 1048576, 1)} MB (zoom ${r.z}).`; }
  if (kind === 'dsm') { const r = await X.exportDSM(project); msg = `Elevation model ${fmt(r.res, 2)} m grid, UTM zone ${r.zone}; ${r.abs ? 'heights in the height system of your control points' : r.ref ? `heights above sea level (${r.ref.datum}), lined up with ${r.ref.short}` : 'heights relative to take-off'}.`; }
  if (kind === 'las') {
    // full 3D's points when the 3D model is made that way
    const full = resolveMethod(project, $('meshMethod').value) === 'full';
    const cloud = full ? await fullCloud(project, $('meshDetail').value, (what, f) => say(`${what}… ${Math.round(f * 100)}%`)) : null;
    const r = await X.exportLAS(project, $('cloudFormat').value, cloud);
    msg = `${r.full ? 'Full 3D points' : r.dense ? 'Dense point cloud' : 'Tie points (build with a dense point cloud for more)'}: ${fmt(r.n)} points, ${r.format.toUpperCase()}, ${fmt(r.size / 1048576, 1)} MB, UTM zone ${r.zone}${r.south ? 'S' : 'N'} (EPSG:${(r.south ? 32700 : 32600) + r.zone})${r.offset ? ` less ${r.offset[0]} E, ${r.offset[1]} N (noted in the file)` : ''}; ${r.abs ? 'heights in the height system of your control points' : 'heights relative to take-off'}.`;
  }
  if (kind === 'mesh') {
    const r = await X.exportMesh(project, { format: $('meshFormat').value, detail: $('meshDetail').value, method: $('meshMethod').value }, (what, f) => say(`${what}… ${Math.round(f * 100)}%`));
    msg = `3D model (${FORMAT3D[r.format]}${r.format === 'obj' ? ', zip' : ''}, ${r.kind === 'full' ? 'full 3D' : 'height map'}): ${fmt(r.nt)} triangles ${r.kind === 'full' ? 'from' : 'on'} a ${fmt(r.step * 100)} cm ${r.kind === 'full' ? 'voxel grid' : 'grid'}, ${fmt(r.size / 1048576, 1)} MB${r.tex ? `, texture ${fmt(r.tex[0])} × ${fmt(r.tex[1])} px` : ''}${r.base != null ? `, a closed solid on a base at ${fmt(r.base, 1)} m` : ''}. Coordinates: UTM zone ${r.zone}${r.south ? 'S' : 'N'} (EPSG:${r.epsg}) less ${r.offset[0]} E, ${r.offset[1]} N, noted in the file; ${r.abs ? 'heights in the height system of your control points' : 'heights relative to take-off'}.`;
  }
  if (kind === 'splats') {
    const r = await X.exportSplats(project, { quality: activeQuality() }, (what, f) => say(`${what}… ${Math.round(f * 100)}%`));
    msg = `Gaussian splats (.ply, for splat viewers and editors): ${fmt(r.n)} splats, ${fmt(r.size / 1048576, 1)} MB. Coordinates: UTM zone ${r.zone}${r.south ? 'S' : 'N'} (EPSG:${r.epsg}) less ${r.offset[0]} E, ${r.offset[1]} N, noted in the file, z up.`;
  }
  if (kind === 'tiles') { const r = await X.exportTiles(project); msg = `${fmt(r.count)} tiles, ${fmt(r.size / 1048576, 1)} MB.`; }
  if (kind === 'cameras') X.exportCameras(project);
  if (kind === 'report') await X.exportReport(project);
  return msg || 'Downloaded.';
}
document.querySelectorAll('[data-export]').forEach((btn) => btn.addEventListener('click', async () => {
  if (busy) return;
  const kind = btn.dataset.export;
  if (kind !== 'report' && kind !== 'cameras' && !project.map) { toast('Build the map first.'); return; }
  if (kind === 'report' && !project.analysis) { toast('Check the photos first.'); return; }
  const st = $('exportStatus');
  setBusy(true, 'Preparing download…');
  st.textContent = 'Preparing download…';
  try { st.textContent = await runExport(kind, (t) => { st.textContent = t; }); } catch (e) { report(e); st.textContent = ''; } finally { setBusy(false); }
}));

// the 3D model and point cloud choices, kept between visits
const EXPORT3D = 'om.export3d';
const KEPT3D = ['meshFormat', 'meshMethod', 'meshDetail', 'cloudFormat'];
try { const o = JSON.parse(localStorage.getItem(EXPORT3D) || '{}'); for (const id of KEPT3D) if (o[id] && [...$(id).options].some((op) => op.value === o[id])) $(id).value = o[id]; } catch {}
const save3d = () => { try { localStorage.setItem(EXPORT3D, JSON.stringify(Object.fromEntries(KEPT3D.map((id) => [id, $(id).value])))); } catch {} };
for (const id of KEPT3D) $(id).addEventListener('change', save3d);
const GENERATIONS = ['adaptive', 'adaptivePlus', 'meshReady', 'superDetail'];
// Only reuse a legacy preset while its saved result is valid. Never train it.
function activeQuality() {
  if (project.savedQuality && splatMade(project, project.savedQuality, !!project.splatShorten)) return project.savedQuality;
  project.splatShorten = false;
  return GENERATIONS.includes(project.trainingQuality) ? project.trainingQuality : 'adaptive';
}

// ---------------- 3D view ----------------
viewer3d = initViewer3d({
  els: { root: $('view3d') }, getProject: () => project, fmt, report,
  detail: { get: () => $('meshDetail').value, set: (v) => { $('meshDetail').value = v; save3d(); } },
  method: { get: () => $('meshMethod').value, set: (v) => { $('meshMethod').value = v; save3d(); } },
  splatQuality: { get: activeQuality, set: (quality) => {
    project.savedQuality = null;
    project.splatShorten = false;
    project.trainingQuality = quality;
  } },
  splatShorten: { get: () => !!project.splatShorten },
  onDownload: async (say, show) => {
    if (busy) return;
    if (project.splatFile?.kind === 'mesh') { X.download(project.splatFile.file, project.splatFile.name); return; }
    setBusy(true);
    // (Photoreal shown: its splats, the .ply with their place)
    if (show === 'splats' && !project.scan && !project.splatFile) {
      if (!splatMade(project, activeQuality())) { setBusy(false); say('Make the splats first: Make splats in the card.'); return; }
      try { say(await runExport('splats', say)); } catch (e) { report(e); say(''); } finally { setBusy(false); }
      return;
    }
    // (a scan's splats only once made: making them is asked for in Photoreal, never by a download)
    if (project.scan && !splatMade(project, activeQuality())) { setBusy(false); say('Make the splats first: Photoreal, then Make splats.'); return; }
    if (project.splatFile) { try { const r = await X.exportSplats(project); say(`Splats as placed (.ply): ${fmt(r.n)}, ${fmt(r.size / 1048576, 1)} MB.`); } catch (e) { report(e); say(''); } finally { setBusy(false); } return; }
    try { say(project.scan ? await exportScanSplats(say) : await runExport('mesh', say)); } catch (e) { report(e); say(''); } finally { setBusy(false); }
  },
  onSave: (say) => saveProjectFile(say),
});
$('btn3d').addEventListener('click', () => { if (busy) return; if (!project.map) { toast('Build the map first.'); return; } viewer3d.open(); });
// sharing the splats shown to the shared gallery (js/gallery.js): a compact .splat copy (a model file: as it is)
$('v3Share').hidden = !galleryURL();
$('v3Share').addEventListener('click', async () => {
  if (busy) return;
  const sf = project.splatFile;
  try {
    const picture = () => viewer3d?.snapshot?.(640, 480) ?? null;
    if (sf?.kind === 'mesh') { if (await shareDialog({ name: sf.name, blob: sf.file, picture })) toast('Shared to the gallery: open it in the Splat viewer.', 6000); return; }
    let S, n, name;
    if (sf?.placed?.S) { ({ S, n } = sf.placed); name = sf.name; }
    else {
      if (!splatMade(project, activeQuality())) { toast('Make the splats first: Photoreal, then Make splats.'); return; }
      ({ S, n } = await splatModel(project, activeQuality()));
      name = `${(project.scan?.name || 'site').replace(/[^\w.-]+/g, '_')}_${new Date().toISOString().slice(0, 10)}.splat`;
    }
    const { writeDotSplat } = await import('./splatfile.js');
    const r = await shareDialog({ name, blob: null, compact: () => writeDotSplat(S, n), compactSize: 32 * n, picture, frame: sf?.frame || (!project.scan && project.ds?.frame) });
    if (r?.access === 'unlisted') toast('Unlisted link created.',6000);
    else if (r) { addLog(`Shared ${r.name} to the gallery (${fmt(r.size / 1048576, 1)} MB).`, 'ok'); toast('Shared to the gallery: open it in the Splat viewer.', 6000); }
  } catch (e) { report(e); }
});
// the flight that took the photos, replayed in the flight simulator over what was made from them
async function replayFlight(mine = 'model') {
  const { replayProject } = await import('./mission/replayproject.js');
  const { splatKey } = await import('./model3d.js');
  await replayProject(project, { toast, mine, splat: splatKeyOf(activeQuality(), project.splatShorten ? 1 : 0) });
}
$('btnFlight').addEventListener('click', () => { if (!project.ds) { toast('Load photos first.'); return; } replayFlight('model'); });
$('v3Flight').addEventListener('click', () => {
  const s = viewer3d.state();
  // (the 3D view let go first: the simulator draws its own, and a phone has room for one)
  viewer3d.close();
  replayFlight(s.show === 'splats' ? 'splats' : 'model');
});

// ---------------- project files ----------------
// The whole project saved to a file (projectfile.js: the map, the results, the 3D models and
// splats, the 3D view), to open again here in moments. The photos are not in it.
const isProjectFile = (f) => /\.omproj(\.zip)?$/i.test(f.name);
// (iPhone and iPad: the file picker greys out a type it does not know, so let it offer any file)
if (/iPhone|iPad|iPod/.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1)) { $('pickProject').removeAttribute('accept'); $('pickSplats').removeAttribute('accept'); $('pickFiles').removeAttribute('accept'); }
function setProjectStatus(t) { $('projectStatus').textContent = t; $('projectStatus').hidden = !t; }
function photosHere(what) {
  if (!project.opened) return true;
  const miss = enabledImages(project.ds).filter((im) => !project.files.get(im.id)).length;
  if (!miss) return true;
  toast(`${what} needs the photos (${miss} missing): add the photo folder again (Choose folder, or drop it here). The project file keeps the results, not the photos.`, 9000);
  return false;
}
/** The app's settings kept with a project. */
function projectUI() {
  return {
    app: APP_VERSION, preset, mapOpts: mapOpts(), zoom: $('zoomSel').value,
    export3d: { ...Object.fromEntries(KEPT3D.map((id) => [id, $(id).value])), splatQuality: activeQuality() }, shorten: !!project.splatShorten,
    view3d: viewer3d?.state() || null,
  };
}
function applyProjectUI(ui) {
  if (ui.preset && PRESETS[ui.preset]) setPreset(ui.preset);
  const o = ui.mapOpts;
  if (o) {
    for (const [k, id] of [['edges', 'optEdges'], ['gaps', 'optGaps'], ['gapColor', 'optGapColor'], ['dense', 'optDense'], ['filter', 'optFilter'], ['drawOn', 'optDrawOn']]) {
      if (o[k] != null && (!$(id).options || [...$(id).options].some((op) => op.value === o[k]))) $(id).value = o[k];
    }
    if (typeof o.seams === 'boolean') $('optSeams').checked = o.seams;
    if (typeof o.trueOrtho === 'boolean') $('optTrueOrtho').checked = o.trueOrtho;
    mapOptsChanged();
  }
  for (const id of KEPT3D) { const v = ui.export3d?.[id]; if (v && [...$(id).options].some((op) => op.value === v)) $(id).value = v; }
  save3d();
  const saved = project.cache3d?.splats || {};
  const preferred = splatKeyOf(ui.export3d?.splatQuality, ui.shorten);
  const key = saved[preferred] ? preferred : saved.adaptive ? 'adaptive' : Object.keys(saved)[0];
  project.trainingQuality = GENERATIONS.includes(ui.export3d?.splatQuality) ? ui.export3d.splatQuality : 'adaptive';
  project.savedQuality = key?.split('+')[0];
  project.splatShorten = !!key?.endsWith('+short');
}
/** Ask where to save first (while the click still counts), then make the file. */
async function pickSaveTarget(name) {
  if (!window.showSaveFilePicker) return null;
  try {
    return await window.showSaveFilePicker({ suggestedName: name, types: [{ description: 'OrthoMapper project', accept: { 'application/zip': ['.omproj'] } }] });
  } catch (e) {
    if (e.name === 'AbortError') return false;
    return null; // (refused: downloaded instead)
  }
}
async function saveProjectFile(say = setProjectStatus) {
  if (busy) { toast('Wait for the current step to finish, or cancel it.'); return; }
  if (!project.ds) { toast('Add photos first.'); return; }
  const name = (project.opened?.name?.replace(/\.omproj(\.zip)?$/i, '') || X.baseName(project)) + '.omproj';
  if (project.cache3d?.splatRun && !project.cache3d.splatRun.done) { toast('Wait for splat training to finish.'); return; }
  setBusy(true);
  $('v3Save').disabled = true;
  let resume;
  const t0 = performance.now();
  try {
    const target = await pickSaveTarget(name);
    if (target === false) return;
    const ui = projectUI();
    if (project.mobile || project.lowMem) {
      project.pool.recycle();
      resume = viewer3d.pauseForSave();
      say('Preparing project file…');
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    const r = await saveProject(project, ui, (what, f) => say(`${what}… ${Math.round(f * 100)}%`));
    if (r.classes.length) console.warn('Project file: kept as plain data:', r.classes.join(', '));
    if (r.note) addLog(r.note, 'warn');
    say('Saving the file…');
    if (target) { const w = await target.createWritable(); await w.write(r.blob); await w.close(); rememberProject(target).then(renderRecent); } else X.download(r.blob, name);
    const c = project.cache3d || {}, has = [c.mesh || c.fullMesh ? '3D model' : '', c.cloud ? '3D points' : '', ...Object.keys(c.splats || {}).map(splatKeyName)].filter(Boolean);
    const msg = `Saved ${target?.name || name}: ${fmt(r.size / 1048576, 1)} MB, ${fmt(r.tiles)} map tiles${has.length ? `, ${has.join(', ')}` : ''}, in ${fmt((performance.now() - t0) / 1000, 1)} s. Open it again with Open project (the photos are not in it).`;
    addLog(msg, 'ok');
    say(msg);
  } catch (e) { report(e); say('Save failed. Your open project is still available.'); }
  finally { $('v3Save').disabled = false; setBusy(false); resume?.(); }
}
async function openProjectFile(file, handle = null) {
  if (busy) { toast('Wait for the current step to finish, or cancel it.'); return; }
  if (project.map && !confirm(`Open ${file.name}? The project open now is closed (save it first to keep it).`)) return;
  startOver();
  setBusy(true);
  const t0 = performance.now();
  let ok = false, ui = null;
  try {
    const r = await loadProject(project, file, (what, f) => setProjectStatus(`${what}… ${Math.round(f * 100)}%`));
    ui = r.ui;
    applyProjectUI(ui);
    showProject();
    if (ui.zoom && [...$('zoomSel').options].some((op) => op.value === ui.zoom)) $('zoomSel').value = ui.zoom;
    const c = project.cache3d || {}, has = [c.mesh || c.fullMesh ? '3D model' : '', ...Object.keys(c.splats || {}).map(splatKeyName)].filter(Boolean);
    const msg = `Opened ${file.name} (saved ${new Date(r.head.saved).toLocaleString()}): ${fmt(r.head.photos)} photos, ${fmt(project.store.count)} map tiles${has.length ? `, ${has.join(', ')}` : ''}, in ${fmt((performance.now() - t0) / 1000, 1)} s.`;
    addLog(msg, 'ok');
    setProjectStatus(msg);
    ok = true;
    if (handle) rememberProject(handle).then(renderRecent);
  } catch (e) { report(e); setProjectStatus(''); startOver(); } finally { setBusy(false); }
  // straight back into the 3D view when it was open
  if (ok && ui?.view3d?.open && project.map && project.recon) viewer3d.open(ui.view3d);
  else if (ok && project.map) toast('Project opened. The 3D view opens from the results card.');
}
/** The project's photos, tick boxes, map and results on screen (after opening a project file). */
function showProject() {
  showInputSummary();
  photoNote();
  drawPhotoLayers();
  fitToPhotos();
  $('inputActions').hidden = false;
  $('cardBuild').hidden = !project.ds.ok;
  $('areaBox').hidden = !project.ds.ok;
  showAreaInfo();
  areaDraw.redraw();
  fillZoomOptions();
  if (project.analysis) renderQuality();
  if (project.recon?.points?.n) {
    pointsLayer = makePointLayer(project.recon.points, frame());
    if ($('lyrPoints').checked) pointsLayer.addTo(procLayers);
  }
  if (project.map) { showOrtho(project.map.z, false); showResult(); }
  showGcpCard();
  tools.refresh();
}
/** Photos added to a project opened from a file: matched to its photos. */
function photosBack(files) {
  const r = project.relinkPhotos(files);
  if (!r.matched && !r.have) { toast(r.other ? 'Those photos are not this project\'s. To map them, use Start over first.' : 'No photos there.', 8000); return; }
  addLog(`Photos added back: ${r.have} of ${r.total} of the project's photos are here${r.other ? ` (${r.other} other photo(s) left out)` : ''}.`, r.have === r.total ? 'ok' : 'warn');
  showInputSummary();
  toast(r.have === r.total ? 'All the photos are back: you can carry on processing.' : `${r.have} of ${r.total} of the project's photos found.`);
}
// (Chrome and Edge on a computer: the browser's own file picker, whose file the app can remember)
$('pickProject').addEventListener('click', async (e) => {
  if (!canRemember()) return;
  e.preventDefault();
  if (busy) { toast('Wait for the current step to finish, or cancel it.'); return; }
  try {
    const [h] = await window.showOpenFilePicker({ types: [{ description: 'OrthoMapper project', accept: { 'application/octet-stream': ['.omproj'] } }] });
    openProjectFile(await h.getFile(), h);
  } catch (err) { if (err.name !== 'AbortError') report(err); }
});
/** Recent project files (where the browser lets the app remember them): one click to open again. */
function displayRecovery(info) {
  $('splatRecovery').hidden = !info;
  if (info) $('recoveryInfo').textContent = `Previous local backup · ${fmt(info.n)} splats · ${new Date(info.saved).toLocaleString()}. Open the matching project first to restore them into it.`;
}
recoveryInfo().then(displayRecovery).catch(() => {});
$('clearRecovery').onclick = async () => {
  if (busy || !confirm('Remove the latest splat backup from this browser? Your project files are unchanged.')) return;
  try { await clearRecovery(); displayRecovery(null); } catch (err) { report(err); }
};
$('recoverSplats').onclick = async () => {
  if (busy || (project.cache3d?.splatRun && !project.cache3d.splatRun.done)) return;
  setBusy(true);
  try {
    const { info, res } = await readRecovery();
    if (info.key && info.key === await projectKey(project)) {
      const cache = (project.cache3d ||= {}).splats ||= {};
      if (cache.adaptive && cache.adaptive.res.recoveredAt !== info.saved &&
          !confirm('Replace the open Adaptive splats with the local backup? Saved files are unchanged.')) return;
      cache.adaptive = { r: project.recon, res, short: 0, cap: project.photoCap || 0 };
      project.savedQuality = 'adaptive';
      project.splatShorten = false;
      viewer3d.forget();
      await viewer3d.open({ show: 'splats' });
    } else {
      if (project.ds || project.scan || project.splatFile) {
        toast('Open the matching project first or start a new project to recover the splats on their own.', 8000);
        return;
      }
      const file = new File([writeSplatPLY(res.S, res.n, { H: res.H })], 'Recovered.ply');
      setBusy(false);
      await openSplatFile(file, { ...res, kind: 'splats', name: file.name, frame: info.frame || null, up: 'z' });
      if (project.splatFile?.placed) await viewer3d.open();
    }
  } catch (err) { report(err); } finally { setBusy(false); }
};
async function renderRecent() {
  const box = $('recentProjects'), list = await recentProjects();
  box.hidden = !list.length;
  box.innerHTML = list.length ? '<span class="muted small">Recent:</span>' + list.map((r, i) => `<button type="button" class="btn small" data-recent="${i}" title="${esc(r.name)}, saved or opened ${esc(new Date(r.when).toLocaleString())}">${esc(r.name.replace(/\.omproj$/i, ''))}</button>`).join('') : '';
  box.querySelectorAll('[data-recent]').forEach((b) => b.addEventListener('click', async () => {
    const r = list[+b.dataset.recent];
    if (busy) { toast('Wait for the current step to finish, or cancel it.'); return; }
    try { openProjectFile(await fileOf(r.handle), r.handle); } catch (e) {
      if (e.name === 'NotFoundError') { await forgetProject(r.handle); renderRecent(); toast(`${r.name} is no longer where it was (moved or deleted). Open it with Open project.`, 8000); } else report(e);
    }
  }));
}
renderRecent();
$('pickProject').addEventListener('change', (e) => {
  const f = e.target.files[0];
  e.target.value = '';
  if (f) openProjectFile(f);
});
document.querySelectorAll('[data-save-project]').forEach((b) => b.addEventListener('click', () => saveProjectFile()));

// ---------------- measuring and analysing ----------------
let camsHeldByTools = false;
const tools = initTools({
  L, map, getProject: () => project, fmt, esc, toast, report,
  beforeOpen: () => { setPicking(false); closeGcp(); areaDraw?.close(); },
  // camera dots would catch the taps while drawing
  onDrawing: (on) => {
    if (on) { camsHeldByTools = procLayers.hasLayer(layers.cams); if (camsHeldByTools) procLayers.removeLayer(layers.cams); }
    else { if (camsHeldByTools && $('lyrCams').checked && !picking) layers.cams.addTo(procLayers); camsHeldByTools = false; }
  },
});

// ---------------- the area to map ----------------
// Draw (or load) the part of the flight to map: only the photos that see it are processed.
areaDraw = initAreaDraw({
  L, map, parent: procLayers, getProject: () => project, fmt,
  beforeOpen: () => { setPicking(false); closeGcp(); tools.close(); },
  onPreview: (sel) => { areaPreview = sel; drawPhotoLayers(); },
  onChange: (sel) => areaChanged(sel),
});
function showAreaInfo() {
  if (!project.ds?.ok) return;
  const sel = project.area ? project.areaSelection() : null;
  $('areaInfo').textContent = sel ? areaDraw.summary(sel) : 'All of it';
  $('btnArea').textContent = project.area ? 'Edit area' : 'Draw area';
  $('btnAreaClear').hidden = !project.area;
}
function areaChanged(sel) {
  showAreaInfo();
  addLog(project.area ? `Area to map: ${areaDraw.summary(sel)} will be processed.` : 'Mapping all of the flight: every photo will be processed.');
  if (project.analysis) { project.reanalyse(); renderQuality(); }
  else if (!$('cardQuality').hidden) renderPhotoGrid();
  drawPhotoLayers();
  fillZoomOptions();
  areaDraw.redraw();
  if (project.map) toast('Build the map again to map the new area.');
}
$('btnArea').addEventListener('click', () => { if (!busy) { if (workspace.dataset.view === 'tools') setView('split'); areaDraw.open(); } });
$('btnAreaClear').addEventListener('click', () => { if (!busy) areaDraw.set(null); });
$('pickArea').addEventListener('change', async (e) => {
  const f = e.target.files[0];
  e.target.value = '';
  if (!f || busy || !project.ds?.ok) return;
  try {
    const ll = /\.(geo)?json$/i.test(f.name) ? geojsonArea(JSON.parse(await f.text())) : await readAreaFile(f);
    const sel = project.areaSelection(ll);
    if (!sel || sel.used < 2) { toast(`No photos see the area in ${f.name}: is it the right file?`); return; }
    areaDraw.set(ll);
  } catch (err) { toast(`${f.name}: ${err.message || err}`); }
});

// ---------------- survey plan (PDF) and QGIS package ----------------
const planDlg = initPlanDialog({ getProject: () => project, tools, toast, report, isBusy: () => busy, setBusy });
$('btnPlan').addEventListener('click', () => { if (busy) return; if (!project.map) { toast('Build the map first.'); return; } planDlg.open(); });

// ---------------- tabs & layout ----------------
let planner = null;
function setTab(tab) {
  document.querySelectorAll('.tabs button').forEach((b) => { const on = b.dataset.tab === tab; b.classList.toggle('on', on); b.setAttribute('aria-selected', on); });
  $('process').hidden = tab !== 'process';
  $('plan').hidden = tab !== 'plan';
  if (tab === 'plan') {
    if (workspace.dataset.view === 'tools') setView('split');
    areaDraw?.close();
    map.removeLayer(procLayers);
    if (!planner) planner = initPlanner(map, L, { toast, getProject: () => project, log: addLog, splatKey: () => { const c = project?.cache3d?.splats; if (!c) return null; const k = splatKeyOf(activeQuality(), project.splatShorten ? 1 : 0); return c[k] ? k : null; } });
    planner.show();
  } else {
    planner?.hide();
    procLayers.addTo(map);
  }
  tools.setEnabled(tab === 'process');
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
  if (view !== 'map') workspace.classList.remove('sheet-hidden');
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
new MutationObserver(() => {
  syncDrawing();
  if (!$('drawTools').hidden && (narrow() || workspace.dataset.view === 'tools')) setView(narrow() ? 'map' : 'split');
}).observe($('mDraw'), { attributes:true, attributeFilter:['aria-pressed'] });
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

// a splat file from a link (the splat viewer's ↗ Open in OrthoMapper): opened as a splat-file project
{
  const q = new URLSearchParams(location.search), u = q.get('splat');
  const local = q.get('private');
  if (/^[a-f0-9-]{36}$/.test(local || '')) (async () => {
    history.replaceState(null, '', location.pathname);
    try {
      const res = await (await caches.open('om-private-sites')).match('./private/'+local);
      if (!res) throw Error('Private model unavailable in this browser.');
      const item = JSON.parse(decodeURIComponent(res.headers.get('x-info')));
      const file = new File([await res.blob()], item.name);
      await openSplatFile(file, item.origin ? await (await import('./compact.js')).located(file,item.origin) : null);
    } catch (e) { report(e); }
  })();
  else if (u && /^https?:\/\//i.test(u)) (async () => {
    try {
      toast('Downloading the splats…', 60000);
      const r = await fetch(u);
      if (!r.ok) throw new Error(`Could not download the splats (${r.status})`);
      const b = await r.blob(), name = (q.get('name') || decodeURIComponent(new URL(u).pathname.split('/').pop()) || 'splats.ply').replace(/[^\w.\- ()]+/g, '_');
      history.replaceState(null, '', location.pathname);
      $('toast').hidden = true;
      const file = new File([b], name);
      if (q.has('origin') && /\.splat$/i.test(name)) {
        const { located } = await import('./compact.js');
        await openSplatFile(file, await located(file, JSON.parse(q.get('origin'))));
      } else await openSplatFile(file);
    } catch (e) { report(e); }
  })();
}

// test hook for automated end-to-end runs
window.__om = { get project() { return project; }, build, setPreset, addFiles, map };

// for scripting and debugging from the browser console
window.orthomapper = {
  get project() { return project; },
  map,
  get gcpView() { return gcpOpen?.view ? { ...gcpOpen.view, sel: gcpOpen.sel, source: gcpOpen.pred.source } : null; },
  tools,
  plan: planDlg,
};

// a build the browser ended last time (see crumbCheck)
crumbCheck();

import { initReview } from './review.js';
initReview(map, L, procLayers, () => project, points => {
  if (busy || !confirm('Replace the planner boundary with this suggested area? Check terrain, clearance and flight settings before use.')) return;
  setTab('plan');
  planner.reviewArea(points);
});
