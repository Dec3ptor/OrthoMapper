// Mission planner tab: draw an area, set flight parameters, preview lines, export KMZ/KML.
import { DRONES, footprintAt, heightForGsd } from './drones.js';
import { planMission } from './planner.js';
import { buildMissionKmz, readMissionKmz, areaKml, readAreaFile } from './wpml.js';
import { download } from '../exports.js';

const $ = (id) => document.getElementById(id);
const fmt = (n, d = 0) => (n == null || !isFinite(n) ? '–' : Number(n).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));
const COLORS = ['#ff3d00', '#2979ff', '#00c853', '#d500f9', '#ffab00', '#00b8d4'];
const KEY = 'om.planner';

export function initPlanner(map, L, { toast }) {
  const group = L.layerGroup();
  const planLayer = L.layerGroup().addTo(group);
  let area = [];
  let markers = [];
  let poly = null;
  let drawing = false;
  let plan = null;
  let placeholder = null;

  // ---- drones ----
  const sel = $('mDrone');
  sel.innerHTML = Object.entries(DRONES).map(([k, d]) => `<option value="${k}">${d.name}</option>`).join('');
  const saved = JSON.parse(localStorage.getItem(KEY) || '{}');
  const fields = ['mAlt', 'mFront', 'mSide', 'mAngle', 'mMargin', 'mSpeed', 'mPitch', 'mTrigger', 'mMaxWp', 'mBattery'];
  sel.value = saved.drone && DRONES[saved.drone] ? saved.drone : 'mini5pro';
  for (const f of fields) if (saved[f] != null && saved[f] !== '') $(f).value = saved[f];
  $('mCross').checked = !!saved.cross;
  if (Array.isArray(saved.area)) area = saved.area;
  const drone = () => DRONES[sel.value];
  function droneChanged(resetDefaults) {
    const d = drone();
    $('mDroneNote').textContent = d.note;
    if (resetDefaults || !$('mMaxWp').value) $('mMaxWp').value = d.maxWaypoints;
    if (resetDefaults || !$('mBattery').value) $('mBattery').value = d.battery;
    if (resetDefaults) $('mTrigger').value = d.app === 'pilot2' ? 'distance' : 'waypoint';
    $('mExportFly').hidden = d.app !== 'fly';
    syncGsd();
  }
  sel.addEventListener('change', () => { placeholder = null; $('mPlaceholderInfo').textContent = ''; droneChanged(true); replan(); });

  // ---- height <-> GSD ----
  function syncGsd() { const h = +$('mAlt').value; if (h > 0) $('mGsd').value = (footprintAt(drone(), h).gsd * 100).toFixed(2); }
  $('mAlt').addEventListener('input', () => { syncGsd(); replan(); });
  $('mGsd').addEventListener('input', () => { const g = +$('mGsd').value; if (g > 0) $('mAlt').value = Math.round(heightForGsd(drone(), g / 100)); replan(); });
  for (const f of fields.filter((x) => x !== 'mAlt')) $(f).addEventListener('input', replan);
  $('mCross').addEventListener('change', replan);

  // ---- area editing ----
  function redrawArea() {
    for (const m of markers) group.removeLayer(m);
    markers = [];
    if (poly) group.removeLayer(poly);
    poly = area.length >= 2 ? L.polygon(area, { color: '#d81b60', weight: 2, fillOpacity: 0.08, interactive: false }).addTo(group) : null;
    area.forEach((p, i) => {
      const m = L.marker(p, { draggable: true, icon: L.divIcon({ className: 'vertex', iconSize: [14, 14] }), title: `Point ${i + 1}` }).addTo(group);
      m.on('drag', (e) => { area[i] = [e.latlng.lat, e.latlng.lng]; poly?.setLatLngs(area); });
      m.on('dragend', () => { save(); replan(); });
      m.on('click', () => { if (drawing || area.length > 3) { area.splice(i, 1); redrawArea(); replan(); } });
      markers.push(m);
    });
  }
  function onMapClick(e) {
    if (!drawing) return;
    area.push([e.latlng.lat, e.latlng.lng]);
    redrawArea(); replan();
  }
  map.on('click', onMapClick);
  $('mDraw').addEventListener('click', () => {
    drawing = !drawing;
    $('mDraw').setAttribute('aria-pressed', String(drawing));
    $('mDraw').textContent = drawing ? 'Finish drawing' : 'Draw area';
    $('mDraw').classList.toggle('primary', !drawing);
    map.getContainer().style.cursor = drawing ? 'crosshair' : '';
    if (drawing && area.length >= 3) toast('Click the map to add more points; click a point to remove it.');
  });
  $('mClear').addEventListener('click', () => { area = []; redrawArea(); replan(); });
  $('mImport').addEventListener('change', async (e) => {
    const f = e.target.files[0];
    e.target.value = '';
    if (!f) return;
    try { area = await readAreaFile(f); redrawArea(); replan(); map.fitBounds(L.latLngBounds(area).pad(0.2)); }
    catch (err) { toast(`Could not read the area: ${err.message}`); }
  });
  $('mLocate').addEventListener('click', () => map.locate({ setView: true, maxZoom: 17 }));
  map.on('locationerror', () => toast('Location not available.'));

  // ---- plan ----
  let timer = null;
  function replan() { clearTimeout(timer); timer = setTimeout(doPlan, 120); save(); }
  function params() {
    const num = (id) => ($(id).value === '' ? null : +$(id).value);
    return {
      drone: drone(), height: num('mAlt') || 80, front: (num('mFront') ?? 80) / 100, side: (num('mSide') ?? 70) / 100,
      angle: num('mAngle'), margin: num('mMargin') ?? 0, speed: num('mSpeed'), pitch: num('mPitch') ?? -90,
      trigger: $('mTrigger').value, crosshatch: $('mCross').checked, maxWaypoints: num('mMaxWp'), battery: num('mBattery'),
    };
  }
  function doPlan() {
    planLayer.clearLayers();
    plan = area.length >= 3 ? planMission(area, params()) : null;
    const st = $('mStats');
    if (!plan) {
      st.innerHTML = '<p class="muted small" style="grid-column:1/-1">Outline an area on the map to see the flight plan.</p>';
      $('mAdvice').innerHTML = ''; $('mMissions').innerHTML = '';
      return;
    }
    const T = plan.total;
    const stat = (l, v) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`;
    st.innerHTML = stat('area', `${fmt(plan.area / 10000, 2)} ha`) + stat('resolution', `${fmt(plan.footprint.gsd * 100, 2)} cm/px`) +
      stat('photos', fmt(T.photos)) + stat('waypoints', fmt(T.waypoints)) + stat('flight time', `${fmt(T.time / 60, 0)} min`) +
      stat('missions', plan.missions.length) + stat('speed', `${fmt(plan.speed, 1)} m/s`) + stat('line spacing', `${fmt(plan.lineSpacing, 1)} m`) +
      stat('photo spacing', `${fmt(plan.photoSpacing, 1)} m`);
    $('mAdvice').innerHTML = plan.advice.map((x) => `<li class="${x.level}">${x.text}</li>`).join('');
    plan.missions.forEach((m, k) => {
      const col = COLORS[k % COLORS.length];
      L.polyline(m.waypointsLL.map((w) => [w.lat, w.lon]), { color: col, weight: 2.5, opacity: 0.95 }).addTo(planLayer);
      if (m.waypointsLL.length <= 1500) for (const w of m.waypointsLL) L.circleMarker([w.lat, w.lon], { radius: 2.5, color: col, weight: 1, fillOpacity: 1, interactive: false }).addTo(planLayer);
      const s = m.waypointsLL[0];
      L.marker([s.lat, s.lon], { icon: L.divIcon({ className: '', html: `<div style="background:${col};color:#fff;border-radius:10px;padding:0 6px;font-weight:700;font-size:12px;white-space:nowrap">Start ${plan.missions.length > 1 ? k + 1 : ''}</div>`, iconAnchor: [0, 22] }), interactive: false }).addTo(planLayer);
    });
    $('mMissions').innerHTML = plan.missions.length > 1 ? plan.missions.map((m, k) =>
      `<div class="mission-row"><span class="sw" style="background:${COLORS[k % COLORS.length]}"></span>Mission ${k + 1}: ${m.waypointsLL.length} waypoints, ${m.photos} photos, ~${fmt(m.time / 60)} min <button class="btn small" data-m="${k}">KMZ</button></div>`).join('') : '';
    $('mMissions').querySelectorAll('[data-m]').forEach((b) => b.addEventListener('click', () => exportMission(+b.dataset.m)));
  }

  async function exportMission(k) {
    if (!plan) { toast('Outline an area first.'); return; }
    const m = plan.missions[k];
    const d = drone();
    try {
      const ph = placeholder && (placeholder.app === d.app) ? placeholder : null;
      const r = await buildMissionKmz(m, plan, d, ph, { name: `Mapping ${k + 1}` });
      const name = ph?.uuid && k === 0 ? `${ph.uuid}.kmz` : `orthomapper_mission${plan.missions.length > 1 ? `_${k + 1}of${plan.missions.length}` : ''}.kmz`;
      download(r.blob, name);
      toast(ph?.uuid && k === 0 ? `Saved as ${name}: copy it over the placeholder file.` : `Saved ${name}.`);
    } catch (e) { toast(`Export failed: ${e.message}`); }
  }
  $('mExportKmz').addEventListener('click', async () => {
    if (!plan) { toast('Outline an area first.'); return; }
    for (let k = 0; k < plan.missions.length; k++) await exportMission(k);
  });
  $('mExportKml').addEventListener('click', () => {
    if (area.length < 3) { toast('Outline an area first.'); return; }
    download(new Blob([areaKml(area)], { type: 'application/vnd.google-earth.kml+xml' }), 'mapping_area.kml');
  });
  $('mPlaceholder').addEventListener('change', async (e) => {
    const f = e.target.files[0];
    e.target.value = '';
    if (!f) return;
    try {
      placeholder = await readMissionKmz(await f.arrayBuffer(), f.name);
      const d = drone();
      if (placeholder.drone) { d.wpml = { ...d.wpml, drone: placeholder.drone.drone, droneSub: placeholder.drone.droneSub }; }
      $('mPlaceholderInfo').innerHTML = `Loaded <b>${f.name}</b>: ${placeholder.app === 'fly' ? 'DJI Fly' : 'DJI Pilot'} format, drone code ${placeholder.drone ? `${placeholder.drone.drone}/${placeholder.drone.droneSub}` : 'unknown'}, ${placeholder.waypoints} waypoint(s).` +
        (placeholder.uuid ? ` The download will be named <code>${placeholder.uuid}.kmz</code>.` : ' Rename the download to the placeholder’s file name.');
    } catch (err) { placeholder = null; $('mPlaceholderInfo').textContent = `Could not read it: ${err.message}`; }
  });

  function save() {
    const o = { drone: sel.value, cross: $('mCross').checked, area };
    for (const f of fields) o[f] = $(f).value;
    localStorage.setItem(KEY, JSON.stringify(o));
  }

  droneChanged(!saved.drone);
  redrawArea();
  doPlan();

  return {
    show() { group.addTo(map); if (area.length >= 3) map.fitBounds(L.latLngBounds(area).pad(0.2)); },
    hide() { map.removeLayer(group); if (drawing) $('mDraw').click(); },
  };
}
