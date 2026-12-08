// Mission planner tab: draw an area, set flight parameters, preview lines, export KMZ/KML.
import { DRONES, footprintAt, heightForGsd } from './drones.js';
import { planMission } from './planner.js';
import { terrariumDem, geoTiffDem } from './terrain.js';
import { buildMissionKmz, readMissionKmz, areaKml, readAreaFile } from './wpml.js';
import { download } from '../exports.js';

const $ = (id) => document.getElementById(id);
const fmt = (n, d = 0) => (n == null || !isFinite(n) ? '–' : Number(n).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));
const COLORS = ['#ff3d00', '#2979ff', '#00c853', '#d500f9', '#ffab00', '#00b8d4'];
const KEY = 'om.planner';

// presets: the fields they set (others stay as they are)
const PRESETS = {
  quick: { mPattern: 'grid', mFront: 75, mSide: 65, mPitch: -90, mAlt: 80, mHover: 0, mTerrain: 'off' },
  detail: { mPattern: 'grid', mFront: 80, mSide: 75, mPitch: -90, mAlt: 50, mTrigger: 'waypoint', mHover: 1, mTerrain: 'off' },
  trees: { mPattern: 'grid', mFront: 85, mSide: 75, mPitch: -90, mAlt: 80, mTrigger: 'waypoint', mHover: 0 },
  oblique: { mPattern: 'oblique', mFront: 80, mSide: 70, mPitch: -60, mAlt: 60, mTrigger: 'waypoint', mHover: 1, mTerrain: 'off' },
  orbit: { mPattern: 'orbit', mFront: 85, mPitch: -90, mAlt: 40, mMargin: 15, mHover: 1, mTerrain: 'off' },
  hills: { mPattern: 'grid', mFront: 80, mSide: 70, mPitch: -90, mAlt: 80, mTrigger: 'waypoint', mHover: 0, mTerrain: 'online' },
};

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
  const fields = ['mPreset', 'mPattern', 'mAlt', 'mFront', 'mSide', 'mAngle', 'mMargin', 'mSpeed', 'mPitch', 'mTrigger', 'mHover', 'mTerrain', 'mMaxWp', 'mBattery'];
  sel.value = saved.drone && DRONES[saved.drone] ? saved.drone : 'mini5pro';
  if (saved.cross && !saved.mPattern) saved.mPattern = 'double'; // the old crosshatch switch
  for (const f of fields) if (saved[f] != null && saved[f] !== '') $(f).value = saved[f];
  if (Array.isArray(saved.area)) area = saved.area;
  let takeoff = Array.isArray(saved.takeoff) ? saved.takeoff : null;
  let takeoffMarker = null, placingTakeoff = false;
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
  for (const f of fields.filter((x) => !['mAlt', 'mPreset', 'mTerrain'].includes(x))) $(f).addEventListener('input', () => { $('mPreset').value = 'custom'; replan(); });
  $('mAlt').addEventListener('input', () => { $('mPreset').value = 'custom'; });
  $('mPreset').addEventListener('change', () => {
    const P = PRESETS[$('mPreset').value];
    if (!P) return;
    for (const [k, v] of Object.entries(P)) $(k).value = v;
    syncGsd(); terrainChanged(); replan();
  });

  // ---- following the ground ----
  let dem = null, demKey = '', demFile = null, demBusy = null;
  function showTakeoff() {
    if (takeoffMarker) { group.removeLayer(takeoffMarker); takeoffMarker = null; }
    if ($('mTerrain').value === 'off' || !takeoff) return;
    takeoffMarker = L.marker(takeoff, { draggable: true, title: 'Take-off point', icon: L.divIcon({ className: '', html: '<div style="background:#111;color:#fff;border:2px solid #fff;border-radius:50%;width:24px;height:24px;line-height:20px;text-align:center;font-weight:700;font-size:13px">H</div>', iconSize: [24, 24], iconAnchor: [12, 12] }) }).addTo(group);
    takeoffMarker.on('dragend', (e) => { const p = e.target.getLatLng(); takeoff = [p.lat, p.lng]; save(); retryTerrain(); });
  }
  function terrainChanged() {
    const mode = $('mTerrain').value;
    $('mTerrainOpts').hidden = mode === 'off';
    $('mDemBtn').hidden = mode !== 'file';
    $('mAltLabel').textContent = mode === 'off' ? 'Height above take-off (m)' : 'Height above ground (m)';
    if (mode !== 'off' && !takeoff && area.length) takeoff = area[0].slice();
    showTakeoff();
    retryTerrain();
  }
  $('mTerrain').addEventListener('change', () => { $('mPreset').value = 'custom'; terrainChanged(); replan(); });
  $('mTakeoffBtn').addEventListener('click', () => {
    placingTakeoff = !placingTakeoff;
    $('mTakeoffBtn').textContent = placingTakeoff ? 'Click the map…' : 'Set take-off point';
    map.getContainer().style.cursor = placingTakeoff ? 'crosshair' : '';
  });
  $('mDem').addEventListener('change', (e) => {
    const f = e.target.files[0];
    e.target.value = '';
    if (!f) return;
    demFile = f; demKey = ''; dem = null; updateTerrain();
  });
  // the box the heights are needed over: the area, the take-off point and room for orbits and run-outs
  function demBox() {
    const pts = takeoff ? area.concat([takeoff]) : area;
    if (pts.length < 3) return null;
    let s = Math.min(...pts.map((p) => p[0])), n = Math.max(...pts.map((p) => p[0])), w = Math.min(...pts.map((p) => p[1])), e = Math.max(...pts.map((p) => p[1]));
    const padM = 150 + (+$('mMargin').value || 0) + (+$('mAlt').value || 0), dLat = padM / 111320, dLon = padM / (111320 * Math.cos((((s + n) / 2) * Math.PI) / 180));
    return [[s - dLat, w - dLon], [n + dLat, e + dLon]];
  }
  // after an error, a new take-off point or source tries again
  function retryTerrain() { if (!dem) demKey = ''; updateTerrain(); }
  const inside = (b, o) => b && o && b[0][0] >= o[0][0] && b[0][1] >= o[0][1] && b[1][0] <= o[1][0] && b[1][1] <= o[1][1];
  let demBoxLoaded = null;
  const demWanted = () => ($('mTerrain').value === 'file' ? (demFile ? `file:${demFile.name}:${demFile.size}` : '') : 'online');
  // heights are loaded when the source changes or the area grows past what was loaded
  const demStale = () => $('mTerrain').value !== 'off' && demBox() && !demBusy && !(demKey === demWanted() && inside(demBox(), demBoxLoaded));
  async function updateTerrain() {
    const mode = $('mTerrain').value, info = $('mTerrainInfo');
    if (mode === 'off') { dem = null; return; }
    const box = demBox();
    if (!box) { info.textContent = 'Outline the area first.'; return; }
    if (mode === 'file' && !demFile) { info.textContent = 'Load a GeoTIFF height map of the site (from a survey, or this app’s own height map export).'; dem = null; replan(); return; }
    const key = demWanted();
    if (key === demKey && inside(box, demBoxLoaded)) { replan(); return; }
    const mine = (demBusy = {});
    if (key !== demKey) dem = null;
    info.textContent = 'Loading heights…';
    try {
      // fetch a little more than needed so small edits do not reload
      const grow = (b, f) => { const dl = (b[1][0] - b[0][0]) * f, dn = (b[1][1] - b[0][1]) * f; return [[b[0][0] - dl, b[0][1] - dn], [b[1][0] + dl, b[1][1] + dn]]; };
      const want = grow(box, 0.25);
      const d = mode === 'file' ? await geoTiffDem(demFile, want) : await terrariumDem(want);
      if (mine !== demBusy) return;
      demBusy = null;
      dem = d; demKey = key; demBoxLoaded = want;
      info.textContent = `Heights from ${d.source}${d.resolution ? `, about ${Math.round(d.resolution)} m per sample` : ''}. Drag the H marker to where you will take off.`;
    } catch (err) {
      if (mine !== demBusy) return;
      demBusy = null;
      dem = null; demKey = key; demBoxLoaded = box; // do not retry on every edit; changing the source or moving H retries
      info.textContent = mode === 'file' ? `Could not read the height map: ${err.message}` : `Could not load online heights (${err.message}). Check the connection, or load a height map file.`;
    }
    replan();
  }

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
    if (placingTakeoff) {
      takeoff = [e.latlng.lat, e.latlng.lng];
      $('mTakeoffBtn').click();
      save(); showTakeoff(); retryTerrain();
      return;
    }
    if (!drawing) return;
    area.push([e.latlng.lat, e.latlng.lng]);
    redrawArea(); replan();
  }
  map.on('click', onMapClick);
  $('mDraw').addEventListener('click', () => {
    drawing = !drawing;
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
      trigger: $('mTrigger').value, pattern: $('mPattern').value, hover: num('mHover') || 0, maxWaypoints: num('mMaxWp'), battery: num('mBattery'),
      terrain: $('mTerrain').value !== 'off' && dem && takeoff ? { at: dem.at, takeoff, source: dem.source, bare: !!dem.bare } : null,
    };
  }
  function triggerUi() {
    const orbit = $('mPattern').value === 'orbit', stop = orbit || $('mTrigger').value === 'waypoint';
    $('mTrigger').disabled = orbit;
    $('mHoverRow').hidden = !stop;
    $('mTriggerNote').textContent = orbit ? 'An orbit always stops at each photo, turned to the centre.'
      : stop ? 'The drone stops, (optionally) pauses, shoots and moves on: slower, but every photo is sharp and undistorted.'
        : drone().shutter === 'rolling' ? 'This camera has a rolling shutter: photos taken while moving are slightly skewed, which shows as small misalignments in the map.' : '';
  }
  function doPlan() {
    triggerUi();
    if ($('mTerrain').value !== 'off' && !takeoff && area.length >= 3) { takeoff = area[0].slice(); showTakeoff(); }
    if (demStale()) { updateTerrain(); }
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
    const heightStat = plan.terrain ? stat('height above take-off', `${fmt(Math.min(...plan.missions.flatMap((m) => m.waypointsLL.map((w) => w.height ?? plan.height))))}–${fmt(plan.maxHeight)} m`) : '';
    st.innerHTML = stat('area', `${fmt(plan.area / 10000, 2)} ha`) + stat('resolution', `${fmt(plan.footprint.gsd * 100, 2)} cm/px`) +
      stat('photos', fmt(T.photos)) + stat('waypoints', fmt(T.waypoints)) + stat('flight time', `${fmt(T.time / 60, 0)} min`) +
      stat('missions', plan.missions.length) + stat('speed', `${fmt(plan.speed, 1)} m/s`) + (plan.orbit ? stat('radius', `${fmt(plan.orbit.radius)} m`) + stat('camera pitch', `${plan.pitch}°`) : stat('line spacing', `${fmt(plan.lineSpacing, 1)} m`)) +
      stat('photo spacing', `${fmt(plan.photoSpacing, 1)} m`) + heightStat;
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
    const o = { drone: sel.value, area, takeoff };
    for (const f of fields) o[f] = $(f).value;
    localStorage.setItem(KEY, JSON.stringify(o));
  }

  droneChanged(!saved.drone);
  redrawArea();
  terrainChanged();
  doPlan();

  return {
    show() { group.addTo(map); if (area.length >= 3) map.fitBounds(L.latLngBounds(area).pad(0.2)); },
    hide() { map.removeLayer(group); if (drawing) $('mDraw').click(); },
  };
}
