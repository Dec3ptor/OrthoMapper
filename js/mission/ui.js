// Mission planner tab: draw an area, add flights (orbits, grids…) flown in turn, set each one's
// parameters, preview the route, export KMZ/KML.
import { DRONES, footprintAt, heightForGsd } from './drones.js';
import { planFlights, PATTERNS, GROUND_CLEAR } from './planner.js';
import { terrariumDem, geoTiffDem } from './terrain.js';
import { lidarGround } from '../lidar.js';
import { buildMissionKmz, readFlyPlaceholders, flyFolderZip, newMissionId, onePlacemark, areaKml, readAreaFile } from './wpml.js';
import { download } from '../exports.js';
import { routePreview } from './preview.js';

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
  hills: { mPattern: 'grid', mFront: 80, mSide: 70, mPitch: -90, mAlt: 80, mTrigger: 'waypoint', mHover: 0, mTerrain: 'lidar' },
  // 3D models and splats: views from many heights and angles. A preset with flights sets them all.
  // A building: a low orbit looking across at it, a higher one looking down (each a photo every 6–8°,
  // the height no more than doubling), then a cross-hatch with the camera tilted for the roofs and
  // what is round it. A wider area: an oblique cross-hatch (four directions) and a straight-down grid.
  splat: {
    mTerrain: 'off',
    flights: [
      { mPattern: 'orbit', mAlt: 25, mPitch: -30, mFront: 90, mMargin: 15, mHover: 1 },
      { mPattern: 'orbit', mAlt: 45, mPitch: -50, mFront: 88, mMargin: 25, mHover: 1 },
      { mPattern: 'oblique', mAlt: 60, mPitch: -60, mFront: 80, mSide: 70, mMargin: 10, mTrigger: 'waypoint', mHover: 1 },
    ],
  },
  splatwide: {
    mTerrain: 'off',
    flights: [
      { mPattern: 'oblique', mAlt: 60, mPitch: -45, mFront: 80, mSide: 70, mMargin: 10, mTrigger: 'waypoint', mHover: 1 },
      { mPattern: 'grid', mAlt: 80, mPitch: -90, mFront: 80, mSide: 70, mMargin: 10, mTrigger: 'waypoint', mHover: 1 },
    ],
  },
};

export function initPlanner(map, L, { toast, getProject = () => null, log = () => {}, splatKey = () => null }) {
  const group = L.layerGroup();
  const planLayer = L.layerGroup().addTo(group);
  let area = [];
  let markers = [];
  let poly = null;
  let drawing = false;
  let plan = null, planErr = null, lastPlanErr = '';
  let placeholder = null;

  // ---- drones ----
  const sel = $('mDrone');
  sel.innerHTML = Object.entries(DRONES).map(([k, d]) => `<option value="${k}">${d.name}</option>`).join('');
  const saved = JSON.parse(localStorage.getItem(KEY) || '{}');
  // DJI Fly placeholders (see below) and the mission files made ahead to send
  let flySlots = Array.isArray(saved.flySlots) ? saved.flySlots.filter((q) => q?.uuid) : [];
  let sendFiles = [], sendTimer = null, sendGen = 0;
  const fields = ['mPreset', 'mPattern', 'mAlt', 'mFront', 'mSide', 'mAngle', 'mMargin', 'mSpeed', 'mPitch', 'mTrigger', 'mHover', 'mTerrain', 'mMaxWp', 'mBattery', 'mEnd'];
  sel.value = saved.drone && DRONES[saved.drone] ? saved.drone : 'mini5pro';
  if (saved.cross && !saved.mPattern) saved.mPattern = 'double'; // the old crosshatch switch
  for (const f of fields) if (saved[f] != null && saved[f] !== '') $(f).value = saved[f];
  // ---- the flights, flown in turn: each its own settings; the form shows the one chosen (cur) ----
  const FLIGHT = ['mPreset', 'mPattern', 'mAlt', 'mFront', 'mSide', 'mAngle', 'mMargin', 'mSpeed', 'mPitch', 'mTrigger', 'mHover'];
  const readFlight = () => Object.fromEntries(FLIGHT.map((f) => [f, $(f).value]));
  const writeFlight = (F) => { for (const f of FLIGHT) if (F[f] != null) $(f).value = F[f]; };
  // (a flight set up on the 3D site keeps what the form has no field for: x… — its outline, wall, shots, name)
  const extras = (F) => Object.fromEntries(Object.entries(F || {}).filter(([k]) => k[0] === 'x'));
  const plain = (F) => Object.fromEntries(Object.entries(F || {}).filter(([k]) => k[0] !== 'x'));
  let flights = Array.isArray(saved.flights) && saved.flights.length ? saved.flights : [readFlight()];
  let cur = Math.max(0, Math.min(flights.length - 1, saved.cur | 0));
  writeFlight(flights[cur]);
  if (Array.isArray(saved.area)) area = saved.area;
  let takeoff = Array.isArray(saved.takeoff) ? saved.takeoff : null;
  let takeoffMarker = null, placingTakeoff = false;
  // the take-off spots saved (phone GPS, on the map, where the photo flight started), and the one chosen
  let spots = Array.isArray(saved.spots) ? saved.spots.filter((q) => isFinite(q?.lat) && isFinite(q?.lon)) : [];
  let spotId = saved.spot ?? null;
  const spotLayer = L.layerGroup().addTo(map);
  const drone = () => DRONES[sel.value];
  function droneChanged(resetDefaults) {
    const d = drone();
    $('mDroneNote').textContent = d.note;
    if (resetDefaults || !$('mMaxWp').value) $('mMaxWp').value = d.maxWaypoints;
    if (resetDefaults || !$('mBattery').value) $('mBattery').value = d.battery;
    if (resetDefaults) $('mTrigger').value = d.app === 'pilot2' ? 'distance' : 'waypoint';
    $('mExportFly').hidden = d.app !== 'fly';
    $('mExportFlyNew').hidden = d.app !== 'fly';
    syncGsd();
  }
  sel.addEventListener('change', () => { droneChanged(true); applySlots(); replan(); });

  // ---- height <-> GSD ----
  function syncGsd() { const h = +$('mAlt').value; if (h > 0) $('mGsd').value = (footprintAt(drone(), h).gsd * 100).toFixed(2); }
  $('mAlt').addEventListener('input', () => { syncGsd(); replan(); });
  $('mGsd').addEventListener('input', () => { const g = +$('mGsd').value; if (g > 0) $('mAlt').value = Math.round(heightForGsd(drone(), g / 100)); replan(); });
  for (const f of fields.filter((x) => !['mAlt', 'mPreset', 'mTerrain', 'mEnd'].includes(x))) $(f).addEventListener('input', () => { $('mPreset').value = 'custom'; replan(); });
  $('mEnd').addEventListener('change', replan);
  $('mAlt').addEventListener('input', () => { $('mPreset').value = 'custom'; });
  $('mPreset').addEventListener('change', () => {
    const key = $('mPreset').value, P = PRESETS[key];
    if (!P) return;
    const { flights: set, ...fieldsOf } = P;
    for (const [k, v] of Object.entries(fieldsOf)) $(k).value = v;
    if (set) {
      // a preset of several flights: they replace the plan's flights (each from the one being edited)
      const base = readFlight();
      flights = set.map((f) => ({ ...base, ...Object.fromEntries(Object.entries(f).map(([k, v]) => [k, String(v)])), mPreset: key }));
      cur = 0;
      writeFlight(flights[0]);
      fitRoute = true;
      toast(`${flights.length} flights set up: ${flights.map(flightName).join(', then ')}. Tap one in the list below to change it.`);
    }
    syncGsd(); terrainChanged(); renderFlights(); replan();
  });

  // ---- following the ground ----
  let dem = null, demKey = '', demFile = null, demBusy = null;
  function showTakeoff() {
    if (takeoffMarker) { group.removeLayer(takeoffMarker); takeoffMarker = null; }
    if (($('mTerrain').value === 'off' && !siteM && !spots.length) || !takeoff) { drawSpots(); return; }
    takeoffMarker = L.marker(takeoff, { draggable: true, title: 'Take-off point', icon: L.divIcon({ className: '', html: '<div style="background:#111;color:#fff;border:2px solid #fff;border-radius:50%;width:24px;height:24px;line-height:20px;text-align:center;font-weight:700;font-size:13px">H</div>', iconSize: [24, 24], iconAnchor: [12, 12] }) }).addTo(group);
    takeoffMarker.on('dragend', (e) => { const p = e.target.getLatLng(); setTakeoff([p.lat, p.lng], 'map'); });
    drawSpots();
  }
  function terrainChanged() {
    const mode = $('mTerrain').value;
    $('mTerrainOpts').hidden = mode === 'off';
    $('mDemBtn').hidden = mode !== 'file';
    $('mAltLabel').textContent = mode === 'off' ? 'Height above take-off (m)' : 'Height above ground (m)';
    if (mode !== 'off' && !takeoff && area.length) setTakeoff(area[0].slice(), 'map', { quiet: true });
    showTakeoff();
    retryTerrain();
  }
  $('mTerrain').addEventListener('change', () => { $('mPreset').value = 'custom'; terrainChanged(); replan(); });
  function placeTakeoff(on) {
    placingTakeoff = on;
    $('mTkMap').textContent = on ? 'Tap the map…' : 'Set on the map';
    map.getContainer().style.cursor = on ? 'crosshair' : '';
  }
  $('mTkMap').addEventListener('click', () => placeTakeoff(!placingTakeoff));

  // ---- take-off spots ----
  const SRC_NAME = { map: 'On the map', photos: 'Photo flight start' };
  /**
   * Take off from ll: from the map (one spot, moved each time), where the photos started (one spot),
   * a saved spot (spot: its id) or a new GPS spot ({ gps: { name, acc, n } }). quiet: no replan.
   */
  function setTakeoff(ll, src, { id = null, gps = null, quiet = false } = {}) {
    let s = id != null ? spots.find((q) => q.id === id) : null;
    if (!s && gps) { s = { id: Date.now(), name: gps.name, lat: ll[0], lon: ll[1], acc: gps.acc, n: gps.n, src: 'gps', t: Date.now() }; spots.push(s); }
    if (!s && src && SRC_NAME[src]) {
      s = spots.find((q) => q.src === src);
      if (!s) { s = { id: Date.now(), name: SRC_NAME[src], src }; spots.push(s); }
      // (moved: a height measured for where it was no longer holds)
      if (s.cal && Math.hypot((s.lat - ll[0]) * 111320, (s.lon - ll[1]) * 111320 * Math.cos((ll[0] * Math.PI) / 180)) > 1) delete s.cal;
      s.lat = ll[0]; s.lon = ll[1]; s.t = Date.now();
    }
    if (!s) return;
    spotId = s.id; takeoff = [s.lat, s.lon];
    if (quiet) { renderSpots(); return; }
    save(); showTakeoff(); retryTerrain(); replan(); renderSpots();
  }
  /** The ground's height at each spot, all from one source (the site model where it covers them all, else the elevation data). */
  function spotHeights() {
    // (the map's heights are from where the photo flight took off: that spot is 0 even off the map)
    const inModel = (q) => siteM && siteM.at(q.lat, q.lon), zModel = (q) => calZ(q) ?? inModel(q)?.ground ?? (q.src === 'photos' ? 0 : null);
    const model = { src: 'the site’s 3D model', z: zModel, slope: (q, r) => spread(q, r, (la, lo) => siteM.at(la, lo)?.ground) };
    if (siteM && spots.every((q) => zModel(q) != null)) return model;
    if (dem) return { src: `the elevation data (${dem.source})`, z: (q) => dem.at(q.lat, q.lon), slope: (q, r) => spread(q, r, (la, lo) => dem.at(la, lo)) };
    if (siteM) return model;
    return null;
  }
  // (how much the ground varies within r metres: what the GPS's error does to the height)
  function spread(q, r, at) {
    const zs = [];
    for (let k = 0; k <= 8; k++) {
      const a = (k / 8) * 2 * Math.PI, rr = k === 8 ? 0 : r;
      const z = at(q.lat + (rr * Math.cos(a)) / 111320, q.lon + (rr * Math.sin(a)) / (111320 * Math.cos(q.lat * Math.PI / 180)));
      if (z != null && isFinite(z)) zs.push(z);
    }
    return zs.length > 1 ? Math.max(...zs) - Math.min(...zs) : null;
  }
  const signed = (d) => `${d >= 0 ? '+' : '−'}${Math.abs(d).toFixed(1)} m`;
  function renderSpots() {
    const sel = $('mTkList'), cur = spots.find((q) => q.id === spotId) || null, H = spotHeights();
    const zc = cur && H ? H.z(cur) : null;
    sel.innerHTML = (cur ? '' : '<option value="">(none chosen)</option>') + spots.map((q) => {
      const z = H && cur && q !== cur ? H.z(q) : null, d = z != null && zc != null ? ` · ground ${signed(z - zc)}` : '';
      return `<option value="${q.id}">${esc(q.name)}${q.acc ? ` (±${Math.round(q.acc)} m)` : ''}${d}</option>`;
    }).join('');
    sel.value = cur ? String(cur.id) : '';
    $('mTkDel').disabled = !cur;
    const info = $('mTkInfo');
    if (!cur) { info.textContent = takeoff ? '' : 'No take-off point chosen: the simulator starts at the first waypoint.'; return; }
    let t = `<b>${esc(cur.name)}</b>: ${cur.lat.toFixed(6)}, ${cur.lon.toFixed(6)}${cur.acc ? ` (phone GPS, ±${Math.round(cur.acc)} m from ${cur.n || 1} reading${cur.n > 1 ? 's' : ''})` : ''}. `;
    const cz = calZ(cur);
    if (cz != null) t += `Its height was measured with the drone: <b>${signed(cz)}</b> in the map’s heights (level with the photo flight’s take-off is 0; from ${cur.cal.n} photo${cur.cal.n > 1 ? 's' : ''}${cur.cal.spread != null ? `, within ${cur.cal.spread.toFixed(2)} m of each other` : ''}). `;
    else if (cur.cal) t += 'Its height was measured with the drone on another map. ';
    if (cur.src === 'photos') t += 'Where the first photo was taken; its height is the photo flight’s take-off height, which the map’s heights are measured from (the drone’s own log keeps where it actually took off). ';
    if (H) {
      const others = spots.filter((q) => q !== cur).map((q) => [q, H.z(q)]).filter(([, z]) => z != null && zc != null);
      if (zc == null) t += siteM ? 'It is outside the mapped site: its ground height is not known, so it is taken as level with where the photo flight started. ' : '';
      else {
        const unknown = spots.filter((q) => q !== cur && H.z(q) == null);
        if (unknown.length) t += `${unknown.map((q) => esc(q.name)).join(', ')}: outside the mapped site, so ${unknown.length > 1 ? 'their' : 'its'} height is not known. `;
        if (others.length) t += `The ground at the others, from ${H.src}: ${others.map(([q, z]) => `${esc(q.name)} ${signed(z - zc)}`).join(', ')}. Taking off at one of those instead, the whole flight would be that much higher (+) or lower (−). `;
        const v = cur.acc ? H.slope(cur, cur.acc) : null;
        if (v != null && v > 0.5) t += `Within the GPS's ±${Math.round(cur.acc)} m the ground varies by ${v.toFixed(1)} m: take off on the flattest spot there. `;
      }
    } else if (spots.length > 1) t += 'Turn on <i>Follow the ground</i> or use a mapped site to compare the spots’ heights. ';
    if (cur.acc > 10) t += 'The GPS fix was rough: try again in the open, away from buildings and trees. ';
    info.innerHTML = t;
  }
  // a spot's take-off height measured with the drone (calibration photos), on this project's map
  const frameKeyOf = (pr) => (pr?.ds?.frame ? `${pr.ds.frame.lat0.toFixed(7)},${pr.ds.frame.lon0.toFixed(7)}` : null);
  function calZ(q) { const k = q?.cal && frameKeyOf(getProject()); return k && q.cal.frameKey === k ? q.cal.z : null; }
  function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]); }
  // the other saved spots on the map: small dots, tap one to take off there
  function drawSpots() {
    spotLayer.clearLayers();
    if (!takeoffMarker) return;
    for (const q of spots) {
      if (q.id === spotId) continue;
      L.marker([q.lat, q.lon], { title: `Take off from ${q.name}`, icon: L.divIcon({ className: '', html: '<div style="background:#fff;color:#111;border:2px solid #111;border-radius:50%;width:18px;height:18px;line-height:14px;text-align:center;font-weight:700;font-size:10px">H</div>', iconSize: [18, 18], iconAnchor: [9, 9] }) })
        .on('click', () => setTakeoff([q.lat, q.lon], null, { id: q.id })).addTo(spotLayer);
    }
  }
  $('mTkList').addEventListener('change', (e) => { const q = spots.find((s) => String(s.id) === e.target.value); if (q) setTakeoff([q.lat, q.lon], null, { id: q.id }); });
  $('mTkDel').addEventListener('click', () => {
    const i = spots.findIndex((q) => q.id === spotId);
    if (i < 0) return;
    spots.splice(i, 1);
    const next = spots[spots.length - 1];
    if (next) setTakeoff([next.lat, next.lon], null, { id: next.id });
    else { spotId = null; takeoff = null; save(); showTakeoff(); replan(); renderSpots(); }
  });
  // ---- the take-off height measured with the drone: a calibration flight, then its photos (calib.js) ----
  $('mTkCalFly').addEventListener('click', async () => {
    const pr = getProject(), cur = spots.find((q) => q.id === spotId);
    if (!cur) { toast('Choose the take-off point first (save it with GPS where you will stand).'); return; }
    if (!pr?.recon || !pr.map || pr.scan) { toast('Open the project of the mapped site first (the Map tab): the photos are checked against its map.'); return; }
    const { projectShots } = await import('./replayproject.js');
    const { calibShots } = await import('./calib.js');
    // over the map: the take-off spot itself when the photos' flight flew near it, else the nearest photo's spot
    const ph = projectShots(pr), k = Math.cos((cur.lat * Math.PI) / 180);
    const en = (la, lo) => [(lo - cur.lon) * 111320 * k, (la - cur.lat) * 111320], ll = (e, n) => [cur.lat + n / 111320, cur.lon + e / (111320 * k)];
    let P = [0, 0], dmin = Infinity;
    for (const q of ph) { const p = en(q.lat, q.lon), d = Math.hypot(p[0], p[1]); if (d < dmin) { dmin = d; P = p; } }
    if (dmin < 25) P = [0, 0];
    if (dmin > 500) { toast('This take-off point is far from the mapped site (over 500 m).'); return; }
    const shots = calibShots([0, 0], P).map((q) => { const [lat, lon] = ll(q.e, q.n); return { lat, lon, height: q.height, heading: q.heading, pitch: q.pitch, dist: q.height }; });
    const d = 12 / 111320, outline = [[-d, -d / k], [-d, d / k], [d, d / k], [d, -d / k]].map(([a, b]) => { const c = ll(P[0], P[1]); return [c[0] + a, c[1] + b]; });
    addFlights([{ mPattern: 'shots', mTrigger: 'waypoint', mHover: 2, mAlt: 40, mPitch: -90, mSpeed: '', xShots: shots, xArea: outline, xName: `calibration from ${cur.name}` }]);
    toast(`Calibration flight added: take off exactly at “${cur.name}”, fly it, then load its photos here.`);
  });
  $('mTkCalPhotos').addEventListener('change', async (e) => {
    const files = [...e.target.files];
    e.target.value = '';
    if (!files.length) return;
    const pr = getProject(), cur = spots.find((q) => q.id === spotId), info = $('mTkCalInfo');
    if (!cur) { info.textContent = 'Choose the take-off point the photos were flown from first.'; return; }
    if (!pr?.recon || !pr.map || pr.scan) { info.textContent = 'Open the project of the mapped site first (the Map tab): the photos are checked against its map.'; return; }
    $('mTkCalBtn').classList.add('busy');
    try {
      const { takeoffFromPhotos } = await import('./calib.js');
      const zGuess = siteM?.at(cur.lat, cur.lon)?.ground ?? 0;
      const R = await takeoffFromPhotos(files, pr, { zGuess, onStatus: (t) => { info.textContent = t; } });
      const lines = R.photos.map((p) => (p.fail ? `${esc(p.name)}: not used: ${esc(p.fail)}.`
        : `${esc(p.name)}: take-off ${signed(p.z)} (from ${p.relAlt.toFixed(1)} m up; found ${Math.hypot(p.moved[0], p.moved[1]).toFixed(1)} m from its GPS position, ${p.n} points, ±${Math.max(0.01, p.sz).toFixed(2)} m)${R.best && !R.best.used.includes(p) ? ' — left out: too far from the others' : ''}.`));
      const B = R.best;
      if (!B) { info.innerHTML = `Could not measure it. ${lines.join('<br>')}`; return; }
      const times = R.photos.filter((p) => p.time).map((p) => p.time);
      const span = times.length > 1 ? (Math.max(...times) - Math.min(...times)) / 60000 : 0;
      cur.cal = { z: B.z, spread: B.spread, n: B.n, frameKey: R.frameKey, t: Date.now() };
      save(); renderSpots(); replan();
      const head = `<b>${esc(cur.name)}: ${signed(B.z)}</b> in the map’s heights (0 = the photo flight’s take-off), from ${B.n} photo${B.n > 1 ? 's' : ''}${B.spread != null ? ` within ${B.spread.toFixed(2)} m of each other` : ''}. Saved with the spot: flights from it are worked out from this height.`;
      const ag = R.agree, agTxt = ag ? ` This map’s own ${ag.n} photos stray ±${ag.sd.toFixed(2)} m from their barometer heights${ag.sd > 0.4 ? ' (its heights lean or bend a little): the measurement is only about that good here. Ground control points, or a map from a bigger grid flight, make both better' : ''}.` : '';
      const warn = span > 30 ? ' <b>These photos span more than 30 minutes:</b> if they are from different flights (another take-off), load each flight’s photos on its own.' : '';
      info.innerHTML = `${head}${agTxt}${warn}<br>${lines.join('<br>')}`;
    } catch (err) {
      info.textContent = `Could not measure it: ${err.message}`;
    } finally { $('mTkCalBtn').classList.remove('busy'); }
  });
  // where the phone is: GPS readings for up to 20 s (done sooner once good), the best averaged
  let gpsWatch = null;
  $('mTkGps').addEventListener('click', () => {
    const btn = $('mTkGps');
    if (gpsWatch) { gpsWatch.finish(); return; }
    if (!navigator.geolocation) { toast('This browser cannot read the phone’s position.'); return; }
    const fixes = [], t0 = Date.now();
    let id = null, timer = null;
    const stop = () => { navigator.geolocation.clearWatch(id); clearTimeout(timer); gpsWatch = null; btn.textContent = 'Save where I am (GPS)'; };
    const finish = () => {
      stop();
      if (!fixes.length) { toast('No GPS position yet: try again in the open, with location allowed for this site.'); return; }
      const best = Math.min(...fixes.map((f) => f.acc)), use = fixes.filter((f) => f.acc <= 1.5 * best + 1);
      let w = 0, la = 0, lo = 0;
      for (const f of use) { const k = 1 / (f.acc * f.acc); w += k; la += f.lat * k; lo += f.lon * k; }
      const d = new Date(), name0 = `Here ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
      const name = (window.prompt('Name this take-off spot', name0) || name0).trim().slice(0, 40) || name0;
      setTakeoff([la / w, lo / w], null, { gps: { name, acc: best, n: use.length } });
      if (takeoffMarker) map.panTo(takeoff);
      toast(`Saved “${name}” (±${Math.round(best)} m) and chosen for take-off.`);
    };
    gpsWatch = { finish };
    btn.textContent = 'Reading GPS… (tap to save now)';
    id = navigator.geolocation.watchPosition((p) => {
      const c = p.coords;
      fixes.push({ lat: c.latitude, lon: c.longitude, acc: Math.max(1, c.accuracy || 50) });
      const best = Math.min(...fixes.map((f) => f.acc));
      btn.textContent = `±${Math.round(best)} m, ${fixes.length} reading${fixes.length > 1 ? 's' : ''}… (tap to save now)`;
      if (Date.now() - t0 > 8000 && fixes.length >= 5 && best <= 4) finish();
    }, (err) => { stop(); toast(err.code === 1 ? 'Location is not allowed for this site: allow it in the browser’s settings.' : `No GPS position: ${err.message}`); }, { enableHighAccuracy: true, maximumAge: 0, timeout: 30000 });
    timer = setTimeout(finish, 20000);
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
  const demWanted = () => ($('mTerrain').value === 'file' ? (demFile ? `file:${demFile.name}:${demFile.size}` : '') : $('mTerrain').value);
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
      const d = mode === 'file' ? await geoTiffDem(demFile, want)
        : mode === 'lidar' ? await lidarGround(want, { onStatus: (t) => { if (mine === demBusy) info.textContent = t; } })
        : await terrariumDem(want);
      if (mine !== demBusy) return;
      demBusy = null;
      dem = d; demKey = key; demBoxLoaded = want;
      renderSpots();
      info.textContent = `Heights from ${d.source}${d.resolution ? `, about ${Math.round(d.resolution)} m per sample` : ''}. Drag the H marker to where you will take off.`;
    } catch (err) {
      if (mine !== demBusy) return;
      demBusy = null;
      dem = null; demKey = key; demBoxLoaded = box; // do not retry on every edit; changing the source or moving H retries
      info.textContent = mode === 'file' ? `Could not read the height map: ${err.message}` : `Could not load online ${mode === 'lidar' ? 'lidar or elevation ' : ''}heights (${err.message}). Check the connection, or load a height map file.`;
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
      placeTakeoff(false);
      setTakeoff([e.latlng.lat, e.latlng.lng], 'map');
      return;
    }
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

  // ---- the site model: what stands on a mapped site (sitemodel.js), drawn here, routes checked against it ----
  let siteM = null, siteBusy = null;
  const siteLayer = L.layerGroup().addTo(group);
  if (saved.clearOn === false) $('mClearOn').checked = false;
  if (+saved.clearM > 0) $('mClearM').value = saved.clearM;
  const margin = () => Math.max(1, +$('mClearM').value || 5);
  // (over open ground, where nothing stands, a closer pass is fine: how a wall's foot is reached)
  const groundMargin = () => Math.min(margin(), GROUND_CLEAR);
  const KIND = { tree: ['#2e7d32', 'Probably a tree'], building: ['#ef6c00', 'Probably a building'], object: ['#757575', 'Something'] };
  const describeObj = (o) => `${KIND[o.kind][1]} · ${Math.round(o.height)} m tall · about ${Math.round(o.size[0])} × ${Math.round(o.size[1])} m`;
  function drawSite() {
    siteLayer.clearLayers();
    if (!siteM) return;
    for (const ob of siteM.objects) {
      if (ob.outlineLL.length < 3) continue;
      L.polygon(ob.outlineLL, { color: KIND[ob.kind][0], weight: 1.5, fillOpacity: 0.2 }).bindTooltip(describeObj(ob)).addTo(siteLayer);
    }
  }
  /** The site model of the project open (made once; a promise). */
  function useSite() {
    const pr = getProject();
    if (siteM && siteM.project === pr) return Promise.resolve(siteM);
    if (!pr?.splatFile?.placed && (!pr?.recon || !pr.map || pr.scan)) { toast(pr?.splatFile ? 'Place the splat file on the map first (its card in the Map tab).' : 'Make a map of the site first (the Map tab): its heights, and its splats when made, are the site model. Or open a splat file there.'); return Promise.resolve(null); }
    if (siteBusy) return siteBusy;
    const info = $('mSiteInfo');
    siteBusy = (async () => {
      try {
        const { siteModel } = await import('./sitemodel.js');
        const M = await siteModel(pr, { splat: splatKey(), prefer: window.omSiteSource || 'model', onStatus: (t) => { info.textContent = t; } }); // (omSiteSource: for tests)
        if (!M) { info.textContent = 'This project has no map to read.'; return null; }
        M.project = pr; siteM = M;
        // a take-off spot's height measured with the drone, where the drone takes off from one
        M.setCalibrated?.((t) => { const q = spots.find((s) => Math.abs(s.lat - t[0]) < 1e-7 && Math.abs(s.lon - t[1]) < 1e-7); return q ? calZ(q) : null; });
        const c = M.counts, n = (k, one, many) => `${c[k]} ${c[k] === 1 ? one : many}`;
        info.innerHTML = `<b>${M.name}</b>: ${n('building', 'building', 'buildings')}, ${n('tree', 'tree', 'trees')} and ${n('object', 'other thing', 'other things')} over 2 m tall found in ${M.source} (every ${M.cell.toFixed(1)} m). ` +
          (M.kind === 'splats' ? 'The full 3D model, when made, gives crisper walls and roofs. ' : '') +
          'Wires, thin branches and poles are not in it: keep a margin, and keep watching the drone.';
        $('mSiteOpts').hidden = false;
        // the take-off point: where the photos' flight started, until one is set
        if (!takeoff) {
          const { projectShots } = await import('./replayproject.js');
          const sh = projectShots(pr).sort((a, b) => (a.t ?? 0) - (b.t ?? 0));
          if (sh.length) { setTakeoff([sh[0].lat, sh[0].lon], 'photos', { quiet: true }); save(); }
        }
        drawSite(); showTakeoff(); renderSpots();
        if (area.length < 3 && M.objects.length) map.fitBounds(L.latLngBounds(M.objects.flatMap((ob) => ob.outlineLL)).pad(0.3));
        replan();
        return M;
      } catch (e) { info.textContent = e.no3d ? e.message : `Could not read the site: ${e.message}`; if (!e.no3d) log(`Site model: ${e.message}`, 'warn'); else toast(e.message); return null; }
      finally { siteBusy = null; }
    })();
    return siteBusy;
  }
  $('mSiteUse').addEventListener('click', () => useSite());
  $('mClearOn').addEventListener('change', () => { save(); replan(); });
  $('mClearM').addEventListener('input', () => { save(); replan(); });

  // ---- plan ----
  let timer = null;
  function replan() { flights[cur] = { ...extras(flights[cur]), ...readFlight() }; clearTimeout(timer); timer = setTimeout(doPlan, 120); save(); }
  // each flight's settings; those all share (the drone, limits, the ground, the end)
  function flightParams(F) {
    const num = (id) => (F[id] == null || F[id] === '' ? null : +F[id]);
    return {
      height: num('mAlt') || 80, front: (num('mFront') ?? 80) / 100, side: (num('mSide') ?? 70) / 100,
      angle: num('mAngle'), margin: num('mMargin') ?? 0, speed: num('mSpeed'), pitch: num('mPitch') ?? -90,
      trigger: F.mTrigger || 'waypoint', pattern: F.mPattern || 'grid', hover: num('mHover') || 0,
      area: F.xArea || null, wall: F.xWall || null, shots: F.xShots || null,
    };
  }
  function shared() {
    const num = (id) => ($(id).value === '' ? null : +$(id).value);
    return {
      drone: drone(), maxWaypoints: num('mMaxWp'), battery: num('mBattery'), end: $('mEnd').value,
      terrain: $('mTerrain').value !== 'off' && dem && takeoff ? { at: dem.at, takeoff, source: dem.source, bare: !!dem.bare } : null,
      clearance: siteM && $('mClearOn').checked ? (path) => siteM.check(path, margin(), takeoff, groundMargin()) : null, clearanceMargin: margin(), clearanceGround: groundMargin(),
      takeoffSpot: takeoff ? { name: spots.find((q) => q.id === spotId)?.name || 'the take-off point', lat: takeoff[0], lon: takeoff[1] } : null,
    };
  }

  // ---- the flights' list: choose one to edit, add, move, remove ----
  let fitRoute = false; // (after adding a flight: the map zoomed out to the whole route)
  const flightName = (F) => F.mPattern === 'shots' ? `${F.xShots?.length || 0} shot${F.xShots?.length === 1 ? '' : 's'}${F.xName ? ` of ${F.xName}` : ''}`
    : `${PATTERNS[F.mPattern] || 'Grid'}${F.xName ? ` of ${F.xName}` : ''} at ${F.mAlt || 80} m`;
  const END = { goHome: 'return home and land', autoLand: 'land where it finishes', noAction: 'hover where it finishes', gotoFirstWaypoint: 'fly back to the first waypoint' };
  function renderFlights() {
    const n = flights.length;
    $('mFlights').innerHTML = flights.map((F, k) => {
      const s = plan?.flights?.[k];
      const sub = s ? `${fmt(s.photos)} photos · ~${fmt(Math.max(1, s.time / 60))} min · camera ${s.pitch}°${s.radius ? ` · ${fmt(s.radius)} m round` : ''}` : 'outline the area to see it';
      return `<li class="flight-row${k === cur ? ' on' : ''}" data-k="${k}"><span class="sw" style="background:${COLORS[k % COLORS.length]}"></span>` +
        `<span class="fr-text"><b>${k + 1}. ${flightName(F)}</b><span>${sub}</span></span>` +
        `<button type="button" data-act="up" title="Fly it earlier" aria-label="Fly it earlier"${k ? '' : ' disabled'}>↑</button>` +
        `<button type="button" data-act="down" title="Fly it later" aria-label="Fly it later"${k < n - 1 ? '' : ' disabled'}>↓</button>` +
        `<button type="button" data-act="del" title="Remove it" aria-label="Remove it"${n > 1 ? '' : ' disabled'}>✕</button></li>`;
    }).join('') + `<li class="flight-row end"><span class="sw" style="background:#888"></span><span class="fr-text"><b>Then ${END[$('mEnd').value] || END.goHome}</b></span></li>`;
    $('mFlightTitle').textContent = n > 1 ? `Flight ${cur + 1} of ${n}: ${flightName(flights[cur])}` : 'Flight';
  }
  function choose(k) {
    flights[cur] = { ...extras(flights[cur]), ...readFlight() };
    cur = k;
    writeFlight(flights[cur]);
    syncGsd(); renderFlights(); replan();
  }
  $('mFlights').addEventListener('click', (e) => {
    const row = e.target.closest('.flight-row[data-k]');
    if (!row) return;
    const k = +row.dataset.k, act = e.target.closest('button')?.dataset.act;
    flights[cur] = { ...extras(flights[cur]), ...readFlight() };
    if (act === 'up' || act === 'down') {
      const j = act === 'up' ? k - 1 : k + 1;
      if (j < 0 || j >= flights.length) return;
      [flights[k], flights[j]] = [flights[j], flights[k]];
      cur = cur === k ? j : cur === j ? k : cur;
    } else if (act === 'del') {
      if (flights.length < 2) return;
      flights.splice(k, 1);
      if (cur > k || cur >= flights.length) cur--;
    } else if (k !== cur) { choose(k); return; } else return;
    writeFlight(flights[cur]); syncGsd(); renderFlights(); replan();
  });
  // a new flight: the one being edited copied, as the pattern asked for (another orbit 20 m higher)
  document.querySelectorAll('[data-add]').forEach((b) => b.addEventListener('click', () => {
    flights[cur] = { ...extras(flights[cur]), ...readFlight() };
    const pattern = b.dataset.add, last = flights[flights.length - 1], F = { ...plain(flights[cur]), mPattern: pattern, mPreset: 'custom' };
    F.mPitch = pattern === 'oblique' ? '-60' : '-90';
    if (pattern === 'orbit') {
      F.mTrigger = 'waypoint';
      F.mAlt = last.mPattern === 'orbit' ? String((+last.mAlt || 40) + 20) : F.mAlt;
      if (!(+F.mMargin > 0)) F.mMargin = '15';
    }
    flights.push(F);
    cur = flights.length - 1;
    writeFlight(F); syncGsd(); renderFlights(); replan();
    fitRoute = true;
    toast(`Added flight ${cur + 1}: ${flightName(F)}. Its settings are below.`);
  }));
  function triggerUi() {
    const pat = $('mPattern').value, orbit = pat === 'orbit' || pat === 'facade' || pat === 'shots', stop = orbit || $('mTrigger').value === 'waypoint';
    $('mTrigger').disabled = orbit;
    $('mMarginLabel').textContent = pat === 'facade' ? 'Distance from the wall (m)' : pat === 'orbit' ? 'Distance outside the outline (m)' : 'Extend past area (m)';
    $('mHoverRow').hidden = !stop;
    $('mTriggerNote').textContent = pat === 'facade' ? 'A wall close-up stops at each photo, facing the wall: the height is its top row; the rows go down to the foot set on the 3D site.'
      : pat === 'shots' ? 'Shots are set up on the 3D site (Plan in 3D): the drone stops at each, turned and tilted as set.'
      : orbit ? 'An orbit always stops at each photo, turned to the centre.'
      : stop ? 'The drone stops, (optionally) pauses, shoots and moves on: slower, but every photo is sharp and undistorted.'
        : drone().shutter === 'rolling' ? 'This camera has a rolling shutter: photos taken while moving are slightly skewed, which shows as small misalignments in the map.' : '';
  }
  function doPlan() {
    triggerUi();
    // a take-off point left from another area (more than 5 km from this one): not this area's
    if (takeoff && area.length >= 3 && area.every((q) => Math.hypot((takeoff[0] - q[0]) * 111320, (takeoff[1] - q[1]) * 111320 * Math.cos(q[0] * Math.PI / 180)) > 5000)) {
      takeoff = null; spotId = null; showTakeoff(); save(); renderSpots();
      if ($('mTerrain').value !== 'off') toast('The take-off point was far from this area: it is now at the area\'s first corner. Drag it to where you will stand.');
    }
    if ($('mTerrain').value !== 'off' && !takeoff && area.length >= 3) { setTakeoff(area[0].slice(), 'map', { quiet: true }); showTakeoff(); }
    if (demStale()) { updateTerrain(); }
    planLayer.clearLayers();
    // a plan too big to make (or settings that cannot make one): not made, and said here and in the log
    planErr = null;
    try { plan = area.length >= 3 ? planFlights(area, flights.map(flightParams), shared()) : null; } catch (e) { plan = null; planErr = e; }
    renderFlights();
    renderSend();
    const st = $('mStats');
    if (!plan) {
      $('mMissions').innerHTML = '';
      if (planErr) {
        const msg = planErr.message || String(planErr);
        st.innerHTML = '<p class="small" style="grid-column:1/-1"><b>No flight plan made.</b></p>';
        const li = document.createElement('li');
        li.className = 'bad'; li.textContent = msg;
        $('mAdvice').replaceChildren(li);
        if (msg !== lastPlanErr) { log(`Flight plan not made: ${msg}`, 'warn'); lastPlanErr = msg; }
        return;
      }
      st.innerHTML = '<p class="muted small" style="grid-column:1/-1">Outline an area on the map to see the flight plan.</p>';
      $('mAdvice').innerHTML = '';
      return;
    }
    lastPlanErr = '';
    const T = plan.total, F = plan.flights[cur] || plan.flights[0], many = plan.flights.length > 1, of = many ? ` (flight ${cur + 1})` : '';
    const stat = (l, v) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`;
    const heightStat = plan.terrain || many ? stat('height above take-off', `${fmt(plan.minHeight)}–${fmt(plan.maxHeight)} m`) : '';
    st.innerHTML = stat('area', `${fmt(plan.area / 10000, 2)} ha`) + stat('photos', fmt(T.photos)) + stat('waypoints', fmt(T.waypoints)) +
      stat('flight time', `${fmt(T.time / 60, 0)} min`) + stat('missions', plan.missions.length) + heightStat +
      stat(`resolution${of}`, `${fmt(F.gsd * 100, 2)} cm/px`) + stat(`speed${of}`, `${fmt(F.speed, 1)} m/s`) +
      (F.radius ? stat(`radius${of}`, `${fmt(F.radius)} m`) + stat(`camera pitch${of}`, `${F.pitch}°`) : stat(`line spacing${of}`, `${fmt(F.lineSpacing, 1)} m`)) +
      stat(`photo spacing${of}`, `${fmt(F.photoSpacing, 1)} m`);
    $('mAdvice').innerHTML = plan.advice.map((x) => `<li class="${x.level}">${x.text}</li>`).join('');
    // the route: each flight in its colour, climbs and moves between flights dashed
    const colOf = (w) => COLORS[(w.flight ?? 0) % COLORS.length];
    plan.missions.forEach((m, k) => {
      const w = m.waypointsLL, line = (pts, st2) => L.polyline(pts.map((q) => [q.lat, q.lon]), st2 === 'move' ? { color: '#444', weight: 2, dashArray: '5 6', opacity: 0.85 } : { color: COLORS[st2 % COLORS.length], weight: 2.5, opacity: 0.95 }).addTo(planLayer);
      let run = [w[0]], style = null;
      for (let i = 1; i < w.length; i++) {
        const st2 = w[i].transit || w[i - 1].transit || w[i].flight !== w[i - 1].flight ? 'move' : w[i].flight ?? 0;
        if (style !== null && st2 !== style) { line(run, style); run = [w[i - 1]]; }
        style = st2; run.push(w[i]);
      }
      if (run.length > 1) line(run, style);
      if (w.length <= 1500 && plan.total.waypoints <= 6000) for (const q of w) if (!q.transit) L.circleMarker([q.lat, q.lon], { radius: 2.5, color: colOf(q), weight: 1, fillOpacity: 1, interactive: false }).addTo(planLayer);
      const s = w[0];
      L.marker([s.lat, s.lon], { icon: L.divIcon({ className: '', html: `<div style="background:${colOf(s)};color:#fff;border-radius:10px;padding:0 6px;font-weight:700;font-size:12px;white-space:nowrap">Start ${plan.missions.length > 1 ? k + 1 : ''}</div>`, iconAnchor: [0, 22] }), interactive: false }).addTo(planLayer);
    });
    // too close to what stands on the site: red
    for (const c of plan.conflicts || []) L.circleMarker(c.at, { radius: 8, color: '#d50000', weight: 3, fillOpacity: 0.25 }).bindTooltip(`Too close: ${Math.max(0, c.d).toFixed(1)} m from ${c.object ? `a ${c.object.kind === 'object' ? 'thing' : c.object.kind} ${Math.round(c.object.height)} m tall` : 'the ground'} (mission ${c.mission + 1})`).addTo(planLayer);
    if (fitRoute) {
      fitRoute = false;
      const pts = plan.missions.flatMap((m) => m.waypointsLL.map((q) => [q.lat, q.lon]));
      if (pts.length) map.fitBounds(L.latLngBounds(pts.concat(area)).pad(0.15));
    }
    const fl = (m) => (many ? `flight${m.flights.length > 1 ? 's' : ''} ${m.flights.map((x) => x + 1).join(', ')}: ` : '');
    $('mMissions').innerHTML = plan.missions.length > 1 ? plan.missions.map((m, k) =>
      `<div class="mission-row"><span class="sw" style="background:${COLORS[(m.flights[0] ?? 0) % COLORS.length]}"></span>Mission ${k + 1}: ${fl(m)}${m.waypointsLL.length} waypoints, ${m.photos} photos, ~${fmt(m.time / 60)} min <button class="btn small" data-sim="${k}" aria-label="Simulate mission ${k + 1}">▶</button><button class="btn small" data-m="${k}">KMZ</button></div>`).join('') : '';
    $('mMissions').querySelectorAll('[data-m]').forEach((b) => b.addEventListener('click', () => exportMission(+b.dataset.m)));
    $('mMissions').querySelectorAll('[data-sim]').forEach((b) => b.addEventListener('click', () => simulatePlan(+b.dataset.sim)));
    $('mSim').textContent = plan.missions.length > 1 ? `▶ Simulate the ${plan.missions.length} missions in 3D` : '▶ Simulate the flight in 3D';
  }

  async function exportMission(k) {
    if (!plan) { toast('Outline an area first.'); return; }
    const m = plan.missions[k];
    const d = drone();
    try {
      const { blob, name, slot } = await missionFile(k);
      download(blob, name);
      toast(slot ? `Saved as ${name}: copy it over the file of the same name (placeholder ${slot.n}).` : `Saved ${name}.`);
    } catch (e) { toast(`Export failed: ${e.message}`); }
  }
  $('mExportKmz').addEventListener('click', async () => {
    if (!plan) { toast('Outline an area first.'); return; }
    for (let k = 0; k < plan.missions.length; k++) await exportMission(k);
  });
  // every mission as a brand-new DJI Fly mission (new IDs, with list pictures): whether DJI Fly lists
  // missions it did not make itself is not known; this is the way to find out
  $('mExportFlyNew')?.addEventListener('click', async () => {
    if (!plan) { toast('Outline an area first.'); return; }
    if (drone().app !== 'fly') { toast('This is for DJI Fly drones.'); return; }
    try {
      const d = drone(), list = [];
      for (let k = 0; k < plan.missions.length; k++) {
        const r = await buildMissionKmz(plan.missions[k], plan, d, placeholder && placeholder.app === 'fly' ? placeholder : null, { name: `Mapping ${k + 1}` });
        list.push({ uuid: newMissionId(), kmz: r.blob, preview: await previewOf(k, plan.missions.length > 1 ? `OM ${k + 1}` : 'OM') });
      }
      download(await flyFolderZip(list, { root: 'waypoint/' }), 'orthomapper_dji_fly_waypoint.zip');
      toast(`Saved ${list.length} new mission${list.length > 1 ? 's' : ''}: unzip, copy what is inside its waypoint folder into DJI Fly’s waypoint folder (adding, not replacing), restart DJI Fly and see whether they are listed.`);
    } catch (e) { toast(`Export failed: ${e.message}`); }
  });
  $('mExportKml').addEventListener('click', () => {
    if (area.length < 3) { toast('Outline an area first.'); return; }
    download(new Blob([areaKml(area)], { type: 'application/vnd.google-earth.kml+xml' }), 'mapping_area.kml');
  });
  // ---- DJI Fly placeholders: missions saved in DJI Fly whose files each mission replaces ----
  // (kept: { uuid, app, prefix, ns, drone }, in the order added; mission k goes in place of the k-th)
  const slotFor = (k) => (drone().app === 'fly' && flySlots[k] ? { ...flySlots[k], n: k + 1 } : null);
  const slotTag = (q) => `${q.uuid.slice(0, 8)}…`;
  const slotName = (q, i) => (q.label || '').trim() || `Placeholder ${i + 1}`;
  const fileSafe = (t) => t.replace(/[\\/:*?"<>|]+/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 40);
  function applySlots() {
    const d = drone(), q = flySlots.find((x) => x.drone);
    placeholder = null;
    if (d.app === 'fly' && q) { d.wpml = { ...d.wpml, drone: q.drone.drone, droneSub: q.drone.droneSub }; placeholder = { ...q, app: 'fly' }; }
    $('mSlotClear').hidden = !flySlots.length;
    $('mPlaceholderInfo').innerHTML = flySlots.length
      ? `${flySlots.length} placeholder${flySlots.length > 1 ? 's' : ''}${q ? ` (drone code ${q.drone.drone}/${q.drone.droneSub})` : ''}. Type each one’s name as it shows in DJI Fly, so you can find it there:`
      : 'None yet: missions download with plain names, to rename by hand.';
    $('mSlots').innerHTML = flySlots.map((x, i) => `<li><span><b>${i + 1}</b> <input type="text" data-slot-name="${i}" value="${esc(x.label || '')}" placeholder="${esc(slotName(x, i))}" maxlength="40" aria-label="Placeholder ${i + 1}’s name in DJI Fly"> <code>${slotTag(x)}</code></span>` +
      `<button class="btn small" type="button" data-slot-del="${i}" aria-label="Forget placeholder ${i + 1}">✕</button></li>`).join('');
    renderSend();
  }
  $('mSlots').addEventListener('change', (e) => {
    const i = e.target.dataset?.slotName;
    if (i == null || !flySlots[+i]) return;
    flySlots[+i].label = e.target.value.trim().slice(0, 40);
    save(); applySlots();
  });
  $('mSlots').addEventListener('click', (e) => {
    const b = e.target.closest('[data-slot-del]');
    if (!b) return;
    flySlots.splice(+b.dataset.slotDel, 1);
    save(); applySlots();
  });
  /** Mission k's KMZ: { blob, name, slot } — named for its placeholder when there is one. */
  async function missionFile(k) {
    const d = drone(), slot = slotFor(k);
    // DJI Fly's own documents for the placeholder when kept (only the waypoints change), else DJI Fly's layout
    const ph = slot ? { prefix: slot.prefix, ns: slot.ns, app: 'fly', template: slot.template, waylines: slot.waylines } : placeholder && placeholder.app === d.app ? placeholder : null;
    const r = await buildMissionKmz(plan.missions[k], plan, d, ph, { name: `Mapping ${k + 1}` });
    const name = slot ? `${slot.uuid}.kmz` : `orthomapper_mission${plan.missions.length > 1 ? `_${k + 1}of${plan.missions.length}` : ''}.kmz`;
    return { blob: r.blob, name, slot };
  }
  // the picture DJI Fly lists the mission with: its route, and the name in big letters
  const previewOf = (k, title) => {
    const m = plan.missions[k], M = plan.missions.length;
    return routePreview(m.waypointsLL, title, `${M > 1 ? `Mission ${k + 1} of ${M} · ` : ''}${m.photos} photos · ~${Math.max(1, Math.round(m.time / 60))} min · OrthoMapper`).catch(() => null);
  };
  /** A placeholder mission as DJI Fly's whole folder (<ID>/<ID>.kmz, <ID>/image/ShotSnap.json, map_preview/<ID>/<ID>.jpg), zipped and named after the placeholder. */
  const folderOf = async (f, k) => {
    const title = slotName(f.slot, k);
    return { blob: await flyFolderZip([{ uuid: f.slot.uuid, kmz: f.blob, preview: await previewOf(k, title) }]), name: `${fileSafe(title)} ${f.slot.uuid.slice(0, 8)}.zip`, slot: f.slot };
  };
  // the files to send, made ahead: a share sheet must open straight from the tap (iPhone)
  const canShareFiles = () => { try { return !!navigator.canShare?.({ files: [new File([new Uint8Array(1)], 'x.kmz', { type: 'application/vnd.google-earth.kmz' })] }); } catch { return false; } };
  function renderSend() {
    const ul = $('mSend');
    if (!ul) return;
    clearTimeout(sendTimer);
    const gen = ++sendGen;
    sendFiles = [];
    if (!plan || drone().app !== 'fly' || !flySlots.length) { ul.innerHTML = ''; return; }
    const share = canShareFiles();
    const M = plan.missions.length, n = Math.min(M, flySlots.length), lab = (k) => (M > 1 ? `Mission ${k + 1}` : 'The mission');
    ul.innerHTML = plan.missions.slice(0, n).map((m, k) => `<li><span>${lab(k)} → <b>${esc(slotName(flySlots[k], k))}</b> <code>${slotTag(flySlots[k])}</code></span>` +
      `<span class="row"><button class="btn small" type="button" data-send="${k}" data-kind="kmz" disabled title="${share ? 'Send' : 'Download'} the .kmz, to copy over the file of the same name">${share ? 'Send ' : ''}KMZ</button>` +
      `<button class="btn small" type="button" data-send="${k}" data-kind="folder" disabled title="${share ? 'Send' : 'Download'} the whole mission folder (with its image folder), zipped">${share ? 'Send ' : ''}folder</button></span></li>`).join('') +
      (M > n ? `<li><span class="muted">${M - n === 1 ? `Mission ${n + 1} has` : `Missions ${n + 1}–${M} have`} no placeholder: add ${M - n} more, or download ${M - n === 1 ? 'it' : 'them'} and rename by hand.</span></li>` : '');
    sendTimer = setTimeout(async () => {
      for (let k = 0; k < Math.min(plan.missions.length, flySlots.length); k++) {
        try {
          const kmz = await missionFile(k);
          const folder = await folderOf(kmz, k);
          if (gen !== sendGen) return;
          sendFiles[k] = { kmz, folder };
        } catch { continue; }
        ul.querySelectorAll(`[data-send="${k}"]`).forEach((b) => { b.disabled = false; });
      }
    }, 250);
  }
  $('mSend')?.addEventListener('click', (e) => {
    const b = e.target.closest('[data-send]');
    if (!b) return;
    const k = +b.dataset.send, folder = b.dataset.kind === 'folder', f = sendFiles[k]?.[folder ? 'folder' : 'kmz'];
    if (!f) return;
    const where = `${slotName(f.slot, k)} (${slotTag(f.slot)})`;
    const done = folder
      ? `${f.name}: open it to unzip, then copy what is inside (the ${slotTag(f.slot)} folder and map_preview) into DJI Fly’s waypoint folder, replacing ${where}’s files. Restart DJI Fly.`
      : `${f.name}: copy it over the file of the same name in ${where}’s folder, replacing it. Restart DJI Fly.`;
    const file = new File([f.blob], f.name, { type: folder ? 'application/zip' : 'application/vnd.google-earth.kmz' });
    if (canShareFiles() && navigator.canShare({ files: [file] })) {
      navigator.share({ files: [file] })
        .then(() => toast(`Sent ${done}`))
        .catch((err) => { if (err?.name !== 'AbortError') { download(f.blob, f.name); toast(`Could not open the share sheet: downloaded ${done}`); } });
    } else { download(f.blob, f.name); toast(`Saved ${done}`); }
  });
  $('mPlaceholder').addEventListener('change', async (e) => {
    const files = [...e.target.files];
    e.target.value = '';
    const notes = [];
    for (const f of files) {
      let found;
      try { found = await readFlyPlaceholders(await f.arrayBuffer(), f.name); } catch (err) { notes.push(`${f.name}: could not read it (${err.message})`); continue; }
      for (const ph of found) {
        if (!ph.uuid) { notes.push(`${f.name}: its name is not a DJI Fly mission’s ID; pick the .kmz inside the mission’s folder without renaming it, or zip the folder`); continue; }
        if (ph.app !== 'fly') { notes.push(`${ph.fileName}: a DJI Pilot mission, not DJI Fly`); continue; }
        if (flySlots.some((q) => q.uuid.toUpperCase() === ph.uuid.toUpperCase())) { notes.push(`${slotTag(ph)}: already added`); continue; }
        flySlots.push({ uuid: ph.uuid, app: 'fly', prefix: ph.prefix, ns: ph.ns, drone: ph.drone || null, label: '', t: Date.now(),
          template: ph.template && ph.template.length < 200000 ? onePlacemark(ph.template) : null, waylines: ph.waylines && ph.waylines.length < 400000 ? onePlacemark(ph.waylines) : null });
      }
    }
    save(); applySlots();
    if (notes.length) $('mPlaceholderInfo').innerHTML += `<br>${notes.map((t) => esc(t)).join('<br>')}`;
  });
  $('mSlotClear').addEventListener('click', () => { flySlots = []; save(); applySlots(); });

  // ---- the flight simulated in 3D: the very KMZ each mission downloads as, or one opened ----
  async function simulateMissions(missions, { droneKey = sel.value, home = takeoff, start = 0 } = {}) {
    const { openSim } = await import('./sim3d.js');
    document.body.classList.add('v3-open');
    // this project's own map, as the ground where it covers the flight
    const site = async (bbox) => {
      const pr = getProject();
      if (!pr?.recon && !pr?.splatFile?.placed) return null;
      const { projectSite } = await import('./site.js');
      return projectSite(pr, { maxSide: Math.min(innerWidth, innerHeight) < 600 ? 2048 : 4096, near: bbox });
    };
    const sim = await openSim({ missions, drones: DRONES, droneKey, home: home ? home.slice() : null, battery: +$('mBattery').value || drone().battery, toast, site, start, lidar: $('mTerrain').value === 'lidar' });
    if (sim) window.omSim = sim; // (for tests)
  }
  // every mission of the plan as the simulator reads it: the very KMZ each downloads as
  async function planMissions() {
    if (!plan) return [];
    const d = drone(), ph = placeholder && placeholder.app === d.app ? placeholder : null;
    const { readWpml } = await import('./flightsim.js');
    const missions = [];
    for (let k = 0; k < plan.missions.length; k++) {
      const r = await buildMissionKmz(plan.missions[k], plan, d, ph, { name: `Mapping ${k + 1}` });
      missions.push({ name: plan.missions.length > 1 ? `Mission ${k + 1}` : 'This plan', M: readWpml(r.waylines) });
    }
    return missions;
  }
  // every mission of the plan (each its own battery), starting with mission `start`
  async function simulatePlan(start = 0) {
    if (!plan) { toast(planErr ? 'No flight plan was made: see the planner for why.' : 'Outline an area first.'); return; }
    try { await simulateMissions(await planMissions(), { start }); } catch (e) { toast(`Could not simulate it: ${e.message}`); }
  }

  // ---- planning on the 3D site: flights and shots set up in the simulator come here ----
  const undoStack = [];
  const snapshot = () => { undoStack.push(JSON.stringify({ area, flights, cur })); if (undoStack.length > 40) undoStack.shift(); };
  // the plan now, for the simulator: its missions, a line on it, the places too close
  async function planState() {
    let missions = [];
    try { missions = await planMissions(); } catch (e) { planErr ||= e; }
    const T = plan?.total;
    return {
      missions, flights: flights.map(flightName), conflicts: plan?.conflicts || [], error: planErr ? planErr.message || String(planErr) : null,
      summary: plan ? `${flights.length} flight${flights.length > 1 ? 's' : ''}: ${fmt(T.photos)} photos, ~${fmt(T.time / 60)} min, ${plan.missions.length} mission${plan.missions.length > 1 ? 's' : ''}` : planErr ? `No plan: ${planErr.message || planErr}` : 'No flights yet',
      canUndo: undoStack.length > 0,
    };
  }
  function planChanged() {
    cur = Math.max(0, Math.min(flights.length - 1, cur));
    writeFlight(flights[cur]); syncGsd(); redrawArea(); renderFlights();
    clearTimeout(timer); fitRoute = true; doPlan(); save();
    return planState();
  }
  /** Flights (planner flights with x… extras) added after those there. With no area yet, the first one's outline is the area and they are the plan. */
  function addFlights(list) {
    snapshot();
    flights[cur] = { ...extras(flights[cur]), ...readFlight() };
    const base = plain(flights[cur]);
    const made = list.map((f) => ({ ...base, mPreset: 'custom', mAngle: '', ...Object.fromEntries(Object.entries(f).map(([k, v]) => [k, k[0] === 'x' ? v : String(v)])) }));
    if (area.length < 3) { area = made[0].xArea.map((q) => q.slice()); flights = []; }
    flights.push(...made);
    cur = flights.length - 1;
    return planChanged();
  }
  /** A shot added to the last flight when it is one of shots, else to a new one. */
  function addShot(shot, { name = null, outline = null } = {}) {
    snapshot();
    flights[cur] = { ...extras(flights[cur]), ...readFlight() };
    const last = flights[flights.length - 1];
    if (last?.mPattern === 'shots' && area.length >= 3) { last.xShots = [...(last.xShots || []), shot]; cur = flights.length - 1; return planChanged(); }
    // (the area round it: the thing's outline, else a square 10 m round the shot)
    const sq = () => { const d = 5 / 111320, e = d / Math.cos((shot.lat * Math.PI) / 180); return [[shot.lat - d, shot.lon - e], [shot.lat - d, shot.lon + e], [shot.lat + d, shot.lon + e], [shot.lat + d, shot.lon - e]]; };
    const F = { ...plain(flights[cur]), mPreset: 'custom', mPattern: 'shots', mTrigger: 'waypoint', mHover: '1', mAlt: String(Math.round(shot.height)), mPitch: String(Math.round(shot.pitch)), mSpeed: '', xShots: [shot], xArea: outline || sq(), xName: name };
    if (area.length < 3) { area = F.xArea.map((q) => q.slice()); flights = []; }
    flights.push(F);
    cur = flights.length - 1;
    return planChanged();
  }
  function undo() {
    const s = undoStack.pop();
    if (!s) return planState();
    ({ area, flights, cur } = JSON.parse(s));
    return planChanged();
  }
  // the 3D site to plan on: your map (or splats), what stands on it, the plan's missions (or, before
  // there are any, the photos' own flight), from the take-off point
  async function plan3d() {
    const M = await useSite();
    if (!M) return;
    const pr = M.project;
    let missions = plan ? await planMissions().catch(() => []) : [];
    let droneKey = sel.value;
    if (!missions.length) {
      const { projectShots } = await import('./replayproject.js');
      const { flownMissions } = await import('./flightsim.js');
      missions = flownMissions(pr.splatFile ? lookAround(M) : projectShots(pr), { name: pr.splatFile ? 'A look around' : 'The photos\' flight' });
      for (const m of missions) m.M.ownFrame = true;
    }
    if (!missions.length) { toast('This project has no photo positions to show the site from.'); return; }
    const { openSim } = await import('./sim3d.js');
    const { projectSite } = await import('./site.js');
    document.body.classList.add('v3-open');
    // (its heights the site model's, from the 3D model or splats: not the map's height map)
    const site = async (bbox) => {
      const got = await projectSite(pr, { maxSide: Math.min(innerWidth, innerHeight) < 600 ? 2048 : 4096, near: bbox, splat: splatKey() });
      if (got) Object.assign(got, { height: M.surfaceAt, heights: 'surface', note: pr.splatFile ? got.note : M.kind === 'model' ? 'its full 3D model' : 'its splats', coarse: false });
      return got;
    };
    const hasSplats = !!pr.splatFile?.placed?.S || !!Object.keys(pr.cache3d?.splats || {}).length;
    const sim = await openSim({
      missions, drones: DRONES, droneKey, home: takeoff ? takeoff.slice() : null, battery: +$('mBattery').value || drone().battery, toast, site, start: 0, lidar: $('mTerrain').value === 'lidar',
      mine: hasSplats ? 'splats' : pr.cache3d?.fullMesh || pr.cache3d?.mesh || pr.splatFile?.placed?.mesh ? 'model' : 'map',
      onHome: (h) => { clearTimeout(timer); setTakeoff(h.slice(), 'map'); },
      planner: { model: M, margin, groundMargin, addFlights, addShot, undo, state: planState, describe: describeObj },
    });
    if (sim) window.omSim = sim; // (for tests)
  }
  /** A splat file has no photos' flight: a ring of shots around the site, looking in, to start from. */
  function lookAround(M) {
    const pr = getProject(), v = pr.splatFile.placed.top, cx = (v.x0 + v.x1) / 2, cy = (v.y0 + v.y1) / 2;
    let top = 0;
    for (const z of v.z) if (z > top) top = z;
    const r = Math.max(10, 0.6 * Math.hypot(v.x1 - v.x0, v.y1 - v.y0)), z = Math.max(15, top + 10), out = [];
    for (let k = 0; k < 12; k++) {
      const a = (k / 12) * 2 * Math.PI, x = cx + r * Math.sin(a), y = cy + r * Math.cos(a), [lat, lon] = M.toLL(x, y);
      out.push({ t: null, lat, lon, z, yaw: k < 6 ? k * 30 + 180 - 360 : k * 30 - 180, pitch: -Math.round((Math.atan2(z, r) * 180) / Math.PI), name: `look ${k + 1}` });
    }
    return out;
  }
  $('mPlan3d').addEventListener('click', () => plan3d().catch((e) => toast(`Could not open the 3D site: ${e.message}`)));
  $('mSim').addEventListener('click', () => simulatePlan(0));
  // KMZ files: one or several (each a mission, in file-name order)
  $('mSimFile').addEventListener('change', async (e) => {
    const files = [...e.target.files].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    e.target.value = '';
    if (!files.length) return;
    try {
      const { missionFromKmz, readWpml } = await import('./flightsim.js');
      const missions = [];
      let droneKey = null;
      for (const f of files) {
        let M;
        try { M = /\.kmz$/i.test(f.name) ? await missionFromKmz(await f.arrayBuffer()) : readWpml(await f.text()); } catch (err) { throw new Error(`${f.name}: ${err.message}`); }
        if (!M.waypoints.length) throw new Error(`${f.name}: no waypoints in it`);
        // the drone its codes name (DJI Pilot 2's Mavic 3 E/T), else the one chosen here
        const code = M.config.drone, own = drone();
        droneKey ||= code === 77 ? (M.config.droneSub === 1 ? 'm3t' : 'm3e') : own.app === 'fly' ? sel.value : 'mini5pro';
        // the take-off point marked here, when it is by this mission
        const w = M.waypoints[0], near = takeoff && Math.hypot((takeoff[0] - w.lat) * 111320, (takeoff[1] - w.lon) * 111320 * Math.cos(w.lat * Math.PI / 180)) < 500;
        missions.push({ name: f.name.replace(/\.(kmz|wpml|kml)$/i, ''), M, home: near ? takeoff.slice() : null });
      }
      await simulateMissions(missions, { droneKey, home: missions[0].home });
    } catch (err) { toast(`Could not read it: ${err.message}`); }
  });

  function save() {
    const o = { drone: sel.value, area, takeoff, spots, spot: spotId, flights, cur, clearOn: $('mClearOn').checked, clearM: $('mClearM').value, flySlots };
    for (const f of fields) o[f] = $(f).value;
    localStorage.setItem(KEY, JSON.stringify(o));
  }

  droneChanged(!saved.drone);
  applySlots();
  // (a take-off point saved before there were spots: kept as the map's)
  if (takeoff && !spots.some((q) => q.id === spotId)) setTakeoff(takeoff, 'map', { quiet: true });
  redrawArea();
  terrainChanged();
  doPlan();
  renderSpots();

  return {
    reviewArea(points) { area = points; redrawArea(); replan(); map.fitBounds(L.latLngBounds(area).pad(0.2)); },
    plan3d, useSite, addFlights, addShot, undo, // (for tests)
    show() { group.addTo(map); if (area.length >= 3) map.fitBounds(L.latLngBounds(area).pad(0.2)); },
    hide() { map.removeLayer(group); if (drawing) $('mDraw').click(); },
  };
}
