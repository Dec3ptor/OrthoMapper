// DJI WPML (KMZ) writer for waypoint missions: DJI Pilot 2 (dji.com namespace) and DJI Fly
// (uav.com namespace). With a placeholder KMZ exported from the user's own DJI Fly, its exact
// document is reused and only the waypoints are replaced, so model codes and app-specific fields match.
import { writeZip, readZip } from '../zip.js';
import { haversine } from '../geo.js';

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const f6 = (x) => (+x).toFixed(7).replace(/0+$/, '').replace(/\.$/, '');
const fx = (x, d = 2) => String(+(+x).toFixed(d));

/** Read a DJI KMZ (placeholder or any mission). */
export async function readMissionKmz(buffer, fileName = '') {
  const files = await readZip(buffer);
  const dec = new TextDecoder();
  const get = (re) => { for (const [k, v] of files) if (re.test(k)) return dec.decode(v); return null; };
  const template = get(/(^|\/)template\.kml$/i), waylines = get(/(^|\/)waylines\.wpml$/i);
  if (!template && !waylines) throw new Error('This KMZ has no wpmz/template.kml or waylines.wpml — is it a DJI waypoint mission?');
  const src = template || waylines;
  const ns = (/xmlns:(\w+)="(http:\/\/www\.(?:dji|uav)\.com\/wpmz\/[\d.]+)"/.exec(src) || [])[2] || null;
  const prefix = (/xmlns:(\w+)="http:\/\/www\.(?:dji|uav)\.com\/wpmz/.exec(src) || [])[1] || 'wpml';
  const tag = (name, text = src) => { const m = new RegExp(`<${prefix}:${name}>([^<]*)</${prefix}:${name}>`).exec(text); return m ? m[1].trim() : null; };
  const uuid = (/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/i.exec(fileName) || [])[1] || null;
  return {
    files, template, waylines, ns, prefix, uuid, fileName,
    drone: tag('droneEnumValue') != null ? { drone: +tag('droneEnumValue'), droneSub: +(tag('droneSubEnumValue') ?? 0) } : null,
    payload: tag('payloadEnumValue') != null ? +tag('payloadEnumValue') : null,
    waypoints: Math.max(((template || '').match(/<Placemark>/g) || []).length, ((waylines || '').match(/<Placemark>/g) || []).length),
    app: ns && /uav\.com/.test(ns) ? 'fly' : 'pilot2',
  };
}

/**
 * Build a mission KMZ.
 * mission: { waypointsLL: [{ lat, lon, lineStart, lineEnd, height?, heading?, pass?, transit?, pitch?,
 *   speed?, trigger?, hover?, interval? }] }
 *   height: metres above take-off for this waypoint (terrain following, or a plan of several
 *   flights), else plan.height; heading: degrees the drone faces at the waypoint (orbits), else it
 *   faces along the route; pass: flown through without stopping (extra points where the ground
 *   bends); transit: a climb or descent between two flights (no photo); pitch, speed, trigger,
 *   hover, interval: its flight's, else the plan's
 * plan: planMission() result (height, speed, pitch, trigger, hover, distanceInterval, timeInterval,
 *   end: the finish action, goHome by default)
 * drone: profile; placeholder: readMissionKmz() result or null
 */
export async function buildMissionKmz(mission, plan, drone, placeholder = null, { name = 'OrthoMapper mapping' } = {}) {
  const wps = mission.waypointsLL;
  const P = placeholder?.prefix || 'wpml';
  const ns = placeholder?.ns || drone.wpml.ns;
  const now = Date.now();
  // (each waypoint's own flight's settings, else the plan's)
  const trigOf = (i) => wps[i].trigger ?? plan.trigger, pitchOf = (i) => wps[i].pitch ?? plan.pitch, speedOf = (i) => wps[i].speed ?? plan.speed;
  const hoverOf = (i) => (trigOf(i) === 'waypoint' ? wps[i].hover ?? plan.hover ?? 0 : 0);
  const intervalOf = (i) => wps[i].interval ?? (trigOf(i) === 'distance' ? plan.distanceInterval : plan.timeInterval);
  const shoots = (i) => !wps[i].pass && !wps[i].transit;
  const v = speedOf(0), oneSpeed = wps.every((_, i) => speedOf(i) === v), vMax = Math.max(...wps.map((_, i) => speedOf(i)));
  const hOf = (i) => wps[i].height ?? plan.height;
  const perPointHeight = wps.some((w) => w.height != null);
  const H = perPointHeight ? hOf(0) : plan.height, Hmax = Math.max(...wps.map((_, i) => hOf(i)));
  let distance = 0;
  let duration = 0;
  for (let i = 1; i < wps.length; i++) { const dd = haversine(wps[i - 1].lat, wps[i - 1].lon, wps[i].lat, wps[i].lon); distance += dd; duration += dd / speedOf(i); }
  for (let i = 0; i < wps.length; i++) if (trigOf(i) === 'waypoint' && shoots(i)) duration += 2.5 + hoverOf(i);
  const pilot2 = !/uav\.com/.test(ns), fly = !pilot2;
  const t = (n, val) => `<${P}:${n}>${val}</${P}:${n}>`;

  // ----- action groups -----
  let groupId = 0, actionSeq = 0;
  const first = () => (fly ? 1 : 0); // (DJI Fly counts groups and actions from 1)
  const gimbal = (id) => `<${P}:action>${t('actionId', id.n)}${t('actionActuatorFunc', 'gimbalRotate')}<${P}:actionActuatorFuncParam>` +
    t('gimbalHeadingYawBase', 'aircraft') + t('gimbalRotateMode', 'absoluteAngle') + t('gimbalPitchRotateEnable', 1) + t('gimbalPitchRotateAngle', pitchOf(id.i)) +
    t('gimbalRollRotateEnable', 0) + t('gimbalRollRotateAngle', 0) + t('gimbalYawRotateEnable', 0) + t('gimbalYawRotateAngle', 0) +
    t('gimbalRotateTimeEnable', 0) + t('gimbalRotateTime', 0) + t('payloadPositionIndex', 0) + `</${P}:actionActuatorFuncParam></${P}:action>`;
  const photo = (id) => `<${P}:action>${t('actionId', id)}${t('actionActuatorFunc', 'takePhoto')}<${P}:actionActuatorFuncParam>` +
    t('payloadPositionIndex', 0) + t('fileSuffix', 'map') + (pilot2 && drone.wpml.lens ? t('payloadLensIndex', drone.wpml.lens) : '') + t('useGlobalPayloadLensIndex', 0) +
    `</${P}:actionActuatorFuncParam></${P}:action>`;
  const hoverAct = (id, i) => `<${P}:action>${t('actionId', id)}${t('actionActuatorFunc', 'hover')}<${P}:actionActuatorFuncParam>` +
    t('hoverTime', fx(hoverOf(i), 1)) + `</${P}:actionActuatorFuncParam></${P}:action>`;
  const group = (start, end, trigger, actions) => `<${P}:actionGroup>${t('actionGroupId', groupId++)}${t('actionGroupStartIndex', start)}${t('actionGroupEndIndex', end)}` +
    `${t('actionGroupMode', fly ? 'parallel' : 'sequence')}<${P}:actionTrigger>${trigger}</${P}:actionTrigger>${actions}</${P}:actionGroup>`;
  const actionsFor = (i) => {
    const w = wps[i];
    let out = '';
    let aid = 0;
    // (DJI Fly numbers actions through the whole file; DJI Pilot 2 within each group)
    const nid = () => (fly ? actionSeq++ : aid++);
    const acts = [];
    // the gimbal set at the start, and where a flight with another pitch begins
    if (i === 0 || pitchOf(i) !== pitchOf(i - 1)) acts.push(gimbal({ n: nid(), i }));
    if (trigOf(i) === 'waypoint' && shoots(i)) {
      // a pause before the photo lets the drone settle after stopping
      if (hoverOf(i) > 0) acts.push(hoverAct(nid(), i));
      acts.push(photo(nid()));
    }
    // (DJI Fly's own files give each action its own group: it is said to run only one action of a group)
    if (acts.length && fly) for (const a of acts) out += group(i, i, t('actionTriggerType', 'reachPoint'), a);
    else if (acts.length) out += group(i, i, t('actionTriggerType', 'reachPoint'), acts.join(''));
    if (trigOf(i) !== 'waypoint' && w.lineStart && !w.transit) {
      // shoot along this line until its last waypoint
      let end = i;
      while (end < wps.length - 1 && !wps[end].lineEnd) end++;
      const trig = trigOf(i) === 'distance'
        ? t('actionTriggerType', 'multipleDistance') + t('actionTriggerParam', fx(intervalOf(i), 1))
        : t('actionTriggerType', 'multipleTiming') + t('actionTriggerParam', fx(Math.max(intervalOf(i), drone.minInterval), 1));
      out += group(i, end, trig, photo(fly ? nid() : 0));
    }
    return out;
  };

  // stop at each waypoint; points added to follow the ground are flown through on a straight line
  // (DJI Fly writes the ContinuityCurvature modes; DJI Pilot 2 mapping routes the Discontinuity one)
  const turnMode = fly ? 'toPointAndStopWithContinuityCurvature' : 'toPointAndStopWithDiscontinuityCurvature', passMode = 'toPointAndPassWithContinuityCurvature';
  const turnOf = (i) => (wps[i].pass ? passMode : turnMode);
  const turnParam = (i) => `<${P}:waypointTurnParam>${t('waypointTurnMode', turnOf(i))}${t('waypointTurnDampingDist', wps[i].pass ? 1 : 0)}</${P}:waypointTurnParam>`;
  // heading: along the route, or turned to a given direction (the centre of an orbit)
  const headingParam = (i, full) => {
    const hd = wps[i].heading;
    return `<${P}:waypointHeadingParam>${t('waypointHeadingMode', hd != null ? 'smoothTransition' : 'followWayline')}${t('waypointHeadingAngle', hd != null ? fx(hd, 1) : 0)}` +
      `${t('waypointPoiPoint', '0.000000,0.000000,0.000000')}${full ? t('waypointHeadingAngleEnable', hd != null ? 1 : 0) : ''}${t('waypointHeadingPathMode', 'followBadArc')}${t('waypointHeadingPoiIndex', 0)}</${P}:waypointHeadingParam>`;
  };

  const missionConfig = () => {
    let s = `<${P}:missionConfig>${t('flyToWaylineMode', 'safely')}${t('finishAction', plan.end || 'goHome')}${t('exitOnRCLost', 'executeLostAction')}${t('executeRCLostAction', 'goBack')}` +
      (fly ? t('globalTransitionalSpeed', fx(Math.min(vMax * 1.5, drone.maxSpeed), 1))
        : `${t('takeOffSecurityHeight', 20)}${t('globalTransitionalSpeed', fx(Math.min(vMax * 1.5, drone.maxSpeed), 1))}${t('globalRTHHeight', Math.max(30, Math.ceil(Hmax + 10)))}`) +
      `<${P}:droneInfo>${t('droneEnumValue', drone.wpml.drone)}${t('droneSubEnumValue', drone.wpml.droneSub)}</${P}:droneInfo>`;
    if (drone.wpml.payload != null) s += `<${P}:payloadInfo>${t('payloadEnumValue', drone.wpml.payload)}${t('payloadSubEnumValue', drone.wpml.payloadSub || 0)}${t('payloadPositionIndex', 0)}</${P}:payloadInfo>`;
    return s + `</${P}:missionConfig>`;
  };

  // ----- placemarks -----
  const templatePm = (i) => {
    const w = wps[i], ownHeading = w.heading != null, ownTurn = !!w.pass;
    return `<Placemark><Point><coordinates>${f6(w.lon)},${f6(w.lat)}</coordinates></Point>${t('index', i)}${t('ellipsoidHeight', fx(hOf(i)))}${t('height', fx(hOf(i)))}` +
      `${t('useGlobalHeight', perPointHeight ? 0 : 1)}${t('useGlobalSpeed', oneSpeed ? 1 : 0)}${oneSpeed ? '' : t('waypointSpeed', fx(speedOf(i), 1))}${t('useGlobalHeadingParam', ownHeading ? 0 : 1)}${ownHeading ? headingParam(i, false) : ''}` +
      `${t('useGlobalTurnParam', ownTurn ? 0 : 1)}${ownTurn ? turnParam(i) : ''}${t('useStraightLine', 1)}` +
      `${t('gimbalPitchAngle', pitchOf(i))}${actionsFor(i)}</Placemark>`;
  };
  const waylinePm = (i) => {
    const w = wps[i];
    return `<Placemark><Point><coordinates>${f6(w.lon)},${f6(w.lat)}</coordinates></Point>${t('index', i)}${t('executeHeight', fx(hOf(i)))}${t('waypointSpeed', fx(speedOf(i), 1))}` +
      `${headingParam(i, true)}${turnParam(i)}${t('useStraightLine', 1)}${actionsFor(i)}` +
      (fly ? `<${P}:waypointGimbalHeadingParam>${t('waypointGimbalPitchAngle', pitchOf(i))}${t('waypointGimbalYawAngle', 0)}</${P}:waypointGimbalHeadingParam>` : '') + '</Placemark>';
  };

  let template, waylines;
  if (placeholder && placeholder.template && placeholder.waylines) {
    // keep the user's own documents: each waypoint is a copy of their first Placemark with our
    // position, height, speed and actions, so app-specific fields stay exactly as DJI Fly wrote them
    const fill = (model, i, wayline) => {
      const w = wps[i];
      let pm = model.replace(/<coordinates>[^<]*<\/coordinates>/, `<coordinates>${f6(w.lon)},${f6(w.lat)}</coordinates>`);
      const has = (k) => new RegExp(`<${P}:${k}>`).test(pm);
      const set = (k, val) => { pm = pm.replace(new RegExp(`(<${P}:${k}>)[^<]*(</${P}:${k}>)`), `$1${val}$2`); };
      const h = fx(hOf(i));
      set('index', i); set('ellipsoidHeight', h); set('height', h); set('executeHeight', h);
      set('waypointSpeed', fx(speedOf(i), 1)); set('gimbalPitchAngle', pitchOf(i)); set('waypointGimbalPitchAngle', pitchOf(i)); set('waypointTurnMode', turnOf(i));
      if (wps[i].pass) set('waypointTurnDampingDist', 1);
      set('useGlobalHeight', perPointHeight ? 0 : 1); set('useGlobalSpeed', oneSpeed ? 1 : 0);
      if (!oneSpeed && !has('waypointSpeed')) pm = pm.replace('</Placemark>', `${t('waypointSpeed', fx(speedOf(i), 1))}</Placemark>`);
      pm = pm.replace(new RegExp(`<${P}:actionGroup>[\\s\\S]*?</${P}:actionGroup>`, 'g'), '');
      if (wayline && !has('executeHeight')) pm = pm.replace('</Placemark>', `${t('executeHeight', h)}</Placemark>`);
      if (wps[i].pass && !has('waypointTurnMode')) {
        if (!wayline) set('useGlobalTurnParam', 0);
        pm = pm.replace('</Placemark>', `${turnParam(i)}</Placemark>`);
      } else if (wps[i].pass && !wayline) set('useGlobalTurnParam', 0);
      if (wps[i].heading != null) {
        // their own heading block if the model has one, else ours
        if (has('waypointHeadingMode')) {
          set('waypointHeadingMode', 'smoothTransition'); set('waypointHeadingAngle', fx(wps[i].heading, 1));
          if (has('waypointHeadingAngleEnable')) set('waypointHeadingAngleEnable', 1);
        } else pm = pm.replace('</Placemark>', `${headingParam(i, wayline)}</Placemark>`);
        if (!wayline) set('useGlobalHeadingParam', 0);
      }
      // the actions where DJI's own files have them: before the gimbal block, else last
      const g = pm.indexOf(`<${P}:waypointGimbalHeadingParam>`);
      return g >= 0 ? pm.slice(0, g) + actionsFor(i) + pm.slice(g) : pm.replace(/<\/Placemark>\s*$/, `${actionsFor(i)}</Placemark>`);
    };
    const model = (doc) => { const a = doc.indexOf('<Placemark'), b = doc.indexOf('</Placemark>', a); return a >= 0 && b > a ? doc.slice(a, b + 12) : null; };
    const mt = model(placeholder.template), mw = model(placeholder.waylines);
    groupId = first(); actionSeq = first();
    const tp = wps.map((_, i) => (mt ? fill(mt, i, false) : templatePm(i))).join('\n');
    groupId = first(); actionSeq = first();
    const wl = wps.map((_, i) => (mw ? fill(mw, i, true) : waylinePm(i))).join('\n');
    const common = { autoFlightSpeed: fx(v, 1), updateTime: now, heightMode: 'relativeToStartPoint', executeHeightMode: 'relativeToStartPoint', globalWaypointTurnMode: turnMode, gimbalPitchMode: 'usePointSetting', finishAction: plan.end || 'goHome' };
    template = replacePlacemarks(placeholder.template, tp, P, { ...common, globalHeight: fx(H) });
    waylines = replacePlacemarks(placeholder.waylines, wl, P, { ...common, distance: fx(distance, 1), duration: fx(duration, 1) });
  } else {
    const head = `<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:${P}="${ns}">\n<Document>\n`;
    groupId = first(); actionSeq = first();
    if (fly) template = head + t('author', 'fly') + t('createTime', now) + t('updateTime', now) + '\n' + missionConfig() + '\n</Document>\n</kml>\n';
    else template = head + t('author', 'OrthoMapper') + t('createTime', now) + t('updateTime', now) + '\n' + missionConfig() + '\n<Folder>' +
      t('templateType', 'waypoint') + t('templateId', 0) +
      `<${P}:waylineCoordinateSysParam>${t('coordinateMode', 'WGS84')}${t('heightMode', 'relativeToStartPoint')}</${P}:waylineCoordinateSysParam>` +
      t('autoFlightSpeed', fx(v, 1)) + t('globalHeight', fx(H)) + t('caliFlightEnable', 0) + t('gimbalPitchMode', 'usePointSetting') +
      `<${P}:globalWaypointHeadingParam>${t('waypointHeadingMode', 'followWayline')}${t('waypointHeadingAngle', 0)}${t('waypointPoiPoint', '0.000000,0.000000,0.000000')}${t('waypointHeadingPathMode', 'followBadArc')}${t('waypointHeadingPoiIndex', 0)}</${P}:globalWaypointHeadingParam>` +
      t('globalWaypointTurnMode', turnMode) + t('globalUseStraightLine', 1) +
      (pilot2 && drone.wpml.lens ? `<${P}:payloadParam>${t('payloadPositionIndex', 0)}${t('imageFormat', drone.wpml.lens)}</${P}:payloadParam>` : '') + '\n' +
      wps.map((_, i) => templatePm(i)).join('\n') + '\n</Folder>\n</Document>\n</kml>\n';
    groupId = first(); actionSeq = first();
    waylines = head + missionConfig() + '\n<Folder>' + t('templateId', 0) + t('executeHeightMode', 'relativeToStartPoint') + t('waylineId', 0) +
      t('distance', fx(distance, 1)) + t('duration', fx(duration, 1)) + t('autoFlightSpeed', fx(v, 1)) + '\n' +
      wps.map((_, i) => waylinePm(i)).join('\n') + '\n</Folder>\n</Document>\n</kml>\n';
  }
  const blob = await writeZip([
    { name: 'wpmz/template.kml', data: template },
    { name: 'wpmz/waylines.wpml', data: waylines },
    ...(fly ? [] : [{ name: 'wpmz/res/', data: new Uint8Array(0) }]),
  ], { mime: 'application/vnd.google-earth.kmz' });
  return { blob, template, waylines, distance, duration, name: esc(name) };
}

/** Replace all Placemarks in a WPML document and update a few scalar fields. */
export function replacePlacemarks(doc, placemarks, P, fields = {}) {
  const first = doc.indexOf('<Placemark');
  const last = doc.lastIndexOf('</Placemark>');
  let out;
  if (first >= 0 && last > first) out = doc.slice(0, first) + placemarks + doc.slice(last + '</Placemark>'.length);
  else out = doc.replace(/<\/Folder>/, placemarks + '\n</Folder>');
  for (const [k, v] of Object.entries(fields)) {
    const re = new RegExp(`(<${P}:${k}>)[^<]*(</${P}:${k}>)`, 'g');
    out = out.replace(re, `$1${v}$2`);
  }
  return out;
}

/** Area polygon as KML (DJI Pilot 2 can turn it into a Mapping route). */
export function areaKml(area, name = 'Mapping area') {
  const ring = area.concat([area[0]]).map(([la, lo]) => `${f6(lo)},${f6(la)},0`).join(' ');
  return `<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>${esc(name)}</name>
<Placemark><name>${esc(name)}</name><Polygon><outerBoundaryIs><LinearRing><coordinates>${ring}</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>
</Document></kml>
`;
}

/** Parse a KML/KMZ polygon (first Polygon or LineString) to [[lat, lon], ...]. */
export async function readAreaFile(file) {
  let text;
  if (/\.kmz$/i.test(file.name)) {
    const files = await readZip(await file.arrayBuffer());
    for (const [k, v] of files) if (/\.(kml|wpml)$/i.test(k)) { text = new TextDecoder().decode(v); break; }
  } else text = await file.text();
  if (!text) throw new Error('No KML found');
  const m = /<Polygon[\s\S]*?<coordinates>([\s\S]*?)<\/coordinates>/i.exec(text) || /<LineString[\s\S]*?<coordinates>([\s\S]*?)<\/coordinates>/i.exec(text);
  let pts;
  if (m) pts = m[1].trim().split(/\s+/).map((s) => s.split(',').map(Number)).filter((a) => a.length >= 2 && a.every(isFinite)).map((a) => [a[1], a[0]]);
  else pts = [...text.matchAll(/<coordinates>\s*([-\d.]+),([-\d.]+)/g)].map((x) => [+x[2], +x[1]]);
  if (pts.length > 1 && pts[0][0] === pts[pts.length - 1][0] && pts[0][1] === pts[pts.length - 1][1]) pts.pop();
  if (pts.length < 3) throw new Error('Need at least three points for an area');
  return pts;
}

// ---- DJI Fly mission folders: waypoint/<ID>/<ID>.kmz and waypoint/<ID>/image/ShotSnap.json ----
const ID = '[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}';
/** DJI Fly's per-mission photo-snapshot index, empty: the new route's waypoints have none. */
export const SHOT_SNAP = '{"WAY_POINT":{},"POI_POINT":{}}';

/**
 * The DJI Fly placeholders in a picked file: one mission's <ID>.kmz, or a zip holding mission
 * folders (<ID>/<ID>.kmz, as when a mission folder, or the whole waypoint folder, is zipped).
 * Returns readMissionKmz() results, each with its uuid.
 */
export async function readFlyPlaceholders(buffer, fileName = '') {
  const files = await readZip(buffer);
  const names = [...files.keys()].filter((k) => !/(^|\/)__MACOSX\//.test(k) && !/(^|\/)\._/.test(k));
  if (names.some((k) => /(^|\/)(template\.kml|waylines\.wpml)$/i.test(k))) return [await readMissionKmz(buffer, fileName)];
  const out = [], seen = new Set();
  for (const k of names) {
    const m = new RegExp(`(?:^|/)(${ID})\\.kmz$`).exec(k);
    if (!m || seen.has(m[1].toUpperCase())) continue;
    // inside its own folder (<ID>/<ID>.kmz) when there is one; a loose <ID>.kmz is taken too
    const dir = /(?:^|\/)([^/]+)\/[^/]+$/.exec(k)?.[1];
    if (dir && new RegExp(`^${ID}$`).test(dir) && dir.toUpperCase() !== m[1].toUpperCase()) continue;
    seen.add(m[1].toUpperCase());
    try { out.push(await readMissionKmz(files.get(k), `${m[1]}.kmz`)); } catch { /* not a mission */ }
  }
  if (!out.length) throw new Error('no DJI Fly mission inside (a folder named with a long ID holding <ID>.kmz)');
  return out;
}

/**
 * Missions as DJI Fly keeps them in its waypoint folder, zipped: for each { uuid, kmz (Blob),
 * preview (JPEG Blob, optional) }, <ID>/<ID>.kmz, <ID>/image/ShotSnap.json and
 * map_preview/<ID>/<ID>.jpg (the picture in DJI Fly's mission list). root: a folder to put them
 * in (e.g. 'waypoint/').
 */
export async function flyFolderZip(missions, { root = '' } = {}) {
  const files = [];
  for (const { uuid, kmz, preview } of missions) {
    files.push(
      { name: `${root}${uuid}/`, data: new Uint8Array(0) },
      { name: `${root}${uuid}/${uuid}.kmz`, data: new Uint8Array(await kmz.arrayBuffer()), compress: false },
      { name: `${root}${uuid}/image/`, data: new Uint8Array(0) },
      { name: `${root}${uuid}/image/ShotSnap.json`, data: SHOT_SNAP },
    );
    if (preview) files.push({ name: `${root}map_preview/${uuid}/${uuid}.jpg`, data: new Uint8Array(await preview.arrayBuffer()), compress: false });
  }
  return writeZip(files);
}

/** A new mission ID the way DJI Fly writes them (upper-case UUID). */
export function newMissionId() {
  const b = crypto.getRandomValues(new Uint8Array(16));
  b[6] = (b[6] & 0x0f) | 0x40; b[8] = (b[8] & 0x3f) | 0x80;
  const h = [...b].map((x) => x.toString(16).padStart(2, '0')).join('').toUpperCase();
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}

/** A placeholder's document cut to its first waypoint (all the model needed), to keep it small. */
export function onePlacemark(doc) {
  if (!doc) return doc;
  const a = doc.indexOf('<Placemark'), b = doc.indexOf('</Placemark>', a), z = doc.lastIndexOf('</Placemark>');
  return a >= 0 && b > a ? doc.slice(0, b + 12) + doc.slice(z + 12) : doc;
}
