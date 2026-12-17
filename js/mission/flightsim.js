// Flight simulation of a DJI waypoint mission (WPML: the KMZ files DJI Fly and DJI Pilot 2 fly):
// what the drone would do, moment by moment, from take-off to landing. Pure (no browser), so the
// 3D view (sim3d.js) and the tests share it.
//
// The model is kinematic, from the mission's own settings: take-off to the safe height, the way
// to the first waypoint (flyToWaylineMode), each leg flown straight at its waypoint's speed with
// speeding up and slowing down (stopping at each waypoint, or flying through it, as its turn mode
// says), turns in place where the heading must change, the actions at each waypoint in order
// (gimbal, hover, photo, turn), photos every so many metres or seconds where the mission says so,
// and the finish action (return home at the return height, land, or hover). Speeds, the climb and
// the photo time come from the drone chosen; heights are above the take-off point, as DJI flies
// them, so where you take off from matters: the ground under the route (ground(x, y)) gives the
// height above it.
import { readZip } from '../zip.js';

const R = 6378137, D2R = Math.PI / 180;

/** A local east-north frame (metres) around [lat0, lon0]: exact enough over a few kilometres. */
export function localFrame(lat0, lon0) {
  const kx = D2R * R * Math.cos(lat0 * D2R), ky = D2R * R;
  return { lat0, lon0, toXY: (lat, lon) => [(lon - lon0) * kx, (lat - lat0) * ky], toLL: (x, y) => [lat0 + y / ky, lon0 + x / kx] };
}

/** The mission in a DJI KMZ (ArrayBuffer): waylines.wpml if it has one (what the drone flies), else template.kml. */
export async function missionFromKmz(buffer) {
  const files = await readZip(buffer);
  const dec = new TextDecoder();
  let wl = null, tp = null;
  for (const [k, v] of files) {
    if (/(^|\/)waylines\.wpml$/i.test(k)) wl = dec.decode(v);
    else if (/(^|\/)template\.kml$/i.test(k)) tp = dec.decode(v);
  }
  if (!wl && !tp) throw new Error('This KMZ has no wpmz/waylines.wpml or template.kml: is it a DJI waypoint mission?');
  const M = readWpml(wl || tp);
  // the template has the take-off safety height and such when the waylines file leaves them out
  if (wl && tp) { const T = readWpml(tp); for (const [k, v] of Object.entries(T.config)) if (M.config[k] == null) M.config[k] = v; }
  return M;
}

/**
 * A WPML document (waylines.wpml or template.kml) to { config, heightMode, waypoints, groups }.
 * waypoints: [{ index, lat, lon, height, speed, headingMode, heading, headingPath, poi, turnMode,
 * damping, pitch (the gimbal pitch set for it, or null) }]; groups: [{ start, end, trigger, param,
 * actions: [{ func, hover, pitch, yaw, heading }] }].
 */
export function readWpml(text) {
  const P = (/xmlns:(\w+)="http:\/\/www\.(?:dji|uav)\.com\/wpmz/.exec(text) || [])[1] || 'wpml';
  const tag = (n, s) => { const m = new RegExp(`<${P}:${n}>([^<]*)</${P}:${n}>`).exec(s); return m ? m[1].trim() : null; };
  const num = (n, s, d = null) => { const v = tag(n, s); return v == null || v === '' || !Number.isFinite(+v) ? d : +v; };
  const block = (n, s) => { const m = new RegExp(`<${P}:${n}>([\\s\\S]*?)</${P}:${n}>`).exec(s); return m ? m[1] : null; };
  const all = (n, s) => [...s.matchAll(new RegExp(`<${P}:${n}>([\\s\\S]*?)</${P}:${n}>`, 'g'))].map((m) => m[1]);
  const cfg = block('missionConfig', text) || '';
  const config = {
    flyToWaylineMode: tag('flyToWaylineMode', cfg), finishAction: tag('finishAction', cfg),
    takeOffSecurityHeight: num('takeOffSecurityHeight', cfg), transitSpeed: num('globalTransitionalSpeed', cfg),
    rthHeight: num('globalRTHHeight', cfg), rcLost: tag('executeRCLostAction', cfg),
    drone: num('droneEnumValue', cfg), droneSub: num('droneSubEnumValue', cfg),
  };
  for (const k of Object.keys(config)) if (config[k] == null) delete config[k];
  const fStart = text.indexOf('<Folder'), first = text.indexOf('<Placemark', Math.max(0, fStart));
  const head = text.slice(Math.max(0, fStart), first > 0 ? first : undefined);
  const wayline = new RegExp(`<${P}:executeHeight>`).test(text);
  const heightMode = tag('executeHeightMode', head) || tag('heightMode', block('waylineCoordinateSysParam', head) || '') || 'relativeToStartPoint';
  const autoSpeed = num('autoFlightSpeed', head, 5), globalHeight = num('globalHeight', head, 50);
  const gHead = block('globalWaypointHeadingParam', head) || '';
  const gTurn = tag('globalWaypointTurnMode', head) || 'toPointAndStopWithDiscontinuityCurvature';
  const usePointPitch = tag('gimbalPitchMode', head) === 'usePointSetting';
  const headingOf = (s) => ({
    headingMode: tag('waypointHeadingMode', s) || 'followWayline',
    heading: num('waypointHeadingAngle', s, 0),
    headingPath: tag('waypointHeadingPathMode', s) || 'followBadArc',
    poi: (tag('waypointPoiPoint', s) || '').split(',').map(Number),
  });
  const waypoints = [], groups = [];
  const pms = [...text.matchAll(/<Placemark>([\s\S]*?)<\/Placemark>/g)].map((m) => m[1]);
  pms.forEach((pm, k) => {
    const c = /<coordinates>\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)/.exec(pm);
    if (!c) return;
    const index = num('index', pm, k);
    const height = wayline ? num('executeHeight', pm, globalHeight)
      : num('useGlobalHeight', pm, 0) === 1 ? globalHeight : num(heightMode === 'WGS84' ? 'ellipsoidHeight' : 'height', pm, num('height', pm, globalHeight));
    const speed = !wayline && num('useGlobalSpeed', pm, 0) === 1 ? autoSpeed : num('waypointSpeed', pm, autoSpeed);
    const hb = block('waypointHeadingParam', pm);
    const ownHeading = hb && (wayline || num('useGlobalHeadingParam', pm, 0) !== 1);
    const tb = block('waypointTurnParam', pm);
    const ownTurn = tb && (wayline || num('useGlobalTurnParam', pm, 0) !== 1);
    const w = {
      index, lat: +c[2], lon: +c[1], height, speed: speed > 0 ? speed : autoSpeed,
      ...headingOf(ownHeading ? hb : gHead),
      turnMode: (ownTurn && tag('waypointTurnMode', tb)) || gTurn, damping: ownTurn ? num('waypointTurnDampingDist', tb, 0) : 0,
      pitch: null,
    };
    const gp = block('waypointGimbalHeadingParam', pm);
    if (gp && num('waypointGimbalPitchAngle', gp) != null) w.pitch = num('waypointGimbalPitchAngle', gp);
    else if (usePointPitch && num('gimbalPitchAngle', pm) != null) w.pitch = num('gimbalPitchAngle', pm);
    waypoints.push(w);
    for (const g of all('actionGroup', pm)) {
      const trig = block('actionTrigger', g) || '';
      const start = num('actionGroupStartIndex', g, index), end = num('actionGroupEndIndex', g, start);
      const actions = all('action', g).map((a) => {
        const p = block('actionActuatorFuncParam', a) || '';
        const pitchOn = num('gimbalPitchRotateEnable', p, 1) === 1;
        return {
          func: tag('actionActuatorFunc', a), hover: num('hoverTime', p, 0),
          pitch: pitchOn ? num('gimbalPitchRotateAngle', p) : null, heading: num('aircraftHeading', p),
        };
      });
      groups.push({ start, end, trigger: tag('actionTriggerType', trig) || 'reachPoint', param: num('actionTriggerParam', trig, 0), actions });
    }
  });
  waypoints.sort((a, b) => a.index - b.index);
  // indices to array positions (they are 0..n-1 in every file seen, but be safe)
  const pos = new Map(waypoints.map((w, i) => [w.index, i]));
  for (const g of groups) { g.start = pos.get(g.start) ?? 0; g.end = pos.get(g.end) ?? g.start; }
  return { config, heightMode, wayline, waypoints, groups, prefix: P };
}

// ---------------- the flight ----------------

const angDiff = (a, b) => ((((b - a) % 360) + 540) % 360) - 180; // a → b, shortest, -180..180
const bearing = (dx, dy) => (Math.atan2(dx, dy) / D2R + 360) % 360;
const STOP = /Stop/;

/** Speed profile along a straight leg: length L, entry v0, exit v1, top speed vm, acceleration a. */
function profile(L, v0, v1, vm, a) {
  vm = Math.max(0.1, vm);
  v0 = Math.min(v0, vm);
  v1 = Math.min(v1, vm, Math.sqrt(v0 * v0 + 2 * a * L));
  let peak = Math.sqrt((2 * a * L + v0 * v0 + v1 * v1) / 2);
  if (peak > vm) peak = vm;
  peak = Math.max(peak, v0, v1);
  const tA = (peak - v0) / a, tD = (peak - v1) / a;
  const dA = (peak * peak - v0 * v0) / (2 * a), dD = (peak * peak - v1 * v1) / (2 * a);
  const tC = Math.max(0, (L - dA - dD) / peak);
  return { L, v0, v1, vp: peak, a, tA, tC, tD, dA, dur: tA + tC + tD };
}
function profS(p, t) {
  if (t <= 0) return 0;
  if (t < p.tA) return p.v0 * t + 0.5 * p.a * t * t;
  t -= p.tA;
  if (t < p.tC) return p.dA + p.vp * t;
  t -= p.tC;
  if (t < p.tD) return Math.min(p.L, p.dA + p.vp * p.tC + p.vp * t - 0.5 * p.a * t * t);
  return p.L;
}
function profV(p, t) {
  if (t <= 0) return p.v0;
  if (t < p.tA) return p.v0 + p.a * t;
  t -= p.tA;
  if (t < p.tC) return p.vp;
  t -= p.tC;
  return t < p.tD ? p.vp - p.a * t : p.v1;
}

/**
 * Fly a mission (readWpml result). opts:
 *   drone: { hfov, vfov, maxSpeed, minInterval, battery (minutes) } (drones.js profile)
 *   home: [lat, lon] of the take-off point (default: the first waypoint)
 *   ground(x, y): the ground's height (m) above the take-off point's ground, in the local frame (default flat)
 *   homeAlt: the take-off point's height above sea level (for missions in WGS84 or EGM96 heights)
 *   battery: usable minutes (default the drone's)
 * Returns { frame, segs, photos, path, waypoints, phases, stats, warnings, at(t) }.
 */
export function simulate(M, opts = {}) {
  const drone = opts.drone || { maxSpeed: 12, minInterval: 2, battery: 25 };
  const W0 = M.waypoints;
  if (!W0.length) throw new Error('The mission has no waypoints.');
  const home = opts.home || [W0[0].lat, W0[0].lon];
  const frame = opts.frame || localFrame(home[0], home[1]);
  const ground = opts.ground || (() => 0);
  const acc = opts.accel ?? 2, climb = opts.climb ?? 4, sink = opts.descend ?? 3, yawRate = opts.yawRate ?? 60;
  const photoTime = opts.photoTime ?? Math.max(0.7, drone.minInterval ?? 2), gimbalTime = opts.gimbalTime ?? 0.6;
  const C = M.config || {};
  const secH = C.takeOffSecurityHeight ?? 20, transit = Math.min(C.transitSpeed ?? 10, drone.maxSpeed ?? 15);
  const rthSpeed = Math.min(opts.rthSpeed ?? 10, drone.maxSpeed ?? 15);
  const [hx, hy] = frame.toXY(home[0], home[1]);
  const g0 = ground(hx, hy) || 0; // the take-off point's ground (0 when ground is measured from it)
  const zOf = (w, x, y) => {
    if (M.heightMode === 'realTimeFollowSurface' || M.heightMode === 'aboveGroundLevel') return (ground(x, y) ?? g0) - g0 + w.height;
    if (M.heightMode === 'WGS84' || M.heightMode === 'EGM96') return w.height - (opts.homeAlt ?? 0);
    return w.height;
  };
  const W = W0.map((w, i) => { const [x, y] = frame.toXY(w.lat, w.lon); return { ...w, i, x, y, z: zOf(w, x, y) }; });

  const segs = [], photos = [], phases = [], video = [];
  let t = 0, s = 0, P = [hx, hy, 0], yaw = 0, pitch = 0, phase = 'Take-off', wpAt = -1;
  const startPhase = (name) => { if (phases.length) phases[phases.length - 1].t1 = t; phases.push({ name, t0: t, t1: t }); phase = name; };
  startPhase('Take-off');
  const push = (g) => { g.t0 = t; g.s0 = s; g.phase = phase; g.wp = wpAt; segs.push(g); t += g.dur; s += g.len; };
  const hold = (dur, { yaw1 = yaw, pitch1 = pitch, dir = 0 } = {}) => {
    if (dur <= 1e-6 && yaw1 === yaw && pitch1 === pitch) return;
    push({ a: P.slice(), b: P.slice(), len: 0, prof: null, dur: Math.max(dur, 1e-6), yaw0: yaw, yaw1, yawT: dur, dir, p0: pitch, p1: pitch1, pT: Math.min(dur, gimbalTime) || dur });
    yaw = yaw1; pitch = pitch1;
  };
  const turnTo = (h, dir = 0) => {
    const d = dir > 0 ? ((h - yaw + 360) % 360) : dir < 0 ? -((yaw - h + 360) % 360) : angDiff(yaw, h);
    if (Math.abs(d) > 2) hold(Math.abs(d) / yawRate, { yaw1: (h + 360) % 360, dir: Math.sign(d) });
    else yaw = (h + 360) % 360;
  };
  // a straight leg to Q at top speed v; yaw: 'travel' (face along it), a number (turn smoothly to it), or null (keep)
  const move = (Q, v, { v0 = 0, v1 = 0, yawTo = 'travel', dir = 0, pitchTo = pitch } = {}) => {
    const d = [Q[0] - P[0], Q[1] - P[1], Q[2] - P[2]], L = Math.hypot(...d), Lh = Math.hypot(d[0], d[1]);
    if (L < 1e-3) { if (pitchTo !== pitch) hold(gimbalTime, { pitch1: pitchTo }); return 0; }
    // climbs and descents are slower than flying level
    const vz = d[2] > 0 ? climb : sink, vmax = Math.abs(d[2]) > 1e-6 ? Math.min(v, (vz * L) / Math.abs(d[2])) : v;
    const pr = profile(L, v0, v1, vmax, acc);
    let y1 = yaw, yT = pr.dur;
    if (yawTo === 'travel' && Lh > 0.3) { y1 = bearing(d[0], d[1]); yT = Math.min(pr.dur, Math.abs(angDiff(yaw, y1)) / yawRate); } else if (typeof yawTo === 'number') y1 = (yawTo + 360) % 360;
    push({ a: P.slice(), b: Q.slice(), len: L, prof: pr, dur: pr.dur, yaw0: yaw, yaw1: y1, yawT: yT, dir, p0: pitch, p1: pitchTo, pT: pr.dur });
    P = Q.slice(); yaw = y1; pitch = pitchTo;
    return pr.v1;
  };
  const photo = (kind = 'waypoint') => photos.push({ t, x: P[0], y: P[1], z: P[2], yaw, pitch, wp: wpAt, kind });

  // ----- take-off and the way to the first waypoint -----
  const w0 = W[0];
  yaw = bearing(w0.x - hx, w0.y - hy);
  const firstPitch = W0[0].pitch;
  move([hx, hy, secH], climb, { yawTo: null });
  startPhase('To the first waypoint');
  if (C.flyToWaylineMode === 'pointToPoint') move([w0.x, w0.y, w0.z], transit);
  else {
    // "safely": up (or down) to the first waypoint's height, never below the safe height, then across
    const level = Math.max(secH, w0.z);
    move([hx, hy, level], climb, { yawTo: null });
    move([w0.x, w0.y, level], transit);
    move([w0.x, w0.y, w0.z], sink, { yawTo: null });
  }
  startPhase('Mission');

  // ----- the waypoints -----
  const byStart = new Map();
  for (const g of M.groups) { if (!byStart.has(g.start)) byStart.set(g.start, []); byStart.get(g.start).push(g); }
  const anyGimbalAction = M.groups.some((g) => g.actions.some((a) => a.func === 'gimbalRotate' && a.pitch != null));
  if (!anyGimbalAction && firstPitch != null) pitch = firstPitch;
  const intervals = []; // { from, to, every, by } photos along the legs
  let vIn = 0;
  const missionStart = t;
  for (let i = 0; i < W.length; i++) {
    const w = W[i];
    wpAt = i;
    const stops = STOP.test(w.turnMode) || i === W.length - 1 || i === 0;
    // a stop where the heading is set: turn to it first
    if (stops && (w.headingMode === 'smoothTransition' || w.headingMode === 'fixed')) turnTo(w.heading);
    for (const g of byStart.get(i) || []) {
      if (g.trigger === 'reachPoint' || g.trigger === 'betweenAdjacentPoints') {
        for (const a of g.actions) {
          if (a.func === 'gimbalRotate' || a.func === 'gimbalEvenlyRotate') { if (a.pitch != null) hold(gimbalTime, { pitch1: a.pitch }); }
          else if (a.func === 'hover') hold(a.hover || 0);
          else if (a.func === 'takePhoto' || a.func === 'orientedShoot') { photo(); hold(photoTime); }
          else if (a.func === 'panoShot') { for (let k = 0; k < 4; k++) { photo('pano'); hold(photoTime); } }
          else if (a.func === 'rotateYaw' && a.heading != null) turnTo(a.heading);
          else if (a.func === 'startRecord') video.push({ t0: t, t1: null });
          else if (a.func === 'stopRecord') { const r = video[video.length - 1]; if (r && r.t1 == null) r.t1 = t; }
          else hold(0.5);
        }
      } else if (g.trigger === 'multipleDistance' || g.trigger === 'multipleTiming') {
        if (g.actions.some((a) => a.func === 'takePhoto')) intervals.push({ from: g.start, to: g.end, every: Math.max(0.1, g.param || 1), by: g.trigger === 'multipleDistance' ? 'distance' : 'time' });
      }
    }
    if (i === W.length - 1) break;
    const n = W[i + 1];
    // the heading on the way to the next waypoint
    let yawTo = 'travel', dir = 0;
    if (w.headingMode === 'smoothTransition') {
      yawTo = n.headingMode === 'smoothTransition' || n.headingMode === 'fixed' ? n.heading : null;
      dir = w.headingPath === 'clockwise' ? 1 : w.headingPath === 'counterClockwise' ? -1 : 0;
    } else if (w.headingMode === 'fixed') yawTo = w.heading;
    else if (w.headingMode === 'manually') yawTo = null;
    else if (w.headingMode === 'towardPOI' && w.poi.length >= 2 && Number.isFinite(w.poi[0])) {
      const [px, py] = frame.toXY(w.poi[0], w.poi[1]);
      yawTo = bearing(px - n.x, py - n.y);
    }
    // followWayline from a stop: turn to face the next waypoint before setting off
    const dx = n.x - w.x, dy = n.y - w.y;
    if (yawTo === 'travel' && Math.hypot(dx, dy) > 0.3 && vIn < 0.2) turnTo(bearing(dx, dy));
    const pitchTo = anyGimbalAction || n.pitch == null ? pitch : n.pitch;
    // flying through: as fast round the corner as its angle allows
    let v1 = 0;
    if (!STOP.test(n.turnMode) && i + 1 < W.length - 1) {
      const m = W[i + 2], a1 = Math.atan2(dy, dx), a2 = Math.atan2(m.y - n.y, m.x - n.x);
      const turn = Math.abs(angDiff(a1 / D2R, a2 / D2R));
      v1 = Math.min(w.speed, n.speed) * Math.max(0.15, Math.cos((Math.min(turn, 90) * D2R)));
    }
    vIn = move([n.x, n.y, n.z], w.speed, { v0: vIn, v1, yawTo, dir, pitchTo });
  }
  const missionEnd = t;

  // ----- photos every so many metres or seconds -----
  for (const iv of intervals) {
    const a = segs.find((g) => g.wp === iv.from && g.phase === 'Mission'), lastLeg = segs.filter((g) => g.wp === iv.to - 1 && g.phase === 'Mission').pop();
    if (!a) continue;
    const tA = a.t0, tB = lastLeg ? lastLeg.t0 + lastLeg.dur : missionEnd;
    const sA = a.s0, sB = lastLeg ? lastLeg.s0 + lastLeg.len : s;
    if (iv.by === 'time') for (let tt = tA; tt <= tB + 1e-6; tt += Math.max(iv.every, 0.1)) photos.push({ ...poseAt(segs, tt), t: tt, wp: -1, kind: 'interval' });
    else for (let ss = sA; ss <= sB + 1e-6; ss += iv.every) { const tt = timeAtS(segs, ss, tA, tB); photos.push({ ...poseAt(segs, tt), t: tt, wp: -1, kind: 'interval' }); }
  }
  photos.sort((p, q) => p.t - q.t);

  // ----- the end: home, land, or stay -----
  const end = C.finishAction || 'goHome';
  let landsAt = null, endNote = '';
  wpAt = W.length - 1;
  if (end === 'goHome') {
    startPhase('Return home');
    const rth = Math.max(C.rthHeight ?? 30, P[2]);
    move([P[0], P[1], rth], climb, { yawTo: null });
    move([hx, hy, rth], rthSpeed);
    startPhase('Landing');
    move([hx, hy, Math.min(rth, 3)], sink, { yawTo: null });
    move([hx, hy, 0], 0.7, { yawTo: null });
    landsAt = [hx, hy];
  } else if (end === 'autoLand') {
    startPhase('Landing');
    const gz = (ground(P[0], P[1]) ?? g0) - g0;
    move([P[0], P[1], gz + 3], sink, { yawTo: null });
    move([P[0], P[1], gz], 0.7, { yawTo: null });
    landsAt = [P[0], P[1]];
    endNote = 'The mission ends by landing where it finishes, not at home.';
  } else if (end === 'gotoFirstWaypoint') {
    startPhase('Back to the first waypoint');
    move([w0.x, w0.y, w0.z], transit);
    hold(2);
    endNote = 'The drone ends hovering over the first waypoint: you land it.';
  } else {
    hold(2);
    endNote = 'The drone ends hovering where the mission finishes: you fly it back and land.';
  }
  phases[phases.length - 1].t1 = t;
  for (const r of video) if (r.t1 == null) r.t1 = t;

  // ----- the path flown, and what to know -----
  const path = [segs[0].a];
  for (const g of segs) if (g.len > 0) path.push(g.b);
  const aglAt = (x, y, z) => z - ((ground(x, y) ?? g0) - g0);
  let minAgl = Infinity, minAglAt = null, maxAgl = 0, maxDist = 0, maxH = 0, maxV = 0;
  for (const g of segs) {
    if (g.len <= 0) continue;
    maxV = Math.max(maxV, g.prof.vp);
    const n = Math.max(1, Math.ceil(g.len / 2));
    for (let k = 0; k <= n; k++) {
      const f = k / n, x = g.a[0] + (g.b[0] - g.a[0]) * f, y = g.a[1] + (g.b[1] - g.a[1]) * f, z = g.a[2] + (g.b[2] - g.a[2]) * f;
      maxDist = Math.max(maxDist, Math.hypot(x - hx, y - hy));
      maxH = Math.max(maxH, z);
      if (g.phase === 'Take-off' || g.phase === 'Landing') continue;
      const h = aglAt(x, y, z);
      if (h < minAgl) { minAgl = h; minAglAt = [x, y, z]; }
      maxAgl = Math.max(maxAgl, h);
    }
  }
  const battery = opts.battery ?? drone.battery ?? 25;
  const stats = {
    duration: t, missionTime: missionEnd - missionStart, distance: s, photos: photos.length, waypoints: W.length,
    minAgl: Number.isFinite(minAgl) ? minAgl : null, minAglAt, maxAgl, maxDist, maxHeight: maxH, maxSpeed: maxV,
    battery, batteryUsed: t / (battery * 60), landsAt, endNote, video,
  };
  const warnings = [];
  const say = (level, text) => warnings.push({ level, text });
  const mm = (x) => { const r = Math.round(x); return `${Math.floor(r / 60)}:${String(r % 60).padStart(2, '0')}`; };
  if (drone.maxWaypoints && W.length > drone.maxWaypoints) say('bad', `${W.length} waypoints: more than the ${drone.maxWaypoints} this drone takes.`);
  if (stats.batteryUsed > 1) say('bad', `The flight takes about ${mm(t)}, longer than the ${battery} min of battery set: the drone would come home before the end.`);
  else if (stats.batteryUsed > 0.85) say('warn', `The flight takes about ${mm(t)} of the ${battery} min of battery set: little to spare (wind, a second try).`);
  if (stats.minAgl != null && stats.minAgl < 0) say('bad', `The route goes into the ground (${Math.round(-stats.minAgl)} m below it at the lowest), from the elevation data. Check the take-off point and the heights.`);
  else if (stats.minAgl != null && stats.minAgl < 15) say('warn', `At its lowest the drone is ${Math.round(stats.minAgl)} m above the ground: trees, poles and buildings are not in the elevation data.`);
  if (maxAgl > 120) say('warn', `Up to ${Math.round(maxAgl)} m above the ground: over 120 m, the limit in many countries.`);
  if (maxDist > 500) say('warn', `Up to ${Math.round(maxDist)} m from the take-off point: keep it in sight.`);
  if (drone.maxSpeed && W.some((w) => w.speed > drone.maxSpeed + 0.05)) say('warn', `Some legs ask for more than this drone's ${drone.maxSpeed} m/s.`);
  for (const iv of intervals) if (iv.by === 'time' && iv.every < (drone.minInterval ?? 0)) { say('warn', `Photos every ${iv.every} s: faster than this camera's ${drone.minInterval} s.`); break; }
  if (M.heightMode === 'WGS84' || M.heightMode === 'EGM96') say('warn', 'This mission gives heights above sea level: shown from the elevation data, which can be several metres out.');
  if (endNote) say('info', endNote);
  return { frame, home: [hx, hy], segs, photos, path, waypoints: W, phases, stats, warnings, at: (tt) => poseAt(segs, tt) };
}

/** The drone at time t: { x, y, z, yaw, pitch, v, phase, wp }. */
export function poseAt(segs, t) {
  let lo = 0, hi = segs.length - 1;
  if (t <= segs[0].t0) hi = 0;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (segs[m].t0 <= t) lo = m; else hi = m - 1; }
  const g = segs[lo], tt = Math.max(0, Math.min(g.dur, t - g.t0));
  const sv = g.prof ? profS(g.prof, tt) : 0, f = g.len > 0 ? sv / g.len : 0;
  const fy = g.yawT > 1e-6 ? Math.min(1, tt / g.yawT) : 1, fp = g.pT > 1e-6 ? Math.min(1, tt / g.pT) : 1;
  let d = g.dir > 0 ? (g.yaw1 - g.yaw0 + 360) % 360 : g.dir < 0 ? -((g.yaw0 - g.yaw1 + 360) % 360) : angDiff(g.yaw0, g.yaw1);
  return {
    x: g.a[0] + (g.b[0] - g.a[0]) * f, y: g.a[1] + (g.b[1] - g.a[1]) * f, z: g.a[2] + (g.b[2] - g.a[2]) * f,
    yaw: (g.yaw0 + d * fy + 360) % 360, pitch: g.p0 + (g.p1 - g.p0) * fp, v: g.prof ? profV(g.prof, tt) : 0,
    s: g.s0 + sv, phase: g.phase, wp: g.wp,
  };
}

/** The time at path length sS, between tA and tB. */
function timeAtS(segs, sS, tA, tB) {
  for (const g of segs) {
    if (g.t0 + g.dur < tA || g.t0 > tB || g.len <= 0) continue;
    if (sS <= g.s0 + g.len + 1e-9) {
      const want = Math.max(0, sS - g.s0);
      let lo = 0, hi = g.dur;
      for (let k = 0; k < 40; k++) { const m = (lo + hi) / 2; if (profS(g.prof, m) < want) lo = m; else hi = m; }
      return g.t0 + hi;
    }
  }
  return tB;
}

/** The camera's axes at a pose: forward, right and up (east, north, up), yaw clockwise from north, pitch down negative. */
export function cameraAxes(yaw, pitch) {
  const y = yaw * D2R, p = pitch * D2R;
  const f = [Math.sin(y) * Math.cos(p), Math.cos(y) * Math.cos(p), Math.sin(p)];
  const r = [Math.cos(y), -Math.sin(y), 0];
  const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
  return { f, r, u };
}

/**
 * Where a photo's corners land on the ground: rays through the image corners (the long side across
 * the drone) marched down to ground(x, y). A corner above the horizon stops at maxDist. Returns
 * [[x, y, z] × 4] (top-left, top-right, bottom-right, bottom-left as the camera sees it) and the centre.
 */
export function footprint(pose, hfov, vfov, ground, { maxDist = 400 } = {}) {
  const { f, r, u } = cameraAxes(pose.yaw, pose.pitch), th = Math.tan(hfov / 2), tv = Math.tan(vfov / 2);
  const hit = (sx, sy) => {
    const d = [f[0] + sx * th * r[0] + sy * tv * u[0], f[1] + sx * th * r[1] + sy * tv * u[1], f[2] + sx * th * r[2] + sy * tv * u[2]];
    const l = Math.hypot(...d); d[0] /= l; d[1] /= l; d[2] /= l;
    return rayGround([pose.x, pose.y, pose.z], d, ground, maxDist);
  };
  const corners = [hit(-1, 1), hit(1, 1), hit(1, -1), hit(-1, -1)];
  return { corners, centre: hit(0, 0) };
}

/** March a ray from o along unit d to the ground; the point where it meets it, or the end at maxDist. */
export function rayGround(o, d, ground, maxDist = 400) {
  const above = (k) => o[2] + d[2] * k - (ground(o[0] + d[0] * k, o[1] + d[1] * k) ?? 0);
  let a = 0, ha = above(0);
  if (ha <= 0) return [o[0], o[1], o[2]];
  let step = Math.max(0.5, ha / 8);
  while (a < maxDist) {
    const b = Math.min(maxDist, a + step), hb = above(b);
    if (hb <= 0) {
      let lo = a, hi = b;
      for (let k = 0; k < 30; k++) { const m = (lo + hi) / 2; if (above(m) > 0) lo = m; else hi = m; }
      return [o[0] + d[0] * hi, o[1] + d[1] * hi, o[2] + d[2] * hi, true];
    }
    a = b; step = Math.max(0.5, Math.min(step * 1.25, hb / 4 + 0.5));
  }
  return [o[0] + d[0] * maxDist, o[1] + d[1] * maxDist, o[2] + d[2] * maxDist, false];
}

// ---------------- a flight as it was flown, from its photos ----------------

/**
 * The flights in a set of photos, each as a mission the simulator replays (simulate does not fly it:
 * see replay). shots: [{ t (ms, the photo's time, or null), lat, lon, z (m above the take-off point),
 * yaw, pitch (the camera's, degrees), name }]. Photos more than gap ms apart start another flight (a
 * new battery). Returns [{ name, M }], M: { flown: true, shots, waypoints, groups: [], config: {} }.
 */
export function flownMissions(shots, { gap = 180000, name = 'Flight' } = {}) {
  const S = shots.filter((s) => Number.isFinite(s.lat) && Number.isFinite(s.lon) && Number.isFinite(s.z));
  const timed = S.filter((s) => Number.isFinite(s.t)).length > S.length * 0.8;
  if (timed) S.sort((a, b) => (a.t ?? 0) - (b.t ?? 0));
  const runs = [];
  for (const s of S) {
    const last = runs[runs.length - 1], prev = last?.[last.length - 1];
    if (!last || (timed && Number.isFinite(s.t) && Number.isFinite(prev.t) && s.t - prev.t > gap)) runs.push([s]);
    else last.push(s);
  }
  return runs.filter((r) => r.length).map((r, k) => ({
    name: runs.length > 1 ? `${name} ${k + 1}` : name,
    M: {
      flown: true, timed, shots: r, groups: [], config: {}, heightMode: 'relativeToStartPoint',
      waypoints: r.map((s, i) => ({ index: i, lat: s.lat, lon: s.lon, height: s.z, headingMode: 'flown', pitch: s.pitch, group: `${Math.round(s.pitch / 15)}|${Math.round(s.z / 10)}` })),
    },
  }));
}

/**
 * Replay a flown mission (flownMissions): straight from photo to photo in the time between them (a
 * steady speed; photos without times: at 5 m/s with a 2 s stop), the camera turning between their
 * angles. Before the first photo it takes off where it is told (opts.home, default under the first
 * photo) and flies there; after the last it flies home and lands: those two are guessed, the photos
 * do not say. opts as simulate's, and dz: added to every photo's height (where the ground it was
 * measured from sits in this frame). Returns what simulate does.
 */
export function replay(M, opts = {}) {
  const drone = opts.drone || { maxSpeed: 12, battery: 25 };
  const sh = M.shots;
  if (!sh?.length) throw new Error('The flight has no photos with positions.');
  const home = opts.home || [sh[0].lat, sh[0].lon];
  const frame = opts.frame || localFrame(home[0], home[1]);
  const ground = opts.ground || (() => 0), dz = opts.dz || 0;
  const [hx, hy] = frame.toXY(home[0], home[1]);
  const g0 = ground(hx, hy) || 0;
  const W = M.waypoints.map((w, i) => { const [x, y] = frame.toXY(w.lat, w.lon); return { ...w, i, x, y, z: sh[i].z + dz }; });
  const segs = [], photos = [], phases = [];
  let t = 0, s = 0, P = [hx, hy, 0], yaw = sh[0].yaw ?? 0, pitch = 0, phase = '', wpAt = -1;
  const startPhase = (name) => { if (phases.length) phases[phases.length - 1].t1 = t; phases.push({ name, t0: t, t1: t }); phase = name; };
  const push = (g) => { g.t0 = t; g.s0 = s; g.phase = phase; g.wp = wpAt; segs.push(g); t += g.dur; s += g.len; };
  // a straight move to Q in dur seconds (or at speed v), turning to yaw1 and tilting to pitch1 on the way
  const move = (Q, { dur = null, v = 8, yaw1 = yaw, pitch1 = pitch } = {}) => {
    const len = Math.hypot(Q[0] - P[0], Q[1] - P[1], Q[2] - P[2]);
    const d = Math.max(1e-3, dur ?? len / v), sp = len / d;
    const prof = len > 1e-6 ? { L: len, v0: sp, v1: sp, vp: sp, a: 1, tA: 0, tC: d, tD: 0, dA: 0, dur: d } : null;
    push({ a: P.slice(), b: Q.slice(), len: prof ? len : 0, prof, dur: d, yaw0: yaw, yaw1, yawT: d, dir: 0, p0: pitch, p1: pitch1, pT: d });
    P = Q.slice(); yaw = ((yaw1 % 360) + 360) % 360; pitch = pitch1;
  };
  const climb = 4, sink = 3, transit = Math.min(10, drone.maxSpeed ?? 10);
  startPhase('Take-off');
  if (W[0].z > 0.5) move([hx, hy, W[0].z], { v: climb });
  startPhase('To the first photo');
  move([W[0].x, W[0].y, W[0].z], { v: transit, yaw1: sh[0].yaw ?? yaw, pitch1: sh[0].pitch ?? -90 });
  startPhase('Mission');
  const missionStart = t;
  let longest = 0;
  for (let i = 0; i < W.length; i++) {
    wpAt = i;
    if (i) {
      const a = sh[i - 1], b = sh[i];
      const len = Math.hypot(W[i].x - P[0], W[i].y - P[1], W[i].z - P[2]);
      let dur = M.timed && Number.isFinite(a.t) && Number.isFinite(b.t) ? (b.t - a.t) / 1000 : len / 5 + 2;
      if (!(dur > 0.05)) dur = Math.max(0.3, len / Math.max(1, drone.maxSpeed ?? 12));
      longest = Math.max(longest, dur);
      wpAt = i - 1;
      move([W[i].x, W[i].y, W[i].z], { dur, yaw1: b.yaw ?? yaw, pitch1: b.pitch ?? pitch });
      wpAt = i;
    }
    photos.push({ t, x: P[0], y: P[1], z: P[2], yaw, pitch, wp: i, kind: 'waypoint', name: sh[i].name });
  }
  const missionEnd = t;
  startPhase('Return home');
  wpAt = -1;
  move([hx, hy, P[2]], { v: transit });
  startPhase('Landing');
  if (P[2] > 0.3) move([hx, hy, 0], { v: sink });
  phases[phases.length - 1].t1 = t;

  const path = [segs[0].a];
  for (const g of segs) if (g.len > 0) path.push(g.b);
  const aglAt = (x, y, z) => z - ((ground(x, y) ?? g0) - g0);
  let minAgl = Infinity, minAglAt = null, maxAgl = 0, maxDist = 0, maxH = 0, maxV = 0;
  for (const g of segs) {
    if (g.len <= 0) continue;
    if (g.phase === 'Mission') maxV = Math.max(maxV, g.prof.vp);
    const n = Math.max(1, Math.ceil(g.len / 2));
    for (let k = 0; k <= n; k++) {
      const f = k / n, x = g.a[0] + (g.b[0] - g.a[0]) * f, y = g.a[1] + (g.b[1] - g.a[1]) * f, z = g.a[2] + (g.b[2] - g.a[2]) * f;
      maxDist = Math.max(maxDist, Math.hypot(x - hx, y - hy)); maxH = Math.max(maxH, z);
      if (g.phase !== 'Mission') continue;
      const h = aglAt(x, y, z);
      if (h < minAgl) { minAgl = h; minAglAt = [x, y, z]; }
      maxAgl = Math.max(maxAgl, h);
    }
  }
  const battery = opts.battery ?? drone.battery ?? 25;
  const stats = {
    duration: t, missionTime: missionEnd - missionStart, distance: s, photos: photos.length, waypoints: W.length,
    minAgl: Number.isFinite(minAgl) ? minAgl : null, minAglAt, maxAgl, maxDist, maxHeight: maxH, maxSpeed: maxV,
    battery, batteryUsed: t / (battery * 60), landsAt: 'home', endNote: null, video: [], flown: true,
  };
  const mm = (x) => { const r = Math.round(x); return `${Math.floor(r / 60)}:${String(r % 60).padStart(2, '0')}`; };
  const warnings = [{ level: 'info', text: `The flight as flown, from its ${photos.length} photos${M.timed ? ` (${mm(missionEnd - missionStart)} from the first to the last)` : ' (they have no times: paced at 5 m/s)'}. The take-off, the way to the first photo, and the way home are guessed: the photos do not show them.` }];
  if (longest > 60) warnings.push({ level: 'info', text: `One gap between photos is ${mm(longest)}: the drone is shown moving slowly through it (it may have hovered, or flown elsewhere).` });
  if (stats.minAgl != null && stats.minAgl < 0) warnings.push({ level: 'warn', text: `Some photos are shown ${Math.round(-stats.minAgl)} m below the ground there: the photos' heights and the ground's do not quite agree.` });
  return { frame, home: [hx, hy], segs, photos, path, waypoints: W, phases, stats, warnings, at: (tt) => poseAt(segs, tt) };
}
