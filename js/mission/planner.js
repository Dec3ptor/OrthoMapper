// Mapping mission planner: parallel flight lines ("lawnmower") over a polygon, photo spacing from
// overlap; a second pass at 90° (double grid), the same with the camera tilted (oblique, for 3D), or
// an orbit around a structure. Heights can follow the ground from a height map. A plan is one or
// more such flights flown in turn (an orbit, another orbit higher up, then a grid…), joined into
// one route and split into missions by waypoint limit and battery time.
import { LocalFrame, polygonAreaXY } from '../geo.js';
import { footprintAt } from './drones.js';
import { profileBreaks } from './terrain.js';

const DEG = Math.PI / 180;

export const PATTERNS = {
  grid: 'Grid',
  double: 'Double grid',
  oblique: 'Oblique double grid',
  orbit: 'Orbit',
  facade: 'Wall close-up',
  shots: 'Shots',
};

/**
 * area: [[lat, lon], ...] (≥ 3)
 * p: { drone, height, front, side (0..1), angle (deg from north, null = auto), margin, speed (null = auto),
 *      pitch, trigger ('waypoint'|'distance'|'time'), pattern ('grid'|'double'|'oblique'|'orbit'),
 *      hover (s before each photo when stopping), maxWaypoints, battery (min),
 *      terrain: null | { at(lat, lon) → ground metres | null, takeoff: [lat, lon], source } }
 * With terrain, `height` is above the ground under each waypoint; the heights in the mission are
 * relative to the take-off point, as DJI's apps fly them.
 */
export function planMission(area, p) {
  return planFlights(area, [p], p);
}

/**
 * A plan of several flights over the same area, flown in the order given, as one route: flights is
 * a list of planMission's p (each its own pattern, height, overlaps, pitch, speed, photos), shared
 * the drone, terrain, maxWaypoints, battery and end (what the drone does after the last waypoint:
 * 'goHome', 'autoLand', 'noAction' (hover) or 'gotoFirstWaypoint'). Between flights at different
 * heights the drone climbs before it moves, or moves before it descends, so it never cuts down
 * through what it was flying round. Returns planMission's result for the whole route, its fields
 * of one flight from the first, and flights: each one's own (pattern, height, photos, time…).
 */
/** The most photos one plan makes: past this it is not made (too big to fly, or to make a map of, here). */
export const MAX_PLAN_PHOTOS = 20000;
const fmtN = (x) => Math.round(x).toLocaleString('en');
/** An error for a plan too big to make (err.tooBig: true, err.photos: about how many). */
function tooBig(photos, why = '') {
  const e = new Error(`This plan would take about ${fmtN(photos)} photos, more than the ${fmtN(MAX_PLAN_PHOTOS)} the planner makes${why}. ` +
    'Outline a smaller area (or split it into several), fly higher, or use less overlap.');
  e.tooBig = true; e.photos = photos;
  return e;
}

export function planFlights(area, flights, shared = {}) {
  if (!area || area.length < 3 || !flights?.length) return null;
  const lat0 = area.reduce((s, q) => s + q[0], 0) / area.length, lon0 = area.reduce((s, q) => s + q[1], 0) / area.length;
  const frame = new LocalFrame(lat0, lon0, 0);
  const toLL = (e, n) => { const g = frame.toGeodetic(e, n, 0); return [g[0], g[1]]; };
  const poly = area.map(([la, lo]) => { const e = frame.toENU(la, lo, 0); return [e[0], e[1]]; });
  // (a flight may have its own outline: a thing on the site to orbit or fly over)
  const polyOf = (A) => A.map(([la, lo]) => { const e = frame.toENU(la, lo, 0); return [e[0], e[1]]; });
  const toEN = (la, lo) => { const e = frame.toENU(la, lo, 0); return [e[0], e[1]]; };
  const F = flights.map((f) => flightPlan({ ...shared, ...f }, f.area?.length >= 3 ? polyOf(f.area) : poly, toLL, toEN));
  const photosAll = F.reduce((a, f) => a + f.lines.reduce((b, L) => b + L.photos, 0), 0);
  if (photosAll > MAX_PLAN_PHOTOS) throw tooBig(photosAll, ' (all its flights together)');
  const d = F[0].p.drone, many = F.length > 1;
  // advice: each flight's, once when several say the same, else named by its flight
  const advice = [], seen = new Map();
  F.forEach((f, k) => f.advice.forEach((a) => { if (!seen.has(a.text)) seen.set(a.text, { a, ks: [] }); seen.get(a.text).ks.push(k); }));
  for (const { a, ks } of seen.values()) advice.push(many && ks.length === 1 ? { ...a, text: `Flight ${ks[0] + 1} (${flightName(F[ks[0]])}): ${a.text}` } : a);

  // the route: each flight's lines in turn, a climb (or a descent) between flights where needed
  const units = [];
  F.forEach((f, k) => f.lines.forEach((L) => units.push({ L, f, k })));
  const climb = 3; // m/s, up or down
  const hOf = (q, f) => q.height ?? f.p.height;
  const transit = (u0, u1) => {
    if (!u0 || u0.k === u1.k) return null;
    const P = u0.L.points[u0.L.points.length - 1], Q = u1.L.points[0], hp = hOf(P, u0.f), hq = hOf(Q, u1.f);
    if (Math.abs(hq - hp) < 2 || Math.hypot(Q.e - P.e, Q.n - P.n) < 2) return null;
    return hq > hp ? { e: P.e, n: P.n, height: hq } : { e: Q.e, n: Q.n, height: hp };
  };
  const moveTime = (u0, u1) => {
    if (!u0) return 0;
    const P = u0.L.points[u0.L.points.length - 1], Q = u1.L.points[0];
    return Math.hypot(Q.e - P.e, Q.n - P.n) / u1.f.speed + Math.abs(hOf(Q, u1.f) - hOf(P, u0.f)) / climb + (u0.k !== u1.k ? 5 : 0);
  };
  const maxWp = shared.maxWaypoints || flights[0].maxWaypoints || d.maxWaypoints;
  const maxTime = (shared.battery || flights[0].battery || d.battery) * 60 - 120; // reserve for transit and landing
  const missions = [];
  let cur = null, prev = null;
  for (const u of units) {
    const tr = cur && cur.units.length ? transit(prev, u) : null, extra = tr ? 1 : 0;
    const t = u.f.lineTime(u.L) + (cur && cur.units.length ? moveTime(prev, u) : 0);
    if (!cur || cur.waypoints + u.L.points.length + extra > maxWp || (cur.time + t > maxTime && cur.units.length)) {
      cur = { units: [], transits: [], waypoints: 0, time: 0, distance: 0, photos: 0 };
      missions.push(cur);
    }
    if (cur.units.length) {
      const P = prev.L.points[prev.L.points.length - 1], Q = u.L.points[0];
      cur.distance += Math.hypot(Q.e - P.e, Q.n - P.n);
      const tr2 = transit(prev, u);
      if (tr2) { cur.transits[cur.units.length] = tr2; cur.waypoints++; }
    }
    cur.units.push(u); cur.waypoints += u.L.points.length; cur.time += t; cur.distance += u.L.length; cur.photos += u.L.photos;
    prev = u;
  }
  for (const m of missions) {
    m.lines = m.units.map((u) => u.L);
    m.flights = [...new Set(m.units.map((u) => u.k))];
    m.waypointsLL = [];
    m.units.forEach((u, li) => {
      const f = u.f, own = { pitch: f.pitch, speed: f.speed, trigger: f.trigger, hover: f.hover, interval: f.trigger === 'time' ? f.photoSpacing / f.speed : f.photoSpacing, flight: u.k };
      const tr = m.transits[li];
      if (tr) { const [lat, lon] = toLL(tr.e, tr.n); m.waypointsLL.push({ lat, lon, height: tr.height, transit: true, line: li, ...own }); }
      u.L.points.forEach((q, k) => {
        const [lat, lon] = toLL(q.e, q.n);
        const w = { lat, lon, lineStart: k === 0, lineEnd: k === u.L.points.length - 1, line: li, photos: u.L.photos, ...own };
        if (q.height != null || many) w.height = hOf(q, f);
        if (q.heading != null) w.heading = q.heading;
        if (q.pitch != null) w.pitch = q.pitch;
        if (q.pass) w.pass = true;
        return m.waypointsLL.push(w);
      });
    });
    delete m.units; delete m.transits;
  }
  // what stands on the site (shared.clearance: a path [[lat, lon, height above take-off]] → the
  // spans too close to it): each mission's way from its first waypoint to its last
  let conflicts = [];
  if (shared.clearance) {
    missions.forEach((m, mi) => {
      const path = m.waypointsLL.map((w) => [w.lat, w.lon, w.height ?? F[w.flight]?.p.height ?? F[0].p.height]);
      for (const c of shared.clearance(path)) {
        const w = m.waypointsLL[c.from] || m.waypointsLL[0];
        conflicts.push({ ...c, mission: mi, flight: w.flight ?? 0 });
      }
    });
    if (conflicts.length) {
      const what = (c) => (c.object ? `${c.object.kind === 'object' ? 'something' : `a ${c.object.kind}`} (${Math.round(c.object.height)} m tall)` : 'the ground');
      const list = conflicts.slice(0, 4).map((c) => `mission ${c.mission + 1}, flight ${c.flight + 1}: ${Math.max(0, c.d).toFixed(1)} m from ${what(c)}${c.need != null ? `, clear above ${Math.ceil(c.need)} m` : ''}`).join('; ');
      advice.unshift({ level: 'bad', text: `Too close to what stands on the site (${shared.clearanceMargin ?? 5} m margin${groundNote(shared)}) in ${conflicts.length} place${conflicts.length > 1 ? 's' : ''} (red on the map): ${list}${conflicts.length > 4 ? '…' : ''}. Fly higher or further off, or move the take-off point if the heights are wrong.` });
    } else advice.push({ level: 'good', text: `Clear of everything the site model shows by at least ${shared.clearanceMargin ?? 5} m${groundNote(shared)} (from the first waypoint to the last). Thin things (wires, thin branches) may not be in it.` });
  }
  // planned for one take-off spot (heights fitted to the ground, or checked against a site): say where
  const T = shared.takeoffSpot;
  if (T && (shared.clearance || F.some((f) => f.terrain || f.pattern === 'facade' || f.pattern === 'shots'))) advice.splice(advice.findIndex((a) => a.level !== 'bad') + 1 ? advice.findIndex((a) => a.level !== 'bad') : advice.length, 0, { level: 'warn', text: `Take off from ${T.name} (${T.lat.toFixed(6)}, ${T.lon.toFixed(6)}): every waypoint's height is measured from there, so taking off a metre higher or lower moves the whole flight a metre up or down.` });
  const total = missions.reduce((a, m) => ({ time: a.time + m.time, distance: a.distance + m.distance, photos: a.photos + m.photos, waypoints: a.waypoints + m.waypoints }), { time: 0, distance: 0, photos: 0, waypoints: 0 });
  if (missions.length > 1) advice.push({ level: 'info', text: `Split into ${missions.length} missions (waypoint limit ${maxWp} / about ${Math.round(maxTime / 60)} min of flying each).` });
  if (many && F.some((f, k) => k && Math.abs(f.p.height - F[k - 1].p.height) >= 2)) advice.push({ level: 'info', text: 'Between flights at different heights the drone climbs before it moves on, or moves before it comes down, so it does not cut through what it was flying round.' });
  // 3D models and splats: the photos of each flight must match the others', and orbits join up
  // only when each is no more than twice as high as the one below it
  const hs = F.filter((f) => f.orbitInfo).map((f) => f.p.height).sort((a, b) => a - b);
  const gap = hs.findIndex((h, i) => i && h > 2 * hs[i - 1] + 1);
  if (gap > 0) advice.push({ level: 'warn', text: `The orbits at ${Math.round(hs[gap - 1])} m and ${Math.round(hs[gap])} m are far apart: one more than twice as high as the other sees it too differently for the photos to join up. Add an orbit between them.` });
  if (F.some((f) => f.pitch > -85)) advice.push({ level: 'info', text: 'For a 3D model or splats, set the camera by hand before you fly so every photo matches: fixed exposure (shutter 1/500 s or faster), fixed white balance, focus fixed (at infinity) and no zoom. Fly in even light (overcast, or the sun high) and fly all the flights in one go: shadows and light that change between photos show as blotches and floaters.' });
  const end = shared.end || 'goHome';
  // each flight's own numbers
  const perFlight = F.map((f, k) => {
    const wps = missions.flatMap((m) => m.waypointsLL.filter((w) => w.flight === k && !w.transit));
    return {
      pattern: f.pattern, name: flightName(f), height: f.p.height, pitch: f.pitch, speed: f.speed, gsd: f.fp.gsd, photos: f.lines.reduce((a, L) => a + L.photos, 0),
      waypoints: wps.length, time: f.lines.reduce((a, L) => a + f.lineTime(L), 0), radius: f.orbitInfo?.radius ?? null, lineSpacing: f.orbitInfo ? null : f.lineSpacing, photoSpacing: f.photoSpacing,
      maxHeight: f.hMax, minHeight: f.hMin,
    };
  });
  const f0 = F[0];
  return {
    frame, poly, angle: f0.angle, speed: f0.speed, footprint: f0.fp, lineSpacing: f0.lineSpacing, photoSpacing: f0.photoSpacing, area: polygonAreaXY(poly), pattern: f0.pattern, orbit: f0.orbitInfo,
    missions, total, advice, height: f0.p.height, maxHeight: Math.max(...F.map((f) => f.hMax)), minHeight: Math.min(...F.map((f) => f.hMin)), pitch: f0.pitch, trigger: f0.trigger, hover: f0.hover, terrain: f0.terrain,
    distanceInterval: f0.photoSpacing, timeInterval: f0.photoSpacing / f0.speed, end, flights: perFlight, conflicts,
    lineCoords: F.flatMap((f) => f.lines.map((L) => [toLL(L.a[0], L.a[1]), toLL(L.b[0], L.b[1])])),
  };
}

/** A flight's short name: 'Orbit at 40 m'. */
function flightName(f) { return `${PATTERNS[f.pattern]} at ${Math.round(f.p.height)} m`; }

/** How close a pass may come to open ground (where nothing stands), at most: low enough for a wall's foot. */
export const GROUND_CLEAR = 2;
const groundNote = (sh) => (sh.clearanceGround != null && sh.clearanceGround < (sh.clearanceMargin ?? 5) ? `, ${sh.clearanceGround} m over open ground` : '');

// One flight: its lines and points (east, north in the plan's frame; heights, headings), speed,
// photo spacing, advice; lineTime(L) its time on a line. Not split into missions.
function flightPlan(p, poly, toLL, toEN) {
  const d = p.drone;
  const pattern = PATTERNS[p.pattern] ? p.pattern : p.crosshatch ? 'double' : 'grid';
  const orbit = pattern === 'orbit', own = pattern === 'facade' || pattern === 'shots';
  const trigger = orbit || own ? 'waypoint' : p.trigger;
  const margin = p.margin ?? 0;
  let pitch = p.pitch ?? -90;
  if (pattern === 'oblique' && pitch <= -85) pitch = -60;
  if (pattern === 'facade') pitch = Math.max(-45, Math.min(20, p.pitch > -85 ? p.pitch : 0));
  let fp = footprintAt(d, p.height);
  const lineSpacing = fp.across * (1 - p.side);
  let photoSpacing = fp.along * (1 - p.front);
  const angle = p.angle != null && isFinite(p.angle) ? p.angle : bestAngle(poly);
  const advice = [];
  let lines, orbitInfo = null;
  if (pattern === 'facade') {
    // a wall, close up: rows along it at a distance, from its foot to its top, the camera facing it
    const W = p.wall;
    if (!W) throw new Error('A wall close-up needs a wall: pick one on the 3D site.');
    const A = toEN(W.a[0], W.a[1]), B = toEN(W.b[0], W.b[1]), len = Math.hypot(B[0] - A[0], B[1] - A[1]);
    const ux = (B[0] - A[0]) / len, uy = (B[1] - A[1]) / len;
    // (outwards: the side given, else to the right of a → b)
    const ox = W.out ? W.out[0] : uy, oy = W.out ? W.out[1] : -ux;
    const dist = Math.max(2, p.margin || 8);
    fp = { ...footprintAt(d, dist), slant: dist };
    const across = fp.across * (1 - p.front), up = fp.along * (1 - p.side);
    if (!(across > 0.2 && up > 0.2)) throw new Error('The overlap is too high for this distance: the photos would be less than 20 cm apart.');
    // the lowest row: W.lows [[metres along from a, height]] (following the ground), else W.z0 level
    const zFlat = W.z0 != null ? W.z0 : Math.max(2, Math.min(p.height, 3));
    const prof = (P, t, dflt) => {
      if (!P?.length) return dflt;
      if (t <= P[0][0]) return P[0][1];
      for (let k = 1; k < P.length; k++) if (t <= P[k][0]) { const f = (t - P[k - 1][0]) / ((P[k][0] - P[k - 1][0]) || 1); return P[k - 1][1] + (P[k][1] - P[k - 1][1]) * f; }
      return P[P.length - 1][1];
    };
    const lowAt = (t) => Math.min(p.height, prof(W.lows, t, zFlat)), footAt = (t) => prof(W.feet, Math.max(0, Math.min(len, t)), W.foot ?? null);
    const z1 = Math.max(p.height, W.lows?.length ? Math.max(...W.lows.map((q) => q[1])) : zFlat);
    const ext = fp.across * 0.3, n = Math.max(2, Math.ceil((len + 2 * ext) / across) + 1);
    const ts = Array.from({ length: n }, (_, k) => -ext + ((len + 2 * ext) * k) / (n - 1));
    const zLo = ts.map(lowAt), z0 = Math.min(...zLo), z0max = Math.max(...zLo);
    const rows = Math.max(1, Math.ceil((z1 - z0) / up) + 1);
    // the wall's foot: where the lowest row, level, does not see it, one more pass along it with the
    // camera tilted down to it (the foot a quarter of the way up the lower half of the photo)
    const half = d.vfov / 2, sees = half + Math.max(0, -pitch) * DEG;
    const tilts = ts.map((t, k) => { const f = footAt(t); if (f == null) return null; const below = Math.atan2(zLo[k] - f, dist); return below > sees - 0.1 * half ? Math.min(80, Math.max(Math.round(-pitch), Math.round((below - 0.75 * half) / DEG))) : null; });
    const tilted = tilts.some((x) => x != null) ? tilts.map((x) => -(x ?? Math.round(-pitch))) : null;
    const pass = rows + (tilted ? 1 : 0);
    if (pass * n > MAX_PLAN_PHOTOS) throw tooBig(pass * n);
    let hd = Math.atan2(-ox, -oy) / DEG; if (hd <= -180) hd += 360;
    lines = [];
    for (let r = 0; r < pass; r++) {
      const flip = r % 2 === 1, tilt = r >= rows;
      const ks = Array.from({ length: n }, (_, k) => (flip ? n - 1 - k : k));
      const pts = ks.map((k) => {
        const t = ts[k], q = [A[0] + ux * t + ox * dist, A[1] + uy * t + oy * dist];
        const z = tilt ? zLo[k] : rows > 1 ? z1 - ((z1 - zLo[k]) * r) / (rows - 1) : z1;
        return { e: q[0], n: q[1], height: Math.round(z * 10) / 10, heading: Math.round(hd * 10) / 10 || 0, pitch: tilt ? tilted[k] : Math.round(pitch), photo: true };
      });
      const a = [pts[0].e, pts[0].n], b = [pts[n - 1].e, pts[n - 1].n];
      lines.push({ a, b, length: len + 2 * ext, photos: n, points: pts });
    }
    const maxTilt = tilted ? Math.max(...tilted.map((x) => -x)) : 0, feetLo = W.feet?.length ? Math.min(...W.feet.map((q) => q[1])) : W.foot;
    photoSpacing = across;
    orbitInfo = null;
    const lowTxt = z0max - z0 > 0.5 ? `${fmtM(z0)}–${fmtM(z0max)} m (following the ground)` : `${fmtM(z0)} m`;
    advice.push({ level: 'info', text: `Wall close-up: ${rows} row${rows > 1 ? 's' : ''} from ${lowTxt} up to ${fmtM(z1)} m${tilted ? `, and one more along the lowest with the camera tilted down to the wall's foot (up to ${maxTilt}°${feetLo != null ? `; the foot at ${fmtM(feetLo)} m` : ''})` : ''}, ${fmtM(dist)} m from the wall, a photo every ${across.toFixed(1)} m (${(fp.gsd * 100).toFixed(2)} cm a pixel on it). The drone faces the wall: check nothing (a tree, a wire) is between it and the wall.` });
    if (maxTilt > 50) advice.push({ level: 'warn', text: `In places the wall's foot is far below the lowest row: the tilted pass sees it steeply (${maxTilt}°). Fly further off, or lower the lowest row if the ground there is clear.` });
  } else if (pattern === 'shots') {
    // single photos, each where and as it was set up
    const S = p.shots || [];
    if (!S.length) throw new Error('No shots set up yet: set them up on the 3D site.');
    const pts = S.map((q) => { const e = toEN(q.lat, q.lon); return { e: e[0], n: e[1], height: Math.round(q.height * 10) / 10, heading: Math.round(q.heading * 10) / 10, pitch: Math.round(q.pitch), photo: true }; });
    let len = 0;
    for (let k = 1; k < pts.length; k++) len += Math.hypot(pts[k].e - pts[k - 1].e, pts[k].n - pts[k - 1].n, pts[k].height - pts[k - 1].height);
    lines = [{ a: [pts[0].e, pts[0].n], b: [pts[pts.length - 1].e, pts[pts.length - 1].n], length: len, photos: pts.length, points: pts }];
    const dists = S.map((q) => q.dist).filter((x) => x > 0);
    fp = { ...footprintAt(d, dists.length ? dists.reduce((a, b) => a + b) / dists.length : p.height), slant: true };
    photoSpacing = len / Math.max(1, pts.length - 1) || 1;
    pitch = pts[0].pitch;
    advice.push({ level: 'info', text: `${pts.length} shot${pts.length > 1 ? 's' : ''} set up on the 3D site, flown in the order set up, the drone stopping and turning for each.` });
  } else if (orbit) {
    // a circle around the outline, the camera turned to its centre
    const c = centroid(poly);
    const r = Math.max(5, Math.max(...poly.map((q) => dist(q, c))) + margin);
    if (pitch <= -85) pitch = -Math.round(Math.atan2(p.height, r) / DEG);
    const step = Math.min(30, Math.max(5, (1 - p.front) * 60));
    const n = Math.max(6, Math.ceil(360 / step));
    const pts = [];
    for (let k = 0; k < n; k++) {
      const t = (k / n) * 2 * Math.PI; // clockwise from north
      const e = c[0] + r * Math.sin(t), nn = c[1] + r * Math.cos(t);
      // heading from the point to the centre, degrees in (-180, 180]
      let hd = Math.atan2(c[0] - e, c[1] - nn) / DEG;
      if (hd <= -180) hd += 360;
      pts.push({ e, n: nn, heading: Math.round(hd * 10) / 10, photo: true });
    }
    lines = [{ a: [pts[0].e, pts[0].n], b: [pts[n - 1].e, pts[n - 1].n], length: 2 * Math.PI * r * (n - 1) / n, photos: n, points: pts }];
    photoSpacing = (2 * Math.PI * r) / n;
    const slant = Math.hypot(p.height, r);
    fp = { ...footprintAt(d, slant), slant };
    orbitInfo = { center: toLL(c[0], c[1]), radius: r, photos: n, step: 360 / n };
  } else {
    const ob = pattern === 'oblique' ? p.height * Math.tan((90 + pitch) * DEG) : 0; // the tilted view looks this far ahead
    // too big (or overlap so high the lines never end): said before any line is made
    if (!(lineSpacing > 0.2 && photoSpacing > 0.2)) throw new Error('The overlap is too high for this height: the lines or the photos would be less than 20 cm apart.');
    const m = margin + ob, per = poly.reduce((a, q, i) => a + dist(q, poly[(i + 1) % poly.length]), 0);
    const est = ((pattern === 'double' || pattern === 'oblique' ? 2 : 1) * (polygonAreaXY(poly) + per * m + Math.PI * m * m)) / (lineSpacing * photoSpacing);
    if (est > MAX_PLAN_PHOTOS * 1.05) throw tooBig(est);
    const passes = [planGrid(poly, angle, lineSpacing, photoSpacing, margin + ob, fp)];
    if (pattern === 'double' || pattern === 'oblique') passes.push(secondPass(passes[0], planGrid(poly, angle + 90, lineSpacing, photoSpacing, margin + ob, fp)));
    lines = passes.flatMap((g) => g.lines);
    for (const L of lines) {
      const n = Math.max(2, Math.ceil(L.length / photoSpacing) + 1);
      L.photos = n;
      L.points = trigger === 'waypoint'
        ? Array.from({ length: n }, (_, k) => { const q = lerp(L.a, L.b, k / (n - 1)); return { e: q[0], n: q[1], photo: true }; })
        : [{ e: L.a[0], n: L.a[1] }, { e: L.b[0], n: L.b[1] }];
    }
  }

  // heights: flat, or following the ground
  let terrain = null;
  if (p.terrain && !own) {
    const T = p.terrain, t0 = T.at(T.takeoff[0], T.takeoff[1]);
    if (t0 == null) advice.push({ level: 'bad', text: 'The take-off point is outside the height map: move it, or use another height source.' });
    else {
      const ground = (e, n) => { const g = toLL(e, n); return T.at(g[0], g[1]); };
      // on flying lines, extra waypoints (passed through without stopping) where the ground bends
      if (trigger !== 'waypoint') {
        const tol = Math.max(1, 0.05 * p.height);
        for (const L of lines) {
          const ts = profileBreaks(L.a, L.b, ground, { step: Math.max(2, Math.min(10, p.height / 8)), tol });
          L.points = [L.points[0], ...ts.map((t) => { const q = lerp(L.a, L.b, t); return { e: q[0], n: q[1], pass: true }; }), L.points[L.points.length - 1]];
        }
      }
      let missing = 0, gMin = Infinity, gMax = -Infinity;
      for (const L of lines) for (const q of L.points) {
        let g = ground(q.e, q.n);
        if (g == null) { missing++; g = t0; }
        gMin = Math.min(gMin, g); gMax = Math.max(gMax, g);
        q.height = Math.round((p.height + g - t0) * 10) / 10;
      }
      terrain = { takeoff: t0, min: gMin, max: gMax, source: T.source, missing };
      advice.push({ level: 'info', text: `Following the ground from ${T.source}: ${fmtM(gMin)}–${fmtM(gMax)} m, take-off at ${fmtM(t0)} m. ` +
        (T.bare ? 'These heights are bare earth: trees and buildings are not in them, so keep the height well above them.'
          : 'A terrain model (DTM) leaves out trees and buildings, a surface model (DSM) includes them: keep the height well above the tallest of them either way.') });
      if (missing) advice.push({ level: 'warn', text: `${missing} waypoint(s) are outside the height map and fly at ${p.height} m above take-off.` });
    }
  }
  let hMax = -Infinity, hMin = Infinity;
  for (const L of lines) for (const q of L.points) { const h = q.height ?? p.height; if (h > hMax) hMax = h; if (h < hMin) hMin = h; }

  // speed: limited by the photo interval (when shooting on the move), motion blur and the drone
  const blurLimit = (0.5 * fp.gsd) / (1 / 1000); // ≤ 0.5 px blur at 1/1000 s
  let speed = p.speed;
  if (!speed) {
    speed = Math.min(d.maxSpeed, blurLimit);
    if (trigger !== 'waypoint') speed = Math.min(speed, photoSpacing / (d.minInterval * 1.1));
    speed = Math.min(speed, trigger === 'waypoint' ? (orbit || own ? 5 : 8) : 10);
    if (d.shutter === 'rolling') speed = Math.min(speed, 8);
    speed = Math.max(1, Math.floor(speed * 10) / 10);
  }
  const hover = trigger === 'waypoint' ? Math.max(0, Math.min(10, p.hover || 0)) : 0;
  if (hMax > 120) advice.push({ level: 'warn', text: terrain ? `Waypoints reach ${Math.round(hMax)} m above the take-off point: over the usual 120 m limit, and the drone's own height limit may stop the mission. Take off from higher ground or fly lower.` : 'Above 120 m (400 ft): over the usual legal limit in the UK, EU, US and many other places.' });
  if (!terrain && hMin < -0.5) advice.push({ level: 'warn', text: `Some waypoints are below the take-off point (down to ${Math.round(hMin)} m): the drone flies lower than where it took off. Some apps and drones refuse that; if so, take off from lower ground and plan again.` });
  if (terrain && hMin < 5) advice.push({ level: 'bad', text: `Some waypoints are only ${Math.round(hMin)} m above the take-off point (the ground drops below it, or rises less than expected). Check the route is clear.` });
  if (trigger !== 'waypoint' && photoSpacing / speed < d.minInterval) advice.push({ level: 'bad', text: `Photos would be ${(photoSpacing / speed).toFixed(1)} s apart; this camera needs ${d.minInterval} s. Slow down or reduce front overlap.` });
  const blurPx = (speed * (1 / 1000)) / fp.gsd;
  if (trigger !== 'waypoint' && blurPx > 0.7) advice.push({ level: 'warn', text: `At ${speed} m/s, expect ≈${blurPx.toFixed(1)} px of motion blur at 1/1000 s. Use a faster shutter or fly slower.` });
  if (trigger !== 'waypoint' && d.shutter === 'rolling') advice.push({ level: 'info', text: 'Rolling shutter: photos taken while moving are slightly skewed, which shows as small misalignments in the map. Stopping at each photo removes it.' });
  if (d.app === 'fly' && trigger !== 'waypoint') advice.push({ level: 'info', text: 'Interval shooting inside DJI Fly waypoint missions depends on firmware; test on a small area first. Stopping at each photo is the dependable choice.' });
  if (d.app === 'fly' && hover) advice.push({ level: 'info', text: 'The pause before each photo is a standard waypoint action; if your DJI Fly version ignores it, the drone still stops to shoot.' });
  if (orbit) {
    advice.push({ level: 'info', text: `Orbit of ${Math.round(orbitInfo.radius)} m radius, a photo every ${orbitInfo.step.toFixed(0)}° with the camera at ${pitch}° turned to the centre. Check nothing taller than the flight height is on the circle.` });
    if (orbitInfo.step > 10.5) advice.push({ level: 'warn', text: `A photo every ${orbitInfo.step.toFixed(0)}° round: for a 3D model or splats take one every 5–10° (front overlap 85–90%), or the views are too far apart to match.` });
    if (orbitInfo.radius > 120) advice.push({ level: 'warn', text: 'Orbits suit a single building or structure: outline just that (the circle runs "Extend past area" metres outside it). For a large area, use a grid or an oblique double grid.' });
  }
  if (pattern === 'oblique') advice.push({ level: 'info', text: `Camera tilted to ${pitch}°: lines run ${Math.round(p.height * Math.tan((90 + pitch) * DEG))} m past the area so its edges are seen from all four sides. Good for 3D models; for a flat map, a grid at -90° is sharper.` });
  if (!orbit && !own && (p.front < 0.7 || p.side < 0.6)) advice.push({ level: 'warn', text: 'Low overlap: 75–80% front and 65–75% side give much better maps (more over trees).' });
  if (!orbit && !own) {
    // parallax at seams: photos B apart from height H see a thing h tall about h·B/H apart
    const side = lineSpacing / p.height, front = photoSpacing / p.height, cm = (x) => Math.round(x * 100);
    advice.push({
      level: side > 0.35 ? 'warn' : 'info',
      text: `Where photos meet, something 1 m tall (a fence, a car roof) shifts about ${cm(side)} cm between lines and ${cm(front)} cm along them, so raised things can look broken at a seam. ` +
        (side > 0.35 ? `For sites with fences, posts or buildings, ${Math.ceil((1 - (0.3 * p.height) / fp.across) * 100 / 5) * 5}% side overlap brings it to about 30 cm. ` : '') + 'Flying higher does not reduce it; only more overlap does.',
    });
  }
  if (!terrain && !own) advice.push({ level: 'info', text: 'Heights are relative to the take-off point and do not follow terrain. On slopes, turn on "Follow the ground", take off from the highest point, or raise the height.' });

  const stopTime = 2.5 + hover; // s per stop-and-shoot waypoint (decelerate, shoot, accelerate)
  const lineTime = (L) => L.length / speed + (trigger === 'waypoint' ? L.photos * stopTime : 6);
  return { p, pattern, lines, speed, pitch, trigger, hover, fp, photoSpacing, lineSpacing, angle, orbitInfo, terrain, advice, hMax, hMin, lineTime };
}

/** The second pass of a double grid, starting from the corner nearest where the first one ends. */
function secondPass(first, g) {
  const end = first.lines[first.lines.length - 1]?.b;
  if (!end || !g.lines.length) return g;
  const opts = [];
  for (const rev of [false, true]) for (const flip of [false, true]) {
    let ls = rev ? g.lines.slice().reverse() : g.lines.slice();
    ls = ls.map((L, i) => ((i % 2 === 0) !== flip ? { ...L, ...(rev ? { a: L.b, b: L.a } : {}) } : { ...L, ...(rev ? {} : { a: L.b, b: L.a }) }));
    // keep the lawnmower alternation: line k runs opposite to line k-1
    for (let i = 1; i < ls.length; i++) {
      const d0 = [ls[i - 1].b[0] - ls[i - 1].a[0], ls[i - 1].b[1] - ls[i - 1].a[1]], d1 = [ls[i].b[0] - ls[i].a[0], ls[i].b[1] - ls[i].a[1]];
      if (d0[0] * d1[0] + d0[1] * d1[1] > 0) ls[i] = { ...ls[i], a: ls[i].b, b: ls[i].a };
    }
    opts.push(ls);
  }
  opts.sort((x, y) => dist(end, x[0].a) - dist(end, y[0].a));
  return { ...g, lines: opts[0] };
}

/** Lines for one pass at `angle` (degrees from north, clockwise). */
export function planGrid(poly, angle, spacing, photoSpacing, margin, fp) {
  // rotate so flight lines run along +y
  const a = angle * DEG, c = Math.cos(a), s = Math.sin(a);
  const rot = (p) => [p[0] * c - p[1] * s, p[0] * s + p[1] * c]; // world -> line frame
  const unrot = (p) => [p[0] * c + p[1] * s, -p[0] * s + p[1] * c];
  const P = poly.map(rot);
  const xs = P.map((p) => p[0]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const width = x1 - x0;
  const n = Math.max(1, Math.ceil(width / spacing) + 1);
  const start = (x0 + x1) / 2 - ((n - 1) * spacing) / 2;
  const lines = [];
  for (let k = 0; k < n; k++) {
    const x = start + k * spacing;
    // y extent of the polygon within the swath around this line
    let lo = Infinity, hi = -Infinity;
    for (const xx of [x - spacing / 2, x, x + spacing / 2]) {
      const iv = scan(P, Math.min(x1, Math.max(x0, xx)));
      if (iv) { lo = Math.min(lo, iv[0]); hi = Math.max(hi, iv[1]); }
    }
    if (!isFinite(lo)) continue;
    lo -= margin; hi += margin;
    // shoot at least half a footprint before/after so the edge has full overlap
    lo -= fp.along * 0.15; hi += fp.along * 0.15;
    const dirUp = lines.length % 2 === 0;
    const A = unrot([x, dirUp ? lo : hi]), B = unrot([x, dirUp ? hi : lo]);
    lines.push({ a: A, b: B, length: hi - lo });
  }
  return { lines, angle };
}

/** y-interval of polygon P crossing the vertical line X (min..max over all crossings). */
function scan(P, X) {
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < P.length; i++) {
    const p = P[i], q = P[(i + 1) % P.length];
    if ((p[0] <= X && q[0] >= X) || (q[0] <= X && p[0] >= X)) {
      const t = q[0] === p[0] ? 0.5 : (X - p[0]) / (q[0] - p[0]);
      const y = p[1] + t * (q[1] - p[1]);
      lo = Math.min(lo, y); hi = Math.max(hi, y);
    }
  }
  return isFinite(lo) ? [lo, hi] : null;
}

/** Angle (deg) giving the fewest lines: flight lines along the polygon's longest dimension. */
export function bestAngle(poly) {
  let best = 0, bestW = Infinity;
  for (let a = 0; a < 180; a += 1) {
    const r = a * DEG, c = Math.cos(r), s = Math.sin(r);
    let lo = Infinity, hi = -Infinity;
    for (const p of poly) { const x = p[0] * c - p[1] * s; lo = Math.min(lo, x); hi = Math.max(hi, x); }
    if (hi - lo < bestW - 1e-6) { bestW = hi - lo; best = a; }
  }
  return best;
}

function centroid(P) {
  // area-weighted centre of a polygon (vertex mean if it has no area)
  let A = 0, x = 0, y = 0;
  for (let i = 0; i < P.length; i++) {
    const p = P[i], q = P[(i + 1) % P.length], c = p[0] * q[1] - q[0] * p[1];
    A += c; x += (p[0] + q[0]) * c; y += (p[1] + q[1]) * c;
  }
  if (Math.abs(A) < 1e-9) return [P.reduce((s, p) => s + p[0], 0) / P.length, P.reduce((s, p) => s + p[1], 0) / P.length];
  return [x / (3 * A), y / (3 * A)];
}
const fmtM = (x) => Math.round(x).toLocaleString();
function lerp(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]; }
function dist(a, b) { return Math.hypot(a[0] - b[0], a[1] - b[1]); }
