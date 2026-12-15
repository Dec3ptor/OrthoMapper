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
  const F = flights.map((f) => flightPlan({ ...shared, ...f }, poly, toLL));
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
        if (q.pass) w.pass = true;
        return m.waypointsLL.push(w);
      });
    });
    delete m.units; delete m.transits;
  }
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
    distanceInterval: f0.photoSpacing, timeInterval: f0.photoSpacing / f0.speed, end, flights: perFlight,
    lineCoords: F.flatMap((f) => f.lines.map((L) => [toLL(L.a[0], L.a[1]), toLL(L.b[0], L.b[1])])),
  };
}

/** A flight's short name: 'Orbit at 40 m'. */
function flightName(f) { return `${PATTERNS[f.pattern]} at ${Math.round(f.p.height)} m`; }

// One flight: its lines and points (east, north in the plan's frame; heights, headings), speed,
// photo spacing, advice; lineTime(L) its time on a line. Not split into missions.
function flightPlan(p, poly, toLL) {
  const d = p.drone;
  const pattern = PATTERNS[p.pattern] ? p.pattern : p.crosshatch ? 'double' : 'grid';
  const orbit = pattern === 'orbit';
  const trigger = orbit ? 'waypoint' : p.trigger;
  const margin = p.margin ?? 0;
  let pitch = p.pitch ?? -90;
  if (pattern === 'oblique' && pitch <= -85) pitch = -60;
  let fp = footprintAt(d, p.height);
  const lineSpacing = fp.across * (1 - p.side);
  let photoSpacing = fp.along * (1 - p.front);
  const angle = p.angle != null && isFinite(p.angle) ? p.angle : bestAngle(poly);
  const advice = [];
  let lines, orbitInfo = null;
  if (orbit) {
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
  if (p.terrain) {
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
    speed = Math.min(speed, trigger === 'waypoint' ? (orbit ? 5 : 8) : 10);
    if (d.shutter === 'rolling') speed = Math.min(speed, 8);
    speed = Math.max(1, Math.floor(speed * 10) / 10);
  }
  const hover = trigger === 'waypoint' ? Math.max(0, Math.min(10, p.hover || 0)) : 0;
  if (hMax > 120) advice.push({ level: 'warn', text: terrain ? `Waypoints reach ${Math.round(hMax)} m above the take-off point: over the usual 120 m limit, and the drone's own height limit may stop the mission. Take off from higher ground or fly lower.` : 'Above 120 m (400 ft): over the usual legal limit in the UK, EU, US and many other places.' });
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
  if (!orbit && (p.front < 0.7 || p.side < 0.6)) advice.push({ level: 'warn', text: 'Low overlap: 75–80% front and 65–75% side give much better maps (more over trees).' });
  if (!orbit) {
    // parallax at seams: photos B apart from height H see a thing h tall about h·B/H apart
    const side = lineSpacing / p.height, front = photoSpacing / p.height, cm = (x) => Math.round(x * 100);
    advice.push({
      level: side > 0.35 ? 'warn' : 'info',
      text: `Where photos meet, something 1 m tall (a fence, a car roof) shifts about ${cm(side)} cm between lines and ${cm(front)} cm along them, so raised things can look broken at a seam. ` +
        (side > 0.35 ? `For sites with fences, posts or buildings, ${Math.ceil((1 - (0.3 * p.height) / fp.across) * 100 / 5) * 5}% side overlap brings it to about 30 cm. ` : '') + 'Flying higher does not reduce it; only more overlap does.',
    });
  }
  if (!terrain) advice.push({ level: 'info', text: 'Heights are relative to the take-off point and do not follow terrain. On slopes, turn on "Follow the ground", take off from the highest point, or raise the height.' });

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
