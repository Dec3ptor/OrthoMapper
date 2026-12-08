// Mapping mission planner: parallel flight lines ("lawnmower") over a polygon, photo spacing from
// overlap; a second pass at 90° (double grid), the same with the camera tilted (oblique, for 3D), or
// an orbit around a structure. Heights can follow the ground from a height map. Split into missions
// by waypoint limit and battery time.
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
  if (!area || area.length < 3) return null;
  const d = p.drone;
  const pattern = PATTERNS[p.pattern] ? p.pattern : p.crosshatch ? 'double' : 'grid';
  const orbit = pattern === 'orbit';
  const trigger = orbit ? 'waypoint' : p.trigger;
  const lat0 = area.reduce((s, q) => s + q[0], 0) / area.length, lon0 = area.reduce((s, q) => s + q[1], 0) / area.length;
  const frame = new LocalFrame(lat0, lon0, 0);
  const toLL = (e, n) => { const g = frame.toGeodetic(e, n, 0); return [g[0], g[1]]; };
  const poly = area.map(([la, lo]) => { const e = frame.toENU(la, lo, 0); return [e[0], e[1]]; });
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
  const heights = lines.flatMap((L) => L.points.map((q) => q.height ?? p.height));
  const hMax = Math.max(...heights), hMin = Math.min(...heights);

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

  // split into missions
  const stopTime = 2.5 + hover; // s per stop-and-shoot waypoint (decelerate, shoot, accelerate)
  const lineTime = (L) => L.length / speed + (trigger === 'waypoint' ? L.photos * stopTime : 6);
  const maxWp = p.maxWaypoints || d.maxWaypoints;
  const maxTime = (p.battery || d.battery) * 60 - 120; // reserve for transit and landing
  const missions = [];
  let cur = null;
  for (let li = 0; li < lines.length; li++) {
    const L = lines[li];
    const t = lineTime(L) + (cur && cur.lines.length ? dist(cur.lines[cur.lines.length - 1].b, L.a) / speed : 0);
    if (!cur || cur.waypoints + L.points.length > maxWp || (cur.time + t > maxTime && cur.lines.length)) {
      cur = { lines: [], waypoints: 0, time: 0, distance: 0, photos: 0 };
      missions.push(cur);
    }
    if (cur.lines.length) cur.distance += dist(cur.lines[cur.lines.length - 1].b, L.a);
    cur.lines.push(L); cur.waypoints += L.points.length; cur.time += t; cur.distance += L.length; cur.photos += L.photos;
  }
  for (const m of missions) {
    m.waypointsLL = m.lines.flatMap((L, li) => L.points.map((q, k) => {
      const [lat, lon] = toLL(q.e, q.n);
      const w = { lat, lon, lineStart: k === 0, lineEnd: k === L.points.length - 1, line: li, photos: L.photos };
      if (q.height != null) w.height = q.height;
      if (q.heading != null) w.heading = q.heading;
      if (q.pass) w.pass = true;
      return w;
    }));
  }
  const total = missions.reduce((a, m) => ({ time: a.time + m.time, distance: a.distance + m.distance, photos: a.photos + m.photos, waypoints: a.waypoints + m.waypoints }), { time: 0, distance: 0, photos: 0, waypoints: 0 });
  if (missions.length > 1) advice.push({ level: 'info', text: `Split into ${missions.length} missions (waypoint limit ${maxWp} / about ${Math.round(maxTime / 60)} min of flying each).` });
  return {
    frame, poly, angle, speed, footprint: fp, lineSpacing, photoSpacing, area: polygonAreaXY(poly), pattern, orbit: orbitInfo,
    missions, total, advice, height: p.height, maxHeight: hMax, pitch, trigger, hover, terrain, distanceInterval: photoSpacing, timeInterval: photoSpacing / speed,
    lineCoords: lines.map((L) => [toLL(L.a[0], L.a[1]), toLL(L.b[0], L.b[1])]),
  };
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
