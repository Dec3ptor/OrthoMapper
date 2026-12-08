// Mapping mission planner: parallel flight lines ("lawnmower") over a polygon, photo spacing from
// overlap, optional crosshatch, split into missions by waypoint limit and battery time.
import { LocalFrame, polygonAreaXY } from '../geo.js';
import { footprintAt } from './drones.js';

const DEG = Math.PI / 180;

/**
 * area: [[lat, lon], ...] (≥ 3)
 * p: { drone, height, front, side (0..1), angle (deg from north, null = auto), margin, speed (null = auto),
 *      pitch, trigger ('waypoint'|'distance'|'time'), crosshatch, maxWaypoints, battery (min) }
 */
export function planMission(area, p) {
  if (!area || area.length < 3) return null;
  const d = p.drone;
  const lat0 = area.reduce((s, q) => s + q[0], 0) / area.length, lon0 = area.reduce((s, q) => s + q[1], 0) / area.length;
  const frame = new LocalFrame(lat0, lon0, 0);
  const poly = area.map(([la, lo]) => { const e = frame.toENU(la, lo, 0); return [e[0], e[1]]; });
  const fp = footprintAt(d, p.height);
  const lineSpacing = fp.across * (1 - p.side);
  const photoSpacing = fp.along * (1 - p.front);
  const angle = p.angle != null && isFinite(p.angle) ? p.angle : bestAngle(poly);
  const passes = [planGrid(poly, angle, lineSpacing, photoSpacing, p.margin ?? 0, fp)];
  if (p.crosshatch) {
    // start the second pass from the corner nearest to where the first one ends
    const g = planGrid(poly, angle + 90, lineSpacing, photoSpacing, p.margin ?? 0, fp);
    const end = passes[0].lines[passes[0].lines.length - 1]?.b;
    if (end && g.lines.length) {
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
      g.lines = opts[0];
    }
    passes.push(g);
  }

  // speed: limited by the photo interval (when shooting on the move), motion blur and the drone
  const blurLimit = (0.5 * fp.gsd) / (1 / 1000); // ≤ 0.5 px blur at 1/1000 s
  let speed = p.speed;
  if (!speed) {
    speed = Math.min(d.maxSpeed, blurLimit);
    if (p.trigger !== 'waypoint') speed = Math.min(speed, photoSpacing / (d.minInterval * 1.1));
    speed = Math.min(speed, p.trigger === 'waypoint' ? 8 : 10);
    if (d.shutter === 'rolling') speed = Math.min(speed, 8);
    speed = Math.max(1, Math.floor(speed * 10) / 10);
  }
  const advice = [];
  if (p.height > 120) advice.push({ level: 'warn', text: 'Above 120 m (400 ft): over the usual legal limit in the UK, EU, US and many other places.' });
  if (p.trigger !== 'waypoint' && photoSpacing / speed < d.minInterval) advice.push({ level: 'bad', text: `Photos would be ${(photoSpacing / speed).toFixed(1)} s apart; this camera needs ${d.minInterval} s. Slow down or reduce front overlap.` });
  const blurPx = (speed * (1 / 1000)) / fp.gsd;
  if (p.trigger !== 'waypoint' && blurPx > 0.7) advice.push({ level: 'warn', text: `At ${speed} m/s, expect ≈${blurPx.toFixed(1)} px of motion blur at 1/1000 s. Use a faster shutter or fly slower.` });
  if (p.trigger !== 'waypoint' && d.shutter === 'rolling') advice.push({ level: 'info', text: 'Rolling shutter: slower flight reduces skew. Stop-and-shoot gives the sharpest photos.' });
  if (d.app === 'fly' && p.trigger !== 'waypoint') advice.push({ level: 'info', text: 'Interval shooting inside DJI Fly waypoint missions depends on firmware; test on a small area first. Stop-and-shoot is the dependable choice.' });
  if (p.front < 0.7 || p.side < 0.6) advice.push({ level: 'warn', text: 'Low overlap: 75–80% front and 65–75% side give much better maps (more over trees).' });
  advice.push({ level: 'info', text: 'Heights are relative to the take-off point and do not follow terrain. On slopes, take off from the highest point or raise the height.' });

  // waypoints per pass
  const lines = passes.flatMap((g) => g.lines);
  const wp = [];
  for (let li = 0; li < lines.length; li++) {
    const L = lines[li];
    const n = Math.max(2, Math.ceil(L.length / photoSpacing) + 1);
    const pts = [];
    if (p.trigger === 'waypoint') for (let k = 0; k < n; k++) pts.push(lerp(L.a, L.b, k / (n - 1)));
    else pts.push(L.a, L.b);
    lines[li].photos = n;
    lines[li].points = pts.map((q) => ({ e: q[0], n: q[1] }));
  }
  // split into missions
  const stopTime = 2.5; // s per stop-and-shoot waypoint (decelerate, shoot, accelerate)
  const lineTime = (L) => L.length / speed + (p.trigger === 'waypoint' ? L.photos * stopTime : 6);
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
  const toLL = (e, n) => { const g = frame.toGeodetic(e, n, 0); return [g[0], g[1]]; };
  for (const m of missions) {
    m.waypointsLL = m.lines.flatMap((L, li) => L.points.map((q, k) => ({ lat: toLL(q.e, q.n)[0], lon: toLL(q.e, q.n)[1], lineStart: k === 0, lineEnd: k === L.points.length - 1, line: li, photos: L.photos })));
  }
  const total = missions.reduce((a, m) => ({ time: a.time + m.time, distance: a.distance + m.distance, photos: a.photos + m.photos, waypoints: a.waypoints + m.waypoints }), { time: 0, distance: 0, photos: 0, waypoints: 0 });
  if (missions.length > 1) advice.push({ level: 'info', text: `Split into ${missions.length} missions (waypoint limit ${maxWp} / about ${Math.round(maxTime / 60)} min of flying each).` });
  return {
    frame, poly, angle, speed, footprint: fp, lineSpacing, photoSpacing, area: polygonAreaXY(poly),
    missions, total, advice, height: p.height, pitch: p.pitch ?? -90, trigger: p.trigger, distanceInterval: photoSpacing, timeInterval: photoSpacing / speed,
    lineCoords: lines.map((L) => [toLL(L.a[0], L.a[1]), toLL(L.b[0], L.b[1])]),
  };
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

function lerp(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]; }
function dist(a, b) { return Math.hypot(a[0] - b[0], a[1] - b[1]); }
