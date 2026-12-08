// Measurements on the map: lengths, areas, volumes, height profiles, cross-sections, transects,
// contours and plant indices, plus the charts and files they are drawn into.
// Pure (no DOM). Positions are metres east/north in the project's local frame, heights in metres.

/** Length of a polyline [[E, N], ...] on the flat. */
export function lineLength(pts) {
  let s = 0;
  for (let i = 1; i < pts.length; i++) s += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
  return s;
}

/** Area of a polygon [[E, N], ...] (either winding, not closed explicitly). */
export function polygonArea(pts) {
  let a = 0;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) a += pts[j][0] * pts[i][1] - pts[i][0] * pts[j][1];
  return Math.abs(a) / 2;
}

export function perimeter(pts) { return pts.length < 2 ? 0 : lineLength([...pts, pts[0]]); }

export function insidePolygon(pts, x, y) {
  let c = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) c = !c;
  }
  return c;
}

/** Points along a polyline every `step` metres and at every vertex: [{ E, N, d }], d = distance along it. */
export function sampleLine(pts, step) {
  if (!pts.length) return [];
  const out = [{ E: pts[0][0], N: pts[0][1], d: 0 }];
  let d0 = 0;
  for (let i = 1; i < pts.length; i++) {
    const [x0, y0] = pts[i - 1], [x1, y1] = pts[i], L = Math.hypot(x1 - x0, y1 - y0);
    if (L < 1e-9) continue;
    const n = Math.max(1, Math.ceil(L / step - 1e-9));
    for (let k = 1; k <= n; k++) { const t = k / n; out.push({ E: x0 + (x1 - x0) * t, N: y0 + (y1 - y0) * t, d: d0 + L * t }); }
    d0 += L;
  }
  return out;
}

/** Position and direction at a distance along a polyline. */
export function pointAlong(pts, dist) {
  let d0 = 0;
  for (let i = 1; i < pts.length; i++) {
    const [x0, y0] = pts[i - 1], [x1, y1] = pts[i], L = Math.hypot(x1 - x0, y1 - y0);
    if (L < 1e-9) continue;
    if (dist <= d0 + L + 1e-9 || i === pts.length - 1) {
      const t = Math.max(0, Math.min(1, (dist - d0) / L));
      return { E: x0 + (x1 - x0) * t, N: y0 + (y1 - y0) * t, dir: [(x1 - x0) / L, (y1 - y0) / L] };
    }
    d0 += L;
  }
  return { E: pts[0][0], N: pts[0][1], dir: [1, 0] };
}

/**
 * Heights along a polyline. hf(E, N) gives the height. Returns the samples and a summary: flat and
 * along-the-ground length, total climb and descent, lowest and highest point, and the steepest slope
 * over runs of at least `minRun` metres (so that a single noisy step does not set it).
 */
export function profile(pts, hf, { step = 0.5, minRun } = {}) {
  const s = sampleLine(pts, step), n = s.length;
  const d = new Float64Array(n), E = new Float64Array(n), N = new Float64Array(n), z = new Float64Array(n);
  for (let i = 0; i < n; i++) { d[i] = s[i].d; E[i] = s[i].E; N[i] = s[i].N; z[i] = hf(E[i], N[i]); }
  let length3d = 0, climb = 0, descent = 0, zmin = Infinity, zmax = -Infinity, iMin = 0, iMax = 0;
  for (let i = 0; i < n; i++) {
    if (z[i] < zmin) { zmin = z[i]; iMin = i; }
    if (z[i] > zmax) { zmax = z[i]; iMax = i; }
    if (!i) continue;
    const dz = z[i] - z[i - 1];
    length3d += Math.hypot(d[i] - d[i - 1], dz);
    if (dz > 0) climb += dz; else descent -= dz;
  }
  const run = minRun ?? Math.max(1, 2 * step);
  let maxSlope = 0, at = 0;
  for (let i = 0, j = 0; i < n; i++) {
    while (j < n && d[j] - d[i] < run) j++;
    if (j >= n) break;
    const sl = Math.abs(z[j] - z[i]) / (d[j] - d[i]);
    if (sl > maxSlope) { maxSlope = sl; at = (d[i] + d[j]) / 2; }
  }
  return { n, d, E, N, z, length: n ? d[n - 1] : 0, length3d, climb, descent, zmin, zmax, iMin, iMax, maxSlope, maxSlopeAt: at, start: z[0], end: z[n - 1] };
}

/**
 * Cloud points within `width` metres of a polyline: distance along it (d), height (z) and signed
 * offset to the right (off). xyz: flat [E, N, z, ...]. At most `max` points, evenly thinned.
 */
export function pointsNearLine(pts, xyz, n, width, max = 3000) {
  const segs = [];
  let d0 = 0, bx0 = Infinity, by0 = Infinity, bx1 = -Infinity, by1 = -Infinity;
  for (let i = 1; i < pts.length; i++) {
    const [x0, y0] = pts[i - 1], [x1, y1] = pts[i], L = Math.hypot(x1 - x0, y1 - y0);
    if (L > 1e-9) segs.push({ x0, y0, ux: (x1 - x0) / L, uy: (y1 - y0) / L, L, d0 });
    d0 += L;
  }
  for (const [x, y] of pts) { bx0 = Math.min(bx0, x); by0 = Math.min(by0, y); bx1 = Math.max(bx1, x); by1 = Math.max(by1, y); }
  bx0 -= width; by0 -= width; bx1 += width; by1 += width;
  const d = [], z = [], off = [], e = [], nn = [];
  for (let k = 0; k < n; k++) {
    const x = xyz[3 * k], y = xyz[3 * k + 1];
    if (x < bx0 || x > bx1 || y < by0 || y > by1) continue;
    let best = Infinity, bd = 0, bo = 0;
    for (const s of segs) {
      const px = x - s.x0, py = y - s.y0;
      const t = Math.max(0, Math.min(s.L, px * s.ux + py * s.uy));
      const ex = px - t * s.ux, ey = py - t * s.uy, dist = Math.hypot(ex, ey);
      if (dist < best) { best = dist; bd = s.d0 + t; bo = ex * s.uy - ey * s.ux; }
    }
    if (best <= width) { d.push(bd); z.push(xyz[3 * k + 2]); off.push(bo); e.push(x); nn.push(y); }
  }
  if (d.length > max) {
    const f = d.length / max, pick = (a) => Array.from({ length: max }, (_, i) => a[Math.floor(i * f)]);
    return { d: pick(d), z: pick(z), off: pick(off), e: pick(e), n: pick(nn), total: d.length };
  }
  return { d, z, off, e, n: nn, total: d.length };
}

/**
 * The base a volume is measured from: 'fit' (least-squares plane through the heights along the
 * edge, the usual base for a pile on sloping ground), 'lowest' (level, at the lowest point of the
 * edge) or 'custom' (level, at height z). Returns { kind, at(E, N) }.
 */
export function volumeBase(poly, hf, kind = 'fit', { step = 0.5, z = 0 } = {}) {
  if (kind === 'custom') return { kind, a: 0, b: 0, c: z, at: () => z };
  const s = sampleLine([...poly, poly[0]], step);
  const zs = s.map((p) => hf(p.E, p.N));
  if (kind === 'lowest') { const m = Math.min(...zs); return { kind, a: 0, b: 0, c: m, at: () => m }; }
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < s.length; i++) { cx += s[i].E; cy += s[i].N; cz += zs[i]; }
  cx /= s.length; cy /= s.length; cz /= s.length;
  let sxx = 0, sxy = 0, syy = 0, sxz = 0, syz = 0;
  for (let i = 0; i < s.length; i++) {
    const x = s[i].E - cx, y = s[i].N - cy, w = zs[i] - cz;
    sxx += x * x; sxy += x * y; syy += y * y; sxz += x * w; syz += y * w;
  }
  const det = sxx * syy - sxy * sxy;
  let a = 0, b = 0;
  if (det > 1e-9 * (sxx + syy) ** 2) { a = (sxz * syy - syz * sxy) / det; b = (syz * sxx - sxz * sxy) / det; }
  return { kind: 'fit', a, b, c: cz, cx, cy, at: (E, N) => cz + a * (E - cx) + b * (N - cy) };
}

/**
 * Area, perimeter, surface (3D) area, heights and volume above and below a base inside a polygon.
 * Sampled on a grid of `cell` metres (chosen from the area if not given, at most maxCells cells);
 * sums are scaled so the sampled area equals the exact polygon area.
 */
export function areaStats(poly, hf, { cell, base = 'fit', baseZ = 0, maxCells = 250000 } = {}) {
  const area = polygonArea(poly), per = perimeter(poly);
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of poly) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  let c = cell || Math.max(0.05, Math.sqrt(area / 40000));
  c = Math.max(c, Math.sqrt(((x1 - x0) * (y1 - y0)) / maxCells), 1e-3);
  const B = volumeBase(poly, hf, base, { step: c, z: baseZ });
  const h = c / 2;
  let cnt = 0, cut = 0, fill = 0, sa = 0, zsum = 0, zmin = Infinity, zmax = -Infinity;
  const xs = [];
  for (let y = y0 + c / 2; y < y1; y += c) {
    // scanline: where the row crosses the edges
    xs.length = 0;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if ((yi > y) !== (yj > y)) xs.push(xi + ((y - yi) * (xj - xi)) / (yj - yi));
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const i0 = Math.ceil((xs[k] - x0) / c - 0.5), i1 = Math.floor((xs[k + 1] - x0) / c - 0.5);
      for (let i = i0; i <= i1; i++) {
        const x = x0 + (i + 0.5) * c, z = hf(x, y);
        const dz = z - B.at(x, y);
        if (dz > 0) cut += dz; else fill -= dz;
        const gx = (hf(x + h, y) - hf(x - h, y)) / c, gy = (hf(x, y + h) - hf(x, y - h)) / c;
        sa += Math.sqrt(1 + gx * gx + gy * gy);
        zsum += z; cnt++;
        if (z < zmin) zmin = z;
        if (z > zmax) zmax = z;
      }
    }
  }
  const k = cnt ? area / (cnt * c * c) : 0, cc = c * c * k;
  return {
    area, perimeter: per, surfaceArea: sa * cc, cut: cut * cc, fill: fill * cc, net: (cut - fill) * cc,
    base: B, zmin, zmax, zmean: cnt ? zsum / cnt : NaN, cell: c, cells: cnt,
  };
}

/**
 * Cross-sections along a centre line: every `spacing` metres (and at the end), `width` metres long,
 * square to the line, from left to right looking along it. [{ a, b, chainage }]
 */
export function crossSections(line, spacing, width) {
  const L = lineLength(line), out = [];
  if (L <= 0 || !(spacing > 0)) return out;
  const at = [];
  for (let c = 0; c <= L + 1e-9; c += spacing) at.push(Math.min(c, L));
  if (L - at[at.length - 1] > 0.25 * spacing) at.push(L);
  for (const c of at) {
    const p = pointAlong(line, c), rx = p.dir[1], ry = -p.dir[0], w = width / 2;
    out.push({ a: [p.E - rx * w, p.N - ry * w], b: [p.E + rx * w, p.N + ry * w], chainage: c });
  }
  return out;
}

/** Direction (degrees clockwise from north, 0–180) across the longest axis of a polygon. */
export function acrossBearing(poly) {
  // second moments of the polygon's area (exact, from its edges)
  let A = 0, cx = 0, cy = 0, ixx = 0, iyy = 0, ixy = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x0, y0] = poly[i], [x1, y1] = poly[(i + 1) % poly.length], a = x0 * y1 - x1 * y0;
    A += a / 2; cx += ((x0 + x1) * a) / 6; cy += ((y0 + y1) * a) / 6;
    iyy += ((x0 * x0 + x0 * x1 + x1 * x1) * a) / 12; ixx += ((y0 * y0 + y0 * y1 + y1 * y1) * a) / 12;
    ixy += ((x0 * y1 + 2 * x0 * y0 + 2 * x1 * y1 + x1 * y0) * a) / 24;
  }
  if (Math.abs(A) < 1e-12) return 0;
  cx /= A; cy /= A;
  const sg = Math.sign(A), sxx = sg * (iyy - A * cx * cx), syy = sg * (ixx - A * cy * cy), sxy = sg * (ixy - A * cx * cy);
  const th = 0.5 * Math.atan2(2 * sxy, sxx - syy); // long axis, from east
  const ux = -Math.sin(th), uy = Math.cos(th); // across it
  return (((Math.atan2(ux, uy) * 180) / Math.PI) % 180 + 180) % 180;
}

/**
 * Parallel lines across a polygon, `spacing` metres apart, running along `bearing` (degrees
 * clockwise from north; across the longest axis if not given), each from where it first enters the
 * polygon to where it last leaves. [{ a, b, label }], plus the bearing used.
 */
export function transects(poly, spacing, bearing = null) {
  if (bearing == null || !isFinite(bearing)) bearing = acrossBearing(poly);
  const br = (bearing * Math.PI) / 180, u = [Math.sin(br), Math.cos(br)], v = [u[1], -u[0]];
  let t0 = Infinity, t1 = -Infinity;
  for (const [x, y] of poly) { const t = x * v[0] + y * v[1]; t0 = Math.min(t0, t); t1 = Math.max(t1, t); }
  const lines = [];
  if (!(spacing > 0) || t1 - t0 <= 0) return { lines, bearing };
  // centred, at least half a spacing in from the ends (lines that only clip a corner say nothing)
  const count = Math.max(1, Math.floor((t1 - t0) / spacing + 1e-9));
  const start = t0 + (t1 - t0 - (count - 1) * spacing) / 2;
  for (let k = 0; k < count; k++) {
    const t = start + k * spacing;
    const ss = [];
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const pi = poly[i][0] * v[0] + poly[i][1] * v[1], pj = poly[j][0] * v[0] + poly[j][1] * v[1];
      if ((pi > t) === (pj > t)) continue;
      const f = (t - pi) / (pj - pi);
      const x = poly[i][0] + f * (poly[j][0] - poly[i][0]), y = poly[i][1] + f * (poly[j][1] - poly[i][1]);
      ss.push(x * u[0] + y * u[1]);
    }
    if (ss.length < 2) continue;
    const s0 = Math.min(...ss), s1 = Math.max(...ss);
    if (s1 - s0 < 1e-6) continue;
    lines.push({ a: [t * v[0] + s0 * u[0], t * v[1] + s0 * u[1]], b: [t * v[0] + s1 * u[0], t * v[1] + s1 * u[1]], len: s1 - s0 });
  }
  // drop slivers where a line only just crosses a narrow part
  const longest = Math.max(0, ...lines.map((l) => l.len));
  const kept = lines.filter((l) => l.len >= 0.2 * longest).map((l, i) => ({ a: l.a, b: l.b, label: String(i + 1) }));
  return { lines: kept, bearing };
}

// ---------------- scales ----------------

/** A round step (1, 2, 2.5 or 5 × 10^k) that cuts `span` into about `target` parts. */
export function niceStep(span, target = 6) {
  if (!(span > 0)) return 1;
  const raw = span / Math.max(1, target), p = 10 ** Math.floor(Math.log10(raw)), m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
}

export function ticks(a, b, target = 6) {
  const step = niceStep(b - a, target), values = [];
  for (let v = Math.ceil(a / step - 1e-9) * step; v <= b + step * 1e-9; v += step) values.push(+v.toFixed(10));
  return { step, values };
}

/** Contour interval for a height range: about `target` lines, from 10 cm up. */
export function contourInterval(zmin, zmax, target = 15) {
  return Math.max(0.1, niceStep(zmax - zmin, target));
}

// ---------------- contours ----------------

/**
 * Where a lattice of values (w × h, row-major) crosses `level`: line segments in lattice units,
 * with the lattice edge each end lies on (for joining them up). valid (optional, per value) leaves
 * out cells with an invalid corner. Saddles are resolved by the cell's mean.
 */
export function isoSegments(vals, w, h, level, valid = null) {
  const segs = [];
  const HE = (i, j) => j * (w - 1) + i, VE = (i, j) => (w - 1) * h + j * w + i;
  for (let j = 0; j < h - 1; j++) for (let i = 0; i < w - 1; i++) {
    const k0 = j * w + i, k1 = k0 + 1, k2 = k0 + w + 1, k3 = k0 + w;
    if (valid && !(valid[k0] && valid[k1] && valid[k2] && valid[k3])) continue;
    const v0 = vals[k0], v1 = vals[k1], v2 = vals[k2], v3 = vals[k3];
    if (Number.isNaN(v0 + v1 + v2 + v3)) continue;
    const a0 = v0 >= level, a1 = v1 >= level, a2 = v2 >= level, a3 = v3 >= level;
    if (a0 === a1 && a1 === a2 && a2 === a3) continue;
    const cross = (e) => {
      if (e === 0) { const t = (level - v0) / (v1 - v0); return [i + t, j, HE(i, j)]; }
      if (e === 1) { const t = (level - v1) / (v2 - v1); return [i + 1, j + t, VE(i + 1, j)]; }
      if (e === 2) { const t = (level - v3) / (v2 - v3); return [i + t, j + 1, HE(i, j + 1)]; }
      const t = (level - v0) / (v3 - v0); return [i, j + t, VE(i, j)];
    };
    const add = (e, f) => { const p = cross(e), q = cross(f); segs.push({ p: [p[0], p[1]], q: [q[0], q[1]], ep: p[2], eq: q[2] }); };
    const es = [];
    if (a0 !== a1) es.push(0);
    if (a1 !== a2) es.push(1);
    if (a3 !== a2) es.push(2);
    if (a0 !== a3) es.push(3);
    if (es.length === 2) add(es[0], es[1]);
    else if (((v0 + v1 + v2 + v3) / 4 >= level) === a0) { add(0, 1); add(2, 3); }
    else { add(3, 0); add(1, 2); }
  }
  return segs;
}

/** Join segments that share lattice edges into lines: [{ pts: [[x, y], ...], closed }]. */
export function joinSegments(segs) {
  const byEdge = new Map();
  const put = (e, s) => { const l = byEdge.get(e); if (l) l.push(s); else byEdge.set(e, [s]); };
  segs.forEach((s, k) => { put(s.ep, k); put(s.eq, k); });
  const used = new Uint8Array(segs.length), lines = [];
  const walk = (k, fromEdge) => {
    // start at the end of segment k that lies on fromEdge
    const s0 = segs[k];
    const pts = s0.ep === fromEdge ? [s0.p, s0.q] : [s0.q, s0.p];
    let edge = s0.ep === fromEdge ? s0.eq : s0.ep;
    used[k] = 1;
    for (;;) {
      const nx = (byEdge.get(edge) || []).find((m) => !used[m]);
      if (nx == null) break;
      const s = segs[nx];
      used[nx] = 1;
      if (s.ep === edge) { pts.push(s.q); edge = s.eq; } else { pts.push(s.p); edge = s.ep; }
    }
    return pts;
  };
  // open lines first (from an end that no other segment shares), then loops
  segs.forEach((s, k) => {
    if (used[k]) return;
    if (byEdge.get(s.ep).length === 1) lines.push({ pts: walk(k, s.ep), closed: false });
    else if (byEdge.get(s.eq).length === 1) lines.push({ pts: walk(k, s.eq), closed: false });
  });
  segs.forEach((s, k) => {
    if (used[k]) return;
    const pts = walk(k, s.ep);
    const a = pts[0], b = pts[pts.length - 1];
    const closed = Math.abs(a[0] - b[0]) < 1e-9 && Math.abs(a[1] - b[1]) < 1e-9;
    if (closed) pts.pop();
    lines.push({ pts, closed });
  });
  return lines;
}

/**
 * Contour lines of a height grid { x0, y0, cell, w, h, z } (row j northward) at the given levels,
 * in metres east/north. valid: optional per-value mask. [{ level, lines: [{ pts, closed }] }]
 */
export function contourLines(grid, levels, valid = null) {
  const { x0, y0, cell, w, h, z } = grid;
  return levels.map((level) => ({
    level,
    lines: joinSegments(isoSegments(z, w, h, level, valid)).map((l) => ({ closed: l.closed, pts: l.pts.map(([i, j]) => [x0 + i * cell, y0 + j * cell]) })),
  }));
}

/** Levels at `step` between lo and hi. */
export function levelsBetween(lo, hi, step) {
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}

// ---------------- colour ----------------

// one hue each, light to dark (more height, more slope, more green = darker)
export const RAMPS = {
  height: ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'],
  slope: ['#fde6d6', '#f9c6a6', '#f6a473', '#f47230', '#d4591b', '#a94412', '#76300c'],
  plant: ['#eef4e4', '#cfe6bf', '#a3d18f', '#6db65d', '#389a36', '#127a22', '#0b5318'],
};

/** 256-entry RGB lookup table for a ramp. */
export function rampLUT(stops, n = 256) {
  const rgb = stops.map((s) => [1, 3, 5].map((k) => parseInt(s.slice(k, k + 2), 16)));
  const out = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    const t = (i / (n - 1)) * (rgb.length - 1), k = Math.min(rgb.length - 2, Math.floor(t)), f = t - k;
    for (let c = 0; c < 3; c++) out[i * 3 + c] = Math.round(rgb[k][c] + (rgb[k + 1][c] - rgb[k][c]) * f);
  }
  return out;
}

/** Vegetation indices from visible colour (no near-infrared): relative, for comparing parts of one map. */
export const PLANT = {
  vari: {
    name: 'Plant health (VARI)',
    f: (r, g, b) => { const d = g + r - b; return d < 12 ? NaN : Math.max(-1, Math.min(1, (g - r) / d)); },
  },
  gli: {
    name: 'Greenness (GLI)',
    f: (r, g, b) => { const d = 2 * g + r + b; return d < 12 ? NaN : (2 * g - r - b) / d; },
  },
};

/** Slope (degrees) and hillshade (0–1, light from the north-west, 45° up) grids from a height grid. */
export function slopeShade(S, zf = 1.5) {
  const { w, h, z, cell } = S;
  const slope = new Float32Array(w * h), shade = new Float32Array(w * h);
  const az = (315 * Math.PI) / 180, alt = (45 * Math.PI) / 180;
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const k = j * w + i;
    const xl = z[j * w + Math.max(0, i - 1)], xr = z[j * w + Math.min(w - 1, i + 1)];
    const yd = z[Math.max(0, j - 1) * w + i], yu = z[Math.min(h - 1, j + 1) * w + i];
    const gx = (xr - xl) / (((Math.min(w - 1, i + 1) - Math.max(0, i - 1)) || 1) * cell);
    const gy = (yu - yd) / (((Math.min(h - 1, j + 1) - Math.max(0, j - 1)) || 1) * cell);
    const g = Math.hypot(gx, gy);
    slope[k] = (Math.atan(g) * 180) / Math.PI;
    // surface normal with exaggeration zf, lit from azimuth az (clockwise from north)
    const nx = -gx * zf, ny = -gy * zf, nz = 1, nl = Math.hypot(nx, ny, nz);
    const lx = Math.sin(az) * Math.cos(alt), ly = Math.cos(az) * Math.cos(alt), lz = Math.sin(alt);
    shade[k] = Math.max(0, (nx * lx + ny * ly + nz * lz) / nl);
  }
  return { slope, shade };
}

// ---------------- chart ----------------

const fmtTick = (v, step) => {
  const d = step >= 1 ? 0 : step >= 0.1 ? 1 : 2;
  return v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }).replace('-', '−');
};

/**
 * A height profile as an SVG string: one line (the surface) with a light wash under it, optional
 * dots (cloud points near the line) and vertical reference lines. Returns { svg, frame } where
 * frame maps data to the drawing ({ L, R, T, B, x0, x1, y0, y1 }) for the hover layer.
 */
export function profileSVG({ x, y, dots = null, refs = [], width = 640, height = 210, xLabel = 'Distance (m)', yLabel = 'Height (m)', title = '' }) {
  const L = 54, R = width - 10, T = 22, B = height - 34;
  const n = x.length;
  let x0 = x[0], x1 = x[n - 1];
  if (!(x1 > x0)) x1 = x0 + 1;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) { lo = Math.min(lo, y[i]); hi = Math.max(hi, y[i]); }
  if (dots) for (let i = 0; i < dots.y.length; i++) {
    // dots far from the surface (outliers) do not stretch the scale
    if (Math.abs(dots.y[i] - (lo + hi) / 2) < (hi - lo) / 2 + 3) { lo = Math.min(lo, dots.y[i]); hi = Math.max(hi, dots.y[i]); }
  }
  const minSpan = 1;
  if (hi - lo < minSpan) { const m = (hi + lo) / 2; lo = m - minSpan / 2; hi = m + minSpan / 2; }
  const pad = (hi - lo) * 0.08;
  const yt = ticks(lo - pad, hi + pad, 5);
  const y0 = Math.min(lo - pad, yt.values[0] ?? lo), y1 = Math.max(hi + pad, yt.values[yt.values.length - 1] ?? hi);
  const xt = ticks(x0, x1, 6);
  const px = (v) => L + ((v - x0) / (x1 - x0)) * (R - L), py = (v) => B - ((v - y0) / (y1 - y0)) * (B - T);
  const f1 = (v) => Math.round(v * 10) / 10;
  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" class="profile-svg" role="img" aria-label="${title ? title.replace(/[<&"]/g, '') + ': ' : ''}height profile" font-family="system-ui, -apple-system, 'Segoe UI', sans-serif" font-size="12">`;
  s += `<rect x="0" y="0" width="${width}" height="${height}" fill="#ffffff"/>`;
  for (const v of yt.values) {
    if (v < y0 - 1e-9 || v > y1 + 1e-9) continue;
    s += `<line x1="${L}" x2="${R}" y1="${f1(py(v))}" y2="${f1(py(v))}" stroke="#e7e7e7" stroke-width="1"/>`;
    s += `<text x="${L - 6}" y="${f1(py(v) + 4)}" text-anchor="end" fill="#666666" style="font-variant-numeric: tabular-nums">${fmtTick(v, yt.step)}</text>`;
  }
  for (const v of xt.values) s += `<text x="${f1(px(v))}" y="${B + 16}" text-anchor="middle" fill="#666666" style="font-variant-numeric: tabular-nums">${fmtTick(v, xt.step)}</text>`;
  s += `<line x1="${L}" x2="${R}" y1="${B}" y2="${B}" stroke="#c2c2c2" stroke-width="1"/>`;
  for (const r of refs) {
    const X = f1(px(r.x));
    s += `<line x1="${X}" x2="${X}" y1="${T}" y2="${B}" stroke="#c2c2c2" stroke-width="1"/>`;
    if (r.label) s += `<text x="${X + 4}" y="${T - 6}" fill="#666666" font-size="11">${r.label}</text>`;
  }
  // wash under the line, then the dots, then the line
  let d = '';
  for (let i = 0; i < n; i++) d += `${i ? 'L' : 'M'}${f1(px(x[i]))} ${f1(py(y[i]))}`;
  s += `<path d="${d}L${f1(px(x[n - 1]))} ${B}L${f1(px(x[0]))} ${B}Z" fill="#257de0" fill-opacity="0.1" stroke="none"/>`;
  if (dots) {
    s += '<g fill="#666666" fill-opacity="0.55">';
    for (let i = 0; i < dots.x.length; i++) {
      const Y = py(dots.y[i]);
      if (Y < T || Y > B) continue;
      s += `<circle cx="${f1(px(dots.x[i]))}" cy="${f1(Y)}" r="1.6"/>`;
    }
    s += '</g>';
  }
  s += `<path d="${d}" fill="none" stroke="#257de0" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
  s += `<text x="${L}" y="${height - 4}" fill="#666666" font-size="11">${xLabel}</text>`;
  s += `<text x="4" y="12" fill="#666666" font-size="11">${yLabel}</text>`;
  // how much taller the drawing is than true scale
  const ex = ((B - T) / (y1 - y0)) / ((R - L) / (x1 - x0));
  if (ex > 1.5) s += `<text x="${R}" y="${height - 4}" text-anchor="end" fill="#666666" font-size="11">heights ×${ex < 10 ? ex.toFixed(1) : Math.round(ex)}</text>`;
  s += `<g class="xh" visibility="hidden"><line x1="0" x2="0" y1="${T}" y2="${B}" stroke="#191919" stroke-width="1"/><circle cx="0" cy="0" r="4" fill="#257de0" stroke="#ffffff" stroke-width="2"/></g>`;
  s += '</svg>';
  return { svg: s, frame: { L, R, T, B, x0, x1, y0, y1, width, height, exaggeration: ex } };
}

// ---------------- files ----------------

/** DXF (R12) of 3D polylines: [{ layer, pts: [[x, y, z], ...], closed }]. */
export function writeDXF(polylines) {
  const o = ['0', 'SECTION', '2', 'ENTITIES'];
  for (const p of polylines) {
    if (p.pts.length < 2) continue;
    o.push('0', 'POLYLINE', '8', p.layer, '66', '1', '70', p.closed ? '9' : '8', '10', '0.0', '20', '0.0', '30', '0.0');
    for (const [x, y, z] of p.pts) o.push('0', 'VERTEX', '8', p.layer, '10', x.toFixed(3), '20', y.toFixed(3), '30', z.toFixed(3), '70', '32');
    o.push('0', 'SEQEND', '8', p.layer);
  }
  o.push('0', 'ENDSEC', '0', 'EOF');
  return o.join('\r\n') + '\r\n';
}

/** CSV text from rows of values (strings are quoted when needed). */
export function toCSV(header, rows) {
  const q = (v) => (typeof v === 'string' && /[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
  return [header.join(','), ...rows.map((r) => r.map(q).join(','))].join('\n') + '\n';
}
