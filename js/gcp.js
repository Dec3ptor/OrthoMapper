// Ground control points: reading GCP files, finding their coordinate system, converting to
// latitude/longitude, fitting the photo block to them, and writing marks for OpenDroneMap.
// Pure (no DOM).
import { projectionFor } from './proj.js';
import { fromUTM, toUTM, utmZone, utmEpsg, haversine } from './geo.js';

const IMG_NAME = /\.(jpe?g|tiff?|png|dng)$/i;
const num = (s) => { const v = Number(String(s).trim().replace(/^\+/, '')); return Number.isFinite(v) ? v : null; };

/**
 * Read a GCP file.
 *  - OpenDroneMap gcp_list.txt: a first line naming the coordinate system (EPSG:xxxx, "WGS84 UTM 32N"
 *    or a +proj string), then one line per mark: geo_x geo_y geo_z im_x im_y image_name [gcp_name].
 *  - A table (comma, semicolon, tab or space separated), with or without a header row: a name, then
 *    two horizontal coordinates and a height. Header words (lat/lon/easting/northing/x/y/z/elevation…)
 *    say which column is which; otherwise the order is worked out from where the photos are.
 * Returns { format, crs: { epsg, name } | null, order, points: [{ name, a, b, c, marks: [{ image, u, v }] }], warnings }.
 * a, b, c are the file's values (order says what a and b are, when known).
 */
export function parseGcpFile(text) {
  const lines = String(text).replace(/^﻿/, '').split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith('#'));
  if (!lines.length) return { format: 'empty', crs: null, order: null, points: [], warnings: ['The file is empty.'] };
  const odmCrs = parseCrs(lines[0]);
  const rest = lines.slice(1).map((l) => l.split(/\s+/));
  if (odmCrs && rest.length && rest.every((f) => f.length >= 6 && num(f[0]) != null && num(f[3]) != null && IMG_NAME.test(f[5]))) {
    const byName = new Map();
    for (const f of rest) {
      const name = f[6] || `${f[0]},${f[1]}`;
      let p = byName.get(name);
      if (!p) { p = { name, a: num(f[0]), b: num(f[1]), c: num(f[2]) ?? 0, marks: [] }; byName.set(name, p); }
      p.marks.push({ image: f[5], u: num(f[3]), v: num(f[4]) });
    }
    // ODM: x is easting or longitude
    return { format: 'odm', crs: odmCrs, order: odmCrs.geographic ? 'lonlat' : 'en', points: [...byName.values()], warnings: [] };
  }
  // a table
  const sep = /\t/.test(lines[0]) ? /\t/ : /;/.test(lines[0]) && !/,\d/.test(lines[0]) ? /;/ : /,/.test(lines[0]) ? /,/ : /\s+/;
  const rows = lines.map((l) => l.split(sep).map((x) => x.trim().replace(/^"(.*)"$/, '$1')));
  const isHeader = rows[0].filter((x) => num(x) == null).length >= 2;
  let cols = null, order = null, crs = null;
  const warnings = [];
  if (isHeader) {
    const h = rows[0].map((x) => x.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim());
    const find = (re, not) => h.findIndex((x) => re.test(x) && !(not && not.test(x)));
    const name = find(/^(name|label|id|point|pt|gcp|station|point (name|id)|code|description)\b/);
    const lat = find(/\b(lat|latitude)\b/), lon = find(/\b(lon|lng|long|longitude)\b/);
    const east = find(/^(e|x|east|easting)\b/), north = find(/^(n|y|north|northing)\b/);
    const hgt = find(/\b(z|h|alt|altitude|elev|elevation|height|ellipsoidal|orthometric|msl)\b/, /(antenna|rms|std|sigma|accuracy|error|precision)/);
    if (lat >= 0 && lon >= 0) { cols = [lat, lon]; order = 'latlon'; }
    else if (east >= 0 && north >= 0) { cols = [east, north]; order = 'en'; }
    if (cols) cols = [name, ...cols, hgt];
    const epsgCol = h.findIndex((x) => /epsg|crs|datum|projection/.test(x));
    if (epsgCol >= 0) crs = parseCrs(rows[1]?.[epsgCol] || '');
    for (const x of rows[0]) crs ??= parseCrs(x);
  }
  const body = isHeader ? rows.slice(1) : rows;
  if (!cols) {
    // no usable header: name (the first text column, if any) then the first three numbers
    const textCol = body[0]?.findIndex((x) => num(x) == null) ?? -1;
    const numeric = (body[0] || []).map((_, i) => i).filter((i) => i !== textCol && body.every((r) => num(r[i]) != null));
    if (numeric.length < 2) return { format: 'table', crs, order, points: [], warnings: ['Could not find the coordinate columns: expected a name, two coordinates and a height on each line.'] };
    // with four numbers and no name, the first is a point number
    let name = textCol;
    if (name < 0 && numeric.length >= 4) name = numeric.shift();
    cols = [name, numeric[0], numeric[1], numeric[2] ?? -1];
  }
  const points = [];
  body.forEach((r, k) => {
    const a = num(r[cols[1]]), b = num(r[cols[2]]), c = cols[3] >= 0 ? num(r[cols[3]]) : 0;
    if (a == null || b == null) { if (r.some((x) => x)) warnings.push(`Line ${k + 1 + (isHeader ? 1 : 0)} skipped: no coordinates.`); return; }
    points.push({ name: (cols[0] >= 0 && r[cols[0]]) || `GCP ${points.length + 1}`, a, b, c: c ?? 0, marks: [] });
  });
  if (cols[3] < 0) warnings.push('No height column: heights set to 0, so only the horizontal position is used.');
  return { format: 'table', crs, order, points, warnings, noHeight: cols[3] < 0 };
}

/** A coordinate system named in a GCP file, or null. */
export function parseCrs(s) {
  s = String(s || '').trim();
  let m = s.match(/^EPSG:\s*(\d{4,6})$/i) || s.match(/\bEPSG[:\s]*(\d{4,6})\b/i);
  if (m) return crsFromEpsg(+m[1]);
  m = s.match(/^(?:WGS\s*-?84\s+)?UTM\s*(?:zone\s*)?(\d{1,2})\s*([NS])\b/i) || s.match(/\bUTM\s*(?:zone\s*)?(\d{1,2})\s*([NS])\b/i);
  if (m) return crsFromEpsg(utmEpsg(+m[1], m[2].toUpperCase() === 'S'));
  if (/^\+proj=/.test(s)) {
    if (/\+proj=(longlat|latlong)/.test(s)) return crsFromEpsg(4326);
    const z = s.match(/\+zone=(\d+)/);
    if (/\+proj=utm/.test(s) && z && /(WGS84|GRS80|NAD83|ETRS89)/i.test(s)) return crsFromEpsg(utmEpsg(+z[1], /\+south/.test(s)));
  }
  if (/^(WGS\s*-?84|lat\/?lon|latitude)/i.test(s)) return crsFromEpsg(4326);
  return null;
}

/** { epsg, name, geographic } for a supported EPSG code, else null. */
export function crsFromEpsg(epsg) {
  const p = projectionFor(epsg);
  return p ? { epsg: +epsg, name: p.name, geographic: !!p.geographic } : null;
}

/**
 * Latitude/longitude of (a, b) in crs. order: 'latlon' | 'lonlat' (geographic) or 'en' | 'ne'
 * (projected). guess [lat, lon] starts the inversion of projections that only go one way.
 */
export function toLatLon(crs, order, a, b, guess) {
  if (crs.geographic) return order === 'lonlat' ? [b, a] : [a, b];
  const [E, N] = order === 'ne' ? [b, a] : [a, b];
  const e = crs.epsg;
  if ((e > 32600 && e <= 32660) || (e > 32700 && e <= 32760)) return fromUTM(E, N, e % 100, e > 32700);
  const fwd = projectionFor(e).fwd;
  return invert(fwd, E, N, guess);
}

/** Solve fwd(lat, lon) = (x, y) by Newton's method from guess. */
export function invert(fwd, x, y, guess) {
  let lat = guess[0], lon = guess[1];
  for (let it = 0; it < 40; it++) {
    const [fx, fy] = fwd(lat, lon);
    const ex = x - fx, ey = y - fy;
    if (Math.abs(ex) < 1e-5 && Math.abs(ey) < 1e-5) break;
    const d = 1e-6;
    const [ax, ay] = fwd(lat + d, lon), [bx, by] = fwd(lat, lon + d);
    const j00 = (ax - fx) / d, j01 = (bx - fx) / d, j10 = (ay - fy) / d, j11 = (by - fy) / d;
    const det = j00 * j11 - j01 * j10;
    if (!det) break;
    let dlat = (j11 * ex - j01 * ey) / det, dlon = (-j10 * ex + j00 * ey) / det;
    const m = Math.max(Math.abs(dlat), Math.abs(dlon));
    if (m > 2) { dlat *= 2 / m; dlon *= 2 / m; }
    lat += dlat; lon += dlon;
  }
  return [lat, lon];
}

/**
 * Turn parsed points into latitude/longitude/height. near: [lat, lon] of the photos. Unless the file
 * (or override { epsg, order }) says otherwise, the coordinate system and axis order are the ones that
 * put the points closest to the photos: lat/lon either way round, the photos' UTM zone, British
 * National Grid, or any EPSG code given in override.
 * Returns { crs, order, points: [{ name, lat, lon, h, a, b, c, marks }], distance (m, median to the photos), guessed }.
 */
export function resolveGcps(parsed, near, override = null) {
  const cands = [];
  const add = (crs, order) => { if (crs) cands.push({ crs, order }); };
  if (override?.epsg) {
    const crs = crsFromEpsg(override.epsg);
    if (crs) for (const o of override.order ? [override.order] : crs.geographic ? ['latlon', 'lonlat'] : ['en', 'ne']) add(crs, o);
  } else if (parsed.crs) {
    for (const o of parsed.order ? [parsed.order] : parsed.crs.geographic ? ['latlon', 'lonlat'] : ['en', 'ne']) add(parsed.crs, o);
  } else {
    const geo = crsFromEpsg(4326), utm = crsFromEpsg(utmEpsg(utmZone(near[0], near[1]), near[0] < 0)), bng = crsFromEpsg(27700);
    const geoOrders = parsed.order === 'latlon' ? ['latlon'] : parsed.order === 'en' ? [] : ['latlon', 'lonlat'];
    const prjOrders = parsed.order === 'en' ? ['en'] : parsed.order === 'latlon' ? [] : ['en', 'ne'];
    for (const o of geoOrders) add(geo, o);
    for (const o of prjOrders) { add(utm, o); add(bng, o); }
  }
  let best = null;
  for (const c of cands) {
    const pts = parsed.points.map((p) => {
      if (c.crs.geographic && (Math.abs(c.order === 'lonlat' ? p.b : p.a) > 90 || Math.abs(c.order === 'lonlat' ? p.a : p.b) > 180)) return null;
      if (!c.crs.geographic && (Math.abs(p.a) < 1000 && Math.abs(p.b) < 1000)) return null;
      const ll = toLatLon(c.crs, c.order, p.a, p.b, near);
      return ll && Number.isFinite(ll[0]) && Number.isFinite(ll[1]) ? { ...p, lat: ll[0], lon: ll[1], h: p.c } : null;
    });
    if (!pts.length || pts.some((p) => !p)) continue;
    const ds = pts.map((p) => haversine(p.lat, p.lon, near[0], near[1])).sort((x, y) => x - y);
    const distance = ds[Math.floor(ds.length / 2)];
    if (!best || distance < best.distance) best = { crs: c.crs, order: c.order, points: pts, distance };
  }
  if (!best) return null;
  return { ...best, guessed: !override?.epsg && !parsed.crs };
}

/** Coordinate systems to offer for GCP files: the photos' UTM zone and a few common ones. */
export function gcpCrsChoices(near) {
  const zone = utmZone(near[0], near[1]), south = near[0] < 0;
  const list = [4326, utmEpsg(zone, south), 27700, 2157, 2193, 3006];
  if (!south && near[1] > -32 && near[1] < 45 && near[0] > 34) list.push(25800 + zone);
  if (!south && near[1] < -50 && near[0] > 15) list.push(26900 + zone, 6329 + zone);
  if (south && near[1] > 100 && near[1] < 160) list.push(7800 + zone);
  return [...new Set(list)].map(crsFromEpsg).filter(Boolean);
}

/**
 * Similarity transform dst ≈ s·Q·src + t (Horn's closed form with unit quaternions). With fewer than
 * three points, or points nearly in a line, only the shift is fitted.
 * Returns { s, Q (row-major 3×3), t, kind: 'shift' | 'similarity' }.
 */
export function fitSimilarity3D(src, dst, { scale = true, shiftOnly = false } = {}) {
  const n = src.length;
  const cs = [0, 0, 0], cd = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) { cs[a] += src[i][a] / n; cd[a] += dst[i][a] / n; }
  const I = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const shift = { s: 1, Q: I, t: [cd[0] - cs[0], cd[1] - cs[1], cd[2] - cs[2]], kind: 'shift' };
  if (n < 3 || shiftOnly) return shift;
  // spread of the points: two directions are needed to fix a rotation
  const C = new Float64Array(9);
  for (const p of src) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) C[a * 3 + b] += (p[a] - cs[a]) * (p[b] - cs[b]);
  const ev = jacobiEigen(Array.from(C), 3).values.sort((x, y) => y - x);
  if (!(ev[1] > 0.0025 * ev[0]) || ev[0] < 1e-6) return shift;
  const S = new Float64Array(9);
  let ss = 0, sd = 0;
  for (let i = 0; i < n; i++) {
    const p = [src[i][0] - cs[0], src[i][1] - cs[1], src[i][2] - cs[2]], q = [dst[i][0] - cd[0], dst[i][1] - cd[1], dst[i][2] - cd[2]];
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) S[a * 3 + b] += p[a] * q[b];
    ss += p[0] ** 2 + p[1] ** 2 + p[2] ** 2; sd += q[0] ** 2 + q[1] ** 2 + q[2] ** 2;
  }
  const [xx, xy, xz, yx, yy, yz, zx, zy, zz] = S;
  const Nm = [
    xx + yy + zz, yz - zy, zx - xz, xy - yx,
    yz - zy, xx - yy - zz, xy + yx, zx + xz,
    zx - xz, xy + yx, -xx + yy - zz, yz + zy,
    xy - yx, zx + xz, yz + zy, -xx - yy + zz,
  ];
  const E = jacobiEigen(Nm, 4);
  let k = 0;
  for (let i = 1; i < 4; i++) if (E.values[i] > E.values[k]) k = i;
  const [w, x, y, z] = [0, 1, 2, 3].map((r) => E.vectors[r * 4 + k]);
  const Q = [
    w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (y * x + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
    2 * (z * x - w * y), 2 * (z * y + w * x), w * w - x * x - y * y + z * z,
  ];
  const s = scale ? Math.sqrt(sd / ss) : 1;
  const t = [0, 1, 2].map((a) => cd[a] - s * (Q[a * 3] * cs[0] + Q[a * 3 + 1] * cs[1] + Q[a * 3 + 2] * cs[2]));
  return { s, Q, t, kind: 'similarity' };
}

/** Apply { s, Q, t } to a point. */
export function applySim(T, p) {
  const Q = T.Q;
  return [0, 1, 2].map((a) => T.s * (Q[a * 3] * p[0] + Q[a * 3 + 1] * p[1] + Q[a * 3 + 2] * p[2]) + T.t[a]);
}

/** Rotation angle of Q in degrees. */
export function simAngle(T) { return (Math.acos(Math.max(-1, Math.min(1, (T.Q[0] + T.Q[4] + T.Q[8] - 1) / 2))) * 180) / Math.PI; }

/** Eigen-decomposition of a symmetric n×n matrix (row-major) by Jacobi rotations. */
export function jacobiEigen(A, n) {
  const a = A.slice(), V = new Array(n * n).fill(0);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p * n + q] ** 2;
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      const apq = a[p * n + q];
      if (Math.abs(apq) < 1e-300) continue;
      const th = (a[q * n + q] - a[p * n + p]) / (2 * apq);
      const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) {
        const akp = a[k * n + p], akq = a[k * n + q];
        a[k * n + p] = c * akp - s * akq; a[k * n + q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = a[p * n + k], aqk = a[q * n + k];
        a[p * n + k] = c * apk - s * aqk; a[q * n + k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = V[k * n + p], vkq = V[k * n + q];
        V[k * n + p] = c * vkp - s * vkq; V[k * n + q] = s * vkp + c * vkq;
      }
    }
  }
  return { values: Array.from({ length: n }, (_, i) => a[i * n + i]), vectors: V };
}

/**
 * OpenDroneMap gcp_list.txt for the marked points (latitude/longitude, EPSG:4326): one line per mark.
 * gcps: [{ name, lat, lon, h, marks: Map(imageId → [u, v]) }]; nameOf(imageId) → file name.
 */
export function writeOdmGcpList(gcps, nameOf) {
  const out = ['EPSG:4326'];
  for (const g of gcps) for (const [id, [u, v]] of g.marks) {
    out.push([g.lon.toFixed(9), g.lat.toFixed(9), (+g.h).toFixed(4), u.toFixed(2), v.toFixed(2), nameOf(id), g.name.replace(/\s+/g, '_')].join(' '));
  }
  return out.join('\n') + '\n';
}

/** UTM easting/northing of a point, for showing GCP errors in metres. */
export function utmOf(lat, lon) { return toUTM(lat, lon); }
