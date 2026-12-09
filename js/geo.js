// Geodesy: WGS84 geodetic <-> ECEF <-> local ENU, Web Mercator tiles, UTM (Krüger series).
export const DEG = Math.PI / 180;
const A = 6378137, F = 1 / 298.257223563, E2 = F * (2 - F), B = A * (1 - F), EP2 = (A * A - B * B) / (B * B);

export function geodeticToEcef(lat, lon, h) {
  const sl = Math.sin(lat * DEG), cl = Math.cos(lat * DEG);
  const so = Math.sin(lon * DEG), co = Math.cos(lon * DEG);
  const N = A / Math.sqrt(1 - E2 * sl * sl);
  return [(N + h) * cl * co, (N + h) * cl * so, (N * (1 - E2) + h) * sl];
}

export function ecefToGeodetic(x, y, z) {
  const p = Math.hypot(x, y);
  const th = Math.atan2(z * A, p * B);
  const st = Math.sin(th), ct = Math.cos(th);
  let lat = Math.atan2(z + EP2 * B * st * st * st, p - E2 * A * ct * ct * ct);
  // two Newton refinements for mm accuracy at any height
  for (let i = 0; i < 2; i++) {
    const sl = Math.sin(lat);
    const N = A / Math.sqrt(1 - E2 * sl * sl);
    const h = p / Math.cos(lat) - N;
    lat = Math.atan2(z, p * (1 - E2 * N / (N + h)));
  }
  const sl = Math.sin(lat);
  const N = A / Math.sqrt(1 - E2 * sl * sl);
  const h = Math.abs(Math.cos(lat)) > 1e-9 ? p / Math.cos(lat) - N : Math.abs(z) - B;
  return [lat / DEG, Math.atan2(y, x) / DEG, h];
}

/** Local East-North-Up tangent frame anchored at (lat0, lon0, h0). */
export class LocalFrame {
  constructor(lat0, lon0, h0 = 0) {
    this.lat0 = lat0; this.lon0 = lon0; this.h0 = h0;
    this.o = geodeticToEcef(lat0, lon0, h0);
    const sl = Math.sin(lat0 * DEG), cl = Math.cos(lat0 * DEG), so = Math.sin(lon0 * DEG), co = Math.cos(lon0 * DEG);
    // rows: E, N, U expressed in ECEF
    this.R = [-so, co, 0, -sl * co, -sl * so, cl, cl * co, cl * so, sl];
  }
  toENU(lat, lon, h = this.h0) {
    const p = geodeticToEcef(lat, lon, h);
    const dx = p[0] - this.o[0], dy = p[1] - this.o[1], dz = p[2] - this.o[2];
    const R = this.R;
    return [R[0] * dx + R[1] * dy + R[2] * dz, R[3] * dx + R[4] * dy + R[5] * dz, R[6] * dx + R[7] * dy + R[8] * dz];
  }
  toGeodetic(e, n, u) {
    const R = this.R;
    const x = this.o[0] + R[0] * e + R[3] * n + R[6] * u;
    const y = this.o[1] + R[1] * e + R[4] * n + R[7] * u;
    const z = this.o[2] + R[2] * e + R[5] * n + R[8] * u;
    return ecefToGeodetic(x, y, z);
  }
  toJSON() { return { lat0: this.lat0, lon0: this.lon0, h0: this.h0 }; }
  static fromJSON(o) { return new LocalFrame(o.lat0, o.lon0, o.h0); }
}

// ---------- Web Mercator (EPSG:3857) ----------
export const MERC_R = 6378137;
export const MERC_MAX = Math.PI * MERC_R;
export function lonToMx(lon) { return lon * DEG * MERC_R; }
export function latToMy(lat) { return MERC_R * Math.log(Math.tan(Math.PI / 4 + lat * DEG / 2)); }
export function mxToLon(x) { return x / MERC_R / DEG; }
export function myToLat(y) { return (2 * Math.atan(Math.exp(y / MERC_R)) - Math.PI / 2) / DEG; }
/** World size in pixels at zoom z for 256 px tiles. */
export function worldPx(z) { return 256 * Math.pow(2, z); }
/** Global pixel coordinate (at zoom z) -> mercator metres. */
export function pxToMerc(px, py, z) {
  const s = 2 * MERC_MAX / worldPx(z);
  return [px * s - MERC_MAX, MERC_MAX - py * s];
}
export function mercToPx(mx, my, z) {
  const s = worldPx(z) / (2 * MERC_MAX);
  return [(mx + MERC_MAX) * s, (MERC_MAX - my) * s];
}
export function lonLatToPx(lon, lat, z) { return mercToPx(lonToMx(lon), latToMy(lat), z); }
export function pxToLonLat(px, py, z) { const m = pxToMerc(px, py, z); return [mxToLon(m[0]), myToLat(m[1])]; }
/**
 * KML ground overlays (and other latitude/longitude boxes) spread an image's rows evenly in latitude,
 * but Web Mercator rows are not even in latitude. For each row of an H-row image redrawn evenly in
 * latitude, the row of the Mercator image (top at global pixel row py0, zoom z) to take it from, as a
 * fractional position whose whole part is the row and fraction the place within it (0.5 = centre).
 * The two differ most at mid-height, by D² tan(lat) / 8R for a map D metres tall.
 */
export function equirectRows(H, py0, z) {
  const top = pxToLonLat(0, py0, z)[1], bot = pxToLonLat(0, py0 + H, z)[1];
  const rows = new Float64Array(H);
  for (let j = 0; j < H; j++) rows[j] = lonLatToPx(0, top + ((bot - top) * (j + 0.5)) / H, z)[1] - py0;
  return rows;
}
/** Ground size (m) of one pixel at zoom z and latitude. */
export function mercPixelSize(z, lat) { return 2 * MERC_MAX / worldPx(z) * Math.cos(lat * DEG); }
/** Highest zoom whose ground pixel is still >= gsd (no oversampling beyond what the photos hold),
 *  or the lowest zoom whose pixel is <= gsd when finer = true. */
export function zoomForGsd(gsd, lat, finer = false) {
  const z = Math.log2(2 * MERC_MAX * Math.cos(lat * DEG) / (256 * gsd));
  return Math.max(0, Math.min(26, finer ? Math.ceil(z - 0.05) : Math.floor(z + 0.05)));
}

// ---------- UTM (Krüger n-series, accurate to < 1 mm within the zone) ----------
const n = F / (2 - F);
const Ahat = A / (1 + n) * (1 + n * n / 4 + n ** 4 / 64 + n ** 6 / 256);
const alpha = [0,
  n / 2 - 2 * n * n / 3 + 5 * n ** 3 / 16 + 41 * n ** 4 / 180 - 127 * n ** 5 / 288 + 7891 * n ** 6 / 37800,
  13 * n * n / 48 - 3 * n ** 3 / 5 + 557 * n ** 4 / 1440 + 281 * n ** 5 / 630 - 1983433 * n ** 6 / 1935360,
  61 * n ** 3 / 240 - 103 * n ** 4 / 140 + 15061 * n ** 5 / 26880 + 167603 * n ** 6 / 181440,
  49561 * n ** 4 / 161280 - 179 * n ** 5 / 168 + 6601661 * n ** 6 / 7257600,
  34729 * n ** 5 / 80640 - 3418889 * n ** 6 / 1995840,
  212378941 * n ** 6 / 319334400];
const beta = [0,
  n / 2 - 2 * n * n / 3 + 37 * n ** 3 / 96 - n ** 4 / 360 - 81 * n ** 5 / 512 + 96199 * n ** 6 / 604800,
  n * n / 48 + n ** 3 / 15 - 437 * n ** 4 / 1440 + 46 * n ** 5 / 105 - 1118711 * n ** 6 / 3870720,
  17 * n ** 3 / 480 - 37 * n ** 4 / 840 - 209 * n ** 5 / 4480 + 5569 * n ** 6 / 90720,
  4397 * n ** 4 / 161280 - 11 * n ** 5 / 504 - 830251 * n ** 6 / 7257600,
  4583 * n ** 5 / 161280 - 108847 * n ** 6 / 3991680,
  20648693 * n ** 6 / 638668800];
const K0 = 0.9996, FE = 500000;
const e = Math.sqrt(E2);

export function utmZone(lat, lon) {
  let z = Math.floor((lon + 180) / 6) + 1;
  if (lat >= 56 && lat < 64 && lon >= 3 && lon < 12) z = 32;
  if (lat >= 72 && lat < 84) {
    if (lon >= 0 && lon < 9) z = 31; else if (lon >= 9 && lon < 21) z = 33;
    else if (lon >= 21 && lon < 33) z = 35; else if (lon >= 33 && lon < 42) z = 37;
  }
  return Math.min(60, Math.max(1, z));
}
export function utmEpsg(zone, south) { return (south ? 32700 : 32600) + zone; }

export function toUTM(lat, lon, zone = utmZone(lat, lon), south = lat < 0) {
  const lon0 = ((zone - 1) * 6 - 180 + 3) * DEG;
  const phi = lat * DEG, lam = lon * DEG - lon0;
  const t = Math.sinh(Math.atanh(Math.sin(phi)) - e * Math.atanh(e * Math.sin(phi)));
  const xip = Math.atan2(t, Math.cos(lam)), etap = Math.atanh(Math.sin(lam) / Math.sqrt(1 + t * t));
  let xi = xip, eta = etap;
  for (let j = 1; j <= 6; j++) {
    xi += alpha[j] * Math.sin(2 * j * xip) * Math.cosh(2 * j * etap);
    eta += alpha[j] * Math.cos(2 * j * xip) * Math.sinh(2 * j * etap);
  }
  return { e: FE + K0 * Ahat * eta, n: (south ? 10000000 : 0) + K0 * Ahat * xi, zone, south };
}

export function fromUTM(E, N, zone, south) {
  const lon0 = ((zone - 1) * 6 - 180 + 3) * DEG;
  const xi = (N - (south ? 10000000 : 0)) / (K0 * Ahat), eta = (E - FE) / (K0 * Ahat);
  let xip = xi, etap = eta;
  for (let j = 1; j <= 6; j++) {
    xip -= beta[j] * Math.sin(2 * j * xi) * Math.cosh(2 * j * eta);
    etap -= beta[j] * Math.cos(2 * j * xi) * Math.sinh(2 * j * eta);
  }
  const tp = Math.sin(xip) / Math.sqrt(Math.sinh(etap) ** 2 + Math.cos(xip) ** 2);
  let t = tp;
  for (let i = 0; i < 6; i++) {
    const s = Math.sinh(e * Math.atanh(e * t / Math.sqrt(1 + t * t)));
    const ti = t * Math.sqrt(1 + s * s) - s * Math.sqrt(1 + t * t);
    const dt = (tp - ti) / Math.sqrt(1 + ti * ti) * (1 + (1 - E2) * t * t) / ((1 - E2) * Math.sqrt(1 + t * t));
    t += dt;
    if (Math.abs(dt) < 1e-13) break;
  }
  return [Math.atan(t) / DEG, (lon0 + Math.atan2(Math.sinh(etap), Math.cos(xip))) / DEG];
}

// ---------- small planar helpers (ENU metres) ----------
export function polygonAreaXY(p) {
  let a = 0;
  for (let i = 0, j = p.length - 1; i < p.length; j = i++) a += (p[j][0] + p[i][0]) * (p[j][1] - p[i][1]);
  return Math.abs(a / 2);
}
export function polygonSignedAreaXY(p) {
  let a = 0;
  for (let i = 0, j = p.length - 1; i < p.length; j = i++) a += (p[j][0] * p[i][1] - p[i][0] * p[j][1]);
  return a / 2;
}
export function pointInPolygonXY(poly, x, y) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
/** Inside test for a polygon (even–odd, so either winding works), with a bounding-box shortcut. */
export function insideFn(poly) {
  const n = poly.length, xs = new Float64Array(n), ys = new Float64Array(n);
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  poly.forEach(([x, y], i) => { xs[i] = x; ys[i] = y; x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); });
  return (x, y) => {
    if (x < x0 || x > x1 || y < y0 || y > y1) return false;
    let inside = false;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      if ((ys[i] > y) !== (ys[j] > y) && x < ((xs[j] - xs[i]) * (y - ys[i])) / (ys[j] - ys[i]) + xs[i]) inside = !inside;
    }
    return inside;
  };
}
/** Sutherland–Hodgman: clip polygon subj by convex polygon clip (both CCW or both CW is fine). */
export function clipConvex(subj, clip) {
  if (polygonSignedAreaXY(clip) < 0) clip = clip.slice().reverse();
  let out = subj;
  for (let i = 0; i < clip.length && out.length; i++) {
    const a = clip[i], b = clip[(i + 1) % clip.length];
    const inp = out; out = [];
    const side = (p) => (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    for (let k = 0; k < inp.length; k++) {
      const p = inp[k], q = inp[(k + 1) % inp.length];
      const sp = side(p), sq = side(q);
      if (sp >= 0) out.push(p);
      if ((sp >= 0) !== (sq >= 0)) {
        const t = sp / (sp - sq);
        out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
      }
    }
  }
  return out;
}
export function convexHull(pts) {
  const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], hi = [];
  for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (let i = p.length - 1; i >= 0; i--) { const q = p[i]; while (hi.length >= 2 && cross(hi[hi.length - 2], hi[hi.length - 1], q) <= 0) hi.pop(); hi.push(q); }
  lo.pop(); hi.pop();
  return lo.concat(hi);
}
export function haversine(lat1, lon1, lat2, lon2) {
  const R = 6371008.8, dl = (lat2 - lat1) * DEG, dn = (lon2 - lon1) * DEG;
  const a = Math.sin(dl / 2) ** 2 + Math.cos(lat1 * DEG) * Math.cos(lat2 * DEG) * Math.sin(dn / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
}
