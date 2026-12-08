// Map projections for reading elevation files: WGS84 lat/lon to the coordinates of a few common
// projected systems (UTM and other Transverse Mercator grids, British National Grid, Web Mercator).
import { geodeticToEcef, lonToMx, latToMy, DEG } from './geo.js';

const WGS84 = { a: 6378137, f: 1 / 298.257223563 };
const GRS80 = { a: 6378137, f: 1 / 298.257222101 };
const AIRY = { a: 6377563.396, f: 1 / 299.3249646 };

/** Transverse Mercator (Krüger series, sub-millimetre within a zone) on any ellipsoid. */
export function transverseMercator({ a, f }, { lat0 = 0, lon0, k0, FE, FN }) {
  const n = f / (2 - f), e = Math.sqrt(f * (2 - f));
  const Ahat = (a / (1 + n)) * (1 + (n * n) / 4 + n ** 4 / 64 + n ** 6 / 256);
  const al = [0, n / 2 - (2 * n * n) / 3 + (5 * n ** 3) / 16 + (41 * n ** 4) / 180 - (127 * n ** 5) / 288 + (7891 * n ** 6) / 37800,
    (13 * n * n) / 48 - (3 * n ** 3) / 5 + (557 * n ** 4) / 1440 + (281 * n ** 5) / 630 - (1983433 * n ** 6) / 1935360,
    (61 * n ** 3) / 240 - (103 * n ** 4) / 140 + (15061 * n ** 5) / 26880 + (167603 * n ** 6) / 181440,
    (49561 * n ** 4) / 161280 - (179 * n ** 5) / 168 + (6601661 * n ** 6) / 7257600,
    (34729 * n ** 5) / 80640 - (3418889 * n ** 6) / 1995840, (212378941 * n ** 6) / 319334400];
  const raw = (lat, dlon) => {
    const phi = lat * DEG, lam = dlon * DEG;
    const t = Math.sinh(Math.atanh(Math.sin(phi)) - e * Math.atanh(e * Math.sin(phi)));
    const xip = Math.atan2(t, Math.cos(lam)), etap = Math.atanh(Math.sin(lam) / Math.sqrt(1 + t * t));
    let xi = xip, eta = etap;
    for (let j = 1; j <= 6; j++) {
      xi += al[j] * Math.sin(2 * j * xip) * Math.cosh(2 * j * etap);
      eta += al[j] * Math.cos(2 * j * xip) * Math.sinh(2 * j * etap);
    }
    return [k0 * Ahat * eta, k0 * Ahat * xi];
  };
  const y0 = raw(lat0, 0)[1];
  return (lat, lon) => { const [x, y] = raw(lat, lon - lon0); return [FE + x, FN + y - y0]; };
}

/** WGS84 → OSGB36 (7-parameter Helmert, about 5 m; ample for elevation lookups). */
function wgs84ToOsgb36(lat, lon) {
  const [x, y, z] = geodeticToEcef(lat, lon, 0);
  const s = -20.4894e-6, rx = (-0.1502 / 3600) * DEG, ry = (-0.247 / 3600) * DEG, rz = (-0.8421 / 3600) * DEG;
  const X = -446.448 + (1 + s) * x - rz * y + ry * z;
  const Y = 125.157 + rz * x + (1 + s) * y - rx * z;
  const Z = -542.06 - ry * x + rx * y + (1 + s) * z;
  // ECEF → geodetic on Airy 1830 (iterative)
  const { a, f } = AIRY, e2 = f * (2 - f), p = Math.hypot(X, Y);
  let phi = Math.atan2(Z, p * (1 - e2));
  for (let i = 0; i < 6; i++) { const N = a / Math.sqrt(1 - e2 * Math.sin(phi) ** 2); phi = Math.atan2(Z + e2 * N * Math.sin(phi), p); }
  return [phi / DEG, Math.atan2(Y, X) / DEG];
}

const utm = (zone, south, ell = WGS84) => transverseMercator(ell, { lon0: zone * 6 - 183, k0: 0.9996, FE: 500000, FN: south ? 10000000 : 0 });

/**
 * A function (lat, lon) → [x, y] in the given EPSG system, or null when the system isn't supported.
 * Geographic systems return [lon, lat].
 */
export function projectionFor(epsg) {
  epsg = +epsg;
  if ([4326, 4258, 4269, 4283, 7844, 4167, 4617, 6318].includes(epsg)) return { geographic: true, fwd: (lat, lon) => [lon, lat], name: `EPSG:${epsg} (latitude/longitude)` };
  if ([3857, 900913, 3785, 102100, 102113].includes(epsg)) return { fwd: (lat, lon) => [lonToMx(lon), latToMy(lat)], name: 'Web Mercator (EPSG:3857)' };
  const range = (lo, hi) => epsg >= lo && epsg <= hi;
  let fwd = null, name = '';
  if (range(32601, 32660)) { fwd = utm(epsg - 32600, false); name = `WGS 84 / UTM ${epsg - 32600}N`; }
  else if (range(32701, 32760)) { fwd = utm(epsg - 32700, true); name = `WGS 84 / UTM ${epsg - 32700}S`; }
  else if (range(25828, 25838)) { fwd = utm(epsg - 25800, false, GRS80); name = `ETRS89 / UTM ${epsg - 25800}N`; }
  else if (range(26901, 26923)) { fwd = utm(epsg - 26900, false, GRS80); name = `NAD83 / UTM ${epsg - 26900}N`; }
  else if (range(6330, 6348)) { fwd = utm(epsg - 6329, false, GRS80); name = `NAD83(2011) / UTM ${epsg - 6329}N`; }
  else if (range(28348, 28358)) { fwd = utm(epsg - 28300, true, GRS80); name = `GDA94 / MGA ${epsg - 28300}`; }
  else if (range(7846, 7859)) { fwd = utm(epsg - 7800, true, GRS80); name = `GDA2020 / MGA ${epsg - 7800}`; }
  else if (epsg === 2193) { fwd = transverseMercator(GRS80, { lon0: 173, k0: 0.9996, FE: 1600000, FN: 10000000 }); name = 'NZGD2000 / NZTM'; }
  else if (epsg === 2157) { fwd = transverseMercator(GRS80, { lat0: 53.5, lon0: -8, k0: 0.99982, FE: 600000, FN: 750000 }); name = 'Irish Transverse Mercator'; }
  else if (epsg === 3006) { fwd = transverseMercator(GRS80, { lon0: 15, k0: 0.9996, FE: 500000, FN: 0 }); name = 'SWEREF99 TM'; }
  else if (epsg === 27700) {
    const tm = transverseMercator(AIRY, { lat0: 49, lon0: -2, k0: 0.9996012717, FE: 400000, FN: -100000 });
    fwd = (lat, lon) => tm(...wgs84ToOsgb36(lat, lon));
    name = 'British National Grid (EPSG:27700)';
  }
  return fwd ? { fwd, name } : null;
}

export const _test = { AIRY, transverseMercator };
