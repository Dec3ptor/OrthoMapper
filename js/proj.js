// Map projections for reading elevation files: WGS84 lat/lon to the coordinates of a few common
// projected systems (UTM and other Transverse Mercator grids, British National Grid, Web Mercator).
import { geodeticToEcef, lonToMx, latToMy, mxToLon, myToLat, DEG } from './geo.js';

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

// geographic systems the grids are based on: name, datum, EPSG codes, ellipsoid (and a shift to WGS 84)
const GEOG = {
  wgs84: { name: 'WGS 84', datum: 'WGS_1984', datumCode: 6326, code: 4326, ell: WGS84, sph: ['WGS 84', 7030] },
  etrs89: { name: 'ETRS89', datum: 'European_Terrestrial_Reference_System_1989', datumCode: 6258, code: 4258, ell: GRS80 },
  nad83: { name: 'NAD83', datum: 'North_American_Datum_1983', datumCode: 6269, code: 4269, ell: GRS80 },
  nad83_2011: { name: 'NAD83(2011)', datum: 'NAD83_National_Spatial_Reference_System_2011', datumCode: 1116, code: 6318, ell: GRS80 },
  gda94: { name: 'GDA94', datum: 'Geocentric_Datum_of_Australia_1994', datumCode: 6283, code: 4283, ell: GRS80 },
  gda2020: { name: 'GDA2020', datum: 'Geocentric_Datum_of_Australia_2020', datumCode: 1168, code: 7844, ell: GRS80 },
  nzgd2000: { name: 'NZGD2000', datum: 'New_Zealand_Geodetic_Datum_2000', datumCode: 6167, code: 4167, ell: GRS80 },
  irenet95: { name: 'IRENET95', datum: 'IRENET95', datumCode: 6173, code: 4173, ell: GRS80 },
  sweref99: { name: 'SWEREF99', datum: 'SWEREF99', datumCode: 6619, code: 4619, ell: GRS80 },
  osgb36: { name: 'OSGB 1936', datum: 'OSGB_1936', datumCode: 6277, code: 4277, ell: AIRY, sph: ['Airy 1830', 7001], towgs84: [446.448, -125.157, 542.06, 0.15, 0.247, 0.842, -20.489] },
};
const GRS80_SPH = ['GRS 1980', 7019];

/** The projected (Transverse Mercator) systems the app knows: name, geographic base and parameters. */
function tmSystem(epsg) {
  const range = (lo, hi) => epsg >= lo && epsg <= hi;
  const utm = (geog, zone, south, prefix = GEOG[geog].name) => ({ name: `${prefix} / UTM zone ${zone}${south ? 'S' : 'N'}`, geog, lat0: 0, lon0: zone * 6 - 183, k0: 0.9996, FE: 500000, FN: south ? 10000000 : 0 });
  if (range(32601, 32660)) return utm('wgs84', epsg - 32600, false);
  if (range(32701, 32760)) return utm('wgs84', epsg - 32700, true);
  if (range(25828, 25838)) return utm('etrs89', epsg - 25800, false);
  if (range(26901, 26923)) return utm('nad83', epsg - 26900, false);
  if (range(6330, 6348)) return utm('nad83_2011', epsg - 6329, false);
  if (range(28348, 28358)) return { ...utm('gda94', epsg - 28300, true), name: `GDA94 / MGA zone ${epsg - 28300}` };
  if (range(7846, 7859)) return { ...utm('gda2020', epsg - 7800, true), name: `GDA2020 / MGA zone ${epsg - 7800}` };
  if (epsg === 2193) return { name: 'NZGD2000 / New Zealand Transverse Mercator 2000', geog: 'nzgd2000', lat0: 0, lon0: 173, k0: 0.9996, FE: 1600000, FN: 10000000 };
  if (epsg === 2157) return { name: 'IRENET95 / Irish Transverse Mercator', geog: 'irenet95', lat0: 53.5, lon0: -8, k0: 0.99982, FE: 600000, FN: 750000 };
  if (epsg === 3006) return { name: 'SWEREF99 TM', geog: 'sweref99', lat0: 0, lon0: 15, k0: 0.9996, FE: 500000, FN: 0 };
  if (epsg === 27700) return { name: 'OSGB 1936 / British National Grid', geog: 'osgb36', lat0: 49, lon0: -2, k0: 0.9996012717, FE: 400000, FN: -100000 };
  return null;
}

const SHORT = { 27700: 'British National Grid (EPSG:27700)', 2193: 'NZGD2000 / NZTM', 2157: 'Irish Transverse Mercator', 3006: 'SWEREF99 TM' };

/**
 * A function (lat, lon) → [x, y] in the given EPSG system, or null when the system isn't supported.
 * Geographic systems return [lon, lat]. Projected systems also carry their WKT.
 */
export function projectionFor(epsg) {
  epsg = +epsg;
  if ([4326, 4258, 4269, 4283, 7844, 4167, 4617, 6318].includes(epsg)) return { geographic: true, fwd: (lat, lon) => [lon, lat], inv: (x, y) => [y, x], name: `EPSG:${epsg} (latitude/longitude)` };
  if ([3857, 900913, 3785, 102100, 102113].includes(epsg)) return { fwd: (lat, lon) => [lonToMx(lon), latToMy(lat)], inv: (x, y) => [myToLat(y), mxToLon(x)], name: 'Web Mercator (EPSG:3857)' };
  const sys = tmSystem(epsg);
  if (!sys) return null;
  const tm = transverseMercator(GEOG[sys.geog].ell, sys);
  // the app takes ETRS89, NAD83, GDA and the like as WGS 84; British National Grid goes through OSGB36
  const fwd = sys.geog === 'osgb36' ? (lat, lon) => tm(...wgs84ToOsgb36(lat, lon)) : tm;
  const name = SHORT[epsg] || sys.name.replace(' / UTM zone ', ' / UTM ').replace('WGS 84 / UTM', 'WGS 84 / UTM');
  return { fwd, inv: inverse(fwd, sys), name, wkt: wktFor(epsg), fullName: sys.name };
}

/** (x, y) → [lat, lon] for a forward projection: Newton's method from a guess near the grid's origin. */
function inverse(fwd, sys) {
  return (x, y) => {
    let lat = sys.lat0 + (y - sys.FN) / (111320 * sys.k0);
    lat = Math.max(-89, Math.min(89, lat));
    let lon = sys.lon0 + (x - sys.FE) / (111320 * sys.k0 * Math.cos(lat * DEG));
    for (let k = 0; k < 12; k++) {
      const [fx, fy] = fwd(lat, lon), ex = x - fx, ey = y - fy;
      if (Math.abs(ex) + Math.abs(ey) < 1e-5) break;
      const h = 1e-6, [ax, ay] = fwd(lat + h, lon), [bx, by] = fwd(lat, lon + h);
      const a = (ax - fx) / h, b = (bx - fx) / h, c = (ay - fy) / h, d = (by - fy) / h, det = a * d - b * c;
      if (!det) break;
      lat += (d * ex - b * ey) / det; lon += (a * ey - c * ex) / det;
    }
    return [lat, lon];
  };
}

const auth = (code) => `AUTHORITY["EPSG","${code}"]`;
function geogcsWkt(key, shift = true) {
  const g = GEOG[key], [sname, scode] = g.sph || GRS80_SPH;
  const tow = g.towgs84 && shift ? `,TOWGS84[${g.towgs84.join(',')}]` : '';
  return `GEOGCS["${g.name}",DATUM["${g.datum}",SPHEROID["${sname}",${g.ell.a},${+(1 / g.ell.f).toFixed(9)},${auth(scode)}]${tow},${auth(g.datumCode)}],PRIMEM["Greenwich",0,${auth(8901)}],UNIT["degree",0.0174532925199433,${auth(9122)}],${auth(g.code)}]`;
}

/**
 * OGC WKT (version 1) of a supported EPSG system, as GeoPackage and GeoTIFF readers expect. shift: false
 * leaves out the datum shift to WGS 84, so that QGIS recognises the EPSG system itself (and uses its own,
 * better shift, such as OSTN15 for British National Grid).
 */
export function wktFor(epsg, { shift = true } = {}) {
  epsg = +epsg;
  if (epsg === 4326) return geogcsWkt('wgs84');
  if (epsg === 3857) return `PROJCS["WGS 84 / Pseudo-Mercator",${geogcsWkt('wgs84')},PROJECTION["Mercator_1SP"],PARAMETER["central_meridian",0],PARAMETER["scale_factor",1],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1,${auth(9001)}],AXIS["Easting",EAST],AXIS["Northing",NORTH],EXTENSION["PROJ4","+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=m +nadgrids=@null +wktext +no_defs"],${auth(3857)}]`;
  const s = tmSystem(epsg);
  if (!s) return null;
  return `PROJCS["${s.name}",${geogcsWkt(s.geog, shift)},PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",${s.lat0}],PARAMETER["central_meridian",${s.lon0}],PARAMETER["scale_factor",${s.k0}],PARAMETER["false_easting",${s.FE}],PARAMETER["false_northing",${s.FN}],UNIT["metre",1,${auth(9001)}],AXIS["Easting",EAST],AXIS["Northing",NORTH],${auth(epsg)}]`;
}

export const _test = { AIRY, transverseMercator };
