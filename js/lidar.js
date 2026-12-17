// Lidar ground heights from public online services. Several governments publish their airborne lidar
// as bare-earth height maps (DTMs) that a web page may fetch directly (the servers allow it, CORS):
// Queensland (1 m / 0.5 m), all of Australia (Geoscience Australia, 5 m), the USA (USGS 3DEP, 1 m where
// flown), the Netherlands (AHN, 0.5 m) and England (Environment Agency, 1 m). lidarGround() picks the
// ones that cover a box, reads the first that has data there as a GeoTIFF, fills small holes (AHN has
// none under buildings) and uses the online elevation tiles for any part the lidar does not cover.
// Heights are above sea level (each country's own datum); the app only uses differences.
import { openGeoTiff } from './geotiff.js';
import { projectionFor } from './proj.js';
import { terrariumDem } from './mission/terrain.js';

const arcgis = (base) => (b, w, h) => `${base}/exportImage?bbox=${b[0][1]},${b[0][0]},${b[1][1]},${b[1][0]}&bboxSR=4326&imageSR=4326&size=${w},${h}&format=tiff&pixelType=F32&noDataInterpretation=esriNoDataMatchAny&interpolation=RSP_BilinearInterpolation&f=image`;

/** The services, most detailed first within a region. boxes: [south, west, north, east] each. */
export const LIDAR_SOURCES = [
  {
    id: 'qld', datum: 'AHD', name: 'Queensland Government lidar', short: 'Queensland lidar', res: 1, maxW: 4096, maxH: 2048, nodata: -9999,
    boxes: [[-29.3, 137.9, -9, 154]],
    url: arcgis('https://spatial-img.information.qld.gov.au/arcgis/rest/services/Elevation/DEM_TimeSeries_AllUsers/ImageServer'),
  },
  {
    // no heights under buildings: holes are filled from the ground around them
    id: 'nl', datum: 'NAP', name: 'AHN (Netherlands) lidar', short: 'AHN lidar', res: 0.5, maxW: 4000, maxH: 4000, fillReach: 80,
    boxes: [[50.7, 3.2, 53.7, 7.3]],
    url: (b, w, h) => `https://service.pdok.nl/rws/ahn/wcs/v1_0?service=WCS&request=GetCoverage&version=2.0.1&coverageId=dtm_05m&format=image/tiff&subsettingCrs=http://www.opengis.net/def/crs/EPSG/0/4326&outputCrs=http://www.opengis.net/def/crs/EPSG/0/4326&subset=x(${b[0][1]},${b[1][1]})&subset=y(${b[0][0]},${b[1][0]})&scaleSize=x(${w}),y(${h})`,
  },
  {
    // British National Grid, at the file's own 1 m (the request has no size): only for boxes up to 2.5 km
    id: 'ea', datum: 'ODN', name: 'Environment Agency (England) lidar', short: 'England lidar', res: 1, maxW: 2500, maxH: 2500, fixed: true,
    boxes: [[49.8, -6.5, 55.9, 1.9]],
    url: (b) => {
      const P = projectionFor(27700), c = [P.fwd(b[0][0], b[0][1]), P.fwd(b[0][0], b[1][1]), P.fwd(b[1][0], b[0][1]), P.fwd(b[1][0], b[1][1])];
      const E0 = Math.floor(Math.min(...c.map((p) => p[0]))), E1 = Math.ceil(Math.max(...c.map((p) => p[0])));
      const N0 = Math.floor(Math.min(...c.map((p) => p[1]))), N1 = Math.ceil(Math.max(...c.map((p) => p[1])));
      return `https://environment.data.gov.uk/spatialdata/lidar-composite-digital-terrain-model-dtm-1m/wcs?service=WCS&version=2.0.1&request=GetCoverage&CoverageId=13787b9a-26a4-4775-8523-806d13af58fc__Lidar_Composite_Elevation_DTM_1m&format=image/tiff&subset=E(${E0},${E1})&subset=N(${N0},${N1})`;
    },
  },
  {
    id: 'us', datum: 'NAVD88', name: 'USGS 3DEP (1 m lidar where flown, 10 m elsewhere)', short: 'USGS 3DEP', res: 1, maxW: 4000, maxH: 4000,
    boxes: [[24, -125, 50, -66], [51, -180, 72, -129], [18, -161, 23, -154], [17.5, -67.5, 18.6, -65]],
    url: arcgis('https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer'),
  },
  {
    // the national 5 m lidar mosaic; where it has none it returns 0
    id: 'ga', datum: 'AHD', name: 'Geoscience Australia 5 m lidar', short: 'GA 5 m lidar', res: 5, maxW: 4000, maxH: 4000, zeroIsNone: true,
    boxes: [[-44, 112, -9, 154]],
    url: (b, w, h) => `https://services.ga.gov.au/gis/services/DEM_LiDAR_5m_2025/MapServer/WCSServer?service=WCS&request=GetCoverage&version=1.0.0&coverage=1&crs=EPSG:4283&bbox=${b[0][1]},${b[0][0]},${b[1][1]},${b[1][0]}&width=${w}&height=${h}&format=GeoTIFF`,
  },
];

const M = 111320;
const spanM = (b) => { const k = Math.cos((((b[0][0] + b[1][0]) / 2) * Math.PI) / 180); return [(b[1][1] - b[0][1]) * M * k, (b[1][0] - b[0][0]) * M]; };

/** The services whose region includes the centre of bbox [[s, w], [n, e]], in order. */
export function lidarSourcesFor(bbox) {
  const la = (bbox[0][0] + bbox[1][0]) / 2, lo = (bbox[0][1] + bbox[1][1]) / 2;
  return LIDAR_SOURCES.filter((p) => p.boxes.some(([s, w, n, e]) => la >= s && la <= n && lo >= w && lo <= e));
}

/** The image size to ask for: the service's own detail, within its limits and maxPixels. */
export function requestSize(p, bbox, maxPixels = 4e6) {
  const [wm, hm] = spanM(bbox);
  let res = p.res;
  res = Math.max(res, wm / p.maxW, hm / p.maxH, Math.sqrt((wm * hm) / maxPixels));
  return { w: Math.max(8, Math.ceil(wm / res)), h: Math.max(8, Math.ceil(hm / res)), res };
}

/**
 * A height grid z (w × h, NaN = none) with its holes filled: a hole is filled from the data around it
 * (an average of ever coarser levels) when data lies within `reach` pixels, and left NaN otherwise.
 * Returns the fraction of the grid that had data.
 */
export function fillHoles(z, w, h, reach) {
  let have = 0;
  for (let k = 0; k < z.length; k++) if (Number.isFinite(z[k])) have++;
  if (!have || have === z.length) return have / z.length;
  // near: a pixel with data within `reach` (a box, by a summed-area table)
  const S = new Int32Array((w + 1) * (h + 1));
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) S[(j + 1) * (w + 1) + i + 1] = (Number.isFinite(z[j * w + i]) ? 1 : 0) + S[j * (w + 1) + i + 1] + S[(j + 1) * (w + 1) + i] - S[j * (w + 1) + i];
  const near = (i, j) => {
    const a = Math.max(0, i - reach), b = Math.max(0, j - reach), c = Math.min(w, i + reach + 1), d = Math.min(h, j + reach + 1);
    return S[d * (w + 1) + c] - S[b * (w + 1) + c] - S[d * (w + 1) + a] + S[b * (w + 1) + a] > 0;
  };
  // pull: halve until little is missing; push: fill each level's holes from the next coarser one
  const levels = [{ z, w, h }];
  while (levels.length < 16) {
    const L = levels[levels.length - 1];
    if (L.w <= 1 && L.h <= 1) break;
    const W2 = Math.ceil(L.w / 2), H2 = Math.ceil(L.h / 2), z2 = new Float32Array(W2 * H2);
    let miss = 0;
    for (let j = 0; j < H2; j++) for (let i = 0; i < W2; i++) {
      let s = 0, n = 0;
      for (let dj = 0; dj < 2; dj++) for (let di = 0; di < 2; di++) {
        const x = 2 * i + di, y = 2 * j + dj;
        if (x < L.w && y < L.h) { const v = L.z[y * L.w + x]; if (Number.isFinite(v)) { s += v; n++; } }
      }
      z2[j * W2 + i] = n ? s / n : NaN;
      if (!n) miss++;
    }
    levels.push({ z: z2, w: W2, h: H2 });
    if (!miss) break;
  }
  for (let l = levels.length - 2; l >= 0; l--) {
    const L = levels[l], C = levels[l + 1];
    for (let j = 0; j < L.h; j++) for (let i = 0; i < L.w; i++) {
      const k = j * L.w + i;
      if (Number.isFinite(L.z[k])) continue;
      if (l === 0 && !near(i, j)) continue;
      // bilinear from the coarser level (its pixel centres at 2i + 0.5)
      const fx = Math.max(0, Math.min(C.w - 1, (i - 0.5) / 2)), fy = Math.max(0, Math.min(C.h - 1, (j - 0.5) / 2));
      const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(C.w - 1, x0 + 1), y1 = Math.min(C.h - 1, y0 + 1), u = fx - x0, v = fy - y0;
      let s = 0, n = 0;
      for (const [x, y, wt] of [[x0, y0, (1 - u) * (1 - v)], [x1, y0, u * (1 - v)], [x0, y1, (1 - u) * v], [x1, y1, u * v]]) {
        const c = C.z[y * C.w + x];
        if (Number.isFinite(c) && wt > 0) { s += c * wt; n += wt; }
      }
      if (n > 0) L.z[k] = s / n;
    }
  }
  return have / z.length;
}

function withTimeout(ms) {
  const ac = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const t = ac ? setTimeout(() => ac.abort(), ms) : null;
  return { signal: ac?.signal, done: () => clearTimeout(t) };
}

/**
 * One service's heights over bbox. fetchFn defaults to fetch. Returns { at(lat, lon) → m | null,
 * source, resolution, bare: true, lidar: id, coverage (0–1: the part of the box with lidar) }.
 */
export async function lidarFrom(p, bbox, { fetchFn = globalThis.fetch, maxPixels = 4e6, timeout = 90000 } = {}) {
  const [wm, hm] = spanM(bbox);
  if (p.fixed && (wm > p.maxW * p.res || hm > p.maxH * p.res)) throw new Error('area too big for this service');
  const { w, h, res } = requestSize(p, bbox, maxPixels);
  const T = withTimeout(timeout);
  let buf;
  try {
    let r = await fetchFn(p.url(bbox, w, h), { mode: 'cors', signal: T.signal });
    // these servers sometimes time out behind their gateway: try again, twice
    for (let k = 0; k < 2 && [502, 503, 504].includes(r.status); k++) r = await fetchFn(p.url(bbox, w, h), { mode: 'cors', signal: T.signal });
    if (r.status === 429) throw new Error('the service is busy (too many requests); try again later');
    if (!r.ok) throw new Error(`the service answered ${r.status}`);
    buf = await r.arrayBuffer();
  } catch (e) {
    throw new Error(e.name === 'AbortError' ? 'timed out' : e.message);
  } finally { T.done(); }
  const head = new Uint8Array(buf, 0, Math.min(4, buf.byteLength));
  if (!((head[0] === 0x49 && head[1] === 0x49) || (head[0] === 0x4d && head[1] === 0x4d))) throw new Error('the service did not send a height map');
  const gt = await openGeoTiff(buf);
  const R = await gt.raster({ maxSide: Math.max(gt.width, gt.height) });
  const z = R.z, W = R.w, H = R.h, kx = R.kx, ky = R.ky;
  for (let k = 0; k < z.length; k++) {
    const v = z[k];
    if ((p.nodata != null && Math.abs(v - p.nodata) < 1e-3) || (p.zeroIsNone && v === 0)) z[k] = NaN;
  }
  // the part of the box asked for with heights (the file can be a little bigger)
  const covered = () => {
    let inBox = 0, withData = 0;
    for (let a = 0; a < 24; a++) for (let b = 0; b < 24; b++) {
      const [fi, fj] = gt.toPixel(bbox[0][0] + ((bbox[1][0] - bbox[0][0]) * (a + 0.5)) / 24, bbox[0][1] + ((bbox[1][1] - bbox[0][1]) * (b + 0.5)) / 24);
      const i = Math.floor(fi / kx), j = Math.floor(fj / ky);
      if (i < 0 || j < 0 || i >= W || j >= H) continue;
      inBox++;
      if (Number.isFinite(z[j * W + i])) withData++;
    }
    return inBox ? withData / inBox : 0;
  };
  const measured = covered();
  const pix = (p.fixed ? p.res : res) * kx;
  // holes up to about 40 m across (under buildings, water) are filled from around them
  fillHoles(z, W, H, Math.max(2, Math.ceil((p.fillReach || 20) / pix)));
  const coverage = measured > 0 ? covered() : 0;
  return {
    source: `${p.name}, ${pix < 1.5 ? `${Math.round(pix * 10) / 10}` : Math.round(pix)} m`,
    bare: true, lidar: p.id, short: p.short, datum: p.datum, coverage, measured, resolution: pix,
    at(lat, lon) {
      const [fi, fj] = gt.toPixel(lat, lon);
      const x = fi / kx - 0.5, y = fj / ky - 0.5;
      if (!(x >= -0.5 && y >= -0.5 && x <= W - 0.5 && y <= H - 0.5)) return null;
      const x0 = Math.max(0, Math.min(W - 2, Math.floor(x))), y0 = Math.max(0, Math.min(H - 2, Math.floor(y)));
      const u = Math.min(1, Math.max(0, x - x0)), v = Math.min(1, Math.max(0, y - y0));
      let s = 0, n = 0;
      for (const [i, j, wt] of [[x0, y0, (1 - u) * (1 - v)], [x0 + 1, y0, u * (1 - v)], [x0, y0 + 1, (1 - u) * v], [x0 + 1, y0 + 1, u * v]]) {
        const c = z[Math.min(H - 1, j) * W + Math.min(W - 1, i)];
        if (Number.isFinite(c) && wt > 0) { s += c * wt; n += wt; }
      }
      return n > 0.25 ? s / n : null;
    },
  };
}

/**
 * Ground heights over bbox from online lidar where a service has it, the rest (or all, where none
 * does) from the online elevation tiles, lined up with the lidar where both have heights.
 * Returns the planner's height source: { at, source, resolution, bare, lidar (service id or null),
 * coverage, tried: [why other services were not used] }. fallback: null for lidar only (an error where
 * there is none).
 */
export async function lidarGround(bbox, { fetchFn, maxPixels, fallback = () => terrariumDem(bbox), onStatus = () => {} } = {}) {
  const tried = [];
  let lid = null;
  for (const p of lidarSourcesFor(bbox)) {
    onStatus(`Asking ${p.short}…`);
    try {
      const d = await lidarFrom(p, bbox, { fetchFn, maxPixels });
      if (d.coverage >= 0.02) { lid = d; break; }
      tried.push(`${p.short}: none here`);
    } catch (e) { tried.push(`${p.short}: ${e.message}`); }
  }
  const why = tried.length ? ` (${tried.join('; ')})` : '';
  if (lid && (lid.coverage >= 0.995 || !fallback)) return { ...lid, tried };
  // (fallback: null for lidar only)
  if (!fallback) throw new Error(`no online lidar for this place${why}`);
  let fb = null;
  try { fb = await fallback(); } catch (e) { if (!lid) throw e; }
  if (!lid) return { ...fb, lidar: null, coverage: 0, tried, source: `${fb.source}; no online lidar for this place${why}` };
  if (!fb) return { ...lid, tried };
  // line the tiles up with the lidar where both have heights (their datums and detail differ)
  const d = [];
  for (let a = 0; a < 20; a++) for (let b = 0; b < 20; b++) {
    const la = bbox[0][0] + ((bbox[1][0] - bbox[0][0]) * (a + 0.5)) / 20, lo = bbox[0][1] + ((bbox[1][1] - bbox[0][1]) * (b + 0.5)) / 20;
    const x = lid.at(la, lo), y = x == null ? null : fb.at(la, lo);
    if (y != null) d.push(x - y);
  }
  d.sort((p, q) => p - q);
  const off = d.length ? d[d.length >> 1] : 0;
  return {
    ...lid, tried,
    source: `${lid.source} over about ${Math.round(lid.coverage * 100)}% of the area, the rest from ${fb.source}`,
    at: (la, lo) => { const v = lid.at(la, lo); if (v != null) return v; const g = fb.at(la, lo); return g == null ? null : g + off; },
  };
}
