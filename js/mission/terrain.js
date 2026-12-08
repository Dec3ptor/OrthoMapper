// Ground heights for terrain-following missions: online elevation tiles (Mapzen/Tilezen "Terrarium"
// tiles on AWS open data, about 3–30 m resolution, bare earth) or a GeoTIFF height map of the site
// (a DSM/DTM from a survey or from this app's own export).
import { openGeoTiff } from '../geotiff.js';

const TERRARIUM = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png';
const R = 6378137;

const lonToX = (lon, z) => ((lon + 180) / 360) * 256 * 2 ** z;
const latToY = (lat, z) => { const s = Math.sin((lat * Math.PI) / 180); return (0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)) * 256 * 2 ** z; };

/** Terrarium pixel (R, G, B) to metres. */
export const terrariumHeight = (r, g, b) => r * 256 + g + b / 256 - 32768;

/** The finest zoom (≤ 15) at which a box needs at most maxTiles tiles. */
export function terrariumZoom(bbox, maxTiles = 36) {
  const [[s, w], [n, e]] = bbox;
  for (let z = 15; z > 0; z--) {
    const nx = Math.floor(lonToX(e, z) / 256) - Math.floor(lonToX(w, z) / 256) + 1;
    const ny = Math.floor(latToY(s, z) / 256) - Math.floor(latToY(n, z) / 256) + 1;
    if (nx * ny <= maxTiles) return z;
  }
  return 1;
}

/**
 * Heights from Terrarium tiles over bbox [[south, west], [north, east]].
 * decode(url) → Promise<{ width, height, data: RGBA bytes }> (the browser one uses fetch + canvas).
 * Returns { at(lat, lon) → metres | null, source, resolution (m) }.
 */
export async function terrariumDem(bbox, decode = decodePng, { maxTiles = 36, url = TERRARIUM } = {}) {
  const z = terrariumZoom(bbox, maxTiles);
  const [[s, w], [n, e]] = bbox;
  const tx0 = Math.floor(lonToX(w, z) / 256), tx1 = Math.floor(lonToX(e, z) / 256);
  const ty0 = Math.floor(latToY(n, z) / 256), ty1 = Math.floor(latToY(s, z) / 256);
  const W = (tx1 - tx0 + 1) * 256, H = (ty1 - ty0 + 1) * 256, hgt = new Float32Array(W * H).fill(NaN);
  const jobs = [];
  for (let ty = ty0; ty <= ty1; ty++) for (let tx = tx0; tx <= tx1; tx++) {
    jobs.push(decode(url.replace('{z}', z).replace('{x}', tx).replace('{y}', ty)).then((img) => {
      for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
        const o = (y * img.width + x) * 4;
        hgt[((ty - ty0) * 256 + y) * W + (tx - tx0) * 256 + x] = terrariumHeight(img.data[o], img.data[o + 1], img.data[o + 2]);
      }
    }));
  }
  await Promise.all(jobs);
  const lat0 = (s + n) / 2;
  return {
    source: `online elevation tiles (zoom ${z})`,
    bare: true,
    resolution: ((2 * Math.PI * R) / (256 * 2 ** z)) * Math.cos((lat0 * Math.PI) / 180),
    at(lat, lon) {
      // pixel centres at +0.5
      const fx = lonToX(lon, z) - tx0 * 256 - 0.5, fy = latToY(lat, z) - ty0 * 256 - 0.5;
      return bilinear(hgt, W, H, fx, fy);
    },
  };
}

/** Heights from a GeoTIFF (File/Blob/ArrayBuffer) over bbox; only the blocks the box needs are read. */
export async function geoTiffDem(source, bbox) {
  const gt = await openGeoTiff(source);
  await gt.load(bbox);
  return {
    source: `your ${gt.width} × ${gt.height} height map (${gt.crs || `EPSG:${gt.epsg}`})`,
    resolution: gt.pixelSize > 0 ? gt.pixelSize : null, // metres
    at: (lat, lon) => gt.heightAt(lat, lon),
  };
}

function bilinear(h, W, H, fx, fy) {
  if (!(fx >= -0.5 && fy >= -0.5 && fx <= W - 0.5 && fy <= H - 0.5)) return null;
  const x0 = Math.max(0, Math.min(W - 2, Math.floor(fx))), y0 = Math.max(0, Math.min(H - 2, Math.floor(fy)));
  const u = Math.min(1, Math.max(0, fx - x0)), v = Math.min(1, Math.max(0, fy - y0));
  const a = h[y0 * W + x0], b = h[y0 * W + x0 + 1], c = h[(y0 + 1) * W + x0], d = h[(y0 + 1) * W + x0 + 1];
  const val = (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v;
  return Number.isFinite(val) ? val : null;
}

async function decodePng(url) {
  const res = await fetch(url, { mode: 'cors' });
  if (!res.ok) throw new Error(`elevation tile ${res.status}`);
  const bmp = await createImageBitmap(await res.blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const cv = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(bmp.width, bmp.height) : Object.assign(document.createElement('canvas'), { width: bmp.width, height: bmp.height });
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const data = ctx.getImageData(0, 0, bmp.width, bmp.height).data;
  bmp.close?.();
  return { width: bmp.width, height: bmp.height, data };
}

/**
 * Points along a → b (local metres) where the height must change to follow the ground: the ground
 * profile sampled every `step` m, simplified (Douglas–Peucker) to within `tol` m.
 * ground(e, n) → metres | null. Returns fractions t in (0, 1) along the line.
 */
export function profileBreaks(a, b, ground, { step = 5, tol = 2 } = {}) {
  const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
  const n = Math.max(1, Math.ceil(len / step));
  const pts = [];
  for (let k = 0; k <= n; k++) {
    const t = k / n, g = ground(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
    if (g != null) pts.push([t * len, g, t]);
  }
  if (pts.length < 3) return [];
  const keep = new Uint8Array(pts.length);
  keep[0] = keep[pts.length - 1] = 1;
  const stack = [[0, pts.length - 1]];
  while (stack.length) {
    const [i, j] = stack.pop();
    let worst = -1, wd = tol;
    for (let k = i + 1; k < j; k++) {
      // vertical distance from the chord: the height error flying straight from i to j
      const t = (pts[k][0] - pts[i][0]) / (pts[j][0] - pts[i][0] || 1);
      const d = Math.abs(pts[k][1] - (pts[i][1] + (pts[j][1] - pts[i][1]) * t));
      if (d > wd) { wd = d; worst = k; }
    }
    if (worst > 0) { keep[worst] = 1; stack.push([i, worst], [worst, j]); }
  }
  const out = [];
  for (let k = 1; k < pts.length - 1; k++) if (keep[k]) out.push(pts[k][2]);
  return out;
}
