// The map in a projected grid (UTM, British National Grid…): the stored Web Mercator tiles drawn into a
// window of the grid, block by block. Each block gets its own affine fit of the projection, which is
// exact to far below a pixel at block size, so long lines stay straight and the grid stays true.
import { lonLatToPx, mercPixelSize } from './geo.js';

/**
 * A function (i, j) → f(x, y) for pixel centres of a w × h window (x0, y1 top left, res per pixel),
 * interpolated between exact values every `step` pixels (the projections involved are smooth).
 */
export function lattice(f, { x0, y1, res, w, h }, step = 16) {
  const nx = Math.ceil(w / step) + 1, ny = Math.ceil(h / step) + 1;
  const A = new Float64Array(nx * ny), B = new Float64Array(nx * ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const v = f(x0 + (i * step + 0.5) * res, y1 - (j * step + 0.5) * res);
    A[j * nx + i] = v[0]; B[j * nx + i] = v[1];
  }
  const out = [0, 0];
  return (i, j) => {
    const fx = i / step, fy = j / step;
    const a = Math.min(nx - 2, Math.floor(fx)), b = Math.min(ny - 2, Math.floor(fy));
    const tx = fx - a, ty = fy - b, k = b * nx + a;
    out[0] = (A[k] * (1 - tx) + A[k + 1] * tx) * (1 - ty) + (A[k + nx] * (1 - tx) + A[k + nx + 1] * tx) * ty;
    out[1] = (B[k] * (1 - tx) + B[k + 1] * tx) * (1 - ty) + (B[k + nx] * (1 - tx) + B[k + nx + 1] * tx) * ty;
    return out;
  };
}

const makeCanvas = (w, h) => {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
  const c = document.createElement('canvas'); c.width = w; c.height = h; return c;
};

/**
 * Draw the photo map into a window of a grid: { x0, y1 (top left), res (units per pixel), w, h }.
 * inv(x, y) → [lat, lon]. store / z / minZ: the map's tile pyramid. Transparent where there is no map.
 * Returns the canvas (a new OffscreenCanvas unless one is given). cache: a Map of decoded tiles to share
 * between windows (close it with closeCache when done); without one the call decodes its own.
 */
export async function renderOrtho({ store, z, minZ }, inv, win, canvas = null, { block = 256, onProgress, cache: shared = null } = {}) {
  const { x0, y1, res, w, h } = win;
  const c = canvas || makeCanvas(w, h);
  const g = c.getContext('2d');
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.clearRect(0, 0, c.width, c.height);
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
  // source level: the coarsest stored zoom whose pixels are no larger than the window's
  const mid = inv(x0 + (w * res) / 2, y1 - (h * res) / 2);
  let zs = z;
  while (zs > minZ && mercPixelSize(zs - 1, mid[0]) <= res) zs--;
  const cache = shared || new Map();
  const bitmap = (tx, ty) => {
    const k = zs + '/' + tx + '/' + ty;
    if (!cache.has(k)) {
      const b = store.get(zs, tx, ty);
      cache.set(k, b ? createImageBitmap(b).catch(() => null) : Promise.resolve(null));
      if (cache.size > 600) { const [k0, p0] = cache.entries().next().value; cache.delete(k0); p0.then((bm) => bm?.close()); }
    }
    return cache.get(k);
  };
  const src = (u, v) => { const [la, lo] = inv(x0 + u * res, y1 - v * res); return lonLatToPx(lo, la, zs); };
  const rows = Math.ceil(h / block), cols = Math.ceil(w / block);
  // the stored tiles a block needs go side by side on a scratch canvas first: drawn one by one through the
  // transform, each tile's edge would be smoothed against nothing and leave faint see-through seams
  let mosaic = null;
  for (let r = 0; r < rows; r++) {
    for (let q = 0; q < cols; q++) {
      const bx = q * block, by = r * block, bw = Math.min(block, w - bx), bh = Math.min(block, h - by);
      const p00 = src(bx, by), p10 = src(bx + bw, by), p01 = src(bx, by + bh), p11 = src(bx + bw, by + bh);
      const xs = [p00[0], p10[0], p01[0], p11[0]], ys = [p00[1], p10[1], p01[1], p11[1]];
      // one source pixel of margin, for the smoothing at the block's edge
      const tx0 = Math.floor((Math.min(...xs) - 1) / 256), tx1 = Math.floor((Math.max(...xs) + 1) / 256);
      const ty0 = Math.floor((Math.min(...ys) - 1) / 256), ty1 = Math.floor((Math.max(...ys) + 1) / 256);
      const tiles = [];
      for (let ty = ty0; ty <= ty1; ty++) for (let tx = tx0; tx <= tx1; tx++) if (store.has(zs, tx, ty)) tiles.push([tx, ty, bitmap(tx, ty)]);
      if (!tiles.length) continue;
      const mw = (tx1 - tx0 + 1) * 256, mh = (ty1 - ty0 + 1) * 256;
      if (!mosaic || mosaic.width < mw || mosaic.height < mh) mosaic = makeCanvas(Math.max(mw, mosaic?.width || 0), Math.max(mh, mosaic?.height || 0));
      const mg = mosaic.getContext('2d');
      mg.clearRect(0, 0, mw, mh);
      for (const [tx, ty, pb] of tiles) { const bm = await pb; if (bm) mg.drawImage(bm, (tx - tx0) * 256, (ty - ty0) * 256); }
      // affine fit, window pixel → source pixel relative to the mosaic (small numbers keep the canvas's
      // single-precision transform exact)
      const ox = tx0 * 256, oy = ty0 * 256;
      const a = (p10[0] - p00[0]) / bw, b = (p01[0] - p00[0]) / bh, c0 = p00[0] - ox - a * bx - b * by;
      const d = (p10[1] - p00[1]) / bw, e = (p01[1] - p00[1]) / bh, f = p00[1] - oy - d * bx - e * by;
      const det = a * e - b * d, ia = e / det, ib = -b / det, id = -d / det, ie = a / det;
      g.save();
      g.beginPath(); g.rect(bx, by, bw, bh); g.clip();
      g.setTransform(ia, id, ib, ie, -(ia * c0 + ib * f), -(id * c0 + ie * f));
      g.drawImage(mosaic, 0, 0, mw, mh, 0, 0, mw, mh);
      g.restore();
    }
    onProgress?.((r + 1) / rows);
  }
  if (!shared) closeCache(cache);
  return c;
}

/** Free the decoded tiles of a shared cache. */
export function closeCache(cache) {
  for (const p of cache.values()) p.then((bm) => bm?.close());
  cache.clear();
}

/** Pixels of the grid per Mercator pixel at zoom z near latitude lat (for choosing a resolution). */
export const nativeRes = (z, lat) => mercPixelSize(z, lat);
