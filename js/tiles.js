// Map tiles: alpha-weighted 2× downsampling, encode/decode, an in-memory tile store and the
// Leaflet layer that shows it.

/** 2×2 average, weighted by alpha so transparent borders don't darken the edge. */
export function downsampleRGBA(src, w, h) {
  const W = Math.ceil(w / 2), H = Math.ceil(h / 2);
  const out = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let r = 0, g = 0, b = 0, a = 0;
    for (let dy = 0; dy < 2; dy++) {
      const sy = 2 * y + dy;
      if (sy >= h) continue;
      for (let dx = 0; dx < 2; dx++) {
        const sx = 2 * x + dx;
        if (sx >= w) continue;
        const i = (sy * w + sx) * 4, al = src[i + 3];
        r += src[i] * al; g += src[i + 1] * al; b += src[i + 2] * al; a += al;
      }
    }
    const o = (y * W + x) * 4;
    if (a > 0) { out[o] = r / a + 0.5; out[o + 1] = g / a + 0.5; out[o + 2] = b / a + 0.5; out[o + 3] = a / 4 + 0.5; }
  }
  return { data: out, w: W, h: H };
}

/** Encode RGBA 256×256 to an image blob (png = lossless; webp/jpeg take quality 0..1). */
/**
 * Give a canvas's pixels back now. Safari caps the memory of all canvases together, and a canvas
 * no longer used keeps its pixels until garbage collection gets to it.
 */
export function freeCanvas(c) { c.width = 0; c.height = 0; }

export async function encodeTile(rgba, format = 'image/png', quality = 0.92, w = 256, h = 256) {
  const c = new OffscreenCanvas(w, h);
  c.getContext('2d').putImageData(new ImageData(rgba, w, h), 0, 0);
  try { return await c.convertToBlob({ type: format, quality }); } finally { freeCanvas(c); }
}

export async function decodeTile(blob, w = 256, h = 256) {
  const bmp = await createImageBitmap(blob, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
  const c = new OffscreenCanvas(w, h);
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  const d = ctx.getImageData(0, 0, w, h).data;
  freeCanvas(c);
  return d;
}

/** Tile pyramid: blobs, or files on the device's storage (see keepTile in worker.js). */
export class TileStore {
  constructor() { this.tiles = new Map(); this.bytes = 0; this.listeners = new Set(); this.minZ = Infinity; this.maxZ = -Infinity; }
  key(z, x, y) { return z + '/' + x + '/' + y; }
  get(z, x, y) { return this.tiles.get(this.key(z, x, y)) || null; }
  has(z, x, y) { return this.tiles.has(this.key(z, x, y)); }
  set(z, x, y, blob) {
    const k = this.key(z, x, y), old = this.tiles.get(k);
    if (old) { this.bytes -= old.size; if (old !== blob) this.release?.(old); }
    if (!blob) { this.tiles.delete(k); return; }
    this.tiles.set(k, blob); this.bytes += blob.size;
    this.minZ = Math.min(this.minZ, z); this.maxZ = Math.max(this.maxZ, z);
    for (const f of this.listeners) f(z, x, y);
  }
  clear() { if (this.release) for (const b of this.tiles.values()) this.release(b); this.tiles.clear(); this.bytes = 0; this.minZ = Infinity; this.maxZ = -Infinity; for (const f of this.listeners) f(null); }
  keysAt(z) {
    const out = [];
    const p = z + '/';
    for (const k of this.tiles.keys()) if (k.startsWith(p)) { const [, x, y] = k.split('/').map(Number); out.push([x, y]); }
    return out;
  }
  get count() { return this.tiles.size; }
}

/**
 * Leaflet GridLayer over a TileStore.
 * Up to the native zoom, stored tiles are shown as images. Beyond it, tiles are not stretched by CSS
 * (each tile would be interpolated on its own, leaving soft seams at tile edges): they are rendered
 * here from the native tile and its neighbours with bicubic (or nearest-neighbour) sampling, so the
 * picture stays continuous across tiles at any magnification.
 * (Leaflet 1.9.4 closes sub-pixel gaps between tiles with mix-blend-mode: plus-lighter; tiles keep
 * their exact size because overlapping tiles would add up into bright seams.)
 * opts: Leaflet options plus nativeZoom (highest stored zoom), pixelated (nearest-neighbour) and
 * filter (a function that recolours each tile's RGBA pixels in place, for analysis views).
 */
export function storeLayer(L, store, opts = {}) {
  const nativeZ = opts.nativeZoom ?? opts.maxNativeZoom;
  const cache = new Map(); // "z/x/y" -> Promise<Uint8ClampedArray|null> (decoded native tiles, LRU)
  const decoded = (z, x, y) => {
    const k = z + '/' + x + '/' + y;
    let p = cache.get(k);
    if (p) { cache.delete(k); cache.set(k, p); return p; }
    const blob = store.get(z, x, y);
    p = blob ? decodeTile(blob) : Promise.resolve(null);
    cache.set(k, p);
    if (cache.size > 96) cache.delete(cache.keys().next().value);
    return p;
  };
  const filter = opts.filter || null;
  const Layer = L.GridLayer.extend({
    createTile(coords, done) {
      const over = nativeZ != null && coords.z > nativeZ;
      if (over || filter) {
        const c = document.createElement('canvas');
        c.width = 256; c.height = 256;
        (over ? overzoom : native)(coords, c).then(() => done(null, c), (e) => done(e, c));
        return c;
      }
      const img = document.createElement('img');
      img.alt = '';
      img.setAttribute('role', 'presentation');
      img.decoding = 'async';
      const blob = store.get(coords.z, coords.x, coords.y);
      if (blob) {
        const url = URL.createObjectURL(blob);
        img.onload = () => { URL.revokeObjectURL(url); done(null, img); };
        img.onerror = () => { URL.revokeObjectURL(url); done(null, img); };
        img.src = url;
      } else setTimeout(() => done(null, img), 0);
      return img;
    },
  });
  /** A stored tile drawn into a canvas through the filter. */
  async function native(coords, canvas) {
    const d = await decoded(coords.z, coords.x, coords.y);
    if (!d) return;
    const out = new ImageData(new Uint8ClampedArray(d), 256, 256);
    filter(out.data);
    canvas.getContext('2d').putImageData(out, 0, 0);
  }
  async function overzoom(coords, canvas) {
    const f = 2 ** (coords.z - nativeZ);
    const S = 256 / f; // native pixels covered by this tile
    const pad = 2;
    const X0 = Math.floor(coords.x * S) - pad, Y0 = Math.floor(coords.y * S) - pad;
    const W = Math.ceil(S) + 2 * pad + 1, H = W;
    const win = new Uint8ClampedArray(W * H * 4);
    const tx0 = Math.floor(X0 / 256), tx1 = Math.floor((X0 + W - 1) / 256), ty0 = Math.floor(Y0 / 256), ty1 = Math.floor((Y0 + H - 1) / 256);
    let any = false;
    for (let ty = ty0; ty <= ty1; ty++) for (let tx = tx0; tx <= tx1; tx++) {
      const d = await decoded(nativeZ, tx, ty);
      if (!d) continue;
      any = true;
      const ox = tx * 256, oy = ty * 256;
      const xa = Math.max(X0, ox), xb = Math.min(X0 + W, ox + 256), ya = Math.max(Y0, oy), yb = Math.min(Y0 + H, oy + 256);
      for (let y = ya; y < yb; y++) win.set(d.subarray(((y - oy) * 256 + (xa - ox)) * 4, ((y - oy) * 256 + (xb - ox)) * 4), ((y - Y0) * W + (xa - X0)) * 4);
    }
    if (!any) return;
    const out = new ImageData(256, 256);
    resample(win, W, H, out.data, coords.x * S - X0, coords.y * S - Y0, 1 / f, layer.options.pixelated);
    if (filter) filter(out.data);
    canvas.getContext('2d').putImageData(out, 0, 0);
  }
  const layer = new Layer({ tileSize: 256, keepBuffer: 4, updateWhenZooming: false, ...opts, maxNativeZoom: undefined, filter: undefined });
  layer.setPixelated = (on) => { layer.options.pixelated = on; if (layer._map) layer.redraw(); };
  // refresh individual tiles as they arrive
  let pending = new Set(), timer = null;
  store.listeners.add((z, x, y) => {
    if (z == null) { cache.clear(); layer.redraw(); return; }
    cache.delete(z + '/' + x + '/' + y);
    pending.add(z + '/' + x + '/' + y);
    if (!timer) timer = setTimeout(() => {
      timer = null;
      const keys = pending; pending = new Set();
      if (!layer._map) return;
      for (const t of Object.values(layer._tiles || {})) {
        const c = t.coords;
        if (t.el.tagName === 'CANVAS' && nativeZ != null && c.z > nativeZ) {
          // magnified tile: draw again if any native tile it reads from changed
          const S = 256 / 2 ** (c.z - nativeZ), X0 = Math.floor(c.x * S) - 2, Y0 = Math.floor(c.y * S) - 2, W = Math.ceil(S) + 5;
          let hit = false;
          for (let ty = Math.floor(Y0 / 256); ty <= Math.floor((Y0 + W - 1) / 256) && !hit; ty++)
            for (let tx = Math.floor(X0 / 256); tx <= Math.floor((X0 + W - 1) / 256); tx++) if (keys.has(nativeZ + '/' + tx + '/' + ty)) { hit = true; break; }
          if (hit) overzoom(c, t.el).catch(() => {});
          continue;
        }
        if (keys.has(c.z + '/' + c.x + '/' + c.y) && t.el.tagName === 'CANVAS') { native(c, t.el).catch(() => {}); continue; }
        if (keys.has(c.z + '/' + c.x + '/' + c.y) && t.el.tagName === 'IMG') {
          const blob = store.get(c.z, c.x, c.y);
          if (!blob) continue;
          const url = URL.createObjectURL(blob);
          t.el.onload = () => URL.revokeObjectURL(url);
          t.el.src = url;
        }
      }
    }, 250);
  });
  return layer;
}

/**
 * Magnify part of an RGBA window into a 256×256 tile. (u0, v0): window position of the tile's
 * top-left corner; step: window pixels per output pixel. Bicubic (Catmull-Rom) on premultiplied
 * colour, or nearest neighbour.
 */
export function resample(win, W, H, out, u0, v0, step, nearest = false) {
  const wx = new Float64Array(4), wy = new Float64Array(4);
  const cw = (t, w) => {
    const t2 = t * t, t3 = t2 * t;
    w[0] = -0.5 * t3 + t2 - 0.5 * t; w[1] = 1.5 * t3 - 2.5 * t2 + 1; w[2] = -1.5 * t3 + 2 * t2 + 0.5 * t; w[3] = 0.5 * t3 - 0.5 * t2;
  };
  for (let j = 0; j < 256; j++) {
    const v = v0 + (j + 0.5) * step - 0.5;
    for (let i = 0; i < 256; i++) {
      const u = u0 + (i + 0.5) * step - 0.5;
      const o = (j * 256 + i) * 4;
      if (nearest) {
        const x = Math.min(W - 1, Math.max(0, Math.round(u))), y = Math.min(H - 1, Math.max(0, Math.round(v)));
        const s = (y * W + x) * 4;
        out[o] = win[s]; out[o + 1] = win[s + 1]; out[o + 2] = win[s + 2]; out[o + 3] = win[s + 3];
        continue;
      }
      const x0 = Math.floor(u), y0 = Math.floor(v);
      cw(u - x0, wx); cw(v - y0, wy);
      let r = 0, g = 0, b = 0, a = 0;
      for (let m = 0; m < 4; m++) {
        const y = Math.min(H - 1, Math.max(0, y0 - 1 + m));
        for (let n = 0; n < 4; n++) {
          const x = Math.min(W - 1, Math.max(0, x0 - 1 + n));
          const s = (y * W + x) * 4, w = wx[n] * wy[m], al = win[s + 3] * w;
          r += win[s] * al; g += win[s + 1] * al; b += win[s + 2] * al; a += al;
        }
      }
      if (a > 0.5) { out[o] = r / a; out[o + 1] = g / a; out[o + 2] = b / a; out[o + 3] = a; }
    }
  }
}
