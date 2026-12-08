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
export async function encodeTile(rgba, format = 'image/png', quality = 0.92, w = 256, h = 256) {
  const c = new OffscreenCanvas(w, h);
  c.getContext('2d').putImageData(new ImageData(rgba, w, h), 0, 0);
  return c.convertToBlob({ type: format, quality });
}

export async function decodeTile(blob, w = 256, h = 256) {
  const bmp = await createImageBitmap(blob, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
  const c = new OffscreenCanvas(w, h);
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  return ctx.getImageData(0, 0, w, h).data;
}

/** Tile pyramid held in memory (Blobs are disk-backed by the browser when large). */
export class TileStore {
  constructor() { this.tiles = new Map(); this.bytes = 0; this.listeners = new Set(); this.minZ = Infinity; this.maxZ = -Infinity; }
  key(z, x, y) { return z + '/' + x + '/' + y; }
  get(z, x, y) { return this.tiles.get(this.key(z, x, y)) || null; }
  has(z, x, y) { return this.tiles.has(this.key(z, x, y)); }
  set(z, x, y, blob) {
    const k = this.key(z, x, y), old = this.tiles.get(k);
    if (old) this.bytes -= old.size;
    if (!blob) { this.tiles.delete(k); return; }
    this.tiles.set(k, blob); this.bytes += blob.size;
    this.minZ = Math.min(this.minZ, z); this.maxZ = Math.max(this.maxZ, z);
    for (const f of this.listeners) f(z, x, y);
  }
  clear() { this.tiles.clear(); this.bytes = 0; this.minZ = Infinity; this.maxZ = -Infinity; for (const f of this.listeners) f(null); }
  keysAt(z) {
    const out = [];
    const p = z + '/';
    for (const k of this.tiles.keys()) if (k.startsWith(p)) { const [, x, y] = k.split('/').map(Number); out.push([x, y]); }
    return out;
  }
  get count() { return this.tiles.size; }
}

/**
 * Leaflet GridLayer over a TileStore. Tiles are drawn 0.5 px oversize to hide the hairline gaps
 * browsers leave between scaled tiles; beyond the native zoom Leaflet magnifies the last level.
 */
export function storeLayer(L, store, opts = {}) {
  const Layer = L.GridLayer.extend({
    createTile(coords, done) {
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
    _initTile(tile) {
      L.GridLayer.prototype._initTile.call(this, tile);
      const s = this.getTileSize();
      tile.style.width = s.x + 0.5 + 'px';
      tile.style.height = s.y + 0.5 + 'px';
    },
  });
  const layer = new Layer({ tileSize: 256, keepBuffer: 4, updateWhenZooming: false, ...opts });
  // refresh individual tiles as they arrive
  let pending = new Set(), timer = null;
  store.listeners.add((z, x, y) => {
    if (z == null) { layer.redraw(); return; }
    pending.add(z + '/' + x + '/' + y);
    if (!timer) timer = setTimeout(() => {
      timer = null;
      const keys = pending; pending = new Set();
      if (!layer._map) return;
      for (const t of Object.values(layer._tiles || {})) {
        const c = t.coords;
        if (keys.has(c.z + '/' + c.x + '/' + c.y)) {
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
