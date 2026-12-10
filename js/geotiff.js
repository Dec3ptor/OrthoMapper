// GeoTIFF reader: classic TIFF and BigTIFF, strips or tiles, uncompressed / Deflate / LZW / PackBits
// (and JPEG, in a browser), predictors 1–3, 8–64-bit integer and floating-point samples. Elevation
// files: heights from band 1, blocks read from the file only when needed, so large DEMs work
// without loading the whole file. Images (an ortho map: RGB, RGBA, grey or palette): read whole,
// from the smallest overview that is big enough, averaged down to the size asked for (raster()).
import { projectionFor } from './proj.js';

const TYPE_SIZE = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8, 17: 8, 18: 8 };

/** source: a File/Blob, an ArrayBuffer or a Uint8Array. */
export async function openGeoTiff(source) {
  const read = source instanceof ArrayBuffer || ArrayBuffer.isView(source)
    ? ((buf) => async (o, n) => buf.subarray(o, o + n))(source instanceof ArrayBuffer ? new Uint8Array(source) : new Uint8Array(source.buffer, source.byteOffset, source.byteLength))
    : async (o, n) => new Uint8Array(await source.slice(o, o + n).arrayBuffer());
  const head = await read(0, 16);
  const le = head[0] === 0x49;
  if (!((head[0] === 0x49 && head[1] === 0x49) || (head[0] === 0x4d && head[1] === 0x4d))) throw new Error('Not a TIFF file');
  const dv = (b) => new DataView(b.buffer, b.byteOffset, b.byteLength);
  const magic = dv(head).getUint16(2, le);
  const big = magic === 43;
  if (magic !== 42 && !big) throw new Error('Not a TIFF file');
  const u64 = (d, o) => Number(d.getBigUint64(o, le));
  let ifdOff = big ? u64(dv(head), 8) : dv(head).getUint32(4, le);

  // the IFDs: the full-resolution image, and its reduced-resolution overviews (masks are left out)
  let tags = null;
  const overviews = [];
  for (let guard = 0; ifdOff && guard < 64; guard++) {
    const cntB = await read(ifdOff, big ? 8 : 2);
    const n = big ? u64(dv(cntB), 0) : dv(cntB).getUint16(0, le);
    const esz = big ? 20 : 12;
    const body = await read(ifdOff + (big ? 8 : 2), n * esz + (big ? 8 : 4));
    const d = dv(body);
    const t = new Map();
    for (let i = 0; i < n; i++) {
      const o = i * esz, tag = d.getUint16(o, le), type = d.getUint16(o + 2, le);
      const count = big ? u64(d, o + 4) : d.getUint32(o + 4, le);
      const size = (TYPE_SIZE[type] || 1) * count, inline = big ? 8 : 4;
      const vb = size <= inline ? body.subarray(o + (big ? 12 : 8), o + (big ? 12 : 8) + size) : await read(big ? u64(d, o + 12) : d.getUint32(o + 8, le), size);
      t.set(tag, decodeValues(dv(vb), type, count, le));
    }
    ifdOff = big ? u64(d, n * esz) : d.getUint32(n * esz, le);
    const subtype = t.get(254)?.[0] ?? 0;
    if (subtype & 4) continue;
    if (!(subtype & 1) && !tags) tags = t;
    else if (tags) overviews.push(t);
  }
  if (!tags) throw new Error('No full-resolution image in this TIFF');

  const main = layout(tags), { width, height } = main;
  for (let k = overviews.length - 1; k >= 0; k--) {
    try { overviews[k] = layout(overviews[k]); } catch { overviews.splice(k, 1); }
    if (overviews[k] && (overviews[k].spp !== main.spp || overviews[k].bits !== main.bits)) overviews.splice(k, 1);
  }
  let nodata = tags.has(42113) ? parseFloat(String(tags.get(42113)).replace(/\0/g, '')) : null;
  if (!Number.isFinite(nodata)) nodata = null;

  // ---- georeferencing ----
  const geo = geoKeys(tags.get(34735), tags.get(34736), tags.get(34737));
  const pixelIsPoint = geo.get(1025) === 2;
  let M;
  if (tags.has(34264)) { const m = tags.get(34264); M = [m[0], m[1], m[3], m[4], m[5], m[7]]; }
  else if (tags.has(33922) && tags.has(33550)) {
    const tp = tags.get(33922), sc = tags.get(33550);
    M = [sc[0], 0, tp[3] - tp[0] * sc[0], 0, -sc[1], tp[4] + tp[1] * sc[1]];
  } else throw new Error('This TIFF has no georeferencing (save it as a GeoTIFF)');
  const model = geo.get(1024);
  const epsg = model === 2 ? geo.get(2048) : geo.get(3072);
  let proj = epsg && epsg !== 32767 ? projectionFor(epsg) : null;
  if (!proj && model === 2) proj = projectionFor(4326); // user-defined geographic: treat as WGS84
  if (!proj) throw new Error(`The file's coordinate system (${epsg ? `EPSG:${epsg}` : 'user-defined'}) isn't supported. Reproject it to WGS84 (EPSG:4326), Web Mercator or UTM, e.g. with QGIS or gdalwarp.`);
  // raster space (I, J) → model: x = M0 I + M1 J + M2; pixel centres are at +0.5 unless PixelIsPoint
  const det = M[0] * M[4] - M[1] * M[3];
  const half = pixelIsPoint ? 0 : 0.5;
  const toPixel = (lat, lon) => {
    const [x, y] = proj.fwd(lat, lon);
    const dx = x - M[2], dy = y - M[5];
    return [(M[4] * dx - M[1] * dy) / det - half, (-M[3] * dx + M[0] * dy) / det - half];
  };
  /** Pixel (centre-based, as toPixel) → [lat, lon]. */
  const toLatLon = (i, j) => proj.inv(M[0] * (i + half) + M[1] * (j + half) + M[2], M[3] * (i + half) + M[4] * (j + half) + M[5]);
  const pixelSize = Math.hypot(M[0], M[3]) * (proj.geographic ? 111320 : 1);
  // an image (8-bit colour or grey, or 16-bit colour) or heights (one band of anything else)
  const isImage = main.photometric === 2 || main.photometric === 3 || main.photometric === 6 || main.compression === 7 || (main.bits === 8 && main.fmt !== 3);

  // ---- blocks: decoding is async, lookups are not, so load() fills `done` before heightAt() ----
  const cache = new Map(), done = new Map();
  const { across, bw, bh } = main;
  async function block(bx, by) {
    const k = by * across + bx;
    if (cache.has(k)) return cache.get(k);
    const p = decode(main, k).then((raw) => toFloat(raw, bw, main.rowsOf(by), main.chunky, main.bits, main.fmt, main.predictor, le));
    cache.set(k, p);
    return p;
  }
  /** Block k of image I: its bytes, decompressed (JPEG: RGBA). */
  async function decode(I, k) {
    let raw = await read(I.offsets[k], I.counts?.[k] ?? I.bw * I.bh * I.chunky * I.bpp);
    const size = I.bw * I.bh * I.chunky * I.bpp;
    if (I.compression === 8 || I.compression === 32946) raw = await inflate(raw);
    else if (I.compression === 5) raw = lzwDecode(raw, size);
    else if (I.compression === 32773) raw = packBits(raw, size);
    else if (I.compression === 7) raw = await jpegBlock(raw, I.jpegTables, I.bw, I.bh);
    return raw;
  }

  return {
    width, height, epsg, crs: proj.name, pixelSize, nodata, blocks: main.across * main.down, isImage, bands: main.spp, bits: main.bits,
    toPixel, toLatLon,
    /** The image's corners as [lat, lon] (top left, top right, bottom right, bottom left). */
    corners() { return [[-0.5, -0.5], [width - 0.5, -0.5], [width - 0.5, height - 0.5], [-0.5, height - 0.5]].map(([i, j]) => toLatLon(i, j)); },
    /** Load every block needed to look up heights in a lat/lon box: [[s, w], [n, e]]. */
    async load(bbox) {
      const [[s, w], [n, e]] = bbox;
      let i0 = Infinity, j0 = Infinity, i1 = -Infinity, j1 = -Infinity;
      for (let a = 0; a <= 8; a++) for (let b = 0; b <= 8; b++) {
        const [i, j] = toPixel(s + ((n - s) * a) / 8, w + ((e - w) * b) / 8);
        i0 = Math.min(i0, i); i1 = Math.max(i1, i); j0 = Math.min(j0, j); j1 = Math.max(j1, j);
      }
      i0 = Math.max(0, Math.floor(i0) - 2); j0 = Math.max(0, Math.floor(j0) - 2);
      i1 = Math.min(width - 1, Math.ceil(i1) + 2); j1 = Math.min(height - 1, Math.ceil(j1) + 2);
      if (i0 > i1 || j0 > j1) return 0;
      const jobs = [];
      for (let by = Math.floor(j0 / bh); by <= Math.floor(j1 / bh); by++) for (let bx = Math.floor(i0 / bw); bx <= Math.floor(i1 / bw); bx++) jobs.push(block(bx, by));
      const ready = await Promise.all(jobs);
      let k = 0;
      for (let by = Math.floor(j0 / bh); by <= Math.floor(j1 / bh); by++) for (let bx = Math.floor(i0 / bw); bx <= Math.floor(i1 / bw); bx++) done.set(by * across + bx, ready[k++]);
      return jobs.length;
    },
    /** Height at lat/lon (bilinear), or null outside the DEM, on no-data or in a block not loaded. */
    heightAt(lat, lon) {
      const [fi, fj] = toPixel(lat, lon);
      if (!(fi >= -0.5 && fj >= -0.5 && fi <= width - 0.5 && fj <= height - 0.5)) return null;
      const i = Math.max(0, Math.min(width - 2, Math.floor(fi))), j = Math.max(0, Math.min(height - 2, Math.floor(fj)));
      const ti = Math.min(1, Math.max(0, fi - i)), tj = Math.min(1, Math.max(0, fj - j));
      let s = 0, ws = 0;
      for (const [di, dj, wt] of [[0, 0, (1 - ti) * (1 - tj)], [1, 0, ti * (1 - tj)], [0, 1, (1 - ti) * tj], [1, 1, ti * tj]]) {
        if (wt <= 0) continue;
        const v = sample(Math.min(width - 1, i + di), Math.min(height - 1, j + dj));
        if (v === undefined) return null;
        if (v === null) continue;
        s += v * wt; ws += wt;
      }
      return ws > 0.25 ? s / ws : null;
    },
    /**
     * The whole file at most maxSide pixels a side, from the smallest overview that is big enough,
     * each pixel the average of the ones it covers. An image: { rgba (Uint8ClampedArray), w, h };
     * heights (band 1): { z (Float32Array, NaN where there is none), w, h }. Either way kx, ky: how
     * many full-size pixels one is, so a full-size pixel (i, j) is at u = (i + 0.5) / (w kx), v = (j
     * + 0.5) / (h ky) across it. onProgress(fraction).
     */
    async raster({ maxSide = 4096 } = {}, onProgress = () => {}) {
      const need = Math.min(maxSide, Math.max(width, height));
      const I = [main, ...overviews].sort((a, b) => a.width - b.width).find((d) => Math.max(d.width, d.height) >= need) || main;
      const f = Math.max(1, Math.ceil(Math.max(I.width, I.height) / maxSide));
      const w = Math.ceil(I.width / f), h = Math.ceil(I.height / f), N = w * h;
      const out = { w, h, kx: (f * width) / I.width, ky: (f * height) / I.height };
      const img = isImage, sum = new Float32Array(N * (img ? 4 : 1)), cnt = new Float32Array(N);
      const total = I.across * I.down;
      const cmap = I.colormap, nd = nodata, grey = I.photometric <= 1 || I.photometric === 3;
      const alphaBand = (I.spp === 4 || I.spp === 2 || (I.extra && I.extra.length)) && I.spp > (grey ? 1 : 3) ? I.spp - 1 : -1;
      const scale = I.bits === 16 ? 1 / 257 : I.bits === 32 && I.fmt !== 3 ? 1 / 16843009 : 1;
      for (let k = 0; k < total; k++) {
        const bx = k % I.across, by = Math.floor(k / I.across), rows = I.rowsOf(by);
        const x0 = bx * I.bw, y0 = by * I.bh, cols = Math.min(I.bw, I.width - x0);
        let raw = await decode(I, k);
        if (I.compression === 7) {
          // JPEG blocks come back as RGBA bytes
          for (let y = 0; y < rows && y0 + y < I.height; y++) {
            const oy = Math.floor((y0 + y) / f) * w;
            for (let x = 0; x < cols; x++) {
              const o = oy + Math.floor((x0 + x) / f), q = 4 * (y * I.bw + x);
              cnt[o]++;
              sum[4 * o] += raw[q] * 255; sum[4 * o + 1] += raw[q + 1] * 255; sum[4 * o + 2] += raw[q + 2] * 255; sum[4 * o + 3] += 255;
            }
          }
        } else {
          // samples, as numbers: one array per band (planar files: each band its own blocks)
          let bands;
          if (I.planar === 2) {
            bands = [toFloat(raw, I.bw, rows, 1, I.bits, I.fmt, I.predictor, le)];
            if (img) for (let b = 1; b < Math.min(I.spp, 4); b++) bands.push(toFloat(await decode(I, k + b * total), I.bw, rows, 1, I.bits, I.fmt, I.predictor, le));
          } else bands = Array.from({ length: img ? Math.min(I.spp, 4) : 1 }, (_, b) => toFloat(raw, I.bw, rows, I.chunky, I.bits, I.fmt, I.predictor, le, b));
          for (let y = 0; y < rows && y0 + y < I.height; y++) {
            const oy = Math.floor((y0 + y) / f) * w;
            for (let x = 0; x < cols; x++) {
              const o = oy + Math.floor((x0 + x) / f), s = y * I.bw + x;
              if (!img) {
                const v = bands[0][s];
                if (!Number.isFinite(v) || v < -1e4 || (nd !== null && Math.abs(v - nd) < 1e-6 * Math.max(1, Math.abs(nd)))) continue;
                sum[o] += v; cnt[o]++;
                continue;
              }
              let r, g, b, a = 255;
              if (I.photometric === 3 && cmap) { const c = bands[0][s], m = cmap.length / 3; r = cmap[c] / 257; g = cmap[m + c] / 257; b = cmap[2 * m + c] / 257; }
              else if (grey) { r = g = b = I.photometric === 0 ? 255 - bands[0][s] * scale : bands[0][s] * scale; }
              else { r = bands[0][s] * scale; g = bands[1][s] * scale; b = bands[2][s] * scale; }
              if (alphaBand >= 0 && bands[alphaBand]) a = bands[alphaBand][s] * scale;
              if (nd !== null && bands[0][s] === nd && (grey || (bands[1][s] === nd && bands[2][s] === nd))) a = 0;
              cnt[o]++;
              if (a <= 0) continue;
              sum[4 * o] += r * a; sum[4 * o + 1] += g * a; sum[4 * o + 2] += b * a; sum[4 * o + 3] += a;
            }
          }
        }
        raw = null;
        if (k % 8 === 7) { onProgress((k + 1) / total); await new Promise((res) => setTimeout(res, 0)); }
      }
      if (img) {
        const rgba = new Uint8ClampedArray(4 * N);
        for (let o = 0; o < N; o++) {
          const A = sum[4 * o + 3];
          if (!A) continue;
          rgba[4 * o] = sum[4 * o] / A; rgba[4 * o + 1] = sum[4 * o + 1] / A; rgba[4 * o + 2] = sum[4 * o + 2] / A; rgba[4 * o + 3] = A / cnt[o];
        }
        out.rgba = rgba;
      } else {
        const z = new Float32Array(N);
        for (let o = 0; o < N; o++) z[o] = cnt[o] ? sum[o] / cnt[o] : NaN;
        out.z = z;
      }
      onProgress(1);
      return out;
    },
  };

  /** An IFD's image layout. */
  function layout(t) {
    const g = (k, d) => t.get(k)?.[0] ?? d;
    const w = g(256), h = g(257);
    const bits = g(258, 1), compression = g(259, 1), spp = g(277, 1), planar = g(284, 1), predictor = g(317, 1);
    const tiled = t.has(322);
    const bw = tiled ? g(322) : w, bh = tiled ? g(323) : Math.min(h, g(278, h));
    const offsets = t.get(tiled ? 324 : 273), counts = t.get(tiled ? 325 : 279);
    if (!w || !h || !offsets) throw new Error('Incomplete TIFF (no image data)');
    if (![1, 5, 7, 8, 32946, 32773].includes(compression)) throw new Error(`Unsupported TIFF compression (${compression}); save it uncompressed, with Deflate or LZW`);
    if (compression === 7 && typeof createImageBitmap === 'undefined') throw new Error('JPEG-compressed TIFFs can only be read in a browser');
    if (![8, 16, 32, 64].includes(bits)) throw new Error(`Unsupported sample size (${bits} bits)`);
    const across = Math.ceil(w / bw), down = Math.ceil(h / bh);
    return {
      width: w, height: h, bits, bpp: bits / 8, compression, spp, planar, predictor, fmt: g(339, 1), tiled, bw, bh, offsets, counts, across, down,
      chunky: planar === 1 ? spp : 1, photometric: g(262, spp >= 3 ? 2 : 1), jpegTables: t.get(347) || null, colormap: t.get(320) || null, extra: t.get(338) || null,
      rowsOf: (by) => (tiled ? bh : Math.min(bh, h - by * bh)),
    };
  }

  function sample(i, j) {
    const bx = Math.floor(i / bw), by = Math.floor(j / bh);
    const b = done.get(by * across + bx);
    if (!b) return undefined;
    const v = b[(j - by * bh) * bw + (i - bx * bw)];
    if (!Number.isFinite(v) || (nodata !== null && (v === nodata || Math.abs(v - nodata) < 1e-6 * Math.max(1, Math.abs(nodata)))) || v < -1e4) return null;
    return v;
  }
}

/** A JPEG-compressed block (with the file's shared tables) → its RGBA bytes, bw × bh. */
async function jpegBlock(raw, tables, bw, bh) {
  let bytes = raw;
  if (tables && tables.length > 4) {
    // tables: SOI … EOI; the block: SOI … EOI. Joined: the tables without their EOI, the block without its SOI
    const T = Uint8Array.from(tables);
    bytes = new Uint8Array(T.length - 2 + raw.length - 2);
    bytes.set(T.subarray(0, T.length - 2)); bytes.set(raw.subarray(2), T.length - 2);
  }
  const bmp = await createImageBitmap(new Blob([bytes], { type: 'image/jpeg' }));
  const c = new OffscreenCanvas(bw, bh), g = c.getContext('2d');
  g.drawImage(bmp, 0, 0);
  bmp.close?.();
  return g.getImageData(0, 0, bw, bh).data;
}

function decodeValues(d, type, count, le) {
  if (type === 2) { let s = ''; for (let i = 0; i < count; i++) s += String.fromCharCode(d.getUint8(i)); return s; }
  const out = new Array(count);
  for (let i = 0; i < count; i++) {
    switch (type) {
      case 1: case 7: out[i] = d.getUint8(i); break;
      case 6: out[i] = d.getInt8(i); break;
      case 3: out[i] = d.getUint16(2 * i, le); break;
      case 8: out[i] = d.getInt16(2 * i, le); break;
      case 4: out[i] = d.getUint32(4 * i, le); break;
      case 9: out[i] = d.getInt32(4 * i, le); break;
      case 5: out[i] = d.getUint32(8 * i, le) / d.getUint32(8 * i + 4, le); break;
      case 10: out[i] = d.getInt32(8 * i, le) / d.getInt32(8 * i + 4, le); break;
      case 11: out[i] = d.getFloat32(4 * i, le); break;
      case 12: out[i] = d.getFloat64(8 * i, le); break;
      case 16: case 18: out[i] = Number(d.getBigUint64(8 * i, le)); break;
      case 17: out[i] = Number(d.getBigInt64(8 * i, le)); break;
      default: out[i] = 0;
    }
  }
  return out;
}

/** GeoKeyDirectory → Map(key → value). */
function geoKeys(dir, doubles, ascii) {
  const m = new Map();
  if (!dir) return m;
  for (let k = 0; k < dir[3]; k++) {
    const [id, loc, count, off] = dir.slice(4 + 4 * k, 8 + 4 * k);
    if (loc === 0) m.set(id, off);
    else if (loc === 34736 && doubles) m.set(id, count === 1 ? doubles[off] : doubles.slice(off, off + count));
    else if (loc === 34737 && ascii) m.set(id, ascii.slice(off, off + count));
    else if (loc === 34735) m.set(id, dir[off]);
  }
  return m;
}

async function inflate(bytes) {
  if (typeof DecompressionStream !== 'undefined') {
    const s = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
    return new Uint8Array(await new Response(s).arrayBuffer());
  }
  const { inflateSync } = await import('node:zlib');
  return new Uint8Array(inflateSync(bytes));
}

/** TIFF LZW (MSB-first codes, early change). */
export function lzwDecode(src, expected) {
  const out = new Uint8Array(expected);
  let op = 0, bitPos = 0, width = 9;
  const dict = [];
  const reset = () => { dict.length = 258; width = 9; };
  for (let i = 0; i < 256; i++) dict[i] = Uint8Array.of(i);
  reset();
  const next = () => {
    let v = 0;
    for (let k = 0; k < width; k++) {
      const byte = src[(bitPos + k) >> 3];
      if (byte === undefined) return 257;
      v = (v << 1) | ((byte >> (7 - ((bitPos + k) & 7))) & 1);
    }
    bitPos += width;
    return v;
  };
  const put = (s) => { const n = Math.min(s.length, expected - op); out.set(n === s.length ? s : s.subarray(0, n), op); op += n; };
  let prev = null;
  for (;;) {
    const code = next();
    if (code === 257) break;
    if (code === 256) { reset(); prev = null; continue; }
    let entry;
    if (code < dict.length) entry = dict[code];
    else if (prev) { entry = new Uint8Array(prev.length + 1); entry.set(prev); entry[prev.length] = prev[0]; }
    else break;
    put(entry);
    if (prev) { const e = new Uint8Array(prev.length + 1); e.set(prev); e[prev.length] = entry[0]; dict.push(e); }
    prev = entry;
    if (dict.length + 1 >= 1 << width && width < 12) width++;
    if (op >= expected) break;
  }
  return out;
}

function packBits(src, expected) {
  const out = new Uint8Array(expected);
  let i = 0, o = 0;
  while (i < src.length && o < expected) {
    const n = (src[i++] << 24) >> 24;
    if (n >= 0) { for (let k = 0; k <= n && o < expected; k++) out[o++] = src[i++]; }
    else if (n !== -128) { const v = src[i++]; for (let k = 0; k < 1 - n && o < expected; k++) out[o++] = v; }
  }
  return out;
}

/** Decoded block bytes → Float64Array of one band (rows × bw; band 1 unless given), undoing the predictor. */
function toFloat(raw, bw, rows, chunky, bits, fmt, predictor, le, band = 0) {
  const bpp = bits / 8, rowBytes = bw * chunky * bpp;
  const bytes = new Uint8Array(rows * rowBytes);
  bytes.set(raw.subarray(0, Math.min(raw.length, bytes.length)));
  if (predictor === 3) {
    // floating point: undo byte differencing, then the byte-plane shuffle (big-endian order)
    const tmp = new Uint8Array(rowBytes);
    for (let y = 0; y < rows; y++) {
      const o = y * rowBytes;
      for (let i = 1; i < rowBytes; i++) bytes[o + i] = (bytes[o + i] + bytes[o + i - 1]) & 255;
      const n = bw * chunky;
      for (let x = 0; x < n; x++) for (let b = 0; b < bpp; b++) tmp[x * bpp + (le ? bpp - 1 - b : b)] = bytes[o + b * n + x];
      bytes.set(tmp, o);
    }
  }
  const d = new DataView(bytes.buffer);
  const out = new Float64Array(rows * bw);
  const get = fmt === 3 ? (bits === 32 ? (o) => d.getFloat32(o, le) : (o) => d.getFloat64(o, le))
    : fmt === 2 ? (bits === 8 ? (o) => d.getInt8(o) : bits === 16 ? (o) => d.getInt16(o, le) : bits === 32 ? (o) => d.getInt32(o, le) : (o) => Number(d.getBigInt64(o, le)))
      : (bits === 8 ? (o) => d.getUint8(o) : bits === 16 ? (o) => d.getUint16(o, le) : bits === 32 ? (o) => d.getUint32(o, le) : (o) => Number(d.getBigUint64(o, le)));
  for (let y = 0; y < rows; y++) {
    let acc = 0;
    for (let x = 0; x < bw; x++) {
      let v = get(y * rowBytes + (x * chunky + band) * bpp);
      if (predictor === 2) {
        // horizontal differencing on integers, wrapping at the sample size
        acc = x ? acc + v : v;
        const m = 2 ** bits;
        v = fmt === 2 ? ((((acc % m) + m + m / 2) % m) - m / 2) : ((acc % m) + m) % m;
      }
      out[y * bw + x] = v;
    }
  }
  return out;
}
