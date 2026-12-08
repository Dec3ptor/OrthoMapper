// Tiled GeoTIFF writer (classic TIFF, or BigTIFF past ~3.5 GB): Deflate + predictor, internal
// overviews, georeferencing via GeoKeys. Opens in QGIS, ArcGIS, GDAL, Global Mapper, etc.

/** Deflate (zlib) a byte array, using CompressionStream where available. */
export async function deflate(bytes) {
  if (typeof CompressionStream !== 'undefined') {
    const cs = new CompressionStream('deflate');
    const stream = new Blob([bytes]).stream().pipeThrough(cs);
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }
  const { deflateSync } = await import('node:zlib');
  return new Uint8Array(deflateSync(bytes));
}

/** Horizontal-differencing predictor (Predictor = 2) then deflate, for 8-bit interleaved tiles. */
export async function deflateTile(pix, w, h, channels) {
  let buf;
  if (channels === 4) buf = new Uint8Array(pix.buffer.slice(pix.byteOffset, pix.byteOffset + w * h * 4));
  else {
    buf = new Uint8Array(w * h * channels);
    for (let i = 0, j = 0; i < w * h; i++, j += channels) for (let c = 0; c < channels; c++) buf[j + c] = pix[i * 4 + c];
  }
  const rowLen = w * channels;
  for (let y = 0; y < h; y++) {
    const o = y * rowLen;
    for (let x = rowLen - 1; x >= channels; x--) buf[o + x] = (buf[o + x] - buf[o + x - channels]) & 255;
  }
  return deflate(buf);
}

/** Float32 tile: floating-point predictor (Predictor = 3) per TIFF Technical Note 3, then deflate. */
export async function deflateFloatTile(f32, w, h) {
  const bytes = new Uint8Array(w * h * 4);
  const src = new Uint8Array(f32.buffer, f32.byteOffset, w * h * 4);
  const out = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    // byte-plane shuffle (big-endian order) then byte differencing across the row
    for (let x = 0; x < w; x++) for (let b = 0; b < 4; b++) bytes[y * w * 4 + b * w + x] = src[(y * w + x) * 4 + (3 - b)];
    const o = y * w * 4;
    out[o] = bytes[o];
    for (let i = 1; i < w * 4; i++) out[o + i] = (bytes[o + i] - bytes[o + i - 1]) & 255;
  }
  return deflate(out);
}

const T = { BYTE: 1, ASCII: 2, SHORT: 3, LONG: 4, DOUBLE: 12, LONG8: 16 };

/**
 * opts: {
 *   width, height, tile = 256, samples (4 = RGBA, 1 = grey/float), bits (8 | 32), sampleFormat (1 uint | 3 float),
 *   photometric (2 RGB | 1 min-is-black), extraSamples ([2] for alpha), predictor (1|2|3),
 *   levels: [{ width, height, tiles: [Uint8Array compressed | null, row-major] }] (level 0 = full res),
 *   emptyTile: compressed tile used for every null entry,
 *   geo: { epsg, x0, y0, res } (top-left corner in CRS units, square pixels), nodata (string), software
 * }
 * Returns a Blob.
 */
export function writeTiff(opts) {
  const total = opts.levels.reduce((s, l) => s + l.tiles.reduce((a, t) => a + (t ? t.length : 0), 0), 0);
  const big = opts.bigtiff ?? total > 3.5e9;
  const parts = [];
  let pos = big ? 16 : 8;
  // tile data first
  // a null tile shares one stored empty tile (opts.emptyTile)
  let emptyAt = -1;
  const put = (t) => { const o = pos; parts.push(t); pos += t.length; if (pos & 1) { parts.push(new Uint8Array(1)); pos++; } return o; };
  const offsets = opts.levels.map((l) => l.tiles.map((t) => {
    if (t) return put(t);
    if (emptyAt < 0) emptyAt = put(opts.emptyTile);
    return emptyAt;
  }));
  const sizeOfTile = (t) => (t ? t.length : opts.emptyTile.length);
  const ifdStarts = [];
  const ifdParts = [];
  opts.levels.forEach((lvl, li) => {
    const entries = [];
    const add = (tag, type, values) => entries.push({ tag, type, values });
    const S = opts.samples;
    add(254, T.LONG, [li ? 1 : 0]);
    add(256, T.LONG, [lvl.width]);
    add(257, T.LONG, [lvl.height]);
    add(258, T.SHORT, new Array(S).fill(opts.bits));
    add(259, T.SHORT, [8]);
    add(262, T.SHORT, [opts.photometric]);
    add(277, T.SHORT, [S]);
    add(284, T.SHORT, [1]);
    if (opts.predictor && opts.predictor !== 1) add(317, T.SHORT, [opts.predictor]);
    add(322, T.LONG, [opts.tile]);
    add(323, T.LONG, [opts.tile]);
    add(324, big ? T.LONG8 : T.LONG, offsets[li]);
    add(325, big ? T.LONG8 : T.LONG, lvl.tiles.map(sizeOfTile));
    if (opts.extraSamples) add(338, T.SHORT, opts.extraSamples);
    add(339, T.SHORT, new Array(S).fill(opts.sampleFormat || 1));
    if (li === 0 && opts.software) add(305, T.ASCII, opts.software);
    if (li === 0 && opts.geo) {
      const g = opts.geo;
      add(33550, T.DOUBLE, [g.res, g.res, 0]);
      add(33922, T.DOUBLE, [0, 0, 0, g.x0, g.y0, 0]);
      const geographic = g.epsg === 4326;
      const keys = [[1024, geographic ? 2 : 1], [1025, 1], [geographic ? 2048 : 3072, g.epsg]];
      if (g.verticalUnits) keys.push([4099, 9001]);
      add(34735, T.SHORT, [1, 1, 0, keys.length, ...keys.flatMap(([k, v]) => [k, 0, 1, v])]);
    }
    if (li === 0 && opts.nodata != null) add(42113, T.ASCII, String(opts.nodata));
    entries.sort((a, b) => a.tag - b.tag);
    ifdParts.push(entries);
  });
  // lay out IFDs after the data
  const enc = new TextEncoder();
  const sizeOf = (type) => ({ 1: 1, 2: 1, 3: 2, 4: 4, 12: 8, 16: 8 })[type];
  const entrySize = big ? 20 : 12, countSize = big ? 8 : 2, nextSize = big ? 8 : 4, inline = big ? 8 : 4;
  const blobs = [];
  for (let li = 0; li < ifdParts.length; li++) {
    const entries = ifdParts[li];
    for (const e of entries) e.bytes = e.type === T.ASCII ? enc.encode(e.values + '\0') : null;
    const ifdSize = countSize + entries.length * entrySize + nextSize;
    let extraPos = pos + ifdSize;
    const extra = [];
    for (const e of entries) {
      const n = e.bytes ? e.bytes.length : e.values.length;
      const sz = sizeOf(e.type) * n;
      if (sz > inline) { e.off = extraPos; extraPos += sz + (sz & 1); extra.push(e); }
    }
    const buf = new ArrayBuffer(extraPos - pos);
    const dv = new DataView(buf);
    const u8 = new Uint8Array(buf);
    let p = 0;
    if (big) { dv.setBigUint64(p, BigInt(entries.length), true); p += 8; } else { dv.setUint16(p, entries.length, true); p += 2; }
    const writeVals = (e, at) => {
      if (e.bytes) { u8.set(e.bytes, at); return; }
      const s = sizeOf(e.type);
      e.values.forEach((v, i) => {
        const o = at + i * s;
        if (e.type === T.SHORT) dv.setUint16(o, v, true);
        else if (e.type === T.LONG) dv.setUint32(o, v, true);
        else if (e.type === T.DOUBLE) dv.setFloat64(o, v, true);
        else if (e.type === T.LONG8) dv.setBigUint64(o, BigInt(v), true);
        else dv.setUint8(o, v);
      });
    };
    for (const e of entries) {
      const n = e.bytes ? e.bytes.length : e.values.length;
      dv.setUint16(p, e.tag, true); dv.setUint16(p + 2, e.type, true);
      if (big) dv.setBigUint64(p + 4, BigInt(n), true); else dv.setUint32(p + 4, n, true);
      const vp = p + (big ? 12 : 8);
      if (e.off != null) { if (big) dv.setBigUint64(vp, BigInt(e.off), true); else dv.setUint32(vp, e.off, true); }
      else writeVals(e, vp);
      p += entrySize;
    }
    const nextAt = p;
    for (const e of extra) writeVals(e, e.off - pos);
    ifdStarts.push(pos);
    blobs.push({ buf: u8, nextAt });
    pos = extraPos;
  }
  // chain IFDs
  blobs.forEach((b, i) => {
    const next = i + 1 < blobs.length ? ifdStarts[i + 1] : 0;
    const dv = new DataView(b.buf.buffer);
    if (big) dv.setBigUint64(b.nextAt, BigInt(next), true); else dv.setUint32(b.nextAt, next, true);
  });
  const head = new DataView(new ArrayBuffer(big ? 16 : 8));
  head.setUint8(0, 0x49); head.setUint8(1, 0x49);
  if (big) { head.setUint16(2, 43, true); head.setUint16(4, 8, true); head.setUint16(6, 0, true); head.setBigUint64(8, BigInt(ifdStarts[0]), true); }
  else { head.setUint16(2, 42, true); head.setUint32(4, ifdStarts[0], true); }
  return new Blob([head.buffer, ...parts, ...blobs.map((b) => b.buf)], { type: 'image/tiff' });
}
