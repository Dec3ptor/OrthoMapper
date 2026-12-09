// LAS 1.2 point cloud writer (point format 2: position, intensity, colour), with the projected
// coordinate system as a GeoTIFF key (EPSG code), as GIS and point-cloud tools read it.

const HEADER = 227, VLR = 54, KEYS = 5;

/**
 * points: { n, x, y, z (Float64Array or Float32Array, metres in the projected system),
 * rgb (Uint8Array, 3 per point, optional), user (Uint8Array, optional: kept as user data) }.
 * epsg: the projected system. Returns a Blob, built in parts (clouds can be hundreds of MB).
 */
export function writeLAS({ n, x, y, z, rgb = null, user = null }, epsg, { software = 'OrthoMapper' } = {}) {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  for (let i = 0; i < n; i++) {
    if (x[i] < x0) x0 = x[i]; if (x[i] > x1) x1 = x[i];
    if (y[i] < y0) y0 = y[i]; if (y[i] > y1) y1 = y[i];
    if (z[i] < z0) z0 = z[i]; if (z[i] > z1) z1 = z[i];
  }
  if (!n) { x0 = x1 = y0 = y1 = z0 = z1 = 0; }
  const sc = 0.001, ox = Math.floor(x0), oy = Math.floor(y0), oz = Math.floor(z0);
  const vlrLen = (4 + 4 * KEYS) * 2;
  const head = new DataView(new ArrayBuffer(HEADER + VLR + vlrLen));
  const str = (off, s, len) => { for (let i = 0; i < len; i++) head.setUint8(off + i, i < s.length ? s.charCodeAt(i) & 127 : 0); };
  str(0, 'LASF', 4);
  head.setUint8(24, 1); head.setUint8(25, 2); // version 1.2
  str(26, software, 32); str(58, software, 32);
  const now = new Date(), start = Date.UTC(now.getUTCFullYear(), 0, 1);
  head.setUint16(90, Math.floor((Date.now() - start) / 86400000) + 1, true);
  head.setUint16(92, now.getUTCFullYear(), true);
  head.setUint16(94, HEADER, true);
  head.setUint32(96, HEADER + VLR + vlrLen, true); // offset to points
  head.setUint32(100, 1, true); // one VLR
  head.setUint8(104, 2); // point format 2
  head.setUint16(105, 26, true);
  head.setUint32(107, n, true);
  head.setUint32(111, n, true); // all first returns
  for (let k = 0; k < 3; k++) head.setFloat64(131 + 8 * k, sc, true);
  head.setFloat64(155, ox, true); head.setFloat64(163, oy, true); head.setFloat64(171, oz, true);
  head.setFloat64(179, x1, true); head.setFloat64(187, x0, true);
  head.setFloat64(195, y1, true); head.setFloat64(203, y0, true);
  head.setFloat64(211, z1, true); head.setFloat64(219, z0, true);
  // the coordinate system: GeoKeyDirectory (projected, EPSG code, metres)
  let o = HEADER;
  str(o + 2, 'LASF_Projection', 16);
  head.setUint16(o + 18, 34735, true);
  head.setUint16(o + 20, vlrLen, true);
  str(o + 22, 'GeoTiff GeoKeyDirectoryTag', 32);
  o += VLR;
  const keys = [1, 1, 0, KEYS, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg, 3076, 0, 1, 9001, 4099, 0, 1, 9001];
  keys.forEach((v, i) => head.setUint16(o + 2 * i, v, true));
  // points, in parts of 256k
  const parts = [head.buffer], CH = 1 << 18;
  for (let s = 0; s < n; s += CH) {
    const m = Math.min(CH, n - s), dv = new DataView(new ArrayBuffer(m * 26));
    for (let i = 0; i < m; i++) {
      const p = s + i, q = i * 26;
      dv.setInt32(q, Math.round((x[p] - ox) / sc), true);
      dv.setInt32(q + 4, Math.round((y[p] - oy) / sc), true);
      dv.setInt32(q + 8, Math.round((z[p] - oz) / sc), true);
      const r = rgb ? rgb[3 * p] : 0, g = rgb ? rgb[3 * p + 1] : 0, b = rgb ? rgb[3 * p + 2] : 0;
      dv.setUint16(q + 12, Math.round((r * 77 + g * 150 + b * 29) / 256) * 257, true);
      dv.setUint8(q + 14, 1 | (1 << 3)); // return 1 of 1
      dv.setUint8(q + 15, 1); // unclassified
      dv.setUint8(q + 17, user ? user[p] : 0);
      dv.setUint16(q + 20, r * 257, true); dv.setUint16(q + 22, g * 257, true); dv.setUint16(q + 24, b * 257, true);
    }
    parts.push(dv.buffer);
  }
  return new Blob(parts, { type: 'application/octet-stream' });
}

/** Read a LAS file's header and points back (for the tests). */
export function readLAS(buf) {
  const dv = new DataView(buf);
  const off = dv.getUint32(96, true), n = dv.getUint32(107, true), len = dv.getUint16(105, true);
  const s = [131, 139, 147].map((o) => dv.getFloat64(o, true)), o = [155, 163, 171].map((q) => dv.getFloat64(q, true));
  const keys = [];
  for (let i = 0; i < 24; i++) keys.push(dv.getUint16(HEADER + VLR + 2 * i, true));
  const pts = [];
  for (let i = 0; i < n; i++) {
    const q = off + i * len;
    pts.push({
      x: dv.getInt32(q, true) * s[0] + o[0], y: dv.getInt32(q + 4, true) * s[1] + o[1], z: dv.getInt32(q + 8, true) * s[2] + o[2],
      r: dv.getUint16(q + 20, true) >> 8, g: dv.getUint16(q + 22, true) >> 8, b: dv.getUint16(q + 24, true) >> 8, user: dv.getUint8(q + 17),
    });
  }
  return { version: `${dv.getUint8(24)}.${dv.getUint8(25)}`, format: dv.getUint8(104), n, epsg: keys[15], pts };
}
