// Minimal ZIP reader/writer (stored + deflate) for KMZ files.

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
/** The CRC tables for slicing by 8 (see projectfile.js crc32Update). */
export const CRC_TABLES = (() => {
  const T = [CRC_TABLE];
  for (let k = 1; k < 8; k++) {
    const t = new Uint32Array(256), p = T[k - 1];
    for (let n = 0; n < 256; n++) t[n] = (p[n] >>> 8) ^ CRC_TABLE[p[n] & 255];
    T.push(t);
  }
  return T;
})();
export function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 255] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

async function rawDeflate(bytes) {
  if (typeof CompressionStream !== 'undefined') {
    const s = new Blob([bytes]).stream().pipeThrough(new CompressionStream('deflate-raw'));
    return new Uint8Array(await new Response(s).arrayBuffer());
  }
  const { deflateRawSync } = await import('node:zlib');
  return new Uint8Array(deflateRawSync(bytes));
}
async function rawInflate(bytes) {
  if (typeof DecompressionStream !== 'undefined') {
    const s = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
    return new Uint8Array(await new Response(s).arrayBuffer());
  }
  const { inflateRawSync } = await import('node:zlib');
  return new Uint8Array(inflateRawSync(bytes));
}

function dosTime(d) {
  return {
    time: (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1),
    date: ((d.getFullYear() - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate(),
  };
}

/** files: [{ name, data: Uint8Array | string, compress? (this file: overrides the option) }] -> Blob (application/zip). */
export async function writeZip(files, { compress = true, mime = 'application/zip', date = new Date() } = {}) {
  const enc = new TextEncoder();
  const { time, date: dd } = dosTime(date);
  const parts = [], central = [];
  let offset = 0;
  for (const f of files) {
    const data = typeof f.data === 'string' ? enc.encode(f.data) : f.data;
    const name = enc.encode(f.name);
    const crc = crc32(data);
    let body = data, method = 0;
    if ((f.compress ?? compress) && data.length > 64) {
      const d = await rawDeflate(data);
      if (d.length < data.length) { body = d; method = 8; }
    }
    const lh = new DataView(new ArrayBuffer(30));
    lh.setUint32(0, 0x04034b50, true); lh.setUint16(4, 20, true); lh.setUint16(6, 0x0800, true); lh.setUint16(8, method, true);
    lh.setUint16(10, time, true); lh.setUint16(12, dd, true); lh.setUint32(14, crc, true);
    lh.setUint32(18, body.length, true); lh.setUint32(22, data.length, true); lh.setUint16(26, name.length, true); lh.setUint16(28, 0, true);
    parts.push(new Uint8Array(lh.buffer), name, body);
    const ch = new DataView(new ArrayBuffer(46));
    ch.setUint32(0, 0x02014b50, true); ch.setUint16(4, 20, true); ch.setUint16(6, 20, true); ch.setUint16(8, 0x0800, true); ch.setUint16(10, method, true);
    ch.setUint16(12, time, true); ch.setUint16(14, dd, true); ch.setUint32(16, crc, true); ch.setUint32(20, body.length, true); ch.setUint32(24, data.length, true);
    ch.setUint16(28, name.length, true); ch.setUint32(42, offset, true);
    central.push(new Uint8Array(ch.buffer), name);
    offset += 30 + name.length + body.length;
  }
  const cdSize = central.reduce((s, p) => s + p.length, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
  end.setUint32(12, cdSize, true); end.setUint32(16, offset, true);
  return new Blob([...parts, ...central, new Uint8Array(end.buffer)], { type: mime });
}

/** Read a zip: returns Map name -> Uint8Array. */
export async function readZip(buffer) {
  const u8 = new Uint8Array(buffer);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let e = -1;
  for (let i = u8.length - 22; i >= Math.max(0, u8.length - 65557); i--) if (dv.getUint32(i, true) === 0x06054b50) { e = i; break; }
  if (e < 0) throw new Error('Not a zip/KMZ file');
  const n = dv.getUint16(e + 10, true);
  let p = dv.getUint32(e + 16, true);
  const dec = new TextDecoder();
  const out = new Map();
  for (let k = 0; k < n; k++) {
    if (dv.getUint32(p, true) !== 0x02014b50) throw new Error('Corrupt zip directory');
    const method = dv.getUint16(p + 10, true), csize = dv.getUint32(p + 20, true);
    const nl = dv.getUint16(p + 28, true), xl = dv.getUint16(p + 30, true), cl = dv.getUint16(p + 32, true);
    const lho = dv.getUint32(p + 42, true);
    const name = dec.decode(u8.subarray(p + 46, p + 46 + nl));
    const dataStart = lho + 30 + dv.getUint16(lho + 26, true) + dv.getUint16(lho + 28, true);
    const raw = u8.subarray(dataStart, dataStart + csize);
    if (!name.endsWith('/')) out.set(name, method === 8 ? await rawInflate(raw) : method === 0 ? raw.slice() : null);
    p += 46 + nl + xl + cl;
  }
  return out;
}

/**
 * A zip's files, read from the Blob (a File) only when asked for: Map name → { size, get() →
 * Promise<Uint8Array>, blob() → the stored bytes as a Blob when not compressed }. For big zips (a
 * phone scan's video and its thousands of depth maps): the directory is read, nothing else until
 * wanted. Zip64 sizes and offsets are read too.
 */
export async function zipEntries(blob) {
  const size = blob.size, tailLen = Math.min(size, 65557 + 20);
  const tail = new Uint8Array(await blob.slice(size - tailLen).arrayBuffer()), tdv = new DataView(tail.buffer);
  let e = -1;
  for (let i = tail.length - 22; i >= 0; i--) if (tdv.getUint32(i, true) === 0x06054b50) { e = i; break; }
  if (e < 0) throw new Error('Not a zip file');
  let count = tdv.getUint16(e + 10, true), cdSize = tdv.getUint32(e + 12, true), cdOff = tdv.getUint32(e + 16, true);
  // (zip64: the locator just before, pointing at the zip64 end record)
  if (e >= 20 && tdv.getUint32(e - 20, true) === 0x07064b50) {
    const at = Number(tdv.getBigUint64(e - 12, true)), r = new DataView(await blob.slice(at, at + 56).arrayBuffer());
    if (r.getUint32(0, true) === 0x06064b50) { count = Number(r.getBigUint64(32, true)); cdSize = Number(r.getBigUint64(40, true)); cdOff = Number(r.getBigUint64(48, true)); }
  }
  const cd = new Uint8Array(await blob.slice(cdOff, cdOff + cdSize).arrayBuffer()), dv = new DataView(cd.buffer), dec = new TextDecoder();
  const out = new Map();
  let p = 0;
  for (let k = 0; k < count && p + 46 <= cd.length; k++) {
    if (dv.getUint32(p, true) !== 0x02014b50) throw new Error('Corrupt zip directory');
    const method = dv.getUint16(p + 10, true);
    let csize = dv.getUint32(p + 20, true), usize = dv.getUint32(p + 24, true), lho = dv.getUint32(p + 42, true);
    const nl = dv.getUint16(p + 28, true), xl = dv.getUint16(p + 30, true), cl = dv.getUint16(p + 32, true);
    const name = dec.decode(cd.subarray(p + 46, p + 46 + nl));
    // (zip64 extra field: the sizes and offset that did not fit, in that order)
    for (let x = p + 46 + nl; x + 4 <= p + 46 + nl + xl;) {
      const id = dv.getUint16(x, true), len = dv.getUint16(x + 2, true);
      if (id === 1) {
        let q = x + 4;
        if (usize === 0xffffffff) { usize = Number(dv.getBigUint64(q, true)); q += 8; }
        if (csize === 0xffffffff) { csize = Number(dv.getBigUint64(q, true)); q += 8; }
        if (lho === 0xffffffff) { lho = Number(dv.getBigUint64(q, true)); q += 8; }
      }
      x += 4 + len;
    }
    p += 46 + nl + xl + cl;
    if (name.endsWith('/')) continue;
    const start = async () => { const h = new DataView(await blob.slice(lho, lho + 30).arrayBuffer()); return lho + 30 + h.getUint16(26, true) + h.getUint16(28, true); };
    out.set(name, {
      size: usize, method,
      async get() { const s = await start(), raw = new Uint8Array(await blob.slice(s, s + csize).arrayBuffer()); return method === 8 ? rawInflate(raw) : method === 0 ? raw : null; },
      async blob(type = '') {
        const s = await start(), part = blob.slice(s, s + csize, type);
        if (method === 0) return part;
        if (method === 8 && typeof DecompressionStream !== 'undefined') return new Response(part.stream().pipeThrough(new DecompressionStream('deflate-raw')), { headers: { 'content-type': type } }).blob();
        return new Blob([await this.get()], { type });
      },
    });
  }
  return out;
}
