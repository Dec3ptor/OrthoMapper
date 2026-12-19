// Project files (.omproj): a processed project saved whole, to open again later and carry on, or
// just look: the map, the photo check, the alignment, the surfaces, the area, the control points,
// the 3D models, the Gaussian splats and the 3D view as it was. The photos themselves are not in it
// (they are big, and already on the device): add the photo folder again to process more.
//
// The file is a zip (stored, not compressed: it is mostly pictures and numbers that compress
// little, and saving and opening stay quick; zip64 past 4 GB):
//   project.json   the project's state, with the big arrays, pictures and blobs as entries:
//   bin/N          typed arrays (raw, little-endian)
//   img/N.jpg      pictures (the 3D models' textures)
//   blob/N         blobs (the photos' thumbnails)
//   tiles/Z/X/Y.*  the map's tiles
// Opening reads the zip's directory, project.json, the arrays and the pictures; the tiles and
// blobs stay in the file (slices of it, read when shown), so a big map opens in moments.
import { CRC_TABLES } from './zip.js';
import { LocalFrame } from './geo.js';

export const PROJECT_FORMAT = 'orthomapper-project';
export const PROJECT_VERSION = 1;
export const PROJECT_EXT = '.omproj';

/** Classes kept as themselves (all their state in their own fields). */
export const CLASSES = { LocalFrame };
const TYPED = { Int8Array, Uint8Array, Uint8ClampedArray, Int16Array, Uint16Array, Int32Array, Uint32Array, Float32Array, Float64Array };
const isCanvas = (v) => (typeof HTMLCanvasElement !== 'undefined' && v instanceof HTMLCanvasElement) || (typeof OffscreenCanvas !== 'undefined' && v instanceof OffscreenCanvas) || (typeof ImageBitmap !== 'undefined' && v instanceof ImageBitmap);
const isBlob = (v) => typeof Blob !== 'undefined' && v instanceof Blob;
const skipped = (v) => v instanceof Promise || v instanceof WeakMap || v instanceof WeakSet || (typeof WeakRef !== 'undefined' && v instanceof WeakRef) || v instanceof RegExp;
const num = (x) => (Number.isFinite(x) ? x : String(x)); // (NaN and the infinities as text: JSON has none)

/**
 * A graph of plain data (objects, arrays, Maps, Sets, typed arrays, blobs, canvases, dates) as JSON,
 * keeping objects that are reached more than once as one (the 3D caches find their model by
 * identity) and cycles. Typed arrays past inlineMax values, blobs and canvases go to the sink:
 * addBin(Uint8Array) → index, addBlob(Blob) → index, addImage(canvas) → index. Functions, promises
 * and undefined values in objects are left out. Instances of the classes named in `classes` (whose
 * state is all in their own fields) come back as instances; others as plain objects. Returns
 * { json (an object for JSON.stringify), classes (names of class instances kept as plain objects:
 * their methods are lost) }.
 */
export function encodeGraph(root, { addBin, addBlob = () => { throw new Error('no blobs here'); }, addImage = () => { throw new Error('no pictures here'); }, inlineMax = 64, classes: known = CLASSES } = {}) {
  const count = new Map(), classes = new Set();
  // how often each object is reached (iteratively: a long linked list would not overflow)
  const stack = [root];
  while (stack.length) {
    const v = stack.pop();
    if (v === null || typeof v !== 'object' || skipped(v)) continue;
    const c = count.get(v);
    count.set(v, (c || 0) + 1);
    if (c) continue;
    if (ArrayBuffer.isView(v) || v instanceof ArrayBuffer || isBlob(v) || isCanvas(v) || v instanceof Date) continue;
    if (Array.isArray(v)) { for (let i = v.length - 1; i >= 0; i--) stack.push(v[i]); continue; }
    if (v instanceof Map) { for (const [k, x] of v) stack.push(k, x); continue; }
    if (v instanceof Set) { for (const x of v) stack.push(x); continue; }
    for (const k of Object.keys(v)) stack.push(v[k]);
  }
  const ids = new Map();
  let nextId = 0;
  const enc = (v) => {
    if (v === undefined || typeof v === 'function' || typeof v === 'symbol') return undefined;
    if (typeof v === 'number') return Number.isFinite(v) ? v : { $n: String(v) };
    if (typeof v === 'bigint') return { $big: String(v) };
    if (v === null || typeof v !== 'object') return v;
    if (skipped(v)) return undefined;
    const seen = ids.get(v);
    if (seen != null) return { $r: seen };
    let id = null;
    if (count.get(v) > 1) { id = nextId++; ids.set(v, id); }
    const withId = (o) => (id == null ? o : Object.assign({ $id: id }, o));
    if (ArrayBuffer.isView(v)) {
      const name = v.constructor.name;
      if (!TYPED[name]) return undefined; // (DataView, BigInt arrays: not in a project)
      return withId(v.length <= inlineMax ? { $t: name, v: Array.from(v, num) } : { $t: name, bin: addBin(new Uint8Array(v.buffer, v.byteOffset, v.byteLength)) });
    }
    if (v instanceof ArrayBuffer) return withId({ $ab: addBin(new Uint8Array(v)) });
    if (isBlob(v)) return withId({ $b: addBlob(v), type: v.type, ...(typeof File !== 'undefined' && v instanceof File ? { name: v.name } : {}) });
    if (isCanvas(v)) return v.width && v.height ? withId({ $c: addImage(v), w: v.width, h: v.height }) : null;
    if (v instanceof Date) return withId({ $d: v.getTime() });
    if (Array.isArray(v)) { const a = v.map(encU); return id == null ? a : { $id: id, $a: a }; }
    if (v instanceof Map) return withId({ $m: [...v].map(([k, x]) => [encU(k), encU(x)]) });
    if (v instanceof Set) return withId({ $s: [...v].map(encU) });
    const proto = Object.getPrototypeOf(v);
    let cls = null;
    if (proto !== Object.prototype && proto !== null) {
      cls = Object.keys(known).find((k) => known[k].prototype === proto) || null;
      if (!cls) classes.add(v.constructor?.name || '?');
    }
    const o = {};
    let dollar = false;
    for (const k of Object.keys(v)) {
      const e = enc(v[k]);
      if (e === undefined) continue;
      o[k] = e;
      if (k[0] === '$') dollar = true;
    }
    if (cls) return withId({ $cls: cls, $o: o });
    return id == null && !dollar ? o : withId({ $o: o });
  };
  // (in arrays, Maps and Sets an undefined value keeps its place)
  const encU = (x) => { const e = enc(x); return e === undefined ? { $u: 1 } : e; };
  return { json: enc(root), classes: [...classes] };
}

/**
 * The graph back from encodeGraph's JSON. src: bin(index, TypedArrayClass | null) → the typed array
 * (or ArrayBuffer for null), blob(index, type, name) → Blob, image(index) → canvas.
 */
export function decodeGraph(json, { bin, blob = () => null, image = () => null, classes: known = CLASSES } = {}) {
  const refs = [];
  const dec = (e) => {
    if (e === null || typeof e !== 'object') return e;
    if (Array.isArray(e)) return e.map(dec);
    if ('$r' in e) return refs[e.$r];
    if ('$n' in e) return Number(e.$n);
    if ('$u' in e) return undefined;
    if ('$big' in e) return BigInt(e.$big);
    const id = e.$id, reg = (v) => { if (id != null) refs[id] = v; return v; };
    if ('$t' in e) {
      const T = TYPED[e.$t];
      return reg(e.bin != null ? bin(e.bin, T) : T.from(e.v, (x) => (typeof x === 'string' ? Number(x) : x)));
    }
    if ('$ab' in e) return reg(bin(e.$ab, null));
    if ('$b' in e) return reg(blob(e.$b, e.type || '', e.name));
    if ('$c' in e) return reg(image(e.$c));
    if ('$d' in e) return reg(new Date(e.$d));
    if ('$a' in e) { const a = reg([]); for (const x of e.$a) a.push(dec(x)); return a; }
    if ('$m' in e) { const m = reg(new Map()); for (const [k, x] of e.$m) m.set(dec(k), dec(x)); return m; }
    if ('$s' in e) { const s = reg(new Set()); for (const x of e.$s) s.add(dec(x)); return s; }
    const C = e.$cls ? known[e.$cls] : null;
    const src = '$o' in e ? e.$o : e, o = reg(C ? Object.create(C.prototype) : {});
    for (const k of Object.keys(src)) o[k] = dec(src[k]);
    return o;
  };
  return dec(json);
}

// ---------------- the zip: written from parts, read lazily ----------------

/** CRC-32 of bytes, continuing from crc (slicing by 8: about a gigabyte a second). */
export function crc32Update(crc, b) {
  const [T0, T1, T2, T3, T4, T5, T6, T7] = CRC_TABLES;
  let c = ~crc >>> 0, i = 0;
  const n8 = b.length & ~7;
  for (; i < n8; i += 8) {
    const lo = (c ^ (b[i] | (b[i + 1] << 8) | (b[i + 2] << 16) | (b[i + 3] << 24))) >>> 0;
    c = T7[lo & 255] ^ T6[(lo >>> 8) & 255] ^ T5[(lo >>> 16) & 255] ^ T4[lo >>> 24] ^ T3[b[i + 4]] ^ T2[b[i + 5]] ^ T1[b[i + 6]] ^ T0[b[i + 7]];
  }
  for (; i < b.length; i++) c = T0[(c ^ b[i]) & 255] ^ (c >>> 8);
  return ~c >>> 0;
}

const U32 = 0xffffffff;
const setU64 = (dv, at, v) => { dv.setUint32(at, v % 4294967296, true); dv.setUint32(at + 4, Math.floor(v / 4294967296), true); };
const getU64 = (dv, at) => dv.getUint32(at, true) + dv.getUint32(at + 4, true) * 4294967296;

/**
 * A stored zip (zip64 past 4 GB or 65 535 entries) from entries [{ name, data: Uint8Array | Blob }].
 * Blobs are read once for their CRC and then joined by reference (a map's tiles on the device's
 * storage are not copied into memory). onProgress(fraction). Returns a Blob, or the byte count when writing to a stream.
 */
export async function writeZipParts(entries, { mime = 'application/zip', date = new Date(), onProgress = () => {}, force64 = false, writable = null, lowMemory = false } = {}) {
  const enc = new TextEncoder();
  const time = (date.getHours() << 11) | (date.getMinutes() << 5) | (date.getSeconds() >> 1);
  const day = ((date.getFullYear() - 1980) << 9) | ((date.getMonth() + 1) << 5) | date.getDate();
  const total = entries.reduce((s, e) => s + (e.data.size ?? e.data.byteLength), 0) || 1;
  // CRCs: blobs a few at a time (many small tiles), arrays as they are
  const crcs = new Array(entries.length);
  let done = 0, next = 0, last = 0;
  const work = async () => {
    for (let k = next++; k < entries.length; k = next++) {
      const d = entries[k].data;
      const size = d.size ?? d.byteLength;
      if (size >= U32) throw new Error(`${entries[k].name} is too big for the project file (4 GB a part)`);
      const block = lowMemory ? 2 ** 20 : Math.max(size, 1);
      let crc = 0;
      for (let pos = 0; pos < size; pos += block) {
        const bytes = isBlob(d) ? new Uint8Array(await d.slice(pos,pos+block).arrayBuffer()) : d.subarray(pos,pos+block);
        crc = crc32Update(crc, bytes);
        done += bytes.length;
        if (done - last > total / 100) { last = done; onProgress(done / total * (writable ? 0.5 : 1)); await new Promise((r) => setTimeout(r, 0)); }
      }
      crcs[k] = crc;
    }
  };
  await Promise.all(Array.from({ length: lowMemory ? 1 : 8 }, work));
  const parts = [], central = [];
  let offset = 0;
  entries.forEach((e, k) => {
    const name = enc.encode(e.name), size = e.data.size ?? e.data.byteLength;
    const lh = new DataView(new ArrayBuffer(30));
    lh.setUint32(0, 0x04034b50, true); lh.setUint16(4, 20, true); lh.setUint16(6, 0x0800, true);
    lh.setUint16(10, time, true); lh.setUint16(12, day, true); lh.setUint32(14, crcs[k], true);
    lh.setUint32(18, size, true); lh.setUint32(22, size, true); lh.setUint16(26, name.length, true);
    parts.push(new Uint8Array(lh.buffer), name, e.data);
    const big = force64 || offset >= U32;
    const ch = new DataView(new ArrayBuffer(46 + (big ? 12 : 0)));
    ch.setUint32(0, 0x02014b50, true); ch.setUint16(4, 45, true); ch.setUint16(6, big ? 45 : 20, true); ch.setUint16(8, 0x0800, true);
    ch.setUint16(12, time, true); ch.setUint16(14, day, true); ch.setUint32(16, crcs[k], true); ch.setUint32(20, size, true); ch.setUint32(24, size, true);
    ch.setUint16(28, name.length, true); ch.setUint16(30, big ? 12 : 0, true); ch.setUint32(42, big ? U32 : offset, true);
    if (big) { ch.setUint16(46, 1, true); ch.setUint16(48, 8, true); setU64(ch, 50, offset); }
    // (the extra field goes after the name)
    const head = new Uint8Array(ch.buffer, 0, 46), extra = new Uint8Array(ch.buffer, 46);
    central.push(head, name, extra);
    offset += 30 + name.length + size;
  });
  const cdSize = central.reduce((s, p) => s + p.length, 0), n = entries.length;
  const tail = [];
  const zip64 = force64 || n >= 0xffff || offset >= U32 || cdSize >= U32;
  if (zip64) {
    const z = new DataView(new ArrayBuffer(56 + 20));
    z.setUint32(0, 0x06064b50, true); setU64(z, 4, 44); z.setUint16(12, 45, true); z.setUint16(14, 45, true);
    setU64(z, 24, n); setU64(z, 32, n); setU64(z, 40, cdSize); setU64(z, 48, offset);
    z.setUint32(56, 0x07064b50, true); setU64(z, 64, offset + cdSize); z.setUint32(72, 1, true);
    tail.push(new Uint8Array(z.buffer));
  }
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, Math.min(n, 0xffff), true); end.setUint16(10, Math.min(n, 0xffff), true);
  end.setUint32(12, Math.min(cdSize, U32), true); end.setUint32(16, Math.min(offset, U32), true);
  if (zip64) { end.setUint16(8, 0xffff, true); end.setUint16(10, 0xffff, true); end.setUint32(12, U32, true); end.setUint32(16, U32, true); }
  tail.push(new Uint8Array(end.buffer));
  if (writable) {
    // Group headers and small tiles. Large binary arrays go straight to
    // storage in bounded writes instead of copying the entire project.
    // (every write a whole ArrayBuffer of its own: Safari's file writer has written views into
    // a bigger array as the whole array, and a Blob read back first is never stale)
    let pending = [], bytes = 0, written = 0;
    const put = async (chunk) => {
      const data = isBlob(chunk) ? await chunk.arrayBuffer() : chunk.slice().buffer;
      if (data.byteLength !== (chunk.size ?? chunk.byteLength)) throw new Error(`a part read back short (${data.byteLength} of ${chunk.size ?? chunk.byteLength} bytes)`);
      await writable.write(data);
      return data.byteLength;
    };
    const flush = async () => {
      if (!bytes) return;
      written += await put(new Blob(pending));
      onProgress(0.5 + 0.5 * Math.min(1, written / total));
      pending = []; bytes = 0;
    };
    const limit = 2 ** 20;
    for (const part of [...parts, ...central, ...tail]) {
      const size = part.size ?? part.byteLength;
      if (bytes + size > limit) await flush();
      if (size <= limit) { pending.push(part); bytes += size; continue; }
      for (let i = 0; i < size; i += limit) {
        written += await put(isBlob(part) ? part.slice(i, i + limit) : part.subarray(i, i + limit));
        onProgress(0.5 + 0.5 * Math.min(1, written / total));
      }
    }
    await flush();
    return written;
  }
  onProgress(1);
  return new Blob([...parts, ...central, ...tail], { type: mime });
}

/**
 * A zip in a File or Blob, read lazily: its directory now, each entry when asked for (stored entries
 * as slices of the file, without reading them). Returns { names, has(name), size(name),
 * blob(name, type), bytes(name), text(name) }.
 */
export async function openZipFile(file) {
  const len = file.size;
  if (len < 22) throw new Error('not a zip file');
  const tailLen = Math.min(len, 65557 + 20);
  const tail = new Uint8Array(await file.slice(len - tailLen).arrayBuffer());
  const tdv = new DataView(tail.buffer);
  let e = -1;
  for (let i = tail.length - 22; i >= 0; i--) if (tdv.getUint32(i, true) === 0x06054b50) { e = i; break; }
  if (e < 0) throw new Error('not a zip file');
  let n = tdv.getUint16(e + 10, true), cdSize = tdv.getUint32(e + 12, true), cdOff = tdv.getUint32(e + 16, true);
  if ((n === 0xffff || cdSize === U32 || cdOff === U32) && e >= 20 && tdv.getUint32(e - 20, true) === 0x07064b50) {
    const at = getU64(tdv, e - 12);
    const z = new DataView(await file.slice(at, at + 56).arrayBuffer());
    if (z.getUint32(0, true) !== 0x06064b50) throw new Error('the zip file is damaged');
    n = getU64(z, 32); cdSize = getU64(z, 40); cdOff = getU64(z, 48);
  }
  const cd = new Uint8Array(await file.slice(cdOff, cdOff + cdSize).arrayBuffer());
  const dv = new DataView(cd.buffer), dec = new TextDecoder();
  const entries = new Map();
  let p = 0;
  for (let k = 0; k < n; k++) {
    if (dv.getUint32(p, true) !== 0x02014b50) throw new Error('the zip file is damaged');
    const method = dv.getUint16(p + 10, true);
    let csize = dv.getUint32(p + 20, true), usize = dv.getUint32(p + 24, true), lho = dv.getUint32(p + 42, true);
    const nl = dv.getUint16(p + 28, true), xl = dv.getUint16(p + 30, true), cl = dv.getUint16(p + 32, true);
    const name = dec.decode(cd.subarray(p + 46, p + 46 + nl));
    // zip64: the fields that did not fit, in order
    for (let x = p + 46 + nl; x < p + 46 + nl + xl;) {
      const tag = dv.getUint16(x, true), sz = dv.getUint16(x + 2, true);
      if (tag === 1) {
        let q = x + 4;
        if (usize === U32) { usize = getU64(dv, q); q += 8; }
        if (csize === U32) { csize = getU64(dv, q); q += 8; }
        if (lho === U32) { lho = getU64(dv, q); q += 8; }
      }
      x += 4 + sz;
    }
    // (the data starts after the local header, whose name is the same and, in the files saved
    // here, has no extra field: checked on the first read)
    entries.set(name, { method, csize, usize, lho, nl, start: lho + 30 + nl, checked: false });
    p += 46 + nl + xl + cl;
  }
  const entry = (name) => {
    const en = entries.get(name);
    if (!en) throw new Error(`${name} is missing from the file`);
    return en;
  };
  const check = async (en) => {
    if (en.checked) return;
    const lh = new DataView(await file.slice(en.lho, en.lho + 30).arrayBuffer());
    if (lh.getUint32(0, true) !== 0x04034b50) throw new Error('the zip file is damaged');
    en.start = en.lho + 30 + lh.getUint16(26, true) + lh.getUint16(28, true);
    en.checked = true;
  };
  // (the first entry read checks the layout; when it holds, the rest are trusted unread)
  let trusted = null;
  const ready = async (en) => {
    if (trusted === null) { const guess = en.start; await check(en); trusted = en.start === guess; }
    else if (!trusted) await check(en);
  };
  const inflate = async (blob) => new Uint8Array(await new Response(blob.stream().pipeThrough(new DecompressionStream('deflate-raw'))).arrayBuffer());
  const api = {
    names: [...entries.keys()],
    has: (name) => entries.has(name),
    size: (name) => entry(name).usize,
    /** The entry as a Blob (a slice of the file when stored: nothing is read). */
    blobSync(name, type = '') {
      const en = entry(name);
      if (en.method !== 0 || trusted === false) return null;
      return file.slice(en.start, en.start + en.csize, type);
    },
    async blob(name, type = '') {
      const en = entry(name);
      await ready(en);
      const raw = file.slice(en.start, en.start + en.csize, type);
      if (en.method === 0) return raw;
      if (en.method === 8) return new Blob([await inflate(raw)], { type });
      throw new Error(`${name}: compression ${en.method} is not supported`);
    },
    async bytes(name) { return new Uint8Array(await (await api.blob(name)).arrayBuffer()); },
    async text(name) { return (await api.blob(name)).text(); },
    get trusted() { return trusted; },
  };
  return api;
}

// ---------------- the project ----------------

const TILE_EXT = { 'image/webp': 'webp', 'image/png': 'png', 'image/jpeg': 'jpg' };
const EXT_TILE = { webp: 'image/webp', png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg' };

/** What a photo's check keeps in a project file: its numbers and thumbnail (no grey copy, no keypoints). */
function prepLite(p) {
  const { w, h, s, expo, sharp, energy, decodedW, decodedH, thumb, matchSize } = p;
  return { w, h, s, expo, sharp, energy, decodedW, decodedH, thumb, size: matchSize ?? p.size };
}

/** The parts of a project that are saved (see Project in pipeline.js). */
const STATE_KEYS = ['ds', 'analysis', 'recon', 'map', 'area', 'gcps', 'gcpCrs', 'gcpOverride', 'gcpAccuracy', 'seamEdits', 'alignKey', 'renderOpts', 'stage'];
/** The 3D caches that are saved (see model3d.js): a training run in progress is not. */
const CACHE_KEYS = ['mesh', 'tex', 'cloud', 'fullMesh', 'solid', 'fullTex', 'splats'];

/** A canvas as a JPEG (textures have no transparency). */
async function canvasJPEG(cv, quality = 0.92) {
  if (typeof ImageBitmap !== 'undefined' && cv instanceof ImageBitmap) {
    const c = new OffscreenCanvas(cv.width, cv.height);
    c.getContext('2d').drawImage(cv, 0, 0);
    cv = c;
  }
  if (cv.convertToBlob) return cv.convertToBlob({ type: 'image/jpeg', quality });
  return new Promise((res, rej) => cv.toBlob((b) => (b ? res(b) : rej(new Error('could not save a texture'))), 'image/jpeg', quality));
}

/**
 * The project as a project file (a Blob). ui: the app's settings to keep with it (plain data).
 * onProgress(what, fraction).
 */
export async function saveProject(project, ui = {}, onProgress = () => {}) {
  const c3 = project.cache3d || {}, cache3d = {};
  for (const k of CACHE_KEYS) if (c3[k]) cache3d[k] = c3[k];
  const state = { prep: new Map([...project.prep].map(([id, p]) => [id, prepLite(p)])), cache3d };
  for (const k of STATE_KEYS) state[k] = project[k];
  const bins = [], blobs = [], images = [];
  onProgress('Gathering the project', 0);
  const { json, classes } = encodeGraph({ state, ui }, {
    addBin: (u8) => bins.push(u8) - 1,
    addBlob: (b) => blobs.push(b) - 1,
    addImage: (cv) => images.push(cv) - 1,
  });
  const tiles = [...project.store.tiles].map(([key, b]) => [key, b]);
  const head = {
    format: PROJECT_FORMAT, version: PROJECT_VERSION, saved: new Date().toISOString(), app: ui.app || '',
    photos: project.ds?.images?.length || 0, tiles: tiles.length, bins: bins.length, blobs: blobs.length, images: images.map((c) => [c.width, c.height]), classes,
    data: json,
  };
  const entries = [{ name: 'project.json', data: new TextEncoder().encode(JSON.stringify(head)) }];
  bins.forEach((u8, i) => entries.push({ name: `bin/${i}`, data: u8 }));
  blobs.forEach((b, i) => entries.push({ name: `blob/${i}`, data: b }));
  for (let i = 0; i < images.length; i++) {
    onProgress('Saving the textures', i / images.length);
    entries.push({ name: `img/${i}.jpg`, data: await canvasJPEG(images[i]) });
  }
  for (const [key, b] of tiles) entries.push({ name: `tiles/${key}.${TILE_EXT[b.type] || 'bin'}`, data: b });
  // (not application/zip: Safari would add .zip to the name)
  const lowMemory = !!(project.mobile || project.lowMem);
  const options = { mime: 'application/octet-stream', lowMemory, onProgress: f => onProgress('Writing the project file', f) };
  const temp = lowMemory && await temporaryArchive();
  let blob, note = '';
  if (temp) {
    try {
      const size = await writeZipParts(entries, { ...options, writable: temp.writer });
      await temp.writer.close();
      blob = await temp.handle.getFile();
      // (a just-closed file can still show its old size for a moment)
      for (let k = 0; k < 5 && blob.size !== size; k++) { await new Promise((r) => setTimeout(r, 200 * (k + 1))); blob = await temp.handle.getFile(); }
      if (blob.size !== size) throw Error(`Incomplete project file (${size} bytes written, the file holds ${blob.size})`);
    } catch (err) {
      await temp.writer.abort().catch(() => {});
      await temp.remove();
      // (the way saves were made before: the file put together in the browser's memory, by reference)
      note = `The project could not be written to the device's storage first (${err.message}), so it was put together in memory instead.`;
      onProgress('Writing the project file', 0);
      try { blob = await writeZipParts(entries, options); } catch (e2) {
        throw Error(`Could not write the project file. Check available space. ${err.message}; then: ${e2.message}`);
      }
    }
    // Give the browser time to consume the file-backed download URL.
    if (!note) setTimeout(temp.remove, 180000);
  } else blob = await writeZipParts(entries, options);
  return { blob, classes, tiles: tiles.length, size: blob.size, note };
}

/** A picture (a Blob) as a canvas the size it was saved. */
async function canvasOf(blob, w, h) {
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const c = typeof document !== 'undefined' ? Object.assign(document.createElement('canvas'), { width: w || bmp.width, height: h || bmp.height }) : new OffscreenCanvas(w || bmp.width, h || bmp.height);
  c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
  bmp.close();
  return c;
}

/** Map with at most `limit` jobs at once. */
async function eachLimit(list, limit, fn) {
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(limit, list.length) }, async () => { for (let k = next++; k < list.length; k = next++) await fn(list[k], k); }));
}

/**
 * Open a project file into a fresh project (Project.reset() first): its state, the map's tiles (as
 * slices of the file) and the 3D caches. Returns { ui, head }. onProgress(what, fraction).
 */
export async function loadProject(project, file, onProgress = () => {}) {
  onProgress('Opening the project file', 0);
  const z = await openZipFile(file);
  if (!z.has('project.json')) throw new Error('this is not a project file (no project.json in it)');
  const head = JSON.parse(await z.text('project.json'));
  if (head.format !== PROJECT_FORMAT) throw new Error('this is not an OrthoMapper project file');
  if (head.version > PROJECT_VERSION) throw new Error('this project file is from a newer version of the app: reload the page to update it');
  // the arrays and pictures (a few at a time), then the state
  const bins = new Array(head.bins), imgs = new Map();
  head.images ||= [];
  const total = Array.from({ length: head.bins }, (_, i) => z.size(`bin/${i}`)).reduce((a, b) => a + b, 0) || 1;
  let got = 0;
  await eachLimit(Array.from({ length: head.bins }, (_, i) => i), project.mobile || project.lowMem ? 1 : 6, async (i) => {
    const b = await z.blob(`bin/${i}`);
    bins[i] = await b.arrayBuffer();
    got += b.size;
    onProgress('Reading the 3D models and surfaces', got / total);
  });
  onProgress('Reading the textures', 0);
  await eachLimit(head.images.map((wh, i) => [i, wh]), project.mobile || project.lowMem ? 1 : 2, async ([i, [w, h]]) => { imgs.set(i, await canvasOf(await z.blob(`img/${i}.jpg`, 'image/jpeg'), w, h)); });
  const blobs = new Array(head.blobs);
  for (let i = 0; i < head.blobs; i++) blobs[i] = z.blobSync(`blob/${i}`) || await z.blob(`blob/${i}`);
  const { state, ui } = decodeGraph(head.data, {
    bin: (i, T) => (T ? new T(bins[i]) : bins[i]),
    blob: (i, type) => (type && blobs[i].type !== type ? blobs[i].slice(0, blobs[i].size, type) : blobs[i]),
    image: (i) => imgs.get(i),
  });
  for (const k of STATE_KEYS) if (k in state) project[k] = state[k];
  project.gcps ||= [];
  project.seamEdits ||= [];
  // the photos' checks: numbers and thumbnails only (lite: their grey copies are made again when needed)
  project.prep = new Map([...(state.prep || [])].map(([id, p]) => [id, { ...p, lite: true, thumbURL: p.thumb ? URL.createObjectURL(p.thumb) : null }]));
  project.cache3d = state.cache3d && Object.keys(state.cache3d).length ? state.cache3d : null;
  // the map's tiles: slices of the file
  onProgress('Reading the map', 0);
  for (const name of z.names) {
    if (!name.startsWith('tiles/')) continue;
    const m = /^tiles\/(\d+)\/(\d+)\/(\d+)\.(\w+)$/.exec(name);
    if (!m) continue;
    const type = EXT_TILE[m[4]] || '';
    project.store.set(+m[1], +m[2], +m[3], z.blobSync(name, type) || await z.blob(name, type));
  }
  project.opened = { name: file.name, saved: head.saved };
  onProgress('Opened', 1);
  return { ui: ui || {}, head };
}

// Use a private scratch file on phones where file-backed downloads are available.
async function temporaryArchive() {
  let remove;
  try {
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle('om-save-temp', { create: true });
    for await (const key of dir.keys()) {
      if (Number(key.split('-')[0]) < Date.now() - 86400000) await dir.removeEntry(key).catch(() => {});
    }
    const name = Date.now() + '-' + crypto.randomUUID() + '.omproj';
    const handle = await dir.getFileHandle(name, { create: true });
    remove = () => dir.removeEntry(name).catch(() => {});
    const writer = handle.createWritable ? await handle.createWritable() : await workerWriter(name);
    return { writer, handle, remove };
  } catch {
    await remove?.();
    return null;
  }
}

// Transfer only private copies. The source arrays still belong to the project.
async function workerWriter(name) {
  const worker = new Worker(new URL('./archiveWriter.js', import.meta.url), { type: 'module' });
  const send = (data, transfer = []) => new Promise((resolve, reject) => {
    worker.onerror = e => reject(new Error(e.message || 'Archive worker failed'));
    worker.onmessage = e => e.data ? reject(new Error(e.data)) : resolve();
    worker.postMessage(data, transfer);
  });
  try { await send({name}); } catch (err) { worker.terminate(); throw err; }
  return {
    async write(part) {
      const bytes = isBlob(part) ? await part.arrayBuffer() : part.slice().buffer;
      await send(bytes, [bytes]);
    },
    async close() { try { await send({close:true}); } finally { worker.terminate(); } },
    async abort() { worker.terminate(); }
  };
}
