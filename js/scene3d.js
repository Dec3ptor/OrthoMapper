// The 3D view's scenes: what it shows (a model, points, splats, heights, an ortho map) and where
// that is on the Earth, saved to and read from files; and the pieces the view needs around a model
// (heights from a mesh or points, picking with a ray, the ground around it, map tiles).
//
// A scene file (.om3d) is a zip: manifest.json (what is in it, and its place: a local east-north-up
// frame, see geo.js LocalFrame, with x and y of the model relative to an origin) and the arrays as
// raw little-endian binaries, the pictures as JPEG. The app's own 3D downloads open too (GLB, PLY:
// a model, points or Gaussian splats; LAS), placed by the UTM coordinates written in them; files
// from elsewhere open where they are, without a place on the Earth (and so without surroundings).
import { writeZip, readZip } from './zip.js';
import { LocalFrame, fromUTM, toUTM, utmZone, lonLatToPx } from './geo.js';
import { readGLB } from './meshio.js';
import { SF, SH0, HF, turnSH } from './splat.js';
import { projectionFor } from './proj.js';

export const SCENE_FORMAT = 'orthomapper-3d-scene';

const bytesOf = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
/** Typed array over zip bytes (copied when not aligned). */
const view = (T, u8) => {
  if (!u8) return null;
  const b = u8.byteOffset % T.BYTES_PER_ELEMENT ? u8.slice() : u8;
  return new T(b.buffer, b.byteOffset, Math.floor(b.byteLength / T.BYTES_PER_ELEMENT));
};

/**
 * A scene to a .om3d file. s: { name, frame: { lat0, lon0, h0 } | null, heights ('takeoff' | 'gcp' |
 * 'file'), kind, mesh?: { pos, uv, idx, nv, nt, bounds, origin, step, tolerance }, texJPEG?
 * (Uint8Array), points?: { pos, col, n, dense, full, cell, origin }, splats?: { S, n, H? (the angle term) }, surface?:
 * { x0, y0, cell, w, h, z }, ortho?: { jpeg, alpha (Uint8Array w × h, or null), w, h, grid: { x0,
 * y0, x1, y1, n, uv }, name } }. Returns a Blob.
 */
export async function writeScene(s) {
  const files = [];
  const m = { format: SCENE_FORMAT, version: 1, name: s.name || 'scene', created: new Date().toISOString(), frame: s.frame || null, heights: s.heights || 'file', kind: s.kind || 'model' };
  const M = s.mesh;
  if (M) {
    m.mesh = { nv: M.nv, nt: M.nt, bounds: M.bounds, origin: M.origin, step: M.step || 0, tolerance: M.tolerance || 0 };
    files.push({ name: 'mesh/pos.f32', data: bytesOf(M.pos.subarray(0, 3 * M.nv)) }, { name: 'mesh/idx.u32', data: bytesOf(M.idx.subarray(0, 3 * M.nt)) });
    if (M.uv) files.push({ name: 'mesh/uv.f32', data: bytesOf(M.uv.subarray(0, 2 * M.nv)) });
    if (s.texJPEG) { m.mesh.texture = 'mesh/texture.jpg'; files.push({ name: 'mesh/texture.jpg', data: s.texJPEG }); }
  }
  const P = s.points;
  if (P) {
    m.points = { n: P.n, dense: !!P.dense, full: !!P.full, cell: P.cell || 0.1, origin: P.origin };
    files.push({ name: 'points/pos.f32', data: bytesOf(P.pos.subarray(0, 3 * P.n)) }, { name: 'points/col.u8', data: bytesOf(P.col.subarray(0, 4 * P.n)) });
  }
  if (s.splats) {
    m.splats = { n: s.splats.n, floats: SF, quality: s.splats.quality || null, sh: !!s.splats.H };
    files.push({ name: 'splats/splats.f32', data: bytesOf(s.splats.S.subarray(0, SF * s.splats.n)) });
    if (s.splats.H) files.push({ name: 'splats/sh.f32', data: bytesOf(s.splats.H.subarray(0, HF * s.splats.n)) });
  }
  const H = s.surface;
  if (H) {
    m.surface = { x0: H.x0, y0: H.y0, cell: H.cell, w: H.w, h: H.h };
    files.push({ name: 'surface/z.f32', data: bytesOf(H.z.subarray(0, H.w * H.h)), compress: true });
  }
  const O = s.ortho;
  if (O) {
    m.ortho = { name: O.name || 'ortho', w: O.w, h: O.h, grid: { x0: O.grid.x0, y0: O.grid.y0, x1: O.grid.x1, y1: O.grid.y1, n: O.grid.n } };
    files.push({ name: 'ortho/image.jpg', data: O.jpeg }, { name: 'ortho/grid.f32', data: bytesOf(O.grid.uv) });
    if (O.alpha) files.push({ name: 'ortho/alpha.u8', data: O.alpha, compress: true });
  }
  files.unshift({ name: 'manifest.json', data: JSON.stringify(m, null, 1), compress: true });
  files.push({ name: 'readme.txt', compress: true, data: `A 3D scene from OrthoMapper: open it in OrthoMapper's 3D view (3D view, Open).\nmanifest.json says what is here. Arrays are little-endian: x, y relative to the origin, metres east and north in a local frame at the latitude and longitude given (frame), z up.\n` });
  return writeZip(files, { compress: false, mime: 'application/octet-stream' });
}

/**
 * A .om3d file back: { name, frame, heights, kind, mesh, texBlob, points, splats, surface, ortho:
 * { blob, alpha, w, h, grid, name } } (the pictures as Blobs: the view decodes them).
 */
export async function readScene(buffer) {
  const z = await readZip(buffer);
  const mj = z.get('manifest.json');
  if (!mj) throw new Error('This is not an OrthoMapper 3D scene (no manifest.json)');
  const m = JSON.parse(new TextDecoder().decode(mj));
  if (m.format !== SCENE_FORMAT) throw new Error('This is not an OrthoMapper 3D scene');
  if (m.version > 1) throw new Error('This 3D scene was saved by a newer version of the app: reload the page to update it');
  const out = { name: m.name, frame: m.frame, heights: m.heights, kind: m.kind };
  if (m.mesh) {
    const M = m.mesh;
    out.mesh = { pos: view(Float32Array, z.get('mesh/pos.f32')), idx: view(Uint32Array, z.get('mesh/idx.u32')), uv: view(Float32Array, z.get('mesh/uv.f32')), nv: M.nv, nt: M.nt, bounds: M.bounds, origin: M.origin, step: M.step, tolerance: M.tolerance };
    if (!out.mesh.uv) out.mesh.uv = new Float32Array(2 * M.nv);
    if (M.texture && z.get(M.texture)) out.texBlob = new Blob([z.get(M.texture)], { type: 'image/jpeg' });
  }
  if (m.points) out.points = { ...m.points, pos: view(Float32Array, z.get('points/pos.f32')), col: view(Uint8Array, z.get('points/col.u8')) };
  if (m.splats) {
    if (m.splats.floats !== SF) throw new Error('These splats were saved in a different layout: reload the page to update the app');
    out.splats = { n: m.splats.n, S: view(Float32Array, z.get('splats/splats.f32')), quality: m.splats.quality, H: (m.splats.sh && view(Float32Array, z.get('splats/sh.f32'))) || null };
  }
  if (m.surface) out.surface = { ...m.surface, z: view(Float32Array, z.get('surface/z.f32')) };
  if (m.ortho) {
    const O = m.ortho;
    out.ortho = { name: O.name, w: O.w, h: O.h, blob: new Blob([z.get('ortho/image.jpg')], { type: 'image/jpeg' }), alpha: z.get('ortho/alpha.u8') || null, grid: { ...O.grid, uv: view(Float32Array, z.get('ortho/grid.f32')) } };
  }
  return out;
}

// ---------------- places ----------------

/**
 * A grid's coordinates (x, y; inv(x, y) → [lat, lon]) to a local frame: a quadratic fit over the
 * box [x0, y0, x1, y1] (well under a millimetre over a few km). Returns { frame, f(x, y, out) }; the
 * frame at the box's centre unless given.
 */
export function gridToLocal(inv, [x0, y0, x1, y1], frame = null) {
  if (!frame) { const [la, lo] = inv((x0 + x1) / 2, (y0 + y1) / 2); frame = new LocalFrame(la, lo, 0); }
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, rows = [];
  for (let i = 0; i <= 4; i++) for (let j = 0; j <= 4; j++) {
    const x = x0 + ((x1 - x0) * i) / 4, y = y0 + ((y1 - y0) * j) / 4, [la, lo] = inv(x, y), e = frame.toENU(la, lo, 0);
    rows.push([x - cx, y - cy, e[0], e[1]]);
  }
  const basis = (x, y) => [1, x, y, x * x, x * y, y * y];
  const solve = (col) => {
    const A = Array.from({ length: 6 }, () => new Float64Array(7));
    for (const r of rows) { const b = basis(r[0], r[1]); for (let a = 0; a < 6; a++) { for (let c = 0; c < 6; c++) A[a][c] += b[a] * b[c]; A[a][6] += b[a] * r[col]; } }
    for (let c = 0; c < 6; c++) {
      let p = c; for (let q = c + 1; q < 6; q++) if (Math.abs(A[q][c]) > Math.abs(A[p][c])) p = q;
      [A[c], A[p]] = [A[p], A[c]];
      if (Math.abs(A[c][c]) < 1e-30) continue;
      for (let q = 0; q < 6; q++) if (q !== c) { const k = A[q][c] / A[c][c]; for (let t = c; t <= 6; t++) A[q][t] -= k * A[c][t]; }
    }
    return A.map((row, c) => (row[c] ? row[6] / row[c] : 0));
  };
  const X = solve(2), Y = solve(3);
  return {
    frame,
    f(x, y, out = [0, 0]) {
      const u = x - cx, v = y - cy, uu = u * u, uv = u * v, vv = v * v;
      out[0] = X[0] + X[1] * u + X[2] * v + X[3] * uu + X[4] * uv + X[5] * vv;
      out[1] = Y[0] + Y[1] * u + Y[2] * v + Y[3] * uu + Y[4] * uv + Y[5] * vv;
      return out;
    },
  };
}

/** What the app writes in its files: the EPSG code, the offset and what the heights are. */
export function readNotes(lines) {
  const t = lines.join('\n');
  const epsg = +(t.match(/EPSG:(\d{4,5})/)?.[1] || 0) || null;
  const off = t.match(/offset\s+(-?[\d.]+)\s+(-?[\d.]+)(?:\s+(-?[\d.]+))?/);
  const heights = /ground control/i.test(t) ? 'gcp' : /take-off/i.test(t) ? 'takeoff' : 'file';
  return { epsg, offset: off ? [+off[1], +off[2], +(off[3] || 0)] : [0, 0, 0], heights };
}

/** Points [x, y, z] (in the file's grid, less offset) to the local frame, in place: returns the frame. */
function placeXY(pos, n, epsg, offset, stride = 3) {
  const proj = epsg ? projectionFor(epsg) : null;
  if (!proj?.inv || proj.geographic) return null;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < n; i++) { const x = pos[stride * i], y = pos[stride * i + 1]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (!(x1 >= x0)) return null;
  const [E0, N0] = offset;
  const T = gridToLocal((x, y) => proj.inv(x + E0, y + N0), [x0, y0, x1, y1]), o = [0, 0];
  for (let i = 0; i < n; i++) { T.f(pos[stride * i], pos[stride * i + 1], o); pos[stride * i] = o[0]; pos[stride * i + 1] = o[1]; }
  return T.frame.toJSON();
}

/** Bounds [x0, y0, x1, y1] of points (stride floats each). */
export function boundsOf(pos, n, stride = 3) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < n; i++) { const x = pos[stride * i], y = pos[stride * i + 1]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  return n ? [x0, y0, x1, y1] : [0, 0, 0, 0];
}

/** A mesh in absolute local coordinates → relative to the middle of its box (as the view keeps them). */
function centred(pos, nv) {
  const b = boundsOf(pos, nv), ox = Math.round((b[0] + b[2]) / 2), oy = Math.round((b[1] + b[3]) / 2);
  for (let i = 0; i < nv; i++) { pos[3 * i] -= ox; pos[3 * i + 1] -= oy; }
  return { bounds: b, origin: [ox, oy] };
}

/** The usual spacing of a mesh's corners (from its area and triangle count). */
const spacing = (b, nt) => Math.max(0.01, Math.sqrt(((b[2] - b[0]) * (b[3] - b[1]) || 1) / Math.max(1, nt / 2)));

// ---------------- the app's files (and others like them) ----------------

/** A .glb: the first mesh (all its parts), its texture, placed by the app's notes when it has them. */
export function readModelGLB(buf, name = 'model') {
  const { json, bin } = readGLB(buf);
  const acc = (i) => {
    const a = json.accessors[i], bv = json.bufferViews[a.bufferView], comps = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }[a.type];
    const T = { 5126: Float32Array, 5125: Uint32Array, 5123: Uint16Array, 5121: Uint8Array }[a.componentType];
    if (!T) throw new Error('This .glb stores its numbers in a way the app does not read');
    const off = (bv.byteOffset || 0) + (a.byteOffset || 0), stride = bv.byteStride || comps * T.BYTES_PER_ELEMENT;
    const out = new (T === Float32Array ? Float32Array : Uint32Array)(a.count * comps), dv = new DataView(bin);
    const get = { 5126: (o) => dv.getFloat32(o, true), 5125: (o) => dv.getUint32(o, true), 5123: (o) => dv.getUint16(o, true), 5121: (o) => dv.getUint8(o) }[a.componentType];
    for (let k = 0; k < a.count; k++) for (let c = 0; c < comps; c++) out[k * comps + c] = get(off + k * stride + c * T.BYTES_PER_ELEMENT);
    return out;
  };
  const prims = (json.meshes?.[0]?.primitives || []).filter((p) => p.attributes?.POSITION != null && (p.mode ?? 4) === 4);
  if (!prims.length) throw new Error('This .glb has no triangles');
  const P = [], U = [], I = [];
  let nv = 0;
  for (const p of prims) {
    const pos = acc(p.attributes.POSITION), k = pos.length / 3;
    P.push(pos); U.push(p.attributes.TEXCOORD_0 != null ? acc(p.attributes.TEXCOORD_0) : new Float32Array(2 * k));
    const idx = p.indices != null ? acc(p.indices) : Uint32Array.from({ length: k }, (_, i) => i);
    I.push(idx.map((v) => v + nv));
    nv += k;
  }
  const join = (arrs, T) => { const o = new T(arrs.reduce((s, a) => s + a.length, 0)); let q = 0; for (const a of arrs) { o.set(a, q); q += a.length; } return o; };
  const G = join(P, Float32Array), uv = join(U, Float32Array), idx = join(I, Uint32Array);
  // glTF is y up, z south: to x east, y north, z up
  const pos = new Float32Array(3 * nv);
  for (let i = 0; i < nv; i++) { pos[3 * i] = G[3 * i]; pos[3 * i + 1] = -G[3 * i + 2]; pos[3 * i + 2] = G[3 * i + 1]; }
  const ex = json.asset?.extras || {}, notes = readNotes([ex.crs || '', ...(ex.notes || [])]);
  if (ex.offset) notes.offset = ex.offset;
  const frame = placeXY(pos, nv, notes.epsg, notes.offset);
  const { bounds, origin } = centred(pos, nv);
  const mesh = { pos, uv, idx, nv, nt: idx.length / 3, bounds, origin, step: spacing(bounds, idx.length / 3), tolerance: 0 };
  let texBlob = null;
  const im = json.images?.[0];
  if (im && im.bufferView != null && prims[0].material != null) {
    const bv = json.bufferViews[im.bufferView];
    texBlob = new Blob([new Uint8Array(bin, bv.byteOffset || 0, bv.byteLength)], { type: im.mimeType || 'image/jpeg' });
  }
  return { name, kind: 'model', frame, heights: frame ? notes.heights : 'file', mesh, texBlob };
}

const PLY_TYPES = {
  char: ['getInt8', 1], int8: ['getInt8', 1], uchar: ['getUint8', 1], uint8: ['getUint8', 1], short: ['getInt16', 2], int16: ['getInt16', 2],
  ushort: ['getUint16', 2], uint16: ['getUint16', 2], int: ['getInt32', 4], int32: ['getInt32', 4], uint: ['getUint32', 4], uint32: ['getUint32', 4],
  float: ['getFloat32', 4], float32: ['getFloat32', 4], double: ['getFloat64', 8], float64: ['getFloat64', 8],
};

/**
 * A .ply: Gaussian splats (the 3D Gaussian splatting layout), a mesh (with vertex colours as points
 * too) or points. maxPoints: the most points kept (an even spread).
 */
export function readPLYFile(buf, name = 'model', maxPoints = 6e6) {
  const bytes = new Uint8Array(buf), txt = new TextDecoder().decode(bytes.subarray(0, Math.min(bytes.length, 65536)));
  const end = txt.indexOf('end_header');
  if (!txt.startsWith('ply') || end < 0) throw new Error('This is not a .ply file');
  const lines = txt.slice(0, end).split(/\r?\n/), comments = [], elements = [];
  let fmt = 'ascii';
  for (const l of lines) {
    const p = l.trim().split(/\s+/);
    if (p[0] === 'format') fmt = p[1];
    else if (p[0] === 'comment' || p[0] === 'obj_info') comments.push(l.slice(l.indexOf(p[0]) + p[0].length + 1));
    else if (p[0] === 'element') elements.push({ name: p[1], n: +p[2], props: [] });
    else if (p[0] === 'property') elements.at(-1)?.props.push(p[1] === 'list' ? { name: p[4], list: true, count: p[2], type: p[3] } : { name: p[2], type: p[1] });
  }
  const headLen = new TextEncoder().encode(txt.slice(0, end + 10)).length + (bytes[new TextEncoder().encode(txt.slice(0, end + 10)).length] === 13 ? 2 : 1);
  if (fmt === 'binary_big_endian') throw new Error('Big-endian .ply files are not supported');
  const le = true, dv = new DataView(buf);
  const V = elements.find((e) => e.name === 'vertex'), F = elements.find((e) => e.name === 'face');
  if (!V) throw new Error('This .ply has no vertices');
  const notes = readNotes(comments), vp = V.props.map((p) => p.name);
  // read every element into columns
  let o = headLen;
  const cols = {};
  let tokens = null, ti = 0;
  if (fmt === 'ascii') tokens = new TextDecoder().decode(bytes.subarray(headLen)).split(/\s+/).filter(Boolean);
  const num = (type) => {
    if (tokens) return +tokens[ti++];
    const [g, s] = PLY_TYPES[type] || PLY_TYPES.float, v = dv[g](o, le);
    o += s;
    return v;
  };
  for (const e of elements) {
    if (e === V) {
      for (const p of e.props) cols[p.name] = new Float32Array(e.n);
      const fixed = !tokens && e.props.every((p) => !p.list);
      if (fixed) {
        // (the usual case: a fixed record)
        const offs = [], size = e.props.reduce((s, p) => { offs.push(s); return s + PLY_TYPES[p.type][1]; }, 0);
        const getters = e.props.map((p) => dv[PLY_TYPES[p.type][0]].bind(dv));
        for (let i = 0; i < e.n; i++) for (let k = 0; k < e.props.length; k++) cols[e.props[k].name][i] = getters[k](o + i * size + offs[k], le);
        o += size * e.n;
      } else for (let i = 0; i < e.n; i++) for (const p of e.props) { if (p.list) { const c = num(p.count); for (let k = 0; k < c; k++) num(p.type); } else cols[p.name][i] = num(p.type); }
    } else if (e === F) {
      const tris = [];
      for (let i = 0; i < e.n; i++) for (const p of e.props) {
        if (!p.list) { num(p.type); continue; }
        const c = num(p.count), ids = [];
        for (let k = 0; k < c; k++) ids.push(num(p.type));
        if (p.name === 'vertex_indices' || p.name === 'vertex_index') for (let k = 1; k + 1 < c; k++) tris.push(ids[0], ids[k], ids[k + 1]);
      }
      cols.__faces = Uint32Array.from(tris);
    } else {
      // (other elements: skipped)
      for (let i = 0; i < e.n; i++) for (const p of e.props) { if (p.list) { const c = num(p.count); for (let k = 0; k < c; k++) num(p.type); } else num(p.type); }
    }
  }
  const n = V.n, x = cols.x, y = cols.y, zc = cols.z;
  if (!x || !y || !zc) throw new Error('This .ply has no x, y, z');
  if (vp.includes('f_dc_0')) {
    // Gaussian splats
    const S = new Float32Array(SF * n), at = (k) => cols[k] || null;
    const src = ['x', 'y', 'z', 'opacity', 'scale_0', 'scale_1', 'scale_2', null, 'rot_0', 'rot_1', 'rot_2', 'rot_3', 'f_dc_0', 'f_dc_1', 'f_dc_2'].map((k) => (k ? at(k) : null));
    for (let i = 0; i < n; i++) for (let k = 0; k < 15; k++) if (src[k]) S[SF * i + k] = k >= 12 ? src[k][i] * SH0 + 0.5 : src[k][i];
    // (the angle term: f_rest by colour, the first three of each, degree 1)
    const rest = vp.filter((p) => /^f_rest_\d+$/.test(p)).length, per = rest / 3;
    let H = null;
    if (rest >= 9 && Number.isInteger(per)) {
      H = new Float32Array(HF * n);
      for (let ch = 0; ch < 3; ch++) for (let j = 0; j < 3; j++) { const c = at(`f_rest_${ch * per + j}`); if (c) for (let i = 0; i < n; i++) H[HF * i + 4 * j + ch] = c[i]; }
    }
    const frame = placeSplats(S, n, notes, H);
    let b = boundsOf(S, n, SF);
    const origin = [Math.round((b[0] + b[2]) / 2), Math.round((b[1] + b[3]) / 2)];
    return { name, kind: 'splats', frame, heights: frame ? notes.heights : 'file', splats: { S, n, H }, origin, bounds: b };
  }
  const hasCol = !!(cols.red && cols.green && cols.blue);
  const colour = (i, out, q) => { out[q] = hasCol ? cols.red[i] : 200; out[q + 1] = hasCol ? cols.green[i] : 200; out[q + 2] = hasCol ? cols.blue[i] : 200; out[q + 3] = 255; };
  const pos = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { pos[3 * i] = x[i]; pos[3 * i + 1] = y[i]; pos[3 * i + 2] = zc[i]; }
  const frame = placeXY(pos, n, notes.epsg, notes.offset);
  const heights = frame ? notes.heights : 'file';
  if (cols.__faces?.length) {
    const { bounds, origin } = centred(pos, n), idx = cols.__faces;
    const mesh = { pos, uv: new Float32Array(2 * n), idx, nv: n, nt: idx.length / 3, bounds, origin, step: spacing(bounds, idx.length / 3), tolerance: 0 };
    const out = { name, kind: 'model', frame, heights, mesh };
    if (hasCol) { const col = new Uint8Array(4 * n); for (let i = 0; i < n; i++) colour(i, col, 4 * i); out.points = { pos: pos.slice(), col, n, dense: true, cell: mesh.step / 2, origin }; }
    return out;
  }
  return { name, kind: 'points', frame, heights, points: pointsFrom(pos, n, colour, maxPoints) };
}

/** Points kept (at most maxN, an even spread), relative to the middle of their box. */
function pointsFrom(pos, n, colour, maxN) {
  const keep = Math.min(n, Math.floor(maxN)), P = new Float32Array(3 * keep), col = new Uint8Array(4 * keep);
  const b = boundsOf(pos, n), ox = Math.round((b[0] + b[2]) / 2), oy = Math.round((b[1] + b[3]) / 2);
  let m = 0, acc = 0;
  for (let i = 0; i < n && m < keep; i++) {
    acc += keep;
    if (acc < n) continue;
    acc -= n;
    P[3 * m] = pos[3 * i] - ox; P[3 * m + 1] = pos[3 * i + 1] - oy; P[3 * m + 2] = pos[3 * i + 2];
    colour(i, col, 4 * m);
    m++;
  }
  const area = Math.max(1, (b[2] - b[0]) * (b[3] - b[1]));
  return { pos: P.subarray(0, 3 * m), col: col.subarray(0, 4 * m), n: m, dense: true, cell: Math.sqrt(area / Math.max(1, m)), origin: [ox, oy], bounds: b };
}

/** Splats from the app's .ply (UTM less an offset, turned to the grid) back to a local frame. */
function placeSplats(S, n, notes, H = null) {
  const proj = notes.epsg ? projectionFor(notes.epsg) : null;
  if (!proj?.inv || proj.geographic) return null;
  const pos = new Float64Array(3 * n);
  for (let i = 0; i < n; i++) { pos[3 * i] = S[SF * i]; pos[3 * i + 1] = S[SF * i + 1]; }
  const frameJ = placeXY(pos, n, notes.epsg, notes.offset);
  if (!frameJ) return null;
  // the grid's turn and scale at the middle (as the download wrote them): undone
  const b = boundsOf(S, n, SF), [E0, N0] = notes.offset, frame = LocalFrame.fromJSON(frameJ);
  const ex = (b[0] + b[2]) / 2 + E0, ny = (b[1] + b[3]) / 2 + N0, [la, lo] = proj.inv(ex, ny), [la1, lo1] = proj.inv(ex + 1, ny);
  const e0 = frame.toENU(la, lo, 0), e1 = frame.toENU(la1, lo1, 0);
  // a metre east in the grid is (e1 - e0) in the frame: the frame's east is turned by -angle in the grid
  const turn = -Math.atan2(e1[1] - e0[1], e1[0] - e0[0]), lk = -Math.log(Math.hypot(e1[0] - e0[0], e1[1] - e0[1]));
  const cw = Math.cos(-turn / 2), sw = Math.sin(-turn / 2);
  if (H) H.set(turnSH(H, n, -turn)); // (the angle term turned the same way)
  for (let i = 0; i < n; i++) {
    const o = SF * i;
    S[o] = pos[3 * i]; S[o + 1] = pos[3 * i + 1];
    S[o + 4] -= lk; S[o + 5] -= lk; S[o + 6] -= lk;
    const w = S[o + 8], x = S[o + 9], y = S[o + 10], z = S[o + 11];
    S[o + 8] = cw * w - sw * z; S[o + 9] = cw * x - sw * y; S[o + 10] = cw * y + sw * x; S[o + 11] = cw * z + sw * w;
  }
  return frameJ;
}

/** A .las (uncompressed; LAZ is not read): points with their colours, placed by its EPSG code. */
export function readLASFile(buf, name = 'points', maxPoints = 6e6) {
  const dv = new DataView(buf), sig = String.fromCharCode(...new Uint8Array(buf, 0, 4));
  if (sig !== 'LASF') throw new Error('This is not a LAS file');
  const fmt = dv.getUint8(104) & 63, len = dv.getUint16(105, true), off = dv.getUint32(96, true);
  if (dv.getUint8(104) & 128) throw new Error('This is a compressed (LAZ) file: save it as LAS or PLY to open it here');
  let n = dv.getUint32(107, true);
  if (!n && dv.getUint8(25) >= 4) n = Number(dv.getBigUint64(247, true));
  const sc = [131, 139, 147].map((o) => dv.getFloat64(o, true)), of = [155, 163, 171].map((o) => dv.getFloat64(o, true));
  // the EPSG code from the GeoKey directory
  let epsg = null, p = dv.getUint16(94, true);
  for (let v = 0, nv = dv.getUint32(100, true); v < nv && p + 54 <= buf.byteLength; v++) {
    const rec = dv.getUint16(p + 18, true), rl = dv.getUint16(p + 20, true);
    if (rec === 34735) for (let k = 0, nk = dv.getUint16(p + 54 + 6, true); k < nk; k++) {
      const q = p + 54 + 8 + 8 * k, id = dv.getUint16(q, true), val = dv.getUint16(q + 6, true);
      if ((id === 3072 || id === 2048) && val && val !== 32767) epsg = epsg || val;
    }
    p += 54 + rl;
  }
  const rgbAt = { 2: 20, 3: 28, 5: 28, 7: 30, 8: 30, 10: 30 }[fmt];
  // keep at most maxPoints: an even spread
  const keep = Math.min(n, Math.floor(maxPoints)), pos = new Float64Array(3 * keep), raw = new Uint16Array(3 * keep);
  let m = 0, acc = 0, big = false;
  const cx = of[0], cy = of[1];
  for (let i = 0; i < n && m < keep; i++) {
    acc += keep;
    if (acc < n) continue;
    acc -= n;
    const q = off + i * len;
    if (q + len > buf.byteLength) break;
    pos[3 * m] = dv.getInt32(q, true) * sc[0] + of[0] - cx; pos[3 * m + 1] = dv.getInt32(q + 4, true) * sc[1] + of[1] - cy; pos[3 * m + 2] = dv.getInt32(q + 8, true) * sc[2] + of[2];
    if (rgbAt) for (let c = 0; c < 3; c++) { const v = dv.getUint16(q + rgbAt + 2 * c, true); raw[3 * m + c] = v; if (v > 255) big = true; }
    m++;
  }
  const frame = placeXY(pos, m, epsg, [cx, cy]);
  const P = Float32Array.from(pos.subarray(0, 3 * m));
  const colour = (i, out, q) => { for (let c = 0; c < 3; c++) out[q + c] = rgbAt ? (big ? raw[3 * i + c] >> 8 : raw[3 * i + c]) : 200; out[q + 3] = 255; };
  return { name, kind: 'points', frame, heights: 'file', points: pointsFrom(P, m, colour, maxPoints) };
}

// ---------------- heights from a model ----------------

/**
 * A mesh drawn onto a grid ({ x0, y0, cell, w, h }, in the mesh's own coordinates): per cell, the
 * highest point of the surface at its middle (top) and the lowest corner of anything in it (floor),
 * NaN where there is nothing.
 */
export function meshGrid(mesh, { x0, y0, cell, w, h }) {
  const top = new Float32Array(w * h).fill(NaN), floor = new Float32Array(w * h).fill(NaN), P = mesh.pos, I = mesh.idx;
  const put = (k, z) => { if (!(floor[k] <= z)) floor[k] = z; };
  for (let t = 0; t < mesh.nt; t++) {
    const a = 3 * I[3 * t], b = 3 * I[3 * t + 1], c = 3 * I[3 * t + 2];
    const ax = P[a], ay = P[a + 1], az = P[a + 2], bx = P[b], by = P[b + 1], bz = P[b + 2], cx = P[c], cy = P[c + 1], cz = P[c + 2];
    const zmin = Math.min(az, bz, cz);
    const i0 = Math.max(0, Math.floor((Math.min(ax, bx, cx) - x0) / cell)), i1 = Math.min(w - 1, Math.floor((Math.max(ax, bx, cx) - x0) / cell));
    const j0 = Math.max(0, Math.floor((Math.min(ay, by, cy) - y0) / cell)), j1 = Math.min(h - 1, Math.floor((Math.max(ay, by, cy) - y0) / cell));
    const det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy), small = i1 - i0 <= 1 && j1 - j0 <= 1;
    const inside = (px, py) => {
      const l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / det, l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / det;
      return l1 >= -1e-6 && l2 >= -1e-6 && 1 - l1 - l2 >= -1e-6 ? l1 * az + l2 * bz + (1 - l1 - l2) * cz : NaN;
    };
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const k = j * w + i;
      if (!det) { put(k, zmin); continue; }
      const z = inside(x0 + (i + 0.5) * cell, y0 + (j + 0.5) * cell);
      if (!Number.isNaN(z) && !(top[k] >= z)) top[k] = z;
      // (the floor: cells the triangle reaches into, by their middle or a corner; small ones whole)
      if (small || !Number.isNaN(z) || [[0, 0], [1, 0], [0, 1], [1, 1]].some(([a, b]) => !Number.isNaN(inside(x0 + (i + a) * cell, y0 + (j + b) * cell)))) put(k, zmin);
    }
  }
  // cells only corners reach (thin walls, tiny triangles): their corners' heights
  for (let v = 0; v < mesh.nv; v++) {
    const i = Math.floor((P[3 * v] - x0) / cell), j = Math.floor((P[3 * v + 1] - y0) / cell);
    if (i < 0 || j < 0 || i >= w || j >= h) continue;
    const k = j * w + i, z = P[3 * v + 2];
    put(k, z);
    if (Number.isNaN(top[k])) top[k] = z;
  }
  return { top, floor };
}

/**
 * Points (stride floats each, x y z first) onto a grid: per cell the middle height (top) and the
 * lowest (floor), NaN where there are none.
 */
export function pointsGrid(pos, n, { x0, y0, cell, w, h }, stride = 3) {
  const N = w * h, cnt = new Uint32Array(N + 1), cellOf = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const a = Math.floor((pos[stride * i] - x0) / cell), b = Math.floor((pos[stride * i + 1] - y0) / cell);
    cellOf[i] = a >= 0 && b >= 0 && a < w && b < h ? b * w + a : -1;
    if (cellOf[i] >= 0) cnt[cellOf[i] + 1]++;
  }
  for (let k = 0; k < N; k++) cnt[k + 1] += cnt[k];
  const zs = new Float32Array(cnt[N]), fill = cnt.slice(0, N);
  for (let i = 0; i < n; i++) if (cellOf[i] >= 0) zs[fill[cellOf[i]]++] = pos[stride * i + 2];
  const top = new Float32Array(N).fill(NaN), floor = new Float32Array(N).fill(NaN);
  for (let k = 0; k < N; k++) {
    const a = cnt[k], b = cnt[k + 1];
    if (a === b) continue;
    const s = zs.subarray(a, b).sort();
    floor[k] = s[0]; top[k] = s[Math.floor((s.length - 1) * 0.5)];
  }
  return { top, floor };
}

/** Fills the NaN cells of a grid from the nearest cells that have a value (in place). Returns how many had one. */
export function fillGrid(z, w, h) {
  const N = w * h, q = new Int32Array(N);
  let head = 0, tail = 0;
  for (let k = 0; k < N; k++) if (!Number.isNaN(z[k])) q[tail++] = k;
  const known = tail;
  if (!known) { z.fill(0); return 0; }
  while (head < tail) {
    const k = q[head++], x = k % w, y = (k - x) / w;
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const a = x + dx, b = y + dy;
      if (a < 0 || b < 0 || a >= w || b >= h) continue;
      const m = b * w + a;
      if (Number.isNaN(z[m])) { z[m] = z[k]; q[tail++] = m; }
    }
  }
  return known;
}

/** A grid of { cell } over a box [x0, y0, x1, y1], at most maxCells cells. */
export function gridOver([x0, y0, x1, y1], cell, maxCells = 1 << 20) {
  const W = Math.max(1e-6, x1 - x0), H = Math.max(1e-6, y1 - y0);
  cell = Math.max(cell, Math.sqrt((W * H) / maxCells));
  const w = Math.max(2, Math.ceil(W / cell) + 1), h = Math.max(2, Math.ceil(H / cell) + 1);
  return { x0: x0 - cell / 2, y0: y0 - cell / 2, cell, w, h };
}

/**
 * A mesh from a height grid S ({ x0, y0, cell, w, h, z }; NaN: no height), at most maxTris triangles,
 * relative to the middle of its box. uv: across the grid (0..1 from its top left).
 */
export function gridMesh(S, maxTris = 2e6) {
  const k = Math.max(1, Math.ceil(Math.sqrt((2 * (S.w - 1) * (S.h - 1)) / maxTris)));
  const cw = Math.ceil((S.w - 1) / k) + 1, ch = Math.ceil((S.h - 1) / k) + 1;
  const at = (i, j) => S.z[Math.min(S.h - 1, j * k) * S.w + Math.min(S.w - 1, i * k)];
  const vid = new Int32Array(cw * ch).fill(-1);
  let nv = 0;
  for (let j = 0; j < ch; j++) for (let i = 0; i < cw; i++) if (Number.isFinite(at(i, j))) vid[j * cw + i] = nv++;
  const ox = Math.round(S.x0 + ((S.w - 1) * S.cell) / 2), oy = Math.round(S.y0 + ((S.h - 1) * S.cell) / 2);
  const pos = new Float32Array(3 * nv), uv = new Float32Array(2 * nv), Wm = (S.w - 1) * S.cell || 1, Hm = (S.h - 1) * S.cell || 1;
  for (let j = 0; j < ch; j++) for (let i = 0; i < cw; i++) {
    const v = vid[j * cw + i];
    if (v < 0) continue;
    const x = S.x0 + Math.min(S.w - 1, i * k) * S.cell, y = S.y0 + Math.min(S.h - 1, j * k) * S.cell;
    pos[3 * v] = x - ox; pos[3 * v + 1] = y - oy; pos[3 * v + 2] = at(i, j);
    uv[2 * v] = (x - S.x0) / Wm; uv[2 * v + 1] = 1 - (y - S.y0) / Hm;
  }
  const idx = [];
  for (let j = 0; j + 1 < ch; j++) for (let i = 0; i + 1 < cw; i++) {
    const a = vid[j * cw + i], b = vid[j * cw + i + 1], c = vid[(j + 1) * cw + i], d = vid[(j + 1) * cw + i + 1];
    const tri = (p, q, r) => { if (p >= 0 && q >= 0 && r >= 0) idx.push(p, q, r); };
    if (a >= 0 && b >= 0 && c >= 0 && d >= 0) { tri(a, b, d); tri(a, d, c); } else { tri(a, b, d); tri(a, d, c); tri(a, b, c); tri(b, d, c); }
  }
  const I = Uint32Array.from(idx), bounds = [S.x0, S.y0, S.x0 + (S.w - 1) * S.cell, S.y0 + (S.h - 1) * S.cell];
  return { pos, uv, idx: I, nv, nt: I.length / 3, bounds, origin: [ox, oy], step: S.cell * k, tolerance: 0 };
}

// ---------------- picking ----------------

/**
 * Where a ray first meets a mesh: its triangles binned on a grid over x and y, walked along the ray.
 * hit(o, d): the ray o + t d (t ≥ 0) → t, or -1.
 */
export class MeshPicker {
  constructor(pos, idx, nt) {
    this.P = pos; this.I = idx; this.nt = nt;
    const b = boundsOf(pos, pos.length / 3);
    const span = Math.max(b[2] - b[0], b[3] - b[1], 1e-6), G = Math.max(4, Math.min(512, Math.round(Math.sqrt(nt / 3))));
    const c = (this.c = span / G);
    this.x0 = b[0] - c * 0.01; this.y0 = b[1] - c * 0.01;
    this.w = Math.max(1, Math.ceil((b[2] - this.x0) / c) + 1); this.h = Math.max(1, Math.ceil((b[3] - this.y0) / c) + 1);
    let zl = Infinity, zh = -Infinity;
    for (let i = 2; i < pos.length; i += 3) { if (pos[i] < zl) zl = pos[i]; if (pos[i] > zh) zh = pos[i]; }
    this.zl = zl; this.zh = zh;
    const N = this.w * this.h, start = new Uint32Array(N + 1);
    const each = (fn) => {
      for (let t = 0; t < nt; t++) {
        const a = 3 * idx[3 * t], bb = 3 * idx[3 * t + 1], cc = 3 * idx[3 * t + 2];
        const i0 = Math.floor((Math.min(pos[a], pos[bb], pos[cc]) - this.x0) / c), i1 = Math.floor((Math.max(pos[a], pos[bb], pos[cc]) - this.x0) / c);
        const j0 = Math.floor((Math.min(pos[a + 1], pos[bb + 1], pos[cc + 1]) - this.y0) / c), j1 = Math.floor((Math.max(pos[a + 1], pos[bb + 1], pos[cc + 1]) - this.y0) / c);
        for (let j = Math.max(0, j0); j <= Math.min(this.h - 1, j1); j++) for (let i = Math.max(0, i0); i <= Math.min(this.w - 1, i1); i++) fn(j * this.w + i, t);
      }
    };
    each((k) => { start[k + 1]++; });
    for (let k = 0; k < N; k++) start[k + 1] += start[k];
    const list = new Uint32Array(start[N]), fill = start.slice(0, N);
    each((k, t) => { list[fill[k]++] = t; });
    this.start = start; this.list = list;
  }

  /** Möller–Trumbore: t of the ray's crossing of triangle t, or Infinity. */
  tri(t, o, d) {
    const P = this.P, I = this.I, a = 3 * I[3 * t], b = 3 * I[3 * t + 1], c = 3 * I[3 * t + 2];
    const e1x = P[b] - P[a], e1y = P[b + 1] - P[a + 1], e1z = P[b + 2] - P[a + 2], e2x = P[c] - P[a], e2y = P[c + 1] - P[a + 1], e2z = P[c + 2] - P[a + 2];
    const px = d[1] * e2z - d[2] * e2y, py = d[2] * e2x - d[0] * e2z, pz = d[0] * e2y - d[1] * e2x;
    const det = e1x * px + e1y * py + e1z * pz;
    if (Math.abs(det) < 1e-14) return Infinity;
    const inv = 1 / det, tx = o[0] - P[a], ty = o[1] - P[a + 1], tz = o[2] - P[a + 2];
    const u = (tx * px + ty * py + tz * pz) * inv;
    if (u < 0 || u > 1) return Infinity;
    const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
    const v = (d[0] * qx + d[1] * qy + d[2] * qz) * inv;
    if (v < 0 || u + v > 1) return Infinity;
    const s = (e2x * qx + e2y * qy + e2z * qz) * inv;
    return s > 0 ? s : Infinity;
  }

  hit(o, d) {
    const { c, x0, y0, w, h } = this;
    // the part of the ray over the grid's box (and between its lowest and highest points)
    let t0 = 0, t1 = Infinity;
    const slab = (oo, dd, lo, hi) => {
      if (Math.abs(dd) < 1e-15) return oo >= lo && oo <= hi;
      let a = (lo - oo) / dd, b = (hi - oo) / dd;
      if (a > b) [a, b] = [b, a];
      t0 = Math.max(t0, a); t1 = Math.min(t1, b);
      return t0 <= t1;
    };
    if (!slab(o[0], d[0], x0, x0 + w * c) || !slab(o[1], d[1], y0, y0 + h * c) || !slab(o[2], d[2], this.zl - 1e-3, this.zh + 1e-3)) return -1;
    const px = o[0] + d[0] * t0, py = o[1] + d[1] * t0;
    let i = Math.min(w - 1, Math.max(0, Math.floor((px - x0) / c))), j = Math.min(h - 1, Math.max(0, Math.floor((py - y0) / c)));
    const si = d[0] > 0 ? 1 : -1, sj = d[1] > 0 ? 1 : -1;
    const dtx = Math.abs(d[0]) > 1e-15 ? c / Math.abs(d[0]) : Infinity, dty = Math.abs(d[1]) > 1e-15 ? c / Math.abs(d[1]) : Infinity;
    let tx = Math.abs(d[0]) > 1e-15 ? (x0 + (i + (si > 0 ? 1 : 0)) * c - o[0]) / d[0] : Infinity;
    let ty = Math.abs(d[1]) > 1e-15 ? (y0 + (j + (sj > 0 ? 1 : 0)) * c - o[1]) / d[1] : Infinity;
    let best = Infinity;
    for (let guard = 0; guard < 4 * (w + h) + 4; guard++) {
      const k = j * w + i;
      for (let q = this.start[k]; q < this.start[k + 1]; q++) { const s = this.tri(this.list[q], o, d); if (s < best) best = s; }
      const tExit = Math.min(tx, ty);
      if (best <= tExit || tExit > t1) break;
      if (tx < ty) { i += si; tx += dtx; } else { j += sj; ty += dty; }
      if (i < 0 || j < 0 || i >= w || j >= h) break;
    }
    return best < Infinity ? best : -1;
  }
}

// ---------------- the ground around a model ----------------

/**
 * One axis of the ground's grid: even steps of `step` over [c - Rn, c + Rn], then steps growing to
 * c ± Rf over `far` more. Float64Array, increasing.
 */
export function groundAxis(c, Rn, Rf, near, far) {
  const step = (2 * Rn) / near, xs = [];
  for (let i = 0; i <= near; i++) xs.push(c - Rn + i * step);
  if (Rf > Rn * 1.01 && far > 0) {
    // growth r with step (r + r² + … + r^far) = Rf - Rn
    let lo = 1, hi = 4;
    const sum = (r) => (Math.abs(r - 1) < 1e-9 ? far : (r * (r ** far - 1)) / (r - 1)) * step;
    for (let k = 0; k < 60; k++) { const m = (lo + hi) / 2; if (sum(m) < Rf - Rn) lo = m; else hi = m; }
    let d = 0, s = step;
    const out = [];
    for (let k = 0; k < far; k++) { s *= lo; d += s; out.push(Math.min(Rf - Rn, d)); }
    for (const v of out) xs.push(c + Rn + v);
    for (const v of out) xs.unshift(c - Rn - v);
  }
  return Float64Array.from(xs);
}

/**
 * Heights of the ground's corners, so that the model sits on it without it showing through: under
 * and at the model (floor: the lowest of the model per cell of the even part of the grid, NaN where
 * the model is not), a little below the lowest of the model in the cells the corner touches; away
 * from it, blending to a plane through the model's edge over `blend` metres. xs, ys: the axes
 * (groundAxis); near: the even part's step count (its cells are the floor's cells); eps: the gap
 * kept below the model. Returns { z (Float32Array, xs.length × ys.length, x fastest), plane }.
 */
export function groundHeights(xs, ys, nearIdx, floor, { eps = 0.05, blend = 20, maxSlope = 0.2 } = {}) {
  const W = xs.length, H = ys.length, z = new Float32Array(W * H);
  const [ia, ib, ja, jb, fw, fh] = nearIdx; // the even part: corners ia..ib, ja..jb; floor fw × fh cells
  const touch = new Float32Array(W * H).fill(NaN);
  let any = false;
  if (floor) for (let j = ja; j <= jb; j++) for (let i = ia; i <= ib; i++) {
    let m = Infinity;
    for (let b = j - ja - 1; b <= j - ja; b++) for (let a = i - ia - 1; a <= i - ia; a++) {
      if (a < 0 || b < 0 || a >= fw || b >= fh) continue;
      const v = floor[b * fw + a];
      if (v < m) m = v;
    }
    if (m < Infinity) { touch[j * W + i] = m - eps; any = true; }
  }
  // the plane through the edge: a least-squares fit to the touching corners next to untouched ones
  let plane = { a: 0, b: 0, c: 0 };
  if (any) {
    let n = 0, sx = 0, sy = 0, sz = 0;
    const rows = [];
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
      const v = touch[j * W + i];
      if (Number.isNaN(v)) continue;
      const edge = [[1, 0], [-1, 0], [0, 1], [0, -1]].some(([dx, dy]) => { const a = i + dx, b = j + dy; return a >= 0 && b >= 0 && a < W && b < H && Number.isNaN(touch[b * W + a]); });
      if (!edge) continue;
      rows.push([xs[i], ys[j], v + eps]); n++; sx += xs[i]; sy += ys[j]; sz += v + eps;
    }
    if (!n) for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const v = touch[j * W + i]; if (!Number.isNaN(v)) { rows.push([xs[i], ys[j], v + eps]); n++; sx += xs[i]; sy += ys[j]; sz += v + eps; } }
    const cx = sx / n, cy = sy / n, cz = sz / n;
    let sxx = 0, sxy = 0, syy = 0, sxz = 0, syz = 0;
    for (const [x, y, v] of rows) { const a = x - cx, b = y - cy, w = v - cz; sxx += a * a; sxy += a * b; syy += b * b; sxz += a * w; syz += b * w; }
    const det = sxx * syy - sxy * sxy;
    let ga = 0, gb = 0;
    if (det > 1e-9 * (sxx + syy) ** 2) { ga = (sxz * syy - syz * sxy) / det; gb = (syz * sxx - sxz * sxy) / det; }
    const g = Math.hypot(ga, gb);
    if (g > maxSlope) { ga *= maxSlope / g; gb *= maxSlope / g; }
    plane = { a: ga, b: gb, c: cz - ga * cx - gb * cy };
  }
  const P = (x, y) => plane.a * x + plane.b * y + plane.c;
  if (!any) { for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) z[j * W + i] = P(xs[i], ys[j]); return { z, plane }; }
  // distance to the nearest touching corner (two chamfer passes), carrying its height
  const D = new Float64Array(W * H).fill(Infinity), near = new Float32Array(W * H);
  for (let k = 0; k < W * H; k++) if (!Number.isNaN(touch[k])) { D[k] = 0; near[k] = touch[k]; }
  const relax = (k, m) => {
    const ki = k % W, kj = (k - ki) / W, mi = m % W, mj = (m - mi) / W;
    const d = D[m] + Math.hypot(xs[ki] - xs[mi], ys[kj] - ys[mj]);
    if (d < D[k]) { D[k] = d; near[k] = near[m]; }
  };
  for (let pass = 0; pass < 2; pass++) {
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
      const k = j * W + i;
      if (i) relax(k, k - 1); if (j) relax(k, k - W); if (i && j) relax(k, k - W - 1); if (j && i + 1 < W) relax(k, k - W + 1);
    }
    for (let j = H - 1; j >= 0; j--) for (let i = W - 1; i >= 0; i--) {
      const k = j * W + i;
      if (i + 1 < W) relax(k, k + 1); if (j + 1 < H) relax(k, k + W); if (i + 1 < W && j + 1 < H) relax(k, k + W + 1); if (j + 1 < H && i) relax(k, k + W - 1);
    }
  }
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const k = j * W + i;
    if (!Number.isNaN(touch[k])) { z[k] = touch[k]; continue; }
    const t = Math.min(1, D[k] / blend), s = t * t * (3 - 2 * t);
    // (never above the model's edge where it is near: the blend starts from just below it)
    z[k] = near[k] * (1 - s) + P(xs[i], ys[j]) * s;
  }
  return { z, plane };
}

// ---------------- map tiles ----------------

export const SURROUNDINGS = {
  map: { label: 'Street map', url: (z, x, y) => `https://tile.openstreetmap.org/${z}/${x}/${y}.png`, credit: '© OpenStreetMap contributors', maxZ: 19 },
  satellite: { label: 'Satellite', url: (z, x, y) => `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${z}/${y}/${x}`, credit: 'Imagery © Esri, Maxar, Earthstar Geographics', maxZ: 19 },
};

/** The zoom level whose tiles put a box `size` metres across into about `px` pixels at latitude lat. */
export function tileZoom(lat, size, px, maxZ = 19) {
  const z = Math.floor(Math.log2((156543.03392 * Math.cos((lat * Math.PI) / 180) * px) / Math.max(1, size)));
  return Math.max(1, Math.min(maxZ, z));
}

/**
 * The map tiles over a lat/lon box ([[s, w], [n, e]]) at zoom z, drawn into one canvas (tiles that
 * do not arrive stay grey). Returns { canvas, z, px0, py0, w, h, ok, failed, uv(lat, lon) }.
 */
export async function loadTiles(source, [[s, w], [n, e]], z, { signal } = {}) {
  const [ax, ay] = lonLatToPx(w, n, z), [bx, by] = lonLatToPx(e, s, z);
  const tx0 = Math.floor(ax / 256), ty0 = Math.floor(ay / 256), tx1 = Math.floor(bx / 256), ty1 = Math.floor(by / 256), T = 2 ** z;
  const W = (tx1 - tx0 + 1) * 256, H = (ty1 - ty0 + 1) * 256;
  const canvas = document.createElement('canvas');
  canvas.width = W; canvas.height = H;
  const g = canvas.getContext('2d');
  g.fillStyle = '#7d8486'; g.fillRect(0, 0, W, H);
  const jobs = [];
  for (let ty = ty0; ty <= ty1; ty++) for (let tx = tx0; tx <= tx1; tx++) if (ty >= 0 && ty < T) jobs.push([tx, ty]);
  let ok = 0, failed = 0, next = 0;
  const one = async () => {
    while (next < jobs.length) {
      if (signal?.aborted) return;
      const [tx, ty] = jobs[next++];
      try {
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.decoding = 'async';
        img.src = source.url(z, ((tx % T) + T) % T, ty);
        await img.decode();
        g.drawImage(img, (tx - tx0) * 256, (ty - ty0) * 256);
        ok++;
      } catch { failed++; }
    }
  };
  await Promise.all(Array.from({ length: 6 }, one));
  const px0 = tx0 * 256, py0 = ty0 * 256;
  return {
    canvas, z, px0, py0, w: W, h: H, ok, failed,
    uv(lat, lon, out = [0, 0]) { const [x, y] = lonLatToPx(lon, lat, z); out[0] = (x - px0) / W; out[1] = (y - py0) / H; return out; },
  };
}

/**
 * A lookup from the local frame to an image's place (u, v, 0..1 across it): sampled on an (n + 1)²
 * grid over the box [x0, y0, x1, y1] and read bilinearly (exact enough for any map projection over
 * a site). at(lat, lon) → [u, v]. Returns { x0, y0, x1, y1, n, uv (Float32Array), get(x, y, out) }.
 */
export function uvGrid(frame, [x0, y0, x1, y1], at, n = 64) {
  const uv = new Float32Array(2 * (n + 1) * (n + 1));
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
    const x = x0 + ((x1 - x0) * i) / n, y = y0 + ((y1 - y0) * j) / n, g = frame.toGeodetic(x, y, 0), [u, v] = at(g[0], g[1]);
    uv[2 * (j * (n + 1) + i)] = u; uv[2 * (j * (n + 1) + i) + 1] = v;
  }
  return withGet({ x0, y0, x1, y1, n, uv });
}

/** Adds get(x, y, out) (bilinear; extrapolated linearly outside) to a uv grid. */
export function withGet(G) {
  const { x0, y0, x1, y1, n, uv } = G, sx = n / (x1 - x0 || 1), sy = n / (y1 - y0 || 1);
  G.get = (x, y, out = [0, 0]) => {
    const fx = (x - x0) * sx, fy = (y - y0) * sy;
    const i = Math.max(0, Math.min(n - 1, Math.floor(fx))), j = Math.max(0, Math.min(n - 1, Math.floor(fy)));
    const tx = fx - i, ty = fy - j, k = 2 * (j * (n + 1) + i), r = 2 * (n + 1);
    for (let c = 0; c < 2; c++) out[c] = (uv[k + c] * (1 - tx) + uv[k + 2 + c] * tx) * (1 - ty) + (uv[k + r + c] * (1 - tx) + uv[k + r + 2 + c] * tx) * ty;
    return out;
  };
  return G;
}

export { utmZone, toUTM, fromUTM };
