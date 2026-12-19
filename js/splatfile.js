// Gaussian splat files from elsewhere (or saved before), opened to use as a site: glTF binary
// (.glb) with the Khronos KHR_gaussian_splatting extension, the common 3D Gaussian splatting .ply
// (this app's own downloads among them, placed by the UTM notes in them), and the compact .splat.
// They are read into this app's splat layout (splat.js: SF floats a splat, x east, y north, z up,
// metres; H: the degree-1 spherical harmonics, HF floats a splat, when the file has them).
//
// A file without a place on the Earth is placed by hand (the map: where its middle is, and how far
// it is turned), its ground at the height 0 (as the photos' take-off ground). From the placed splats
// come the pictures and heights the rest of the app works with: a picture from above (the map's
// layer and the simulator's ground picture) and a height map (the planner's and simulator's heights).
import { readGLB } from './meshio.js';
import { readPLYFile, readModelGLB } from './scene3d.js';
import { SF, SH0, HF, logit, sigmoid } from './splat.js';

const C1 = Math.SQRT1_2;
/** Quaternion product a ⊗ b, both [w, x, y, z]. */
export function qmul(a, b) {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ];
}
/** A rotation matrix (rows, 9) as a quaternion [w, x, y, z]. */
function quatOf(R) {
  const [a, b, c, d, e, f, g, h, i] = R, t = a + e + i;
  let q;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; q = [0.25 * s, (h - f) / s, (c - g) / s, (d - b) / s]; }
  else if (a > e && a > i) { const s = Math.sqrt(1 + a - e - i) * 2; q = [(h - f) / s, 0.25 * s, (b + d) / s, (c + g) / s]; }
  else if (e > i) { const s = Math.sqrt(1 + e - a - i) * 2; q = [(c - g) / s, (b + d) / s, 0.25 * s, (f + h) / s]; }
  else { const s = Math.sqrt(1 + i - a - e) * 2; q = [(d - b) / s, (c + g) / s, (f + h) / s, 0.25 * s]; }
  const L = Math.hypot(...q) || 1;
  return q.map((v) => v / L);
}
const mat4mul = (A, B) => { const o = new Array(16).fill(0); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += A[k * 4 + r] * B[c * 4 + k]; return o; };
/** A glTF node's own matrix (column-major 16). */
function nodeMatrix(nd) {
  if (nd.matrix?.length === 16) return nd.matrix.slice();
  const [x, y, z, w] = nd.rotation || [0, 0, 0, 1], [sx, sy, sz] = nd.scale || [1, 1, 1], [tx, ty, tz] = nd.translation || [0, 0, 0];
  const R = [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 0, 2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 0, 2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y), 0];
  return [R[0] * sx, R[1] * sx, R[2] * sx, 0, R[4] * sy, R[5] * sy, R[6] * sy, 0, R[8] * sz, R[9] * sz, R[10] * sz, 0, tx, ty, tz, 1];
}

/**
 * Splats in this app's layout from columns, with a rotation (rows, 9), a scale k and a move t applied
 * (p' = k R p + t): pos [x, y, z]·n; rot [w, x, y, z]·n; scale (linear)·3n; opacity (0–1)·n; colour
 * (the splat's own colour, 0.5 + SH0·dc)·3n; sh1: [h_{-1}, h_0, h_1] per colour (3 × 3 a splat) or null.
 */
export function packSplats({ n, pos, rot, scale, opacity, colour, sh1 = null }, R = [1, 0, 0, 0, 1, 0, 0, 0, 1], k = 1, t = [0, 0, 0]) {
  const S = new Float32Array(SF * n), H = sh1 ? new Float32Array(HF * n) : null, qR = quatOf(R), lk = Math.log(k);
  for (let i = 0; i < n; i++) {
    const o = SF * i, x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
    S[o] = k * (R[0] * x + R[1] * y + R[2] * z) + t[0]; S[o + 1] = k * (R[3] * x + R[4] * y + R[5] * z) + t[1]; S[o + 2] = k * (R[6] * x + R[7] * y + R[8] * z) + t[2];
    S[o + 3] = logit(Math.min(1 - 1e-6, Math.max(1e-6, opacity[i])));
    for (let a = 0; a < 3; a++) S[o + 4 + a] = Math.log(Math.max(1e-7, scale[3 * i + a])) + lk;
    const q = qmul(qR, [rot[4 * i], rot[4 * i + 1], rot[4 * i + 2], rot[4 * i + 3]]), L = Math.hypot(...q) || 1;
    S[o + 8] = q[0] / L; S[o + 9] = q[1] / L; S[o + 10] = q[2] / L; S[o + 11] = q[3] / L;
    S[o + 12] = colour[3 * i]; S[o + 13] = colour[3 * i + 1]; S[o + 14] = colour[3 * i + 2];
    if (H) for (let ch = 0; ch < 3; ch++) {
      // (each colour's degree-1 term is a direction (−h1, −h_{-1}, h0): turned as the splats are)
      const b = 9 * i + 3 * ch, gx = -sh1[b + 2], gy = -sh1[b], gz = sh1[b + 1];
      const rx = R[0] * gx + R[1] * gy + R[2] * gz, ry = R[3] * gx + R[4] * gy + R[5] * gz, rz = R[6] * gx + R[7] * gy + R[8] * gz;
      H[HF * i + ch] = -ry; H[HF * i + 4 + ch] = rz; H[HF * i + 8 + ch] = -rx;
    }
  }
  return { S, n, H };
}

// glTF is y up, z towards the viewer: x east, y north, z up is (x, −z, y)
export const Y_UP = [1, 0, 0, 0, 0, -1, 0, 1, 0];
const SUPPORTED = new Set(['KHR_gaussian_splatting', 'KHR_mesh_quantization', 'KHR_materials_unlit', 'KHR_texture_transform']);

/**
 * Splats from a .glb (KHR_gaussian_splatting; also the earlier drafts' attribute names: _SCALE,
 * _ROTATION, _OPACITY). Every splat primitive of the scene, with its node's place. Returns
 * { S, n, H, up: 'y' } in this app's axes (z up). Throws { mesh: true } for a .glb of triangles.
 */
export function readSplatGLB(buf) {
  const { json, bin } = readGLB(buf);
  const req = (json.extensionsRequired || []).filter((e) => !SUPPORTED.has(e));
  if (req.length) throw new Error(`This .glb needs ${req.join(', ')}, which the app does not read (compressed splats): save it uncompressed`);
  const dv = new DataView(bin);
  const acc = (i) => {
    const a = json.accessors[i];
    if (!a) throw new Error('This .glb is missing data');
    if (a.sparse) throw new Error('This .glb stores its splats sparsely, which the app does not read');
    const comps = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }[a.type], out = new Float32Array(a.count * comps);
    if (a.bufferView == null) return out;
    const bv = json.bufferViews[a.bufferView];
    if ((bv.buffer || 0) !== 0) throw new Error('This .glb keeps data outside the file, which the app does not read');
    const ct = a.componentType, size = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 }[ct];
    if (!size) throw new Error('This .glb stores its numbers in a way the app does not read');
    const off = (bv.byteOffset || 0) + (a.byteOffset || 0), stride = bv.byteStride || comps * size, nz = !!a.normalized;
    const get = {
      5126: (o) => dv.getFloat32(o, true),
      5120: (o) => (nz ? Math.max(-1, dv.getInt8(o) / 127) : dv.getInt8(o)),
      5121: (o) => (nz ? dv.getUint8(o) / 255 : dv.getUint8(o)),
      5122: (o) => (nz ? Math.max(-1, dv.getInt16(o, true) / 32767) : dv.getInt16(o, true)),
      5123: (o) => (nz ? dv.getUint16(o, true) / 65535 : dv.getUint16(o, true)),
      5125: (o) => dv.getUint32(o, true),
    }[ct];
    for (let k = 0; k < a.count; k++) for (let c = 0; c < comps; c++) out[k * comps + c] = get(off + k * stride + c * size);
    return out;
  };
  const attr = (p, name) => {
    const A = p.attributes || {};
    for (const k of [`KHR_gaussian_splatting:${name}`, `_${name}`, `KHR_gaussian_splatting_${name}`]) if (A[k] != null) return A[k];
    return null;
  };
  const isSplat = (p) => !!p.extensions?.KHR_gaussian_splatting || (attr(p, 'SCALE') != null && attr(p, 'ROTATION') != null);
  // the scene's nodes with their places (or every mesh as it is, with no scene)
  const placed = [];
  const walk = (ni, parent) => {
    const nd = json.nodes?.[ni];
    if (!nd) return;
    const M = mat4mul(parent, nodeMatrix(nd));
    if (nd.mesh != null) placed.push({ mesh: nd.mesh, M });
    for (const c of nd.children || []) walk(c, M);
  };
  const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const sc = json.scenes?.[json.scene ?? 0];
  if (sc?.nodes?.length) for (const ni of sc.nodes) walk(ni, I);
  else (json.meshes || []).forEach((_, m) => placed.push({ mesh: m, M: I }));
  const parts = [];
  let triangles = false;
  for (const { mesh, M } of placed) for (const p of json.meshes?.[mesh]?.primitives || []) {
    if (!isSplat(p)) { if ((p.mode ?? 4) === 4 && p.attributes?.POSITION != null) triangles = true; continue; }
    if (p.attributes?.POSITION == null) continue;
    const ext = p.extensions?.KHR_gaussian_splatting || {};
    const pos = acc(p.attributes.POSITION), n = pos.length / 3;
    const rq = acc(attr(p, 'ROTATION')), sc3 = acc(attr(p, 'SCALE'));
    // (glTF quaternions are x, y, z, w)
    const rot = new Float32Array(4 * n);
    for (let i = 0; i < n; i++) { rot[4 * i] = rq[4 * i + 3]; rot[4 * i + 1] = rq[4 * i]; rot[4 * i + 2] = rq[4 * i + 1]; rot[4 * i + 3] = rq[4 * i + 2]; }
    const oa = attr(p, 'OPACITY'), c0 = p.attributes.COLOR_0 != null ? acc(p.attributes.COLOR_0) : null, cc = c0 ? c0.length / n : 0;
    let opacity = oa != null ? acc(oa) : null;
    if (!opacity) { opacity = new Float32Array(n).fill(1); if (cc === 4) for (let i = 0; i < n; i++) opacity[i] = c0[4 * i + 3]; }
    // (the drafts kept log sizes and logit opacities: told apart by their ranges)
    let logS = false, logitO = false;
    for (let i = 0; i < sc3.length; i++) if (sc3[i] < 0) { logS = true; break; }
    for (let i = 0; i < n; i++) if (opacity[i] < 0 || opacity[i] > 1) { logitO = true; break; }
    if (logS) for (let i = 0; i < sc3.length; i++) sc3[i] = Math.exp(sc3[i]);
    if (logitO) for (let i = 0; i < n; i++) opacity[i] = sigmoid(opacity[i]);
    // the colour: the 0th harmonic (0.5 + SH0·dc), else COLOR_0 (linear: back to display colours)
    const colour = new Float32Array(3 * n), dc = attr(p, 'SH_DEGREE_0_COEF_0');
    if (dc != null) { const D = acc(dc); for (let i = 0; i < 3 * n; i++) colour[i] = 0.5 + SH0 * D[i]; }
    else if (c0) {
      const srgb = ext.colorSpace !== 'lin_rec709_display';
      const enc = (v) => (!srgb ? v : v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055);
      for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) colour[3 * i + c] = enc(Math.max(0, c0[cc * i + c]));
    } else colour.fill(0.7);
    let sh1 = null;
    const s10 = attr(p, 'SH_DEGREE_1_COEF_0'), s11 = attr(p, 'SH_DEGREE_1_COEF_1'), s12 = attr(p, 'SH_DEGREE_1_COEF_2');
    if (s10 != null && s11 != null && s12 != null) {
      const A = acc(s10), B = acc(s11), Cc = acc(s12);
      sh1 = new Float32Array(9 * n);
      for (let i = 0; i < n; i++) for (let ch = 0; ch < 3; ch++) { const b = 9 * i + 3 * ch; sh1[b] = A[3 * i + ch]; sh1[b + 1] = B[3 * i + ch]; sh1[b + 2] = Cc[3 * i + ch]; }
    }
    // the node's place, then y up to z up
    const cols = [Math.hypot(M[0], M[1], M[2]), Math.hypot(M[4], M[5], M[6]), Math.hypot(M[8], M[9], M[10])], k = Math.cbrt(cols[0] * cols[1] * cols[2]) || 1;
    const Rn = [M[0] / cols[0], M[4] / cols[1], M[8] / cols[2], M[1] / cols[0], M[5] / cols[1], M[9] / cols[2], M[2] / cols[0], M[6] / cols[1], M[10] / cols[2]];
    const R = mul3(Y_UP, Rn), t = apply3(Y_UP, [M[12], M[13], M[14]]);
    parts.push(packSplats({ n, pos, rot, scale: sc3, opacity, colour, sh1 }, R, k, t));
  }
  if (!parts.length) {
    if (triangles) throw Object.assign(new Error('This .glb is a 3D model (a mesh of triangles), not Gaussian splats'), { mesh: true });
    throw new Error('No Gaussian splats in this .glb (no KHR_gaussian_splatting)');
  }
  return { ...join(parts), up: 'y' };
}
const mul3 = (A, B) => { const o = new Array(9).fill(0); for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) o[3 * r + c] += A[3 * r + k] * B[3 * k + c]; return o; };
const apply3 = (A, v) => [A[0] * v[0] + A[1] * v[1] + A[2] * v[2], A[3] * v[0] + A[4] * v[1] + A[5] * v[2], A[6] * v[0] + A[7] * v[1] + A[8] * v[2]];
function join(parts) {
  if (parts.length === 1) return parts[0];
  const n = parts.reduce((s, p) => s + p.n, 0), S = new Float32Array(SF * n), anyH = parts.some((p) => p.H), H = anyH ? new Float32Array(HF * n) : null;
  let q = 0;
  for (const p of parts) { S.set(p.S.subarray(0, SF * p.n), SF * q); if (H && p.H) H.set(p.H.subarray(0, HF * p.n), HF * q); q += p.n; }
  return { S, n, H };
}

/** Splats from a .splat (32 bytes each: position, linear size, RGBA, rotation w x y z as bytes). */
export function readDotSplat(buf) {
  const n = Math.floor(buf.byteLength / 32);
  if (!n || buf.byteLength % 32) throw new Error('This is not a .splat file');
  const dv = new DataView(buf), u8 = new Uint8Array(buf);
  const pos = new Float32Array(3 * n), scale = new Float32Array(3 * n), colour = new Float32Array(3 * n), opacity = new Float32Array(n), rot = new Float32Array(4 * n);
  for (let i = 0; i < n; i++) {
    const o = 32 * i;
    for (let a = 0; a < 3; a++) { pos[3 * i + a] = dv.getFloat32(o + 4 * a, true); scale[3 * i + a] = dv.getFloat32(o + 12 + 4 * a, true); colour[3 * i + a] = u8[o + 24 + a] / 255; }
    opacity[i] = u8[o + 27] / 255;
    for (let a = 0; a < 4; a++) rot[4 * i + a] = (u8[o + 28 + a] - 128) / 128;
  }
  return { ...packSplats({ n, pos, rot, scale, opacity, colour }), up: null };
}

/**
 * The compact .splat (as readDotSplat reads, and most splat viewers): 32 bytes a splat, about a
 * third of a .ply's size (the angle-dependent colour and the place on the Earth are left out).
 * Most visible first (opacity × size), as other viewers expect. Returns a Blob.
 */
/** The compact .splat's frame from this app's (rows, 9): x east, y down, z north. */
export const DOT_SPLAT_FRAME = [1, 0, 0, 0, 0, -1, 0, 1, 0];
export function writeDotSplat(S, n, indices = null, tint = null) {
  // (written y down, as 3D Gaussian splatting's frame: other viewers show it upright; read again, it
  // is set upright by guessUp)
  const qr = quatOf(DOT_SPLAT_FRAME);
  const order = new Uint32Array(n), w = new Float32Array(n);
  for (let i = 0; i < n; i++) { const o = SF * (indices ? indices[i] : i); order[i] = i; w[i] = sigmoid(S[o + 3]) * Math.exp(S[o + 4] + S[o + 5] + S[o + 6]); }
  order.sort((a, b) => w[b] - w[a]);
  const buf = new ArrayBuffer(32 * n), dv = new DataView(buf), u8 = new Uint8Array(buf);
  const b8 = (v) => Math.max(0, Math.min(255, Math.round(v)));
  for (let k = 0; k < n; k++) {
    const o = SF * (indices ? indices[order[k]] : order[k]), p = 32 * k;
    dv.setFloat32(p, S[o], true); dv.setFloat32(p + 4, -S[o + 2], true); dv.setFloat32(p + 8, S[o + 1], true);
    for (let a = 0; a < 3; a++) { dv.setFloat32(p + 12 + 4 * a, Math.exp(S[o + 4 + a]), true); u8[p + 24 + a] = b8((tint ? tint[a] : S[o + 12 + a]) * 255); }
    u8[p + 27] = b8(sigmoid(S[o + 3]) * 255);
    const q = qmul(qr, [S[o + 8], S[o + 9], S[o + 10], S[o + 11]]), L = Math.hypot(...q) || 1, sg = q[0] < 0 ? -1 : 1;
    for (let a = 0; a < 4; a++) u8[p + 28 + a] = b8((sg * q[a] / L) * 128 + 128);
  }
  return new Blob([buf], { type: 'application/octet-stream' });
}

/**
 * Any splat file by its name and bytes: { name, S, n, H, frame (a place on the Earth, from this
 * app's notes) | null, heights, up ('y' from a .glb: already z up; 'z' from this app's .ply; null:
 * not known) }.
 */
/**
 * A splat file or a 3D model (a mesh): { kind: 'splats', ... as readSplatFile } or { kind: 'mesh',
 * name, mesh (pos relative to mesh.origin; in the frame when placed), texBlob, frame | null, up }.
 */
export function read3DFile(buf, name = 'model') {
  try { return { kind: 'splats', ...readSplatFile(buf, name) }; } catch (e) {
    const glb = new Uint8Array(buf, 0, Math.min(4, buf.byteLength))[0] === 0x67;
    if (glb && e.mesh) { const r = readModelGLB(buf, name); return { kind: 'mesh', name, mesh: r.mesh, texBlob: r.texBlob, frame: r.frame, heights: r.heights, up: 'y' }; }
    if (/no Gaussian splats/.test(e.message)) {
      const r = readPLYFile(buf, name);
      if (r.kind === 'model' && r.mesh?.nt) return { kind: 'mesh', name, mesh: r.mesh, texBlob: null, colours: r.mesh.col || null, frame: r.frame, heights: r.heights, up: r.frame ? 'z' : null };
      throw new Error('This .ply has points only (no splats, no triangles): not read as a site yet');
    }
    throw e;
  }
}

export function readSplatFile(buf, name = 'splats') {
  const u8 = new Uint8Array(buf, 0, Math.min(4, buf.byteLength));
  const ext = (/\.(\w+)$/.exec(name)?.[1] || '').toLowerCase();
  if (u8[0] === 0x67 && u8[1] === 0x6c && u8[2] === 0x54 && u8[3] === 0x46) return { name, frame: null, heights: 'file', ...readSplatGLB(buf) };
  if (u8[0] === 0x70 && u8[1] === 0x6c && u8[2] === 0x79) {
    const r = readPLYFile(buf, name);
    if (r.kind !== 'splats') throw new Error('This .ply has no Gaussian splats (it is a mesh or points)');
    // (this app's own: placed, z up; else as written, the up direction found when placed)
    const ours = !!r.frame;
    return { name, S: r.splats.S, n: r.splats.n, H: r.splats.H || null, frame: r.frame, heights: r.heights, up: ours ? 'z' : null };
  }
  if (ext === 'splat') return { name, frame: null, heights: 'file', ...readDotSplat(buf) };
  if (ext === 'spz') throw new Error('.spz (compressed splats) is not read yet: save the splats as .ply or .glb');
  if (ext === 'obj' || ext === 'zip') throw new Error('An .obj model is not read yet: save it as .glb or .ply');
  throw new Error('Not a file the app reads (splats: .glb with KHR_gaussian_splatting, .ply or .splat; 3D models: .glb or .ply)');
}

// ---------------- placing ----------------

/** Quantile of a sample (sorted copy). */
function quant(a, t) { const s = Float32Array.from(a).sort(); return s.length ? s[Math.min(s.length - 1, Math.max(0, Math.floor(t * (s.length - 1))))] : 0; }

/**
 * Which way is up in splats with no stated up: the axis (±x, ±y, ±z) along which they spread the
 * least (a site is wider than it is tall), pointing away from where most of them are (the ground
 * holds most splats, what stands on it reaches up). Returns a rotation (rows, 9) making it z.
 */
export function guessUp(S, n) {
  const step = Math.max(1, Math.floor(n / 50000)), xs = [[], [], []];
  for (let i = 0; i < n; i += step) for (let a = 0; a < 3; a++) xs[a].push(S[SF * i + a]);
  const st = xs.map((v) => { const lo = quant(v, 0.05), md = quant(v, 0.5), hi = quant(v, 0.95); return { range: hi - lo, below: md - lo, above: hi - md }; });
  const a = st.reduce((b, s, i) => (s.range < st[b].range ? i : b), 0), { below, above } = st[a];
  // most of it near one end: that end is the ground. Else (a sloping site, roofs and trees as high
  // as the ground is low) the usual way: z up (this app, drone mapping tools), y down (3D Gaussian
  // splatting's COLMAP frame, and so most .splat and .ply files).
  const k = (above + 1e-9) / (below + 1e-9), clear = k > 2 ? 1 : k < 0.5 ? -1 : 0;
  const usual = a === 2 ? 1 : a === 1 ? -1 : 0;
  return upRotation(a, clear || usual || (below < above ? 1 : -1));
}
/** The rotation (rows, 9) taking axis a (0 x, 1 y, 2 z) with sign s to +z, the others kept right-handed. */
export function upRotation(a, s) {
  if (a === 2) return s > 0 ? [1, 0, 0, 0, 1, 0, 0, 0, 1] : [1, 0, 0, 0, -1, 0, 0, 0, -1];
  if (a === 1) return s > 0 ? Y_UP : [1, 0, 0, 0, 0, 1, 0, -1, 0];
  return s > 0 ? [0, 0, -1, 0, 1, 0, 1, 0, 0] : [0, 0, 1, 0, 1, 0, -1, 0, 0];
}

/** Turn (rows, 9) about z by deg degrees, clockwise seen from above (as a compass). */
export const turnZ = (deg) => { const t = (-deg * Math.PI) / 180, c = Math.cos(t), s = Math.sin(t); return [c, -s, 0, s, c, 0, 0, 0, 1]; };

/** Splats S (n) turned by R (rows, 9) about the origin then moved by t, the degree-1 term with them: new arrays. */
export function transformSplats(S, n, H, R, t = [0, 0, 0]) {
  const S2 = new Float32Array(S.subarray(0, SF * n)), H2 = H ? new Float32Array(H.subarray(0, HF * n)) : null, q = quatOf(R);
  for (let i = 0; i < n; i++) {
    const o = SF * i, x = S[o], y = S[o + 1], z = S[o + 2];
    S2[o] = R[0] * x + R[1] * y + R[2] * z + t[0]; S2[o + 1] = R[3] * x + R[4] * y + R[5] * z + t[1]; S2[o + 2] = R[6] * x + R[7] * y + R[8] * z + t[2];
    const r = qmul(q, [S[o + 8], S[o + 9], S[o + 10], S[o + 11]]);
    S2[o + 8] = r[0]; S2[o + 9] = r[1]; S2[o + 10] = r[2]; S2[o + 11] = r[3];
    if (H2) for (let ch = 0; ch < 3; ch++) {
      const b = HF * i, gx = -H[b + 8 + ch], gy = -H[b + ch], gz = H[b + 4 + ch];
      H2[b + ch] = -(R[3] * gx + R[4] * gy + R[5] * gz); H2[b + 4 + ch] = R[6] * gx + R[7] * gy + R[8] * gz; H2[b + 8 + ch] = -(R[0] * gx + R[1] * gy + R[2] * gz);
    }
  }
  return { S: S2, H: H2 };
}

/**
 * The splats' middle (x, y: of the box of their central 96%) and ground height: the lower part of
 * the lowest opaque splats in 2 m cells (most of a site is ground).
 */
export function middleAndGround(S, n) {
  const step = Math.max(1, Math.floor(n / 200000)), xs = [], ys = [];
  for (let i = 0; i < n; i += step) { xs.push(S[SF * i]); ys.push(S[SF * i + 1]); }
  const x0 = quant(xs, 0.02), x1 = quant(xs, 0.98), y0 = quant(ys, 0.02), y1 = quant(ys, 0.98);
  const cell = Math.max(0.25, Math.min(2, Math.sqrt(((x1 - x0) * (y1 - y0)) / 2000) || 2)), w = Math.ceil((x1 - x0) / cell) + 1, h = Math.ceil((y1 - y0) / cell) + 1;
  const lo = new Float32Array(w * h).fill(Infinity);
  for (let i = 0; i < n; i++) {
    const o = SF * i;
    if (sigmoid(S[o + 3]) < 0.5) continue;
    const ci = Math.floor((S[o] - x0) / cell), cj = Math.floor((S[o + 1] - y0) / cell);
    if (ci < 0 || cj < 0 || ci >= w || cj >= h) continue;
    const k = cj * w + ci;
    if (S[o + 2] < lo[k]) lo[k] = S[o + 2];
  }
  const got = [...lo].filter(Number.isFinite);
  return { middle: [(x0 + x1) / 2, (y0 + y1) / 2], ground: got.length ? quant(got, 0.3) : 0, box: [x0, y0, x1, y1] };
}

/**
 * The view from straight above and the height map of placed splats (x east, y north, z up):
 * { x0, y0, x1, y1, cell, w, h, z (Float32Array: the top, NaN where nothing), rgba (Uint8ClampedArray) },
 * row 0 the north edge (y1), column 0 the west (x0).
 * Each opaque splat covers about its size, the highest one showing; small gaps are filled.
 */
export function topView(S, n, { maxCells = 4e6, box = null } = {}) {
  let [x0, y0, x1, y1] = box || [Infinity, Infinity, -Infinity, -Infinity];
  if (!box) for (let i = 0; i < n; i++) { const o = SF * i; if (sigmoid(S[o + 3]) < 0.3) continue; x0 = Math.min(x0, S[o]); x1 = Math.max(x1, S[o]); y0 = Math.min(y0, S[o + 1]); y1 = Math.max(y1, S[o + 1]); }
  if (!(x1 > x0 && y1 > y0)) throw new Error('No solid splats to make a picture from');
  // a cell about the usual spacing of the splats, no finer than 1 cm, within maxCells
  const area = (x1 - x0) * (y1 - y0);
  const cell = Math.max(0.01, Math.sqrt(area / maxCells), Math.sqrt(area / Math.max(1, n)) * 0.7);
  const w = Math.ceil((x1 - x0) / cell) + 1, h = Math.ceil((y1 - y0) / cell) + 1, N = w * h;
  const z = new Float32Array(N).fill(NaN), rgba = new Uint8ClampedArray(4 * N);
  // the opaque splats, lowest first (the higher drawn over them)
  const ids = [];
  for (let i = 0; i < n; i++) if (sigmoid(S[SF * i + 3]) >= 0.3) ids.push(i);
  ids.sort((a, b) => S[SF * a + 2] - S[SF * b + 2]);
  for (const i of ids) {
    const o = SF * i, r = Math.min(4, Math.floor((Math.exp(Math.max(S[o + 4], S[o + 5])) * 1.2) / cell));
    const ci = Math.round((S[o] - x0) / cell), cj = Math.round((S[o + 1] - y0) / cell);
    const R = Math.max(0, Math.min(255, Math.round(S[o + 12] * 255))), Gc = Math.max(0, Math.min(255, Math.round(S[o + 13] * 255))), B = Math.max(0, Math.min(255, Math.round(S[o + 14] * 255)));
    for (let dj = -r; dj <= r; dj++) for (let di = -r; di <= r; di++) {
      if (di * di + dj * dj > r * r + r) continue;
      const a = ci + di, b = cj + dj;
      if (a < 0 || b < 0 || a >= w || b >= h) continue;
      const k = b * w + a;
      z[k] = S[o + 2]; rgba[4 * k] = R; rgba[4 * k + 1] = Gc; rgba[4 * k + 2] = B; rgba[4 * k + 3] = 255;
    }
  }
  // small gaps: filled from around (a few passes)
  for (let pass = 0; pass < 3; pass++) {
    const fill = [];
    for (let j = 1; j < h - 1; j++) for (let i = 1; i < w - 1; i++) {
      const k = j * w + i;
      if (rgba[4 * k + 3]) continue;
      let c = 0, zr = 0, cr = 0, cg = 0, cb = 0;
      for (const d of [-1, 1, -w, w]) if (rgba[4 * (k + d) + 3]) { c++; zr += z[k + d]; cr += rgba[4 * (k + d)]; cg += rgba[4 * (k + d) + 1]; cb += rgba[4 * (k + d) + 2]; }
      if (c >= 2) fill.push(k, zr / c, cr / c, cg / c, cb / c);
    }
    for (let q = 0; q < fill.length; q += 5) { const k = fill[q]; z[k] = fill[q + 1]; rgba[4 * k] = fill[q + 2]; rgba[4 * k + 1] = fill[q + 3]; rgba[4 * k + 2] = fill[q + 4]; rgba[4 * k + 3] = 255; }
  }
  // (north at the top: row 0 is the highest y)
  const flip = new Uint8ClampedArray(4 * N), zf = new Float32Array(N);
  for (let j = 0; j < h; j++) { flip.set(rgba.subarray(4 * j * w, 4 * (j + 1) * w), 4 * (h - 1 - j) * w); zf.set(z.subarray(j * w, (j + 1) * w), (h - 1 - j) * w); }
  return { x0, y0, x1: x0 + (w - 1) * cell, y1: y0 + (h - 1) * cell, cell, w, h, z: zf, rgba: flip };
}

// ---------------- a splat file as a site ----------------

const FLIP = [1, 0, 0, 0, -1, 0, 0, 0, -1];

/**
 * Ready to place: the splats with z up (from the file, else the up found), upside down when flip,
 * scaled by scale about their middle, the middle at x = y = 0 and the ground at 0 (a file placed by
 * this app keeps its own place: frame, untouched). Returns { S, H, n, frame | null, middle, ground, up }.
 */
export function uprightSplats(f, { flip = false, scale = 1 } = {}) {
  if (f.frame) return { S: f.S, H: f.H, n: f.n, frame: f.frame, ground: 0, up: 'z' };
  let R = f.up === 'y' || f.up === 'z' ? [1, 0, 0, 0, 1, 0, 0, 0, 1] : guessUp(f.S, f.n);
  if (flip) R = mul3(FLIP, R);
  const t = transformSplats(f.S, f.n, f.H, R);
  const { middle, ground } = middleAndGround(t.S, t.n ?? f.n);
  const k = scale > 0 ? scale : 1, lk = Math.log(k);
  for (let i = 0; i < f.n; i++) {
    const o = SF * i;
    t.S[o] = (t.S[o] - middle[0]) * k; t.S[o + 1] = (t.S[o + 1] - middle[1]) * k; t.S[o + 2] = (t.S[o + 2] - ground) * k;
    t.S[o + 4] += lk; t.S[o + 5] += lk; t.S[o + 6] += lk;
  }
  return { S: t.S, H: t.H, n: f.n, frame: null, ground: 0, up: f.up || 'guessed' };
}

/** Upright splats (uprightSplats) turned clockwise by turn degrees (a compass turn): new arrays. */
export function turnSplats(u, turn = 0) {
  if (!turn) return { S: u.S, H: u.H, n: u.n };
  const t = transformSplats(u.S, u.n, u.H, turnZ(turn));
  return { S: t.S, H: t.H, n: u.n };
}

/** Points for the 3D view's point mode from splats: their middles and colours (opaque ones), at most maxN. */
export function splatCloud(S, n, maxN = 2e6) {
  const keep = [];
  for (let i = 0; i < n; i++) if (sigmoid(S[SF * i + 3]) >= 0.3) keep.push(i);
  const step = Math.max(1, keep.length / maxN), m = Math.floor(keep.length / step), xyz = new Float32Array(3 * m), rgb = new Uint8Array(3 * m);
  for (let k = 0; k < m; k++) {
    const o = SF * keep[Math.floor(k * step)];
    xyz[3 * k] = S[o]; xyz[3 * k + 1] = S[o + 1]; xyz[3 * k + 2] = S[o + 2];
    for (let c = 0; c < 3; c++) rgb[3 * k + c] = Math.max(0, Math.min(255, Math.round(S[o + 12 + c] * 255)));
  }
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let k = 0; k < m; k++) { x0 = Math.min(x0, xyz[3 * k]); x1 = Math.max(x1, xyz[3 * k]); y0 = Math.min(y0, xyz[3 * k + 1]); y1 = Math.max(y1, xyz[3 * k + 1]); }
  return { xyz, rgb, n: m, spacing: m ? Math.max(0.005, Math.sqrt(((x1 - x0) * (y1 - y0)) / m)) : 0.05 };
}

/** The top view's picture (topView) on a canvas: north up, transparent where nothing. */
export function topCanvas(v) {
  const c = document.createElement('canvas');
  c.width = v.w; c.height = v.h;
  c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(v.rgba), v.w, v.h), 0, 0);
  return c;
}

// ---------------- a 3D model (mesh) as a site ----------------

/**
 * Ready to place, as uprightSplats for a mesh: z up (a .glb's own up, else guessed), upside down
 * when flip, scaled about its middle, the middle at x = y = 0 and the ground at 0; a mesh placed by
 * this app keeps its place. Returns { mesh (pos relative to mesh.origin), frame | null }.
 */
export function uprightMesh(f, { flip = false, scale = 1 } = {}) {
  const m = f.mesh;
  if (f.frame) return { mesh: m, frame: f.frame };
  const nv = m.nv, [ox, oy] = m.origin || [0, 0], P = new Float32Array(3 * nv);
  for (let i = 0; i < nv; i++) { P[3 * i] = m.pos[3 * i] + ox; P[3 * i + 1] = m.pos[3 * i + 1] + oy; P[3 * i + 2] = m.pos[3 * i + 2]; }
  // (a stand-in splat array, to find up, the middle and the ground the same way as splats')
  const step = Math.max(1, Math.floor(nv / 300000)), k = Math.ceil(nv / step), S = new Float32Array(SF * k);
  for (let i = 0, q = 0; i < nv; i += step, q++) { S[SF * q] = P[3 * i]; S[SF * q + 1] = P[3 * i + 1]; S[SF * q + 2] = P[3 * i + 2]; S[SF * q + 3] = 5; }
  let R = f.up === 'y' || f.up === 'z' ? [1, 0, 0, 0, 1, 0, 0, 0, 1] : guessUp(S, k);
  if (flip) R = mul3([1, 0, 0, 0, -1, 0, 0, 0, -1], R);
  const T = transformSplats(S, k, null, R).S, { middle, ground } = middleAndGround(T, k), sc = scale > 0 ? scale : 1;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < nv; i++) {
    const x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2];
    const X = (R[0] * x + R[1] * y + R[2] * z - middle[0]) * sc, Y = (R[3] * x + R[4] * y + R[5] * z - middle[1]) * sc, Z = (R[6] * x + R[7] * y + R[8] * z - ground) * sc;
    P[3 * i] = X; P[3 * i + 1] = Y; P[3 * i + 2] = Z;
    if (X < x0) x0 = X; if (X > x1) x1 = X; if (Y < y0) y0 = Y; if (Y > y1) y1 = Y;
  }
  // (flipped: the triangles' order too, so their fronts stay outside)
  let idx = m.idx;
  if (flip) { idx = Uint32Array.from(m.idx); for (let t = 0; t < m.nt; t++) { const a = idx[3 * t + 1]; idx[3 * t + 1] = idx[3 * t + 2]; idx[3 * t + 2] = a; } }
  return { mesh: { ...m, pos: P, idx, origin: [0, 0], bounds: [x0, y0, x1, y1], step: m.step * sc }, frame: null };
}

/** An upright mesh (uprightMesh) turned clockwise by turn degrees: a new mesh. */
export function turnMesh(m, turn = 0) {
  if (!turn) return m;
  const R = turnZ(turn), nv = m.nv, P = new Float32Array(3 * nv), [ox, oy] = m.origin || [0, 0];
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < nv; i++) {
    const x = m.pos[3 * i] + ox, y = m.pos[3 * i + 1] + oy, X = R[0] * x + R[1] * y, Y = R[3] * x + R[4] * y;
    P[3 * i] = X; P[3 * i + 1] = Y; P[3 * i + 2] = m.pos[3 * i + 2];
    if (X < x0) x0 = X; if (X > x1) x1 = X; if (Y < y0) y0 = Y; if (Y > y1) y1 = Y;
  }
  return { ...m, pos: P, origin: [0, 0], bounds: [x0, y0, x1, y1] };
}

/**
 * The view from straight above and the height map of a mesh (as topView): each triangle drawn into
 * the cells whose middles it covers, the highest showing, coloured from the texture (tex: { data, w, h },
 * ImageData-like) at that spot, else grey.
 */
export function meshTopView(m, tex = null, { maxCells = 4e6 } = {}) {
  const [ox, oy] = m.origin || [0, 0], P = m.pos, I = m.idx, U = m.uv;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < m.nv; i++) { const x = P[3 * i] + ox, y = P[3 * i + 1] + oy; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (!(x1 > x0 && y1 > y0)) throw new Error('The model is empty');
  const area = (x1 - x0) * (y1 - y0), cell = Math.max(0.01, Math.sqrt(area / maxCells), Math.min(m.step || 0.1, Math.sqrt(area / 2e5)) * 0.5);
  const w = Math.ceil((x1 - x0) / cell) + 1, h = Math.ceil((y1 - y0) / cell) + 1, N = w * h;
  const z = new Float32Array(N).fill(NaN), rgba = new Uint8ClampedArray(4 * N);
  for (let t = 0; t < m.nt; t++) {
    const a = I[3 * t], b = I[3 * t + 1], c = I[3 * t + 2];
    const ax = P[3 * a] + ox, ay = P[3 * a + 1] + oy, az = P[3 * a + 2], bx = P[3 * b] + ox, by = P[3 * b + 1] + oy, bz = P[3 * b + 2], cx = P[3 * c] + ox, cy = P[3 * c + 1] + oy, cz = P[3 * c + 2];
    const det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if (!det) continue;
    const i0 = Math.max(0, Math.ceil((Math.min(ax, bx, cx) - x0) / cell)), i1 = Math.min(w - 1, Math.floor((Math.max(ax, bx, cx) - x0) / cell));
    const j0 = Math.max(0, Math.ceil((Math.min(ay, by, cy) - y0) / cell)), j1 = Math.min(h - 1, Math.floor((Math.max(ay, by, cy) - y0) / cell));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const px = x0 + i * cell, py = y0 + j * cell;
      const l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / det, l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / det, l3 = 1 - l1 - l2;
      if (l1 < -1e-6 || l2 < -1e-6 || l3 < -1e-6) continue;
      const zz = l1 * az + l2 * bz + l3 * cz, k = j * w + i;
      if (zz <= z[k]) continue;
      z[k] = zz;
      let r = 150, g = 150, bl = 150;
      if (tex && U) {
        const u = l1 * U[2 * a] + l2 * U[2 * b] + l3 * U[2 * c], v = l1 * U[2 * a + 1] + l2 * U[2 * b + 1] + l3 * U[2 * c + 1];
        const tx = Math.min(tex.w - 1, Math.max(0, Math.floor(u * tex.w))), ty = Math.min(tex.h - 1, Math.max(0, Math.floor(v * tex.h))), q = 4 * (ty * tex.w + tx);
        r = tex.data[q]; g = tex.data[q + 1]; bl = tex.data[q + 2];
      }
      rgba[4 * k] = r; rgba[4 * k + 1] = g; rgba[4 * k + 2] = bl; rgba[4 * k + 3] = 255;
    }
  }
  const flip = new Uint8ClampedArray(4 * N), zf = new Float32Array(N);
  for (let j = 0; j < h; j++) { flip.set(rgba.subarray(4 * j * w, 4 * (j + 1) * w), 4 * (h - 1 - j) * w); zf.set(z.subarray(j * w, (j + 1) * w), (h - 1 - j) * w); }
  return { x0, y0, x1: x0 + (w - 1) * cell, y1: y0 + (h - 1) * cell, cell, w, h, z: zf, rgba: flip };
}

/** A top view's heights as the app's surface grid (surface.js: row 0 the south edge), gaps at the lowest height. */
export function surfaceOfTop(v) {
  let lo = Infinity;
  for (const x of v.z) if (x < lo) lo = x;
  if (!Number.isFinite(lo)) lo = 0;
  const z = new Float32Array(v.w * v.h);
  for (let j = 0; j < v.h; j++) for (let i = 0; i < v.w; i++) { const q = v.z[(v.h - 1 - j) * v.w + i]; z[j * v.w + i] = Number.isFinite(q) ? q : lo; }
  return { x0: v.x0, y0: v.y0, cell: v.cell, w: v.w, h: v.h, z };
}
