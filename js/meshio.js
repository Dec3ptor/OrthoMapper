// 3D model and point files for other apps: binary glTF (.glb), Wavefront OBJ with its material
// file, PLY (mesh or points, binary), STL (binary) and XYZ text. Pure writers: they take arrays in
// the axes the format expects and give Blobs.

const enc = new TextEncoder();
const pad4 = (n) => (n + 3) & ~3;

/**
 * Binary glTF 2.0: one mesh, optionally with a photo texture. pos: Float32Array (x, y, z) in glTF
 * axes (Y up, metres); idx: Uint32Array triangles (counter-clockwise from the front); uv:
 * Float32Array (u, v; v down the image) or null; image: Uint8Array (JPEG or PNG) or null. The
 * material is unlit (the photos already hold the light), for viewers that know KHR_materials_unlit.
 */
export function writeGLB({ pos, idx, uv = null, image = null, mime = 'image/jpeg', name = 'model', extras = null, rgba = null }) {
  const n = pos.length / 3, min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) { const v = pos[3 * i + a]; if (v < min[a]) min[a] = v; if (v > max[a]) max[a] = v; }
  if (!n) { min.fill(0); max.fill(0); }
  const parts = [], views = [], accessors = [];
  let off = 0;
  const view = (bytes, target) => {
    views.push({ buffer: 0, byteOffset: off, byteLength: bytes.byteLength, ...(target ? { target } : {}) });
    parts.push(bytes);
    const p = pad4(bytes.byteLength) - bytes.byteLength;
    if (p) parts.push(new Uint8Array(p));
    off += bytes.byteLength + p;
    return views.length - 1;
  };
  const u8 = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  accessors.push({ bufferView: view(u8(pos), 34962), componentType: 5126, count: n, type: 'VEC3', min, max });
  const attributes = { POSITION: 0 };
  if (uv) { attributes.TEXCOORD_0 = accessors.length; accessors.push({ bufferView: view(u8(uv), 34962), componentType: 5126, count: n, type: 'VEC2' }); }
  // (a colour a corner: RGBA bytes, 4 so each corner's starts on a 4-byte boundary as glTF wants)
  if (rgba) { attributes.COLOR_0 = accessors.length; accessors.push({ bufferView: view(u8(rgba), 34962), componentType: 5121, normalized: true, count: n, type: 'VEC4' }); }
  const indices = accessors.length;
  accessors.push({ bufferView: view(u8(idx), 34963), componentType: 5125, count: idx.length, type: 'SCALAR' });
  const pbr = { baseColorFactor: [1, 1, 1, 1], metallicFactor: 0, roughnessFactor: 1 };
  const json = {
    asset: { version: '2.0', generator: 'OrthoMapper', ...(extras ? { extras } : {}) },
    extensionsUsed: ['KHR_materials_unlit'],
    scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0, name }],
    meshes: [{ name, primitives: [{ attributes, indices, material: 0, mode: 4 }] }],
    materials: [{ name: 'photo', pbrMetallicRoughness: pbr, doubleSided: true, extensions: { KHR_materials_unlit: {} } }],
    accessors, bufferViews: views, buffers: null,
  };
  if (image && uv) {
    pbr.baseColorTexture = { index: 0 };
    json.images = [{ bufferView: view(image, 0), mimeType: mime }];
    json.samplers = [{ magFilter: 9729, minFilter: 9987, wrapS: 33071, wrapT: 33071 }];
    json.textures = [{ sampler: 0, source: 0 }];
  }
  json.buffers = [{ byteLength: off }];
  let js = enc.encode(JSON.stringify(json));
  const jl = pad4(js.length);
  if (jl !== js.length) { const p = new Uint8Array(jl).fill(0x20); p.set(js); js = p; }
  const head = new DataView(new ArrayBuffer(20));
  head.setUint32(0, 0x46546c67, true); head.setUint32(4, 2, true); head.setUint32(8, 12 + 8 + jl + 8 + off, true);
  head.setUint32(12, jl, true); head.setUint32(16, 0x4e4f534a, true);
  const bh = new DataView(new ArrayBuffer(8));
  bh.setUint32(0, off, true); bh.setUint32(4, 0x004e4942, true);
  return new Blob([head, js, bh, ...parts], { type: 'model/gltf-binary' });
}

/** Read a .glb back: { json, bin } (for the tests and checks). */
export function readGLB(buf) {
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error('not a glb');
  const jl = dv.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jl)));
  const bl = dv.getUint32(20 + jl, true);
  return { json, bin: buf.slice(28 + jl, 28 + jl + bl) };
}

/** Lines of text in pieces (a single string of a big model is too long for some browsers). */
function textParts() {
  const parts = [];
  let cur = [];
  return {
    add(s) { cur.push(s); if (cur.length >= 50000) { parts.push(cur.join('\n') + '\n'); cur = []; } },
    blob(type) { if (cur.length) parts.push(cur.join('\n') + '\n'); return new Blob(parts, { type }); },
  };
}

/**
 * Wavefront OBJ: pos Float32Array (x, y, z, as the app reading it expects; Z up for GIS and CAD),
 * idx triangles, uv (v up the image here) or null; mtl: the material file's name, if any.
 */
export function writeOBJ({ pos, idx, uv = null, mtl = null, material = 'photo', comments = [] }) {
  const T = textParts(), n = pos.length / 3;
  for (const c of comments) T.add('# ' + c);
  if (mtl) T.add('mtllib ' + mtl);
  T.add('o model');
  for (let i = 0; i < n; i++) T.add(`v ${pos[3 * i].toFixed(3)} ${pos[3 * i + 1].toFixed(3)} ${pos[3 * i + 2].toFixed(3)}`);
  if (uv) for (let i = 0; i < n; i++) T.add(`vt ${uv[2 * i].toFixed(6)} ${uv[2 * i + 1].toFixed(6)}`);
  if (mtl) T.add('usemtl ' + material);
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t] + 1, b = idx[t + 1] + 1, c = idx[t + 2] + 1;
    T.add(uv ? `f ${a}/${a} ${b}/${b} ${c}/${c}` : `f ${a} ${b} ${c}`);
  }
  return T.blob('model/obj');
}

/** The OBJ's material file: the photo texture, unlit. */
export function writeMTL(texture, material = 'photo') {
  return [`newmtl ${material}`, 'Ka 1.000 1.000 1.000', 'Kd 1.000 1.000 1.000', 'Ks 0.000 0.000 0.000', 'd 1.0', 'illum 1', `map_Kd ${texture}`, ''].join('\n');
}

/** PLY header lines. */
function plyHeader(comments, n, faces, colour) {
  return enc.encode([
    'ply', 'format binary_little_endian 1.0', ...comments.map((c) => 'comment ' + c),
    `element vertex ${n}`, 'property float x', 'property float y', 'property float z',
    ...(colour ? ['property uchar red', 'property uchar green', 'property uchar blue'] : []),
    ...(faces != null ? [`element face ${faces}`, 'property list uchar int vertex_indices'] : []),
    'end_header', '',
  ].join('\n'));
}

/** PLY (binary): a mesh when idx is given, else points; rgb: Uint8Array (r, g, b per point) or null. */
export function writePLY({ pos, idx = null, rgb = null, comments = [] }) {
  const n = pos.length / 3, vs = 12 + (rgb ? 3 : 0), nf = idx ? idx.length / 3 : null;
  const head = plyHeader(comments, n, nf, !!rgb);
  const body = new DataView(new ArrayBuffer(n * vs + (idx ? nf * 13 : 0)));
  for (let i = 0; i < n; i++) {
    const o = i * vs;
    body.setFloat32(o, pos[3 * i], true); body.setFloat32(o + 4, pos[3 * i + 1], true); body.setFloat32(o + 8, pos[3 * i + 2], true);
    if (rgb) { body.setUint8(o + 12, rgb[3 * i]); body.setUint8(o + 13, rgb[3 * i + 1]); body.setUint8(o + 14, rgb[3 * i + 2]); }
  }
  if (idx) for (let t = 0, o = n * vs; t < nf; t++, o += 13) {
    body.setUint8(o, 3); body.setInt32(o + 1, idx[3 * t], true); body.setInt32(o + 5, idx[3 * t + 1], true); body.setInt32(o + 9, idx[3 * t + 2], true);
  }
  return new Blob([head, body], { type: 'application/octet-stream' });
}

/** STL (binary): triangles with their normals, no colour. */
export function writeSTL({ pos, idx, header = 'OrthoMapper' }) {
  const nt = idx.length / 3, dv = new DataView(new ArrayBuffer(84 + nt * 50));
  const h = enc.encode(header.slice(0, 80));
  for (let i = 0; i < 80; i++) dv.setUint8(i, i < h.length ? h[i] : 0x20);
  dv.setUint32(80, nt, true);
  for (let t = 0; t < nt; t++) {
    const a = 3 * idx[3 * t], b = 3 * idx[3 * t + 1], c = 3 * idx[3 * t + 2];
    const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
    const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1;
    nx /= l; ny /= l; nz /= l;
    const o = 84 + t * 50;
    dv.setFloat32(o, nx, true); dv.setFloat32(o + 4, ny, true); dv.setFloat32(o + 8, nz, true);
    for (let k = 0; k < 3; k++) {
      const p = [a, b, c][k];
      dv.setFloat32(o + 12 + 12 * k, pos[p], true); dv.setFloat32(o + 16 + 12 * k, pos[p + 1], true); dv.setFloat32(o + 20 + 12 * k, pos[p + 2], true);
    }
  }
  return new Blob([dv], { type: 'model/stl' });
}

/** XYZ text: one point a line, "x y z r g b" (or "x y z"), full coordinates. */
export function writeXYZ({ x, y, z, rgb = null, n }) {
  const T = textParts();
  for (let i = 0; i < n; i++) T.add(`${x[i].toFixed(3)} ${y[i].toFixed(3)} ${z[i].toFixed(3)}` + (rgb ? ` ${rgb[3 * i]} ${rgb[3 * i + 1]} ${rgb[3 * i + 2]}` : ''));
  return T.blob('text/plain');
}
