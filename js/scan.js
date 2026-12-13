// Phone scans: a recording from the Stray Scanner app on a LiDAR iPhone or iPad (a folder, or a
// zip of it: rgb.mp4, odometry.csv with the phone's own tracked camera pose for every frame,
// camera_matrix.csv, depth/ and confidence/ maps from the LiDAR). Pure (no DOM): the reading of
// the files, the 16-bit depth PNGs, the choice of frames, the camera axes, and the LiDAR points the
// splats start from. scanio.js does the browser's part (the video's frames).
//
// The world here is the app's: z up, metres. ARKit's world has y up (gravity) and x, z level; it is
// turned so that its y is our z: (x, y, z) → (x, −z, y). The cameras are the app's: R takes the
// world into the camera, whose x is right, y down and z forward (camera.js).

/** The rows of a CSV with a header: { head: [lower-case names], rows: [[numbers or text]] }. */
export function readCSV(text) {
  const lines = String(text).split(/\r?\n/).filter((l) => l.trim());
  const head = lines[0].split(',').map((s) => s.trim().toLowerCase());
  const rows = lines.slice(1).map((l) => l.split(',').map((s) => { const t = s.trim(); return t === '' ? NaN : +t; }));
  return { head, rows };
}

/**
 * odometry.csv: [{ t (s), frame (number), p: [x, y, z] (ARKit world), q: [x, y, z, w], fx, fy, cx, cy
 * (NaN where the file has none: older recordings) }], in time order.
 */
export function parseOdometry(text) {
  const { head, rows } = readCSV(text);
  const col = (n) => head.indexOf(n);
  const need = ['timestamp', 'frame', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'];
  const missing = need.filter((n) => col(n) < 0);
  if (missing.length) throw new Error(`odometry.csv has no ${missing.join(', ')} column`);
  const [it, ifr, ix, iy, iz, iqx, iqy, iqz, iqw] = need.map(col), [ifx, ify, icx, icy] = ['fx', 'fy', 'cx', 'cy'].map(col);
  const out = [];
  for (const r of rows) {
    const o = { t: r[it], frame: r[ifr], p: [r[ix], r[iy], r[iz]], q: [r[iqx], r[iqy], r[iqz], r[iqw]], fx: ifx >= 0 ? r[ifx] : NaN, fy: ify >= 0 ? r[ify] : NaN, cx: icx >= 0 ? r[icx] : NaN, cy: icy >= 0 ? r[icy] : NaN };
    if ([o.t, o.frame, ...o.p, ...o.q].every(Number.isFinite)) out.push(o);
  }
  out.sort((a, b) => a.t - b.t);
  return out;
}

/** camera_matrix.csv (3 × 3): { fx, fy, cx, cy }. */
export function parseCameraMatrix(text) {
  const v = String(text).split(/[\s,]+/).filter(Boolean).map(Number);
  if (v.length < 9 || !v.slice(0, 9).every(Number.isFinite)) throw new Error('camera_matrix.csv is not a 3 × 3 matrix');
  return { fx: v[0], fy: v[4], cx: v[2], cy: v[5] };
}

/** The rotation (row-major 3 × 3) of the unit quaternion [x, y, z, w]. */
export function quatToMat([x, y, z, w]) {
  const L = Math.hypot(x, y, z, w) || 1;
  x /= L; y /= L; z /= L; w /= L;
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ];
}

/**
 * A pose of odometry.csv as the app's camera: { R (world → camera), C }. The pose turns the camera's
 * axes into ARKit's world; `axes` says which camera axes those are: 'cv' (x right, y down, z
 * forward: as the app's) or 'gl' (ARKit's own: x right, y up, z backward). Which one a recording
 * has is found from its depth maps (see chooseAxes).
 */
export function poseToCam(row, axes = 'cv') {
  const M = quatToMat(row.q); // camera → ARKit world (columns: the camera's axes)
  const f = axes === 'gl' ? -1 : 1; // (y and z flipped for ARKit's own camera axes)
  // camera → our world: rows turned by (x, y, z) → (x, −z, y), columns 1 and 2 by f
  const c2w = [
    M[0], f * M[1], f * M[2],
    -M[6], -f * M[7], -f * M[8],
    M[3], f * M[4], f * M[5],
  ];
  const R = [c2w[0], c2w[3], c2w[6], c2w[1], c2w[4], c2w[7], c2w[2], c2w[5], c2w[8]];
  return { R, C: [row.p[0], -row.p[2], row.p[1]] };
}

/** The angle (radians) between two rotations. */
export function rotAngle(A, B) {
  let tr = 0;
  for (let i = 0; i < 3; i++) for (let k = 0; k < 3; k++) tr += A[3 * i + k] * B[3 * i + k];
  return Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2)));
}

/**
 * Which frames to use, `n` of them: spread evenly along the way the camera went (how far it moved
 * against the distance to the scene, `depth` m, and how far it turned), the steadiest of each stretch
 * (moving and turning least just then: the least blur). The first `skip` seconds are left out (the
 * phone's tracking settling). cams: [{ R, C }], times: [s]. Returns indices, in order, and how far
 * the camera went: { idx, moved (m), turned (rad) }.
 */
export function chooseFrames(cams, times, n, { depth = 1.5, skip = 0.3 } = {}) {
  const N = cams.length;
  if (!N) return { idx: [], moved: 0, turned: 0 };
  const s = new Float64Array(N);
  let moved = 0, turned = 0;
  for (let k = 1; k < N; k++) {
    const a = cams[k - 1], b = cams[k];
    const d = Math.hypot(b.C[0] - a.C[0], b.C[1] - a.C[1], b.C[2] - a.C[2]), r = rotAngle(a.R, b.R);
    moved += d; turned += r;
    s[k] = s[k - 1] + d / depth + r;
  }
  const speed = (k) => {
    const a = cams[Math.max(0, k - 1)], b = cams[Math.min(N - 1, k + 1)], dt = times[Math.min(N - 1, k + 1)] - times[Math.max(0, k - 1)];
    const v = Math.hypot(b.C[0] - a.C[0], b.C[1] - a.C[1], b.C[2] - a.C[2]) / depth + rotAngle(a.R, b.R);
    return dt > 0 ? v / dt : v * 1e3;
  };
  let first = 0;
  while (first < N - 1 && times[first] - times[0] < skip) first++;
  const s0 = s[first], span = s[N - 1] - s0, idx = [];
  if (!(span > 0)) return { idx: [first], moved, turned };
  let k = first;
  for (let i = 0; i < n; i++) {
    const hi = s0 + (span * (i + 1)) / n;
    let best = -1, bv = Infinity;
    for (; k < N && (s[k] < hi || (i === n - 1 && k === N - 1)); k++) { const v = speed(k); if (v < bv) { bv = v; best = k; } }
    if (best >= 0) idx.push(best);
  }
  return { idx, moved, turned };
}

// ---------------- depth maps ----------------

/**
 * A PNG's pixels (greyscale, 8 or 16 bits, not interlaced: what the scanner writes), inflated with
 * the browser's (or Node's) DecompressionStream: { w, h, bits, data (Uint8Array or Uint16Array) }.
 */
export async function decodePNG(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const sig = [137, 80, 78, 71, 13, 10, 26, 10];
  if (!sig.every((b, i) => u8[i] === b)) throw new Error('not a PNG');
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let p = 8, w = 0, h = 0, bits = 0, type = 0, lace = 0;
  const idat = [];
  while (p + 8 <= u8.length) {
    const len = dv.getUint32(p), kind = String.fromCharCode(u8[p + 4], u8[p + 5], u8[p + 6], u8[p + 7]);
    const d = u8.subarray(p + 8, p + 8 + len);
    if (kind === 'IHDR') { w = dv.getUint32(p + 8); h = dv.getUint32(p + 12); bits = u8[p + 16]; type = u8[p + 17]; lace = u8[p + 20]; }
    else if (kind === 'IDAT') idat.push(d);
    else if (kind === 'IEND') break;
    p += 12 + len;
  }
  if (type !== 0 || lace || (bits !== 8 && bits !== 16)) throw new Error(`a PNG kind not read here (colour type ${type}, ${bits} bits${lace ? ', interlaced' : ''})`);
  const raw = await inflate(idat);
  const bpp = bits / 8, stride = w * bpp, img = new Uint8Array(h * stride);
  if (raw.length < h * (stride + 1)) throw new Error('the PNG is cut short');
  for (let y = 0; y < h; y++) {
    const ft = raw[y * (stride + 1)], src = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)), o = y * stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? img[o + x - bpp] : 0, b = y ? img[o - stride + x] : 0, c = x >= bpp && y ? img[o - stride + x - bpp] : 0;
      let v = src[x];
      if (ft === 1) v += a;
      else if (ft === 2) v += b;
      else if (ft === 3) v += (a + b) >> 1;
      else if (ft === 4) { const pp = a + b - c, pa = Math.abs(pp - a), pb = Math.abs(pp - b), pc = Math.abs(pp - c); v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      img[o + x] = v;
    }
  }
  if (bits === 8) return { w, h, bits, data: img };
  const data = new Uint16Array(w * h);
  for (let i = 0; i < w * h; i++) data[i] = (img[2 * i] << 8) | img[2 * i + 1];
  return { w, h, bits, data };
}

async function inflate(parts) {
  const ds = new DecompressionStream('deflate'), wr = ds.writable.getWriter();
  for (const d of parts) wr.write(d);
  wr.close();
  return new Uint8Array(await new Response(ds.readable).arrayBuffer());
}

/** A .npy array (older scanner versions' depth maps): { w, h, data } (uint16, uint8 or float32). */
export function decodeNpy(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (u8[0] !== 0x93 || String.fromCharCode(...u8.subarray(1, 6)) !== 'NUMPY') throw new Error('not a .npy file');
  const major = u8[6], dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const hl = major >= 2 ? dv.getUint32(8, true) : dv.getUint16(8, true), h0 = major >= 2 ? 12 : 10;
  const head = new TextDecoder().decode(u8.subarray(h0, h0 + hl));
  const descr = /'descr':\s*'([^']+)'/.exec(head)?.[1], shape = /'shape':\s*\(([^)]*)\)/.exec(head)?.[1].split(',').map((s) => s.trim()).filter(Boolean).map(Number);
  if (!descr || !shape || shape.length < 2 || /True/.test(/'fortran_order':\s*(\w+)/.exec(head)?.[1] || '')) throw new Error('a .npy layout not read here');
  const [h, w] = shape, start = h0 + hl, n = w * h, buf = u8.slice(start, start + n * ({ '<u2': 2, '|u1': 1, '<f4': 4 }[descr] || 0)).buffer;
  if (descr === '<u2') return { w, h, data: new Uint16Array(buf, 0, n) };
  if (descr === '|u1') return { w, h, data: new Uint8Array(buf, 0, n) };
  if (descr === '<f4') return { w, h, data: new Float32Array(buf, 0, n) };
  throw new Error(`a .npy type not read here (${descr})`);
}

/** Depth in metres (Float32Array) from a decoded map: 16-bit is millimetres, float is metres. */
export function depthMetres(m) {
  if (m.data instanceof Float32Array) return m.data;
  const d = new Float32Array(m.data.length);
  for (let i = 0; i < d.length; i++) d[i] = m.data[i] / 1000;
  return d;
}

/**
 * How well two frames' depth maps agree, cameras as given: points of A's map (confident, every
 * `step` px) put where B sees them, and their depth there against B's map. Each frame: { R, C, K: {
 * f, cx, cy } at the map's size, depth (m), conf (or null), w, h }. Returns { agree (share within
 * 5 % + 2 cm), n (points compared) }.
 */
export function depthAgreement(A, B, { step = 4, minConf = 2 } = {}) {
  let n = 0, ok = 0;
  const { R: Ra, C: Ca, K: Ka } = A, { R: Rb, C: Cb, K: Kb } = B;
  for (let v = 0; v < A.h; v += step) for (let u = 0; u < A.w; u += step) {
    const q = v * A.w + u, d = A.depth[q];
    if (!(d > 0.1) || (A.conf && A.conf[q] < minConf)) continue;
    const xc = ((u - Ka.cx) / Ka.f) * d, yc = ((v - Ka.cy) / Ka.f) * d;
    // into the world (Rᵀ), then into B
    const X = Ca[0] + Ra[0] * xc + Ra[3] * yc + Ra[6] * d, Y = Ca[1] + Ra[1] * xc + Ra[4] * yc + Ra[7] * d, Z = Ca[2] + Ra[2] * xc + Ra[5] * yc + Ra[8] * d;
    const dx = X - Cb[0], dy = Y - Cb[1], dz = Z - Cb[2];
    const z = Rb[6] * dx + Rb[7] * dy + Rb[8] * dz;
    if (!(z > 0.1)) continue;
    const ub = Math.round((Kb.f * (Rb[0] * dx + Rb[1] * dy + Rb[2] * dz)) / z + Kb.cx), vb = Math.round((Kb.f * (Rb[3] * dx + Rb[4] * dy + Rb[5] * dz)) / z + Kb.cy);
    if (ub < 0 || vb < 0 || ub >= B.w || vb >= B.h) continue;
    const qb = vb * B.w + ub, db = B.depth[qb];
    if (!(db > 0.1) || (B.conf && B.conf[qb] < minConf)) continue;
    n++;
    if (Math.abs(db - z) < 0.05 * z + 0.02) ok++;
  }
  return { agree: n ? ok / n : 0, n };
}

/**
 * Which camera axes the recording's poses are in ('cv' or 'gl', see poseToCam): the one under which
 * frames a little apart agree on their depth. frames: [{ row, K, depth, conf, w, h }] (the chosen
 * frames, in order). Returns { axes, agree: { cv, gl }, pairs }.
 */
export function chooseAxes(frames, { gap = 3, pairs = 24 } = {}) {
  const res = {};
  const list = [];
  for (let i = 0; i + gap < frames.length && list.length < pairs; i += Math.max(1, Math.floor((frames.length - gap) / pairs))) list.push([i, i + gap]);
  for (const axes of ['cv', 'gl']) {
    let ok = 0, n = 0;
    for (const [i, j] of list) {
      const a = frames[i], b = frames[j];
      const r = depthAgreement({ ...a, ...poseToCam(a.row, axes) }, { ...b, ...poseToCam(b.row, axes) });
      ok += r.agree * r.n; n += r.n;
    }
    res[axes] = n ? ok / n : 0;
  }
  return { axes: res.gl > res.cv ? 'gl' : 'cv', agree: res, pairs: list.length };
}

/**
 * The LiDAR points the splats start from: every frame's confident depths (within `maxDepth` m, and
 * not on a depth edge, where the sensor smears foreground into background) put in the world and
 * joined in voxels of `voxel` m (mean position, colour and facing), those seen by at least `minSeen`
 * frames kept. frames: [{ R, C, K (map size), depth, conf, w, h, rgba (map size, or null) }].
 * Returns { xyz, rgb, nrm (Int8, towards the cameras), n, spacing }.
 */
export function lidarCloud(frames, { voxel = 0.01, maxDepth = 4.5, minConf = 2, minSeen = 2, maxN = 2e6 } = {}) {
  // an open hash of voxel keys
  let cap = 1 << 20, keys = new Float64Array(cap).fill(-1), slot = new Int32Array(cap);
  let n = 0, acc = new Float32Array(10 * 65536); // per voxel: x, y, z, r, g, b, nx, ny, nz, count (sums)
  const inv = 1 / voxel, OFF = 1 << 16, SPAN = 1 << 17; // (keys below 2^51: exact)
  const grow = () => {
    const ok = keys, os = slot;
    cap *= 2; keys = new Float64Array(cap).fill(-1); slot = new Int32Array(cap);
    for (let i = 0; i < ok.length; i++) if (ok[i] >= 0) put(ok[i], os[i]);
  };
  const put = (key, s) => { let h = hash(key, cap); while (keys[h] >= 0) h = (h + 1) & (cap - 1); keys[h] = key; slot[h] = s; };
  const find = (key) => {
    let h = hash(key, cap);
    while (keys[h] >= 0) { if (keys[h] === key) return slot[h]; h = (h + 1) & (cap - 1); }
    if (n * 2 >= cap) { grow(); return find(key); }
    if (10 * (n + 1) > acc.length) { const a = new Float32Array(acc.length * 2); a.set(acc); acc = a; }
    keys[h] = key; slot[h] = n;
    return n++;
  };
  const P = new Float64Array(3);
  for (const F of frames) {
    const { R, C, K, depth, conf, w, h, rgba } = F;
    const at = (u, v, out) => {
      const d = depth[v * w + u], x = ((u - K.cx) / K.f) * d, y = ((v - K.cy) / K.f) * d;
      out[0] = C[0] + R[0] * x + R[3] * y + R[6] * d; out[1] = C[1] + R[1] * x + R[4] * y + R[7] * d; out[2] = C[2] + R[2] * x + R[5] * y + R[8] * d;
    };
    const Pu = new Float64Array(3), Pv = new Float64Array(3);
    for (let v = 1; v < h - 1; v++) for (let u = 1; u < w - 1; u++) {
      const q = v * w + u, d = depth[q];
      if (!(d > 0.1 && d <= maxDepth) || (conf && conf[q] < minConf)) continue;
      // (a depth edge: a neighbour more than 4 % nearer or further)
      const dl = depth[q - 1], dr = depth[q + 1], du = depth[q - w], dd = depth[q + w], tol = 0.04 * d;
      if (!(Math.abs(dl - d) < tol && Math.abs(dr - d) < tol && Math.abs(du - d) < tol && Math.abs(dd - d) < tol)) continue;
      at(u, v, P); at(u + 1, v, Pu); at(u, v + 1, Pv);
      // facing: across the map's two directions, turned towards the camera
      const ax = Pu[0] - P[0], ay = Pu[1] - P[1], az = Pu[2] - P[2], bx = Pv[0] - P[0], by = Pv[1] - P[1], bz = Pv[2] - P[2];
      let nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
      const L = Math.hypot(nx, ny, nz) || 1;
      nx /= L; ny /= L; nz /= L;
      if (nx * (C[0] - P[0]) + ny * (C[1] - P[1]) + nz * (C[2] - P[2]) < 0) { nx = -nx; ny = -ny; nz = -nz; }
      const ix = Math.floor(P[0] * inv) + OFF, iy = Math.floor(P[1] * inv) + OFF, iz = Math.floor(P[2] * inv) + OFF;
      if (ix < 0 || iy < 0 || iz < 0 || ix >= SPAN || iy >= SPAN || iz >= SPAN) continue;
      const s = find((iz * SPAN + iy) * SPAN + ix), o = 10 * s;
      acc[o] += P[0]; acc[o + 1] += P[1]; acc[o + 2] += P[2];
      if (rgba) { acc[o + 3] += rgba[4 * q]; acc[o + 4] += rgba[4 * q + 1]; acc[o + 5] += rgba[4 * q + 2]; }
      else { acc[o + 3] += 128; acc[o + 4] += 128; acc[o + 5] += 128; }
      acc[o + 6] += nx; acc[o + 7] += ny; acc[o + 8] += nz; acc[o + 9]++;
    }
  }
  const need = frames.length >= 4 ? minSeen : 1;
  let m = 0;
  for (let s = 0; s < n; s++) if (acc[10 * s + 9] >= need) m++;
  // (too many: an even share)
  const every = m > maxN ? m / maxN : 1, keep = Math.min(m, Math.floor(maxN));
  const xyz = new Float32Array(3 * keep), rgb = new Uint8Array(3 * keep), nrm = new Int8Array(3 * keep);
  let k = 0, seen = 0;
  for (let s = 0; s < n && k < keep; s++) {
    const o = 10 * s, c = acc[o + 9];
    if (c < need) continue;
    if (Math.floor(seen++ / every) !== k) continue;
    xyz[3 * k] = acc[o] / c; xyz[3 * k + 1] = acc[o + 1] / c; xyz[3 * k + 2] = acc[o + 2] / c;
    rgb[3 * k] = acc[o + 3] / c; rgb[3 * k + 1] = acc[o + 4] / c; rgb[3 * k + 2] = acc[o + 5] / c;
    const L = Math.hypot(acc[o + 6], acc[o + 7], acc[o + 8]) || 1;
    nrm[3 * k] = Math.round((127 * acc[o + 6]) / L); nrm[3 * k + 1] = Math.round((127 * acc[o + 7]) / L); nrm[3 * k + 2] = Math.round((127 * acc[o + 8]) / L);
    k++;
  }
  return { xyz, rgb, nrm, n: k, spacing: voxel * Math.sqrt(every) };
}

function hash(key, cap) {
  // (the key's two halves mixed)
  const lo = key % 4294967296, hi = Math.floor(key / 4294967296);
  let h = Math.imul(lo ^ Math.imul(hi, 0x9e3779b1), 0x85ebca6b);
  h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35); h ^= h >>> 16;
  return h & (cap - 1);
}

/** Intrinsics scaled to another size of the same picture: { f, cx, cy } × s (pixel centres kept). */
export function scaleK(K, s) {
  return { f: K.f * s, cx: (K.cx + 0.5) * s - 0.5, cy: (K.cy + 0.5) * s - 0.5 };
}
