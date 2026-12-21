// Gaussian splats ("3D Gaussian splatting"): the scene as many small coloured, see-through blobs,
// each a 3D Gaussian (a centre, three sizes and a turn: an ellipsoid; an opacity; a colour), drawn
// front to back into each photo's view and moved, sized, turned and coloured until the drawings
// match the photos. They show what a mesh can't (fine, thin and plain things look as in the photos)
// but are not a surface: for viewing, not measuring.
//
// This file: the maths in plain JavaScript (the GPU trainer, gpusplat.js, does the same in WGSL and
// is checked against it), the first splats from the full-3D points, growing and pruning them, and the
// standard .ply file. A splat is SF floats: [x y z opacity] [log sx, sy, sz, ν] [qw qx qy qz] [r g b 0]
// (opacity before the sigmoid, sizes in metres before exp, colour 0..1; ν: the most pixels a metre
// any photo gives it, for the 3D filter below, 0 when not known; −ν once the filter is baked in).
//
// Drawing (as in the original paper): each splat's ellipsoid seen from the camera is a 2D Gaussian
// (its covariance J W Σ Wᵀ Jᵀ, J the projection's derivative there, plus 0.3 px² so none is thinner
// than a pixel); the picture is cut into 16 × 16 tiles, each splat listed in the tiles its ellipse
// reaches, nearest first; each pixel takes alpha = min(0.99, opacity · exp(−½ dᵀ Σ⁻¹ d)) from each in
// turn (skipping those under 1/255) until what light is left drops under 1e−4. Against aliasing, the
// 3D filter of Mip-Splatting (Yu et al. 2024): Σ + s² I with s² = 0.2 / ν², the opacity scaled so the
// splat's total stays the same (√(det before / det after)): no splat sharper than the photos could
// show it, so no thin, spiky splats when looking closer than the photos did. It is baked into the
// sizes and opacities when training ends (bakeFilter: standard splats). Mip-Splatting's 2D filter
// (0.1 px² with the opacity scaled likewise, in place of the 0.3 px²) was tried and left out of
// training: it kept small splats from being opaque, so busy texture finer than a pixel (grass) came
// out worse; the 3D view uses it only when looking from further than the photos did (see viewer3d.js).

export const SF = 16; // floats per splat
export const TILE = 16;
export const SH0 = 0.28209479177387814; // the 0th spherical harmonic (the .ply's colour)
// the angle term (degree-1 spherical harmonics): a splat's colour as seen along d (the unit direction
// from the camera to it) is its colour + Σ_k h_k Y_k(d), Y = SH1 (−d_y, d_z, −d_x) (the paper's code's
// order); h: HF floats a splat, three (r, g, b, Ȳ_k) by k, kept apart from the splats (H), when used.
// While training, the term is about the splat's mean direction: h_k (Y_k − Ȳ_k), Ȳ_k the running mean
// of Y_k over the photos that see it. Else a part all the photos share (a drone's photos all look
// down at about the same angle) would learn as the colour did, drift, and tint views from elsewhere
// (from lower down); about the mean, that part is the colour's alone. Baked in at the end (bakeSH):
// the colour less Σ h_k Ȳ_k, Ȳ 0, so the splats are standard ones.
export const SH1 = 0.4886025119029199, HF = 12;
/** The angle term's basis for splat o (SF floats) seen from C: [Y0, Y1, Y2]. */
export function shBasis(S, o, C) {
  const dx = S[o] - C[0], dy = S[o + 1] - C[1], dz = S[o + 2] - C[2], L = Math.hypot(dx, dy, dz) || 1;
  return [(-SH1 * dy) / L, (SH1 * dz) / L, (-SH1 * dx) / L];
}
const ALPHA_MIN = 1 / 255, ALPHA_MAX = 0.99, T_MIN = 1e-4, NEAR = 0.2;
/** The 3D filter's variance at the photos' sampling rate (px²); the 2D blur (px², as the paper's). */
export const MIP3 = 0.2, DILATE = 0.3;

export const sigmoid = (x) => 1 / (1 + Math.exp(-x));
export const logit = (p) => Math.log(p / (1 - p));

/** Rotation matrix (row-major) of quaternion (w, x, y, z), normalised first. */
export function quatRot(w, x, y, z, out = new Float64Array(9)) {
  const n = Math.hypot(w, x, y, z) || 1;
  w /= n; x /= n; y /= n; z /= n;
  out[0] = 1 - 2 * (y * y + z * z); out[1] = 2 * (x * y - w * z); out[2] = 2 * (x * z + w * y);
  out[3] = 2 * (x * y + w * z); out[4] = 1 - 2 * (x * x + z * z); out[5] = 2 * (y * z - w * x);
  out[6] = 2 * (x * z - w * y); out[7] = 2 * (y * z + w * x); out[8] = 1 - 2 * (x * x + y * y);
  return out;
}

/** Quaternion (w, x, y, z) turning +z to unit vector (nx, ny, nz). */
export function quatFromZ(nx, ny, nz) {
  // half-way vector between z and n
  if (nz < -0.999999) return [0, 1, 0, 0];
  const w = 1 + nz, n = Math.hypot(w, -ny, nx);
  return [w / n, -ny / n, nx / n, 0];
}

/**
 * A pinhole camera for splats: { f, cx, cy, w, h, R (world → camera, row-major), C }. (Photos are
 * undistorted to this first.)
 */
export function splatCamera(f, cx, cy, w, h, R, C) { return { f, cx, cy, w, h, R, C }; }

/**
 * Each splat as the camera sees it. Returns { u, v (centre, px), A, B, Cc (inverse covariance: the
 * exponent is −½(A dx² + Cc dy²) − B dx dy), depth, radius (its reach, px; 0: not seen), a0
 * (opacity), rect (its tiles' box x0, y0, x1, y1, end exclusive: the rows y0 to y1, each row's own
 * tiles by ellipseSpan), n }.
 */
export function projectSplats(S, n, cam, H = null) {
  const P = { col: new Float64Array(3 * n), u: new Float64Array(n), v: new Float64Array(n), A: new Float64Array(n), B: new Float64Array(n), Cc: new Float64Array(n), depth: new Float64Array(n), radius: new Float64Array(n), a0: new Float64Array(n), rect: new Int32Array(4 * n), n };
  const { f, cx, cy, w, h, R, C } = cam, tx = Math.ceil(w / TILE), ty = Math.ceil(h / TILE);
  const limx = 1.3 * (w / 2 / f), limy = 1.3 * (h / 2 / f), Rq = new Float64Array(9), Sg = new Float64Array(6);
  for (let i = 0; i < n; i++) {
    const o = i * SF, dx = S[o] - C[0], dy = S[o + 1] - C[1], dz = S[o + 2] - C[2];
    const X = R[0] * dx + R[1] * dy + R[2] * dz, Y = R[3] * dx + R[4] * dy + R[5] * dz, Z = R[6] * dx + R[7] * dy + R[8] * dz;
    if (Z < NEAR) continue;
    cov3(S, o, Rq, Sg);
    const xz = Math.max(-limx, Math.min(limx, X / Z)), yz = Math.max(-limy, Math.min(limy, Y / Z));
    // T = J R (2 × 3), J = [[f/Z, 0, −f xz/Z], [0, f/Z, −f yz/Z]]
    const T0 = [], T1 = [];
    for (let b = 0; b < 3; b++) { T0[b] = (f / Z) * R[b] - ((f * xz) / Z) * R[6 + b]; T1[b] = (f / Z) * R[3 + b] - ((f * yz) / Z) * R[6 + b]; }
    const F = filtered(S, o, Sg, T0, T1), a = F.a, bb = F.b, c = F.c, det = F.det;
    if (!(det > 0)) continue;
    const u = f * (X / Z) + cx, v = f * (Y / Z) + cy, a0 = sigmoid(S[o + 3]) * F.k;
    if (!(a0 >= ALPHA_MIN)) continue;
    // its tiles (as the GPU's: ellipse below), row by row
    const e = ellipseOf(u, v, c / det, -bb / det, a / det, a0), [y0, y1] = ellipseRows(e, ty);
    let cnt = 0, x0 = tx, x1 = 0;
    for (let y = y0; y < y1; y++) { const [xa, xb] = ellipseSpan(e, y, tx); if (xb > xa) { cnt += xb - xa; x0 = Math.min(x0, xa); x1 = Math.max(x1, xb); } }
    if (!cnt) continue;
    P.u[i] = u; P.v[i] = v; P.A[i] = c / det; P.B[i] = -bb / det; P.Cc[i] = a / det; P.depth[i] = Z; P.radius[i] = Math.max(e.hx, e.hy); P.a0[i] = a0;
    P.rect[4 * i] = x0; P.rect[4 * i + 1] = y0; P.rect[4 * i + 2] = x1; P.rect[4 * i + 3] = y1;
    // its colour from here (with the angle term, H)
    for (let ch = 0; ch < 3; ch++) P.col[3 * i + ch] = S[o + 12 + ch];
    if (H) { const Y = shBasis(S, o, C); for (let k = 0; k < 3; k++) for (let ch = 0; ch < 3; ch++) P.col[3 * i + ch] += H[HF * i + 4 * k + ch] * (Y[k] - H[HF * i + 4 * k + 3]); }
  }
  return P;
}

/**
 * A splat's tiles, as tight as they go (Speedy-Splat's SnugBox and AccuTile, as the GPU's ELLIPSE in
 * gpusplat.js): the ellipse where its opacity a0 is ALPHA_MIN or more (the exponent −½(A dx² +
 * 2B dx dy + Cc dy²) at least ln(ALPHA_MIN / a0)), and in each row of tiles only those from its left
 * edge to its right within the row's band of pixels (centres 16y to 16y + 15).
 */
export function ellipseOf(u, v, A, B, Cc, a0) {
  const D = A * Cc - B * B, t = 2 * Math.log(Math.max(a0, ALPHA_MIN) / ALPHA_MIN);
  return { u, v, A, B, C: Cc, D, t, hx: Math.sqrt(Math.max(0, (t * Cc) / D)), hy: Math.sqrt(Math.max(0, (t * A) / D)) };
}
const ELL_EPS = 0.01;
/** Its rows of tiles: [first, past the last]. */
export function ellipseRows(e, ty) {
  const cl = (x) => Math.min(ty, Math.max(0, x));
  return [cl(Math.ceil((e.v - e.hy - ELL_EPS - 15) / TILE)), cl(Math.floor((e.v + e.hy + ELL_EPS) / TILE) + 1)];
}
/** Its tiles in row y: [first, past the last] (none when the second is not past the first). */
export function ellipseSpan(e, y, tx) {
  const lo = Math.max(y * TILE - e.v, -e.hy), hi = Math.min(y * TILE + 15 - e.v, e.hy);
  if (lo > hi) return [0, 0];
  const X = (dy, sg) => (-e.B * dy + sg * Math.sqrt(Math.max(0, e.A * e.t - e.D * dy * dy))) / e.A;
  let xl = Math.min(X(lo, -1), X(hi, -1)), xr = Math.max(X(lo, 1), X(hi, 1));
  // (the edge turns back at the leftmost and rightmost points: in the band, they are its ends)
  const dl = (e.B * e.hx) / e.C;
  if (lo <= dl && dl <= hi) xl = -e.hx;
  if (lo <= -dl && -dl <= hi) xr = e.hx;
  const cl = (x) => Math.min(tx, Math.max(0, x));
  return [cl(Math.ceil((e.u + xl - ELL_EPS - 15) / TILE)), cl(Math.floor((e.u + xr + ELL_EPS) / TILE) + 1)];
}

// Σ = M Mᵀ, M = Rq diag(exp s): its six entries (xx, xy, xz, yy, yz, zz) into Sg; Rq left in Rq
function cov3(S, o, Rq, Sg) {
  quatRot(S[o + 8], S[o + 9], S[o + 10], S[o + 11], Rq);
  const e0 = Math.exp(S[o + 4]), e1 = Math.exp(S[o + 5]), e2 = Math.exp(S[o + 6]);
  const M = [Rq[0] * e0, Rq[1] * e1, Rq[2] * e2, Rq[3] * e0, Rq[4] * e1, Rq[5] * e2, Rq[6] * e0, Rq[7] * e1, Rq[8] * e2];
  Sg[0] = M[0] * M[0] + M[1] * M[1] + M[2] * M[2]; Sg[1] = M[0] * M[3] + M[1] * M[4] + M[2] * M[5]; Sg[2] = M[0] * M[6] + M[1] * M[7] + M[2] * M[8];
  Sg[3] = M[3] * M[3] + M[4] * M[4] + M[5] * M[5]; Sg[4] = M[3] * M[6] + M[4] * M[7] + M[5] * M[8]; Sg[5] = M[6] * M[6] + M[7] * M[7] + M[8] * M[8];
  return M;
}
// The 2D covariance (a, b, c) with the 3D filter and the 2D blur, its determinant, the opacity's
// factor k (the 3D filter's), and s2 (the 3D filter's variance).
function filtered(S, o, Sg, T0, T1) {
  const nu = S[o + 7], s2 = nu > 0 ? MIP3 / (nu * nu) : 0;
  const a = quad(T0, Sg, T0) + s2 * dot3(T0, T0) + DILATE, b = quad(T0, Sg, T1) + s2 * dot3(T0, T1), c = quad(T1, Sg, T1) + s2 * dot3(T1, T1) + DILATE;
  let k3 = 1;
  if (s2 > 0) for (let k = 4; k < 7; k++) { const e2 = Math.exp(2 * S[o + k]); k3 *= e2 / (e2 + s2); }
  return { s2, a, b, c, det: a * c - b * b, k: Math.sqrt(k3) };
}
const dot3 = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
// pᵀ Σ q for the symmetric Σ in six entries
function quad(p, s, q) {
  return p[0] * (s[0] * q[0] + s[1] * q[1] + s[2] * q[2]) + p[1] * (s[1] * q[0] + s[3] * q[1] + s[4] * q[2]) + p[2] * (s[2] * q[0] + s[4] * q[1] + s[5] * q[2]);
}

/** For each tile, the splats touching it, nearest first (by depth, then number: as the GPU). */
export function tileLists(P, cam) {
  const tx = Math.ceil(cam.w / TILE), ty = Math.ceil(cam.h / TILE), lists = Array.from({ length: tx * ty }, () => []);
  for (let i = 0; i < P.n; i++) {
    if (!P.radius[i]) continue;
    const e = ellipseOf(P.u[i], P.v[i], P.A[i], P.B[i], P.Cc[i], P.a0[i]);
    for (let y = P.rect[4 * i + 1]; y < P.rect[4 * i + 3]; y++) {
      const [xa, xb] = ellipseSpan(e, y, tx);
      for (let x = xa; x < xb; x++) lists[y * tx + x].push(i);
    }
  }
  const key = Float32Array.from(P.depth); // (the GPU's depths are 32-bit)
  for (const L of lists) L.sort((a, b) => key[a] - key[b] || a - b);
  return { lists, tx, ty };
}

/**
 * Draw the splats (CPU). Returns { img (rgb, Float32), T (light left), last (how many of the tile's
 * list each pixel went through), dz (Σ weight × depth: the depth guide's), P, lists }. zHeld: each
 * splat's depth for dz instead of its own (as the guide's gradients take it: held, not moved); H:
 * the angle term (HF floats a splat), or null.
 */
export function renderCPU(S, n, cam, bg = [0, 0, 0], zHeld = null, H = null) {
  const P = projectSplats(S, n, cam, H), { lists, tx } = tileLists(P, cam), { w, h } = cam;
  const img = new Float64Array(3 * w * h), Tl = new Float64Array(w * h), last = new Int32Array(w * h), dz = new Float64Array(w * h);
  for (let py = 0; py < h; py++) for (let px = 0; px < w; px++) {
    const L = lists[Math.floor(py / TILE) * tx + Math.floor(px / TILE)];
    let T = 1, r = 0, g = 0, b = 0, k = 0, end = 0, z = 0;
    for (; k < L.length; k++) {
      const i = L[k], dx = P.u[i] - px, dy = P.v[i] - py;
      const power = -0.5 * (P.A[i] * dx * dx + P.Cc[i] * dy * dy) - P.B[i] * dx * dy;
      if (power > 0) continue;
      const al = Math.min(ALPHA_MAX, P.a0[i] * Math.exp(power));
      if (al < ALPHA_MIN) continue;
      const Tn = T * (1 - al);
      if (Tn < T_MIN) break;
      const wgt = al * T;
      r += P.col[3 * i] * wgt; g += P.col[3 * i + 1] * wgt; b += P.col[3 * i + 2] * wgt; z += (zHeld ? zHeld[i] : P.depth[i]) * wgt;
      T = Tn; end = k + 1;
    }
    const p = py * w + px;
    img[3 * p] = r + T * bg[0]; img[3 * p + 1] = g + T * bg[1]; img[3 * p + 2] = b + T * bg[2];
    Tl[p] = T; last[p] = end; dz[p] = z;
  }
  return { img, T: Tl, last, dz, P, lists };
}

// ---------------- the depth guide ----------------
//
// Full 3D's points say where the surface is; the splats learn only from the photos, and with few
// photos many arrangements match them, some with splats floating off the surface (fuzz in front of
// things, seen from between the photos). The guide fades such splats, and only them: each photo is
// cut into blocks (B px), and only where the points show a surface surely (enough of them, none
// much behind, the nearest on a plane: no edges, no trees, no grass) is the block's mean drawn depth
// compared with it, past a
// tolerance (the points' own error). The comparison is through the splats' weights only (a splat's
// depth is not moved to the surface): a block drawn too near fades its near splats, so fine detail
// the points missed is left to the photos, and the weight fades late in training.

/**
 * The guide's targets: for each camera, the depth (m, along its axis) of the surface the points show
 * in each B × B block of its photo, where they show one surely: the mean of the nearest (those within
 * 3 spacings and 1% of the nearest), where at least `min` fall, at most a quarter lie further, and
 * the nearest lie on a plane (their rms off the plane that fits them best, depth against the pixel,
 * at most `flat` spacings; else 0: no guide there). The plane keeps the guide off bumpy things
 * (grass, a hedge, gravel): there the points' mean is not the depth the photos see first.
 * Returns [{ d: Float32Array (gw × gh), gw, gh, B }].
 */
export function depthPriors(xyz, n, cams, { B = 16, spacing = 0.1, min = 3, flat = 0.5 } = {}) {
  const cell = new Int32Array(n), zs = new Float32Array(n), qx = new Float32Array(n), qy = new Float32Array(n);
  return cams.map(({ f, cx, cy, w, h, R, C }) => {
    const gw = Math.ceil(w / B), gh = Math.ceil(h / B), N = gw * gh, zmin = new Float32Array(N).fill(Infinity);
    for (let i = 0; i < n; i++) {
      cell[i] = -1;
      const dx = xyz[3 * i] - C[0], dy = xyz[3 * i + 1] - C[1], dz = xyz[3 * i + 2] - C[2];
      const Z = R[6] * dx + R[7] * dy + R[8] * dz;
      if (!(Z > NEAR)) continue;
      // (pixel centres at whole numbers)
      const px = Math.floor((f * (R[0] * dx + R[1] * dy + R[2] * dz)) / Z + cx + 0.5), py = Math.floor((f * (R[3] * dx + R[4] * dy + R[5] * dz)) / Z + cy + 0.5);
      if (px < 0 || py < 0 || px >= w || py >= h) continue;
      const c = Math.floor(py / B) * gw + Math.floor(px / B);
      cell[i] = c; zs[i] = Z; qx[i] = px % B; qy[i] = py % B;
      if (Z < zmin[c]) zmin[c] = Z;
    }
    // (per block, of the nearest: count, and sums of x, y (px in the block), z (m past the nearest)
    // and their products, for the plane z = a + b x + c y that fits them best)
    const all = new Uint32Array(N), front = new Uint32Array(N), sum = new Float64Array(N), M = new Float64Array(9 * N);
    for (let i = 0; i < n; i++) {
      const c = cell[i];
      if (c < 0) continue;
      all[c]++;
      if (zs[i] <= zmin[c] * 1.01 + 3 * spacing) {
        front[c]++; sum[c] += zs[i];
        const x = qx[i], y = qy[i], z = zs[i] - zmin[c], o = 9 * c;
        M[o] += x; M[o + 1] += y; M[o + 2] += z; M[o + 3] += x * x; M[o + 4] += x * y; M[o + 5] += y * y; M[o + 6] += x * z; M[o + 7] += y * z; M[o + 8] += z * z;
      }
    }
    const d = new Float32Array(N), lim = (flat * spacing) ** 2;
    for (let c = 0; c < N; c++) {
      const k = front[c];
      if (k < min || 4 * (all[c] - k) > all[c]) continue;
      // (the spread about the plane: with fewer than 5 points, or all in a line, about their mean)
      const o = 9 * c, mx = M[o] / k, my = M[o + 1] / k, mz = M[o + 2] / k;
      const xx = M[o + 3] / k - mx * mx, xy = M[o + 4] / k - mx * my, yy = M[o + 5] / k - my * my, xz = M[o + 6] / k - mx * mz, yz = M[o + 7] / k - my * mz, zz = M[o + 8] / k - mz * mz;
      const det = xx * yy - xy * xy;
      let v = zz;
      if (k >= 5 && det > 1e-6 * (xx + yy + 1e-12) ** 2) { const b = (xz * yy - yz * xy) / det, cc = (yz * xx - xz * xy) / det; v = zz - b * xz - cc * yz; }
      if (v <= lim) d[c] = sum[c] / k;
    }
    return { d, gw, gh, B };
  });
}

/**
 * The guide's loss and its gradient by each pixel's weighted depth offset, from a drawing (renderCPU)
 * and the photo's targets (depthPriors, for this photo's size: B px blocks). Per block with a target
 * P: R = the mean over its pixels (in mask, when given) of Σ weight × (depth − P) / P; the loss is
 * weight × pixels × ρ(R), ρ nothing within the tolerance τ (the larger of tau and tolM / P), rising
 * smoothly to |R| − 1.5τ past 2τ. Returns { loss, gd (per pixel: weight × ρ'(R)), guided, pulled
 * (blocks with a target, and of those past τ) }.
 */
export function depthLossCPU(R0, cam, prior, { weight = 0.5, tau = 0.01, tolM = 0, mask = null } = {}) {
  const { w, h } = cam, { d, gw, B } = prior, gd = new Float64Array(w * h);
  let loss = 0, guided = 0, pulled = 0;
  for (let c = 0; c < d.length; c++) {
    const P = d[c];
    if (!P) continue;
    const x0 = (c % gw) * B, y0 = Math.floor(c / gw) * B;
    let sum = 0, N = 0;
    for (let y = y0; y < Math.min(h, y0 + B); y++) for (let x = x0; x < Math.min(w, x0 + B); x++) {
      const p = y * w + x;
      if (mask && !mask[p]) continue;
      sum += (R0.dz[p] - (1 - R0.T[p]) * P) / P; N++;
    }
    if (!N) continue;
    guided++;
    const Rb = sum / N, t = Math.max(tau, tolM / P), a = Math.abs(Rb);
    if (a <= t) continue;
    pulled++;
    loss += weight * N * (a < 2 * t ? (a - t) ** 2 / (2 * t) : a - 1.5 * t);
    const g = weight * Math.sign(Rb) * Math.min(1, (a - t) / t);
    for (let y = y0; y < Math.min(h, y0 + B); y++) for (let x = x0; x < Math.min(w, x0 + B); x++) { const p = y * w + x; if (!mask || mask[p]) gd[p] = g; }
  }
  return { loss, gd, guided, pulled };
}

/**
 * The depth guide for training (gpusplat.js trainSplats' depth): each view's targets from the points
 * (cams: the views' cameras as trained), in 16 px blocks, or 32 where too few points fall for most
 * 16 px ones; the tolerance 1% of the depth or three spacings (the points' error), whichever is more.
 * null when the points give no targets.
 */
export function depthGuide(xyz, n, cams, { spacing = 0.05, weight = 0.5 } = {}) {
  const share = (gs) => { let a = 0, b = 0; for (const p of gs) { b += p.d.length; for (const x of p.d) if (x > 0) a++; } return b ? a / b : 0; };
  let grids = depthPriors(xyz, n, cams, { B: 16, spacing });
  if (share(grids) < 0.25) { const g32 = depthPriors(xyz, n, cams, { B: 32, spacing }); if (share(g32) > share(grids)) grids = g32; }
  return share(grids) > 0 ? { grids, weight, tau: 0.01, tolM: 3 * spacing } : null;
}

/**
 * Gradients (CPU) of a loss with dL/d(picture) = gImg (rgb per pixel), through the drawing above;
 * with depth ({ gd, prior }: depthLossCPU's gradient and the photo's targets), the depth guide's too.
 * Returns { grad (SF per splat, as the splats), g2 (2D: |dL/d centre|, px, per splat), d2 (the 2D
 * gradients: u, v, A, B, Cc, opacity as drawn (filters counted), r, g, b; 9 per splat), abs2 (AbsGS's growth statistic:
 * the sum of each pixel's |dL/d centre|, px), score (Speedy-Splat's, with gImg all ones: the sum of
 * each pixel's (opacity · dL/d alpha)², each capped at 8, as the GPU's), gh (with H, the angle term
 * R0 was drawn with: its gradients, HF per splat; else null) }.
 */
export function backwardCPU(S, n, cam, R0, gImg, bg = [0, 0, 0], depth = null, H = null) {
  const { P, lists, T: Tl, last } = R0, { w, h } = cam, tx = Math.ceil(w / TILE);
  const d2 = new Float64Array(9 * n), abs2 = new Float64Array(n), score = new Float64Array(n);
  for (let py = 0; py < h; py++) for (let px = 0; px < w; px++) {
    const p = py * w + px, L = lists[Math.floor(py / TILE) * tx + Math.floor(px / TILE)];
    const g0 = gImg[3 * p], g1 = gImg[3 * p + 1], g2 = gImg[3 * p + 2];
    // (depth: { gd, prior }, the guide's: a fourth colour, each splat's (depth − P) / P, none behind)
    const gz = depth ? depth.gd[p] : 0, Pz = gz ? depth.prior.d[Math.floor(py / depth.prior.B) * depth.prior.gw + Math.floor(px / depth.prior.B)] : 0;
    let T = Tl[p], ar = T * bg[0], ag = T * bg[1], ab = T * bg[2], az = 0; // what lies behind: colour so far
    for (let k = last[p] - 1; k >= 0; k--) {
      const i = L[k], dx = P.u[i] - px, dy = P.v[i] - py;
      const power = -0.5 * (P.A[i] * dx * dx + P.Cc[i] * dy * dy) - P.B[i] * dx * dy;
      if (power > 0) continue;
      const G = Math.exp(power), raw = P.a0[i] * G, al = Math.min(ALPHA_MAX, raw);
      if (al < ALPHA_MIN) continue;
      const Tb = T / (1 - al), cr = P.col[3 * i], cg = P.col[3 * i + 1], cb = P.col[3 * i + 2];
      let dAl = g0 * (cr * Tb - ar / (1 - al)) + g1 * (cg * Tb - ag / (1 - al)) + g2 * (cb * Tb - ab / (1 - al));
      if (gz) { const cz = (P.depth[i] - Pz) / Pz; dAl += gz * (cz * Tb - az / (1 - al)); az += cz * al * Tb; }
      d2[9 * i + 6] += g0 * al * Tb; d2[9 * i + 7] += g1 * al * Tb; d2[9 * i + 8] += g2 * al * Tb;
      ar += cr * al * Tb; ag += cg * al * Tb; ab += cb * al * Tb;
      T = Tb;
      score[i] += Math.min(8, (P.a0[i] * dAl) ** 2);
      if (raw > ALPHA_MAX) continue;
      const dG = dAl * P.a0[i], dP = dG * G;
      d2[9 * i + 5] += dAl * G;
      const gu = dP * -(P.A[i] * dx + P.B[i] * dy), gv = dP * -(P.Cc[i] * dy + P.B[i] * dx);
      d2[9 * i] += gu; d2[9 * i + 1] += gv;
      abs2[i] += Math.hypot(gu, gv); // (AbsGS: each pixel's share's size)
      d2[9 * i + 2] += dP * -0.5 * dx * dx; d2[9 * i + 3] += dP * -dx * dy; d2[9 * i + 4] += dP * -0.5 * dy * dy;
    }
  }
  const grad = new Float32Array(SF * n), g2 = new Float32Array(n);
  const out = new Float64Array(SF);
  for (let i = 0; i < n; i++) {
    if (!P.radius[i]) continue;
    projectBackward(S, i, cam, d2.subarray(9 * i, 9 * i + 9), out);
    for (let k = 0; k < SF; k++) grad[SF * i + k] = out[k];
    g2[i] = Math.hypot(d2[9 * i], d2[9 * i + 1]);
  }
  // (the angle term: its colour's gradient × its basis, the direction held)
  let gh = null;
  if (H) {
    gh = new Float32Array(HF * n);
    for (let i = 0; i < n; i++) {
      if (!P.radius[i]) continue;
      const Y = shBasis(S, i * SF, cam.C);
      for (let k = 0; k < 3; k++) for (let ch = 0; ch < 3; ch++) gh[HF * i + 4 * k + ch] = d2[9 * i + 6 + ch] * (Y[k] - H[HF * i + 4 * k + 3]);
    }
  }
  return { grad, g2, d2, abs2, score, gh };
}

/**
 * The splat's gradients from its 2D ones (d: u, v, A, B, Cc, opacity as drawn, r, g, b) through the
 * projection and the filters: into out (SF, as the splat). (ν is not learned: its gradient stays 0.)
 */
export function projectBackward(S, i, cam, d, out) {
  out.fill(0);
  const { f, w, h, R, C } = cam, o = i * SF;
  const dx = S[o] - C[0], dy = S[o + 1] - C[1], dz = S[o + 2] - C[2];
  const X = R[0] * dx + R[1] * dy + R[2] * dz, Y = R[3] * dx + R[4] * dy + R[5] * dz, Z = R[6] * dx + R[7] * dy + R[8] * dz;
  const Rq = new Float64Array(9), Sg = new Float64Array(6), M = cov3(S, o, Rq, Sg);
  const limx = 1.3 * (w / 2 / f), limy = 1.3 * (h / 2 / f), cxz = Math.max(-limx, Math.min(limx, X / Z)), cyz = Math.max(-limy, Math.min(limy, Y / Z));
  const freeX = cxz === X / Z, freeY = cyz === Y / Z;
  const T0 = [], T1 = [];
  for (let b = 0; b < 3; b++) { T0[b] = (f / Z) * R[b] - ((f * cxz) / Z) * R[6 + b]; T1[b] = (f / Z) * R[3 + b] - ((f * cyz) / Z) * R[6 + b]; }
  const F = filtered(S, o, Sg, T0, T1), { a, b, c, det, s2 } = F, d2 = det * det;
  const [gu, gv, gA, gB, gC] = d;
  // inverse: A = c/det, B = −b/det, Cc = a/det
  const ga = (-c * c * gA + b * c * gB - b * b * gC) / d2;
  const gb = (2 * b * c * gA - (det + 2 * b * b) * gB + 2 * a * b * gC) / d2;
  const gc = (-b * b * gA + a * b * gB - a * a * gC) / d2;
  // the opacity drawn: sigmoid × k (k: the 3D filter's factor; dL/d ln k with the sizes, below)
  const sg = sigmoid(S[o + 3]), gk = d[5] * sg * F.k;
  // a = T0 (Σ + s2 I) T0, b = T0 (Σ + s2 I) T1, c = T1 (Σ + s2 I) T1
  const ST0 = mulS(Sg, T0).map((x, k) => x + s2 * T0[k]), ST1 = mulS(Sg, T1).map((x, k) => x + s2 * T1[k]);
  const gT0 = [0, 1, 2].map((k) => 2 * ga * ST0[k] + gb * ST1[k]), gT1 = [0, 1, 2].map((k) => 2 * gc * ST1[k] + gb * ST0[k]);
  // dL/dΣ (full 3 × 3): ga T0T0ᵀ + gb T0T1ᵀ + gc T1T1ᵀ; dL/dM = (G + Gᵀ) M
  const G3 = new Float64Array(9);
  for (let r = 0; r < 3; r++) for (let s = 0; s < 3; s++) G3[3 * r + s] = ga * T0[r] * T0[s] + gb * T0[r] * T1[s] + gc * T1[r] * T1[s];
  const gM = new Float64Array(9);
  for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) { let t = 0; for (let s = 0; s < 3; s++) t += (G3[3 * r + s] + G3[3 * s + r]) * M[3 * s + k]; gM[3 * r + k] = t; }
  // T = J R: dL/dJ[a][k] = Σ_b dL/dT[a][b] R[k][b] (J's used entries: 00, 02, 11, 12)
  const gJ00 = gT0[0] * R[0] + gT0[1] * R[1] + gT0[2] * R[2], gJ02 = gT0[0] * R[6] + gT0[1] * R[7] + gT0[2] * R[8];
  const gJ11 = gT1[0] * R[3] + gT1[1] * R[4] + gT1[2] * R[5], gJ12 = gT1[0] * R[6] + gT1[1] * R[7] + gT1[2] * R[8];
  let gX = gu * (f / Z), gY = gv * (f / Z), gZ = -gu * ((f * X) / (Z * Z)) - gv * ((f * Y) / (Z * Z));
  gZ += -(gJ00 + gJ11) * (f / (Z * Z));
  if (freeX) { gX += gJ02 * (-f / (Z * Z)); gZ += gJ02 * ((2 * f * X) / (Z * Z * Z)); } else gZ += gJ02 * ((f * cxz) / (Z * Z));
  if (freeY) { gY += gJ12 * (-f / (Z * Z)); gZ += gJ12 * ((2 * f * Y) / (Z * Z * Z)); } else gZ += gJ12 * ((f * cyz) / (Z * Z));
  out[0] = R[0] * gX + R[3] * gY + R[6] * gZ; out[1] = R[1] * gX + R[4] * gY + R[7] * gZ; out[2] = R[2] * gX + R[5] * gY + R[8] * gZ;
  out[3] = d[5] * F.k * sg * (1 - sg);
  // sizes: M[r][k] = Rq[r][k] e_k (and the 3D filter's factor, Π √(e² / (e² + s2)))
  const e = [Math.exp(S[o + 4]), Math.exp(S[o + 5]), Math.exp(S[o + 6])];
  for (let k = 0; k < 3; k++) out[4 + k] = e[k] * (Rq[k] * gM[k] + Rq[3 + k] * gM[3 + k] + Rq[6 + k] * gM[6 + k]) + (s2 > 0 ? (gk * s2) / (e[k] * e[k] + s2) : 0);
  // turn: dL/dRq[r][k] = gM[r][k] e_k, through the normalised quaternion
  const gR = [0, 1, 2, 3, 4, 5, 6, 7, 8].map((j) => gM[j] * e[j % 3]);
  const qn = Math.hypot(S[o + 8], S[o + 9], S[o + 10], S[o + 11]) || 1, qw = S[o + 8] / qn, qx = S[o + 9] / qn, qy = S[o + 10] / qn, qz = S[o + 11] / qn;
  const gw = 2 * (-qz * gR[1] + qy * gR[2] + qz * gR[3] - qx * gR[5] - qy * gR[6] + qx * gR[7]);
  const gx = 2 * (qy * gR[1] + qz * gR[2] + qy * gR[3] - 2 * qx * gR[4] - qw * gR[5] + qz * gR[6] + qw * gR[7] - 2 * qx * gR[8]);
  const gy = 2 * (-2 * qy * gR[0] + qx * gR[1] + qw * gR[2] + qx * gR[3] + qz * gR[5] - qw * gR[6] + qz * gR[7] - 2 * qy * gR[8]);
  const gz = 2 * (-2 * qz * gR[0] - qw * gR[1] + qx * gR[2] + qw * gR[3] - 2 * qz * gR[4] + qy * gR[5] + qx * gR[6] + qy * gR[7]);
  const dot = qw * gw + qx * gx + qy * gy + qz * gz;
  out[8] = (gw - qw * dot) / qn; out[9] = (gx - qx * dot) / qn; out[10] = (gy - qy * dot) / qn; out[11] = (gz - qz * dot) / qn;
  out[12] = d[6]; out[13] = d[7]; out[14] = d[8];
  return out;
}
const mulS = (s, q) => [s[0] * q[0] + s[1] * q[1] + s[2] * q[2], s[1] * q[0] + s[3] * q[1] + s[4] * q[2], s[2] * q[0] + s[4] * q[1] + s[5] * q[2]];

/**
 * Bake the 3D filter into the splats (when training ends): each size √(e² + s²), the opacity × the
 * filter's factor, ν kept as −ν. They then draw the same with no filter, as standard splats (and in
 * other splat viewers). In place; returns S.
 */
export function bakeFilter(S, n) {
  for (let i = 0; i < n; i++) {
    const o = i * SF, nu = S[o + 7];
    if (!(nu > 0)) { if (!(nu < 0)) S[o + 7] = 0; continue; }
    const s2 = MIP3 / (nu * nu);
    let k3 = 1;
    for (let k = 4; k < 7; k++) { const e2 = Math.exp(2 * S[o + k]); k3 *= e2 / (e2 + s2); S[o + k] = 0.5 * Math.log(e2 + s2); }
    const op = Math.min(1 - 1e-6, Math.max(1e-6, sigmoid(S[o + 3]) * Math.sqrt(k3)));
    // (−ν kept: no filter drawn again, but the 3D view knows how close the photos saw it)
    S[o + 3] = logit(op); S[o + 7] = -nu;
  }
  return S;
}

/**
 * Shorten splats along the line the photos saw them along (after training). The photos show a
 * splat's outline across that line well but hardly its length along it (a drone's photos all look
 * down at about the same angle), so training leaves many long toward the cameras: needles that look
 * right from where the photos were taken and streak or haze the view from anywhere else. Of the
 * shapes that look the same in the photos, keep the shortest: Σ' = P Σ P, P = I − (1 − k) v vᵀ (v the
 * mean direction from the cameras that see it), k the least for which its outline in each of those
 * photos stays within tol (its sizes across any direction, with the 0.3 px² blur, ×(1 ± tol)), and
 * not below floor × its widest width across v (so only needles: a sheet edge on to the photos, as
 * a wall's, keeps its height). Its centre, opacity and colour stay. tol ≥ 1: no check, each needle
 * down to the floor. cams: the photos' splat cameras. In place; returns { shortened, mean (the
 * mean k of those shortened) }.
 */
export function shortenSplats(S, n, cams, { tol = 0.1, floor = 0.5, iters = 7 } = {}) {
  const Rq = new Float64Array(9), Sg = new Float64Array(6), nc = cams.length;
  const T = new Float64Array(6 * nc), A = new Float64Array(3 * nc), Sk = new Float64Array(6), E = new Float64Array(9), lam = new Float64Array(3);
  const lo = (1 - tol) ** 2, hi = (1 + tol) ** 2, free = !(tol < 1); // (tol ≥ 1: no check, down to the floor)
  let shortened = 0, ksum = 0;
  // the 2D covariance of Σ (six entries) through T's rows t0 = T[6j..], t1 = T[6j+3..], with the blur
  const proj = (s, j) => {
    const t0 = T.subarray(6 * j, 6 * j + 3), t1 = T.subarray(6 * j + 3, 6 * j + 6);
    return [quad(t0, s, t0) + DILATE, quad(t0, s, t1), quad(t1, s, t1) + DILATE];
  };
  for (let i = 0; i < n; i++) {
    const o = i * SF, x = S[o], y = S[o + 1], z = S[o + 2];
    // the photos it is in, each one's projection's rows (as projectSplats), the mean direction
    let m = 0, vx = 0, vy = 0, vz = 0;
    for (let j = 0; j < nc; j++) {
      const { f, cx, cy, w, h, R, C } = cams[j], dx = x - C[0], dy = y - C[1], dz = z - C[2];
      const Z = R[6] * dx + R[7] * dy + R[8] * dz;
      if (Z < NEAR) continue;
      const X = R[0] * dx + R[1] * dy + R[2] * dz, Y = R[3] * dx + R[4] * dy + R[5] * dz, u = (f * X) / Z + cx, v = (f * Y) / Z + cy;
      if (u < 0 || v < 0 || u > w || v > h) continue;
      const xz = X / Z, yz = Y / Z;
      for (let b = 0; b < 3; b++) { T[6 * m + b] = (f / Z) * R[b] - ((f * xz) / Z) * R[6 + b]; T[6 * m + 3 + b] = (f / Z) * R[3 + b] - ((f * yz) / Z) * R[6 + b]; }
      const L = Math.hypot(dx, dy, dz); vx += dx / L; vy += dy / L; vz += dz / L;
      m++;
    }
    if (!m) continue;
    const vl = Math.hypot(vx, vy, vz); if (!(vl > 0)) continue;
    vx /= vl; vy /= vl; vz /= vl;
    cov3(S, o, Rq, Sg);
    // its length along v and its widths across v
    const vS = [Sg[0] * vx + Sg[1] * vy + Sg[2] * vz, Sg[1] * vx + Sg[3] * vy + Sg[4] * vz, Sg[2] * vx + Sg[4] * vy + Sg[5] * vz];
    const s = vx * vS[0] + vy * vS[1] + vz * vS[2];
    const a = Math.abs(vx) < 0.9 ? [0, -vz, vy] : [vz, 0, -vx], al = Math.hypot(...a); for (let k = 0; k < 3; k++) a[k] /= al;
    const b = [vy * a[2] - vz * a[1], vz * a[0] - vx * a[2], vx * a[1] - vy * a[0]];
    const paa = quad(a, Sg, a), pab = quad(a, Sg, b), pbb = quad(b, Sg, b);
    // (its widest: a sheet standing edge on to the photos, as a wall's, keeps its height)
    const wmax2 = 0.5 * (paa + pbb) + Math.sqrt(0.25 * (paa - pbb) ** 2 + pab * pab);
    const kmin = Math.sqrt(Math.max(0, floor * floor * wmax2) / s);
    if (!(s > 0) || !(kmin < 0.95)) continue;
    for (let j = 0; j < m; j++) { const p = proj(Sg, j); A[3 * j] = p[0]; A[3 * j + 1] = p[1]; A[3 * j + 2] = p[2]; }
    // P Σ P = Σ − c (v uᵀ + u vᵀ) + c² s v vᵀ, u = Σ v, c = 1 − k
    const shrunk = (k) => {
      const c = 1 - k, V = [vx, vy, vz], id = [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]];
      for (let q = 0; q < 6; q++) { const [r, t] = id[q]; Sk[q] = Sg[q] - c * (V[r] * vS[t] + vS[r] * V[t]) + c * c * s * V[r] * V[t]; }
      return Sk;
    };
    // the same in every photo: the ratios of its sizes (det(B − λ A) = 0) all within (1 ± tol)²
    const same = (k) => {
      if (free) return true;
      const sk = shrunk(k);
      for (let j = 0; j < m; j++) {
        const [b0, b1, b2] = proj(sk, j), a0 = A[3 * j], a1 = A[3 * j + 1], a2 = A[3 * j + 2];
        const qa = a0 * a2 - a1 * a1, qb = a0 * b2 + a2 * b0 - 2 * a1 * b1, qc = b0 * b2 - b1 * b1, dd = Math.sqrt(Math.max(0, qb * qb - 4 * qa * qc));
        if ((qb - dd) / (2 * qa) < lo || (qb + dd) / (2 * qa) > hi) return false;
      }
      return true;
    };
    let k = 1;
    if (same(kmin)) k = kmin;
    else {
      let l = kmin, r = 1;
      for (let it = 0; it < iters; it++) { const mid = 0.5 * (l + r); if (same(mid)) r = mid; else l = mid; }
      k = r;
    }
    if (k > 0.95) continue;
    // its new sizes and turn (Σ' = R diag(e²) Rᵀ)
    eigSym3(shrunk(k), E, lam);
    if (det3(E) < 0) for (let r = 0; r < 3; r++) E[3 * r + 2] = -E[3 * r + 2];
    const q = quatFromRot(E);
    for (let t = 0; t < 3; t++) S[o + 4 + t] = 0.5 * Math.log(Math.max(lam[t], 1e-24));
    S[o + 8] = q[0]; S[o + 9] = q[1]; S[o + 10] = q[2]; S[o + 11] = q[3];
    shortened++; ksum += k;
  }
  return { shortened, mean: shortened ? ksum / shortened : 1 };
}

const det3 = (M) => M[0] * (M[4] * M[8] - M[5] * M[7]) - M[1] * (M[3] * M[8] - M[5] * M[6]) + M[2] * (M[3] * M[7] - M[4] * M[6]);
/** A symmetric 3 × 3 matrix (six entries xx, xy, xz, yy, yz, zz) as E diag(lam) Eᵀ (Jacobi): its axes, E's columns. */
export function eigSym3(s, E, lam) {
  const M = [s[0], s[1], s[2], s[1], s[3], s[4], s[2], s[4], s[5]];
  E.fill(0); E[0] = E[4] = E[8] = 1;
  for (let sweep = 0; sweep < 12; sweep++) {
    const off = M[1] * M[1] + M[2] * M[2] + M[5] * M[5], scale = M[0] * M[0] + M[4] * M[4] + M[8] * M[8];
    if (off <= 1e-30 * scale || off === 0) break;
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      const apq = M[3 * p + q];
      if (apq === 0) continue;
      const th = (M[3 * q + q] - M[3 * p + p]) / (2 * apq), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), sn = t * c;
      for (let k = 0; k < 3; k++) { // M ← Jᵀ M J
        const mkp = M[3 * k + p], mkq = M[3 * k + q];
        M[3 * k + p] = c * mkp - sn * mkq; M[3 * k + q] = sn * mkp + c * mkq;
      }
      for (let k = 0; k < 3; k++) {
        const mpk = M[3 * p + k], mqk = M[3 * q + k];
        M[3 * p + k] = c * mpk - sn * mqk; M[3 * q + k] = sn * mpk + c * mqk;
      }
      for (let k = 0; k < 3; k++) {
        const ekp = E[3 * k + p], ekq = E[3 * k + q];
        E[3 * k + p] = c * ekp - sn * ekq; E[3 * k + q] = sn * ekp + c * ekq;
      }
    }
  }
  lam[0] = M[0]; lam[1] = M[4]; lam[2] = M[8];
  return E;
}
/** Quaternion (w, x, y, z) of rotation matrix R (row-major; as quatRot's). */
export function quatFromRot(R) {
  const tr = R[0] + R[4] + R[8];
  let w, x, y, z;
  if (tr > 0) { const s = 2 * Math.sqrt(tr + 1); w = s / 4; x = (R[7] - R[5]) / s; y = (R[2] - R[6]) / s; z = (R[3] - R[1]) / s; }
  else if (R[0] > R[4] && R[0] > R[8]) { const s = 2 * Math.sqrt(1 + R[0] - R[4] - R[8]); w = (R[7] - R[5]) / s; x = s / 4; y = (R[1] + R[3]) / s; z = (R[2] + R[6]) / s; }
  else if (R[4] > R[8]) { const s = 2 * Math.sqrt(1 + R[4] - R[0] - R[8]); w = (R[2] - R[6]) / s; x = (R[1] + R[3]) / s; y = s / 4; z = (R[5] + R[7]) / s; }
  else { const s = 2 * Math.sqrt(1 + R[8] - R[0] - R[4]); w = (R[3] - R[1]) / s; x = (R[2] + R[6]) / s; y = (R[5] + R[7]) / s; z = s / 4; }
  return [w, x, y, z];
}

// ---------------- the first splats, growing and pruning ----------------

/**
 * The first splats from full 3D's points (an even share, at most maxN): flat discs lying on the
 * surface (along the points' normals), as wide as the points are apart, half opaque, the points'
 * colours. Returns { S (Float32Array), n }.
 */
export function initSplats(cloud, maxN) {
  const n = Math.min(cloud.n, Math.floor(maxN)), S = new Float32Array(SF * n);
  const step = cloud.n / n, spacing = (cloud.spacing || 0.05) * Math.sqrt(step);
  const ls = Math.log(spacing), lt = Math.log(spacing * 0.2), op = logit(0.5);
  for (let k = 0; k < n; k++) {
    const i = Math.floor(k * step), o = k * SF;
    S[o] = cloud.xyz[3 * i]; S[o + 1] = cloud.xyz[3 * i + 1]; S[o + 2] = cloud.xyz[3 * i + 2]; S[o + 3] = op;
    S[o + 4] = ls; S[o + 5] = ls; S[o + 6] = lt;
    let nx = cloud.nrm ? cloud.nrm[3 * i] / 127 : 0, ny = cloud.nrm ? cloud.nrm[3 * i + 1] / 127 : 0, nz = cloud.nrm ? cloud.nrm[3 * i + 2] / 127 : 1;
    const L = Math.hypot(nx, ny, nz) || 1;
    const q = quatFromZ(nx / L, ny / L, nz / L);
    S[o + 8] = q[0]; S[o + 9] = q[1]; S[o + 10] = q[2]; S[o + 11] = q[3];
    S[o + 12] = cloud.rgb ? cloud.rgb[3 * i] / 255 : 0.5; S[o + 13] = cloud.rgb ? cloud.rgb[3 * i + 1] / 255 : 0.5; S[o + 14] = cloud.rgb ? cloud.rgb[3 * i + 2] / 255 : 0.5;
  }
  return { S, n };
}

// After thinning a surface, the typical distance between samples grows roughly
// with the square root of the area per retained point. Expand tangent axes only.
// Limit expansion across colour edges, creases and layers at different heights.
// Bounded hash chains keep memory linear even for very dense or repeated points.
export function adaptFootprints(S, n, spacing, ratio) {
  if (!(spacing > 0 && ratio > 1 && n > 1)) return;
  const radius = spacing * Math.min(3, Math.sqrt(ratio)), cell = 1.5 * radius;
  const mask = (1 << Math.ceil(Math.log2(n))) - 1;
  const head = new Int32Array(mask + 1), next = new Int32Array(n);
  const hash = (x, y, z) => (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & mask;
  const grid = (x) => Math.floor(x / cell);
  for (let i = 0; i < n; i++) {
    const o = i * SF, h = hash(grid(S[o]), grid(S[o + 1]), grid(S[o + 2]));
    next[i] = head[h]; head[h] = i + 1;
  }
  const R = new Float64Array(9);
  for (let i = 0; i < n; i++) {
    const o = i * SF, x = S[o], y = S[o + 1], z = S[o + 2];
    const a = grid(x), b = grid(y), c = grid(z);
    quatRot(S[o+8], S[o+9], S[o+10], S[o+11], R);
    let sx = radius, sy = radius;
    for (let u = a-1; u <= a+1; u++) for (let v = b-1; v <= b+1; v++) for (let w = c-1; w <= c+1; w++) {
      let budget = 16;
      for (let j = head[hash(u,v,w)]-1; j >= 0 && budget--; j = next[j]-1) {
        if (j === i) continue;
        const p = j * SF, dx = S[p]-x, dy = S[p+1]-y, dz = S[p+2]-z;
        const d2 = dx*dx + dy*dy + dz*dz;
        if (d2 > cell*cell || d2 < 1e-16) continue;
        const normal = dx*R[2] + dy*R[5] + dz*R[8];
        const contrast = Math.max(Math.abs(S[p+12]-S[o+12]), Math.abs(S[p+13]-S[o+13]), Math.abs(S[p+14]-S[o+14]));
        if (contrast < 0.18 && normal*normal < 0.12*d2) continue;
        const tx = dx*R[0] + dy*R[3] + dz*R[6], ty = dx*R[1] + dy*R[4] + dz*R[7];
        const limit = Math.max(spacing, 0.42*Math.sqrt(d2));
        if (tx*tx >= 0.25*d2) sx = Math.min(sx, limit);
        if (ty*ty >= 0.25*d2) sy = Math.min(sy, limit);
      }
    }
    S[o+4] = Math.log(sx); S[o+5] = Math.log(sy);
  }
}

// Only the cutoff is needed. Partition equal values together so tied scores
// use the same threshold as a full sort. Bound work on adversarial inputs.
function rankValue(a, k) {
  let lo = 0, hi = a.length - 1;
  for (let round = 0; lo < hi; round++) {
    if (round === 32 || hi - lo < 32) { a.subarray(lo, hi + 1).sort(); break; }
    const pivot = a[(lo + hi) >>> 1];
    let l = lo, r = hi, i = lo;
    while (i <= r) {
      const x = a[i];
      if (x < pivot) { a[i++] = a[l]; a[l++] = x; }
      else if (x > pivot) { a[i] = a[r]; a[r--] = x; }
      else i++;
    }
    if (k < l) hi = l - 1;
    else if (k > r) lo = r + 1;
    else return pivot;
  }
  return a[k];
}

/**
 * Speedy-Splat's pruning: which splats go (a Uint8Array, 1 for each), the `frac` of the n with the
 * lowest scores (ties broken by index).
 */
export function pruneLowest(score, n, frac) {
  const drop = new Uint8Array(n), k = Math.min(n, Math.max(0, Math.floor(frac * n)));
  if (!k) return drop;
  const thr = rankValue(Float64Array.from(score.subarray(0, n)), k - 1);
  let left = k;
  for (let i = 0; i < n && left; i++) if (score[i] < thr) { drop[i] = 1; left--; }
  for (let i = 0; i < n && left; i++) if (score[i] === thr) { drop[i] = 1; left--; }
  return drop;
}

/**
 * Grow and prune (as the paper): splats the photos pull at most (mean 2D gradient grad[i] over the
 * views that saw it: the `grow` most, of those over minGrad) are copied when small (under
 * `small` metres: one more beside it) or split when large (two, 1.6 times smaller, placed at random
 * within it); splats nearly clear (under minOpacity), too big (over `big` metres), outside the box
 * or marked in drop (pruneLowest's) go. A is the Adam state (SF·2 per splat: means and squares),
 * kept with each splat (new ones start at 0). Returns { S, A, n, cloned, split, pruned }.
 */
export function densify(S, A, n, grad, { grow, small, big, minOpacity = 0.005, minGrad = 0, box = null, maxN = Infinity, rnd = Math.random, correctOpacity = false, drop = null, H = null, HA = null } = {}) {
  let dropped = 0;
  if (drop) for (let i = 0; i < n; i++) dropped += drop[i];
  const room = Math.max(0, Math.min(grow, maxN - n + dropped));
  let thr = Infinity;
  if (room) {
    const scores = grad instanceof Float32Array ? new Float32Array(n) : new Float64Array(n);
    let count = 0;
    for (let i = 0; i < n; i++) if (grad[i] > minGrad) scores[count++] = grad[i];
    thr = room >= count ? minGrad : rankValue(scores.subarray(0, count), count - 1 - room);
  }
  let cloned = 0, split = 0, pruned = 0;
  const keep = (i) => {
    if (drop && drop[i]) return false;
    const o = i * SF, mx = Math.exp(Math.max(S[o + 4], S[o + 5], S[o + 6]));
    if (sigmoid(S[o + 3]) < minOpacity || mx > big) return false;
    if (box && (S[o] < box[0] || S[o + 1] < box[1] || S[o + 2] < box[2] || S[o] > box[3] || S[o + 1] > box[4] || S[o + 2] > box[5])) return false;
    return true;
  };
  // what becomes of each: 0 goes, 1 stays, 2 copied, 3 split
  const act = new Uint8Array(n);
  let m = 0;
  for (let i = 0; i < n; i++) {
    const o = i * SF;
    if (!keep(i)) { pruned++; continue; }
    if (!room || !(grad[i] > thr)) { act[i] = 1; m++; continue; }
    const mx = Math.exp(Math.max(S[o + 4], S[o + 5], S[o + 6]));
    if (mx <= small) { act[i] = 2; cloned++; } else { act[i] = 3; split++; }
    m += 2;
  }
  // Callers own the read-back buffers. No change means no copy or upload.
  if (!pruned && !cloned && !split) return { S, A, n, cloned, split, pruned, H, HA };
  const S2 = new Float32Array(SF * m), A2 = new Float32Array(2 * SF * m), Rq = new Float64Array(9), z = [0, 0, 0], l16 = Math.log(1.6);
  // (the angle term, H, and its Adam state, HA, go with each: the copies' and halves' state from nothing)
  const H2 = H ? new Float32Array(HF * m) : null, HA2 = H && HA ? new Float32Array(2 * HF * m) : null;
  for (let i = 0, j = 0; i < n; i++) {
    const a = act[i], o = i * SF;
    if (!a) continue;
    if (a === 1) {
      let end = i + 1;
      while (end < n && act[end] === 1) end++;
      S2.set(S.subarray(o, SF * end), SF * j);
      A2.set(A.subarray(2 * o, 2 * SF * end), 2 * SF * j);
      if (H2) H2.set(H.subarray(HF * i, HF * end), HF * j);
      if (HA2) HA2.set(HA.subarray(2 * HF * i, 2 * HF * end), 2 * HF * j);
      j += end - i; i = end - 1; continue;
    }
    if (H2) { H2.set(H.subarray(HF * i, HF * i + HF), HF * j); H2.set(H.subarray(HF * i, HF * i + HF), HF * (j + 1)); }
    if (HA2 && a !== 3) HA2.set(HA.subarray(2 * HF * i, 2 * HF * (i + 1)), 2 * HF * j);
    S2.set(S.subarray(o, o + SF), SF * j);
    if (a === 2) {
      A2.set(A.subarray(2 * o, 2 * o + 2 * SF), 2 * SF * j);
      S2.set(S.subarray(o, o + SF), SF * (j + 1));
      if (correctOpacity) {
        // Two coincident copies preserve central transmittance. Work in
        // log space so even saturated logits stay finite.
        const x = S[o + 3], half = 0.5 * (Math.max(0, x) + Math.log1p(Math.exp(-Math.abs(x))));
        S2[SF*j+3] = S2[SF*(j+1)+3] = half + Math.log(-Math.expm1(-half));
        // The GPU packs each vec4 of means beside its four variances.
        A2[2*SF*j+3] = A2[2*SF*j+7] = 0;
      }
      j += 2; continue;
    }
    // split: two, at random points of this one, 1.6 times smaller (Adam's state from nothing)
    quatRot(S[o + 8], S[o + 9], S[o + 10], S[o + 11], Rq);
    S2.set(S.subarray(o, o + SF), SF * (j + 1));
    for (let c = 0; c < 2; c++, j++) {
      const t = SF * j;
      z[0] = gauss(rnd) * Math.exp(S[o + 4]); z[1] = gauss(rnd) * Math.exp(S[o + 5]); z[2] = gauss(rnd) * Math.exp(S[o + 6]);
      for (let r = 0; r < 3; r++) S2[t + r] += Rq[3 * r] * z[0] + Rq[3 * r + 1] * z[1] + Rq[3 * r + 2] * z[2];
      for (let k = 4; k < 7; k++) S2[t + k] -= l16;
    }
  }
  return { S: S2, A: A2, n: m, cloned, split, pruned, H: H2, HA: HA2 };
}
const gauss = (rnd) => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());

// ---------------- the file ----------------

/**
 * The standard splat .ply (as the paper's code writes it, read by splat viewers and editors): x y z,
 * nx ny nz (0), f_dc_0..2 (colour as the 0th spherical harmonic), opacity (before the sigmoid),
 * scale_0..2 (log), rot_0..3 (w x y z); with the angle term (H, HF floats a splat), f_rest_0..8 (the
 * degree-1 harmonics, by colour then by basis, as the paper's code writes them). P: positions to
 * write (Float32Array, 3 per splat; the splats' own when null); turn: angle (radians, about z) and k:
 * scale from the splats' frame to the file's.
 */
export function writeSplatPLY(S, n, { P = null, position = null, turn = 0, k = 1, comments = [], H = null, header = true, total = n } = {}) {
  const names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', ...(H ? Array.from({ length: 9 }, (_, j) => `f_rest_${j}`) : []), 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'];
  const head = ['ply', 'format binary_little_endian 1.0', ...comments.map((c) => 'comment ' + c.replace(/[\r\n]/g, ' ')), `element vertex ${total}`,
    ...names.map((p) => `property float ${p}`), 'end_header', ''].join('\n');
  const np = names.length, hb = new TextEncoder().encode(head), block = Math.min(n, 8192), out = new Float32Array(np * block), parts = header ? [hb] : [];
  const cw = Math.cos(turn / 2), sw = Math.sin(turn / 2), lk = Math.log(k), Ht = H && turn ? turnSH(H, n, turn) : H;
  const body = H ? new Float32Array(17) : out;
  for (let i = 0; i < n; i++) {
    const o = i * SF, row = i % block, b = H ? 0 : 17 * row;
    if (position) position(i, body, b);
    else { body[b] = P ? P[3 * i] : S[o]; body[b + 1] = P ? P[3 * i + 1] : S[o + 1]; body[b + 2] = P ? P[3 * i + 2] : S[o + 2]; }
    body[b + 6] = (S[o + 12] - 0.5) / SH0; body[b + 7] = (S[o + 13] - 0.5) / SH0; body[b + 8] = (S[o + 14] - 0.5) / SH0;
    body[b + 9] = S[o + 3];
    body[b + 10] = S[o + 4] + lk; body[b + 11] = S[o + 5] + lk; body[b + 12] = S[o + 6] + lk;
    // the turn about z first: q' = (cos, 0, 0, sin) q
    const w = S[o + 8], x = S[o + 9], y = S[o + 10], z = S[o + 11];
    body[b + 13] = cw * w - sw * z; body[b + 14] = cw * x - sw * y; body[b + 15] = cw * y + sw * x; body[b + 16] = cw * z + sw * w;
    if (H) {
      const q = np * row;
      out.set(body.subarray(0, 9), q); out.set(body.subarray(9, 17), q + 18);
      for (let ch = 0; ch < 3; ch++) for (let j = 0; j < 3; j++) out[q + 9 + 3 * ch + j] = Ht[HF * i + 4 * j + ch];
    }
    // Snapshot a bounded block, then reuse the same array for the next rows.
    if (row + 1 === block || i + 1 === n) parts.push(new Blob([out.subarray(0, np * (row + 1))]));
  }
  return new Blob(parts, { type: 'application/octet-stream' });
}

/** The angle term's mean directions baked in (in place): each colour less Σ_k h_k Ȳ_k, Ȳ then 0. */
export function bakeSH(S, H, n) {
  for (let i = 0; i < n; i++) {
    const o = HF * i;
    for (let ch = 0; ch < 3; ch++) S[i * SF + 12 + ch] -= H[o + ch] * H[o + 3] + H[o + 4 + ch] * H[o + 7] + H[o + 8 + ch] * H[o + 11];
    H[o + 3] = H[o + 7] = H[o + 11] = 0;
  }
  return H;
}

/**
 * The angle term (HF floats a splat) of splats turned by `turn` (radians) about z: per colour, its
 * three as the vector (−h2, −h0, h1) (the direction it brightens towards), turned. Returns a new array.
 */
export function turnSH(H, n, turn) {
  const out = new Float32Array(HF * n), c = Math.cos(turn), s = Math.sin(turn);
  for (let i = 0; i < n; i++) for (let ch = 0; ch < 3; ch++) {
    const o = HF * i + ch, vx = -H[o + 8], vy = -H[o];
    out[o] = -(s * vx + c * vy); out[o + 4] = H[o + 4]; out[o + 8] = -(c * vx - s * vy);
  }
  return out;
}

/**
 * Splats back from such a file (for tests, and opening one again). Returns { S, n, H } (H: the
 * degree-1 harmonics, HF floats a splat, when the file has them; higher degrees are left out).
 */
export function readSplatPLY(buf) {
  const bytes = new Uint8Array(buf), txt = new TextDecoder().decode(bytes.subarray(0, Math.min(bytes.length, 4096)));
  const end = txt.indexOf('end_header\n');
  if (end < 0) throw new Error('not a .ply');
  const lines = txt.slice(0, end).split('\n'), props = [];
  let n = 0;
  for (const l of lines) { const p = l.trim().split(/\s+/); if (p[0] === 'element' && p[1] === 'vertex') n = +p[2]; if (p[0] === 'property') props.push(p[2]); }
  const off = new TextEncoder().encode(txt.slice(0, end + 11)).length, F = new Float32Array(bytes.slice(off, off + 4 * props.length * n).buffer), np = props.length;
  const at = (name) => props.indexOf(name), S = new Float32Array(SF * n);
  const idx = ['x', 'y', 'z', 'opacity', 'scale_0', 'scale_1', 'scale_2', null, 'rot_0', 'rot_1', 'rot_2', 'rot_3', 'f_dc_0', 'f_dc_1', 'f_dc_2'].map((p) => (p ? at(p) : -1));
  for (let i = 0; i < n; i++) for (let k = 0; k < 15; k++) if (idx[k] >= 0) S[SF * i + k] = k >= 12 ? F[np * i + idx[k]] * SH0 + 0.5 : F[np * i + idx[k]];
  // (f_rest: by colour, each colour's harmonics in order: the first three of each, degree 1)
  const rest = props.filter((p) => /^f_rest_\d+$/.test(p)).length, per = rest / 3;
  let H = null;
  if (rest >= 9 && Number.isInteger(per)) {
    H = new Float32Array(HF * n);
    for (let ch = 0; ch < 3; ch++) for (let j = 0; j < 3; j++) {
      const c = at(`f_rest_${ch * per + j}`);
      if (c >= 0) for (let i = 0; i < n; i++) H[HF * i + 4 * j + ch] = F[np * i + c];
    }
  }
  return { S, n, H };
}

/**
 * The splats in drawing order for a view (furthest first): indices sorted by depth along the view
 * direction (dir, unit) from eye (a counting sort on 16 bits of depth). Reuses out when big enough.
 * stride: floats from one splat's centre to the next (SF for splats, 3 for bare centres); scratch:
 * an object whose arrays are kept and reused from one call to the next (no new arrays each time a
 * view of millions turns).
 */
export function depthOrder(S, n, eye, dir, out = null, stride = SF, scratch = null) {
  const K = 65536, sc = scratch || {};
  if (!sc.d || sc.d.length < n) { sc.d = new Float32Array(n); sc.key = new Uint16Array(n); }
  if (!sc.cnt) sc.cnt = new Uint32Array(K + 1);
  const d = sc.d, key = sc.key, cnt = sc.cnt.fill(0);
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const o = i * stride, z = (S[o] - eye[0]) * dir[0] + (S[o + 1] - eye[1]) * dir[1] + (S[o + 2] - eye[2]) * dir[2];
    // (the range of the depths as kept, 32-bit: the nearest's key must not wrap round to the furthest's)
    d[i] = z; if (d[i] < lo) lo = d[i]; if (d[i] > hi) hi = d[i];
  }
  const s = hi > lo ? (K - 1) / (hi - lo) : 0;
  for (let i = 0; i < n; i++) { key[i] = K - 1 - Math.min(K - 1, Math.max(0, Math.floor((d[i] - lo) * s))); cnt[key[i] + 1]++; }
  for (let k = 0; k < K; k++) cnt[k + 1] += cnt[k];
  const ord = out && out.length >= n ? out : new Uint32Array(n);
  for (let i = 0; i < n; i++) ord[cnt[key[i]]++] = i;
  return ord;
}

/** Splats as the view draws them (SF floats each): centre less origin, opacity, Σ, ν (or 0), colour. */
export function splatData(S, n, origin, capacity = n) {
  const D = new Float32Array(SF * capacity), M = new Float64Array(9);
  const sg = (a, b) => M[a]*M[b] + M[a+1]*M[b+1] + M[a+2]*M[b+2];
  for (let o = 0; o < n * SF; o += SF) {
    quatRot(S[o+8], S[o+9], S[o+10], S[o+11], M);
    // Reuse the rotation matrix for R * diag(scale), avoiding per-splat allocations.
    for (let j = 0; j < 3; j++) {
      const scale = Math.exp(S[o+4+j]);
      M[j] *= scale; M[j+3] *= scale; M[j+6] *= scale;
    }
    D[o] = S[o] - origin[0]; D[o+1] = S[o+1] - origin[1]; D[o+2] = S[o+2];
    D[o+3] = sigmoid(S[o+3]);
    D[o+4] = sg(0,0); D[o+5] = sg(0,3); D[o+6] = sg(0,6);
    D[o+7] = sg(3,3); D[o+8] = sg(3,6); D[o+9] = sg(6,6);
    D[o+10] = S[o+7] < 0 ? -S[o+7] : 0;
    D[o+12] = S[o+12]; D[o+13] = S[o+13]; D[o+14] = S[o+14];
  }
  return D;
}

// Never transfer or filter the trainer's live array or its recovery checkpoint.
export function samplePreview(S, n, limit = 98304) {
  const count = Math.min(limit, n), sample = new Float32Array(count * SF);
  for (let i = 0; i < count; i++) {
    const src = Math.floor(i * n / count) * SF;
    for (let j = 0; j < SF; j++) sample[i * SF + j] = S[src + j];
  }
  return sample;
}

// Preview data is a private GPU snapshot. Only this copy gets coverage
// compensation for subsampling. Training and exported colours stay untouched.
export function previewData(S, total) {
  const n = S.length / SF;
  bakeFilter(S, n);
  const D = splatData(S, n, [0, 0]);
  const area = Math.min(4, Math.sqrt(total / n));
  if (area > 1) for (let i = 0; i < D.length; i += SF) {
    D[i + 3] = 1 - (1 - D[i + 3]) ** area;
    for (let j = 4; j <= 9; j++) D[i + j] *= area;
  }
  return D;
}

// ---------------- training ----------------

/**
 * Learning rates per splat value (as the paper's, for fewer steps): the centre in metres per step as a
 * share of the scene's size (extent), opacity, log sizes, turn, colour.
 */
export function learningRates(extent) {
  const lr = new Float32Array(SF), p = 1.6e-4 * extent;
  lr[0] = lr[1] = lr[2] = p; lr[3] = 0.05; lr[4] = lr[5] = lr[6] = 0.005; lr[8] = lr[9] = lr[10] = lr[11] = 0.001; lr[12] = lr[13] = lr[14] = 0.005;
  return lr;
}

/**
 * One Adam step (β 0.9, 0.999) for the splats the view saw (seen[i]): S −= lr · m̂ / (√v̂ + ε); A holds m
 * and v (2·SF per splat); t counts steps from 1. (The GPU's update does the same.)
 */
export function adamStep(S, A, grad, n, lr, t, seen = null) {
  const b1 = 0.9, b2 = 0.999, c1 = 1 - b1 ** t, c2 = 1 - b2 ** t;
  for (let i = 0; i < n; i++) {
    if (seen && !seen[i]) continue;
    for (let k = 0; k < 15; k++) {
      if (k === 7 || !lr[k]) continue;
      const j = SF * i + k, g = grad[j], a = 2 * SF * i + k;
      A[a] = b1 * A[a] + (1 - b1) * g; A[a + SF] = b2 * A[a + SF] + (1 - b2) * g * g;
      S[j] -= (lr[k] * (A[a] / c1)) / (Math.sqrt(A[a + SF] / c2) + 1e-15);
    }
  }
}

/** The L1 loss's gradient (sign of the difference, where mask > 0) and the mean difference. */
export function l1Grad(img, target, mask = null) {
  const g = new Float64Array(img.length);
  let s = 0, m = 0;
  for (let p = 0; p < img.length; p++) {
    if (mask && !mask[(p / 3) | 0]) continue;
    const d = img[p] - target[p];
    g[p] = d > 0 ? 1 : d < 0 ? -1 : 0;
    s += Math.abs(d); m++;
  }
  return { g, loss: m ? s / m : 0 };
}

/** The loss's weight on D-SSIM (as 3DGS: 0.8 · L1 + 0.2 · (1 − SSIM)). */
export const SSIM_WEIGHT = 0.2;
// SSIM's window: 11 × 11 Gaussian, σ 1.5 (its 1D weights, summing to one)
export const SSIM_W = (() => { const w = Array.from({ length: 11 }, (_, k) => Math.exp(-((k - 5) ** 2) / 4.5)), s = w.reduce((a, b) => a + b); return w.map((x) => x / s); })();
const C1 = 0.01 ** 2, C2 = 0.03 ** 2;

// a w × h map blurred by SSIM's window (zeros past the edges)
function blurSSIM(src, w, h) {
  const t = new Float64Array(w * h), out = new Float64Array(w * h), W = SSIM_W;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let a = 0;
    for (let k = -5; k <= 5; k++) { const xx = x + k; if (xx >= 0 && xx < w) a += W[k + 5] * src[y * w + xx]; }
    t[y * w + x] = a;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let a = 0;
    for (let k = -5; k <= 5; k++) { const yy = y + k; if (yy >= 0 && yy < h) a += W[k + 5] * t[yy * w + x]; }
    out[y * w + x] = a;
  }
  return out;
}

/**
 * SSIM of a drawing (img, rgb) against the photo (target), each colour on its own, summed over the
 * pixels where mask > 0 (all when null): { sum, n (pixels × colours), grad (d sum / d img) }. The
 * window's statistics at each pixel (means, second moments) are blurs of img and target, so the
 * gradient is the blurred derivatives by those (the GPU's way too).
 */
export function ssimCPU(img, target, w, h, mask = null) {
  const N = w * h, grad = new Float64Array(3 * N);
  let sum = 0, cnt = 0;
  const x = new Float64Array(N), y = new Float64Array(N), xx = new Float64Array(N), yy = new Float64Array(N), xy = new Float64Array(N);
  for (let c = 0; c < 3; c++) {
    for (let q = 0; q < N; q++) { const a = img[3 * q + c], b = target[3 * q + c]; x[q] = a; y[q] = b; xx[q] = a * a; yy[q] = b * b; xy[q] = a * b; }
    const m1 = blurSSIM(x, w, h), m2 = blurSSIM(y, w, h), s11 = blurSSIM(xx, w, h), s22 = blurSSIM(yy, w, h), s12 = blurSSIM(xy, w, h);
    const dm = new Float64Array(N), d11 = new Float64Array(N), d12 = new Float64Array(N);
    for (let p = 0; p < N; p++) {
      if (mask && !mask[p]) continue;
      const a = m1[p], b = m2[p], A1 = 2 * a * b + C1, A2 = 2 * (s12[p] - a * b) + C2, B1 = a * a + b * b + C1, B2 = s11[p] - a * a + s22[p] - b * b + C2, D = B1 * B2, S = (A1 * A2) / D;
      sum += S; cnt++;
      dm[p] = (2 * b * (A2 - A1) - 2 * a * (B2 - B1) * S) / D;
      d11[p] = -S / B2;
      d12[p] = (2 * A1) / D;
    }
    const gm = blurSSIM(dm, w, h), g11 = blurSSIM(d11, w, h), g12 = blurSSIM(d12, w, h);
    for (let q = 0; q < N; q++) grad[3 * q + c] = gm[q] + 2 * x[q] * g11[q] + y[q] * g12[q];
  }
  return { sum, n: cnt, grad };
}

/**
 * The training loss's gradient by the drawing, on the scale of a sum over pixels and colours (as
 * the GPU's): (1 − SSIM_WEIGHT) · L1 + SSIM_WEIGHT · (1 − SSIM) where mask > 0 (ssim false: L1 alone).
 */
export function lossGrad(img, target, w, h, mask = null, ssim = true) {
  const { g, loss } = l1Grad(img, target, mask);
  if (!ssim) return { g, loss };
  const S = ssimCPU(img, target, w, h, mask), k = 1 - SSIM_WEIGHT;
  for (let p = 0; p < g.length; p++) g[p] = k * g[p] - SSIM_WEIGHT * S.grad[p];
  return { g, loss, ssim: S.n ? S.sum / S.n : 1 };
}

// ---------------- the photos ----------------

/**
 * The part of a photo (K: its whole size, w × h) to train on: the window round where the points fall
 * in it (their 0.5 to 99.5% in each direction, so a few strays do not widen it), a margin added (a
 * twentieth of the photo, for the splats' reach and the lens's distortion). The photo is then
 * scaled to the training size from this window, not from the whole frame: where the area drawn is a
 * small part of each photo, the same pixels hold up to several times the detail. Returns { sx, sy,
 * cw, ch } (whole pixels), or null for the whole photo (the points fill most of it, or none fall in).
 */
export function cropWindow(K, R, C, pts, { keep = 0.7, detailSide = 0 } = {}) {
  const { f, cx, cy, w, h } = K, step = Math.max(1, Math.floor(pts.n / 50000)), us = [], vs = [];
  for (let i = 0; i < pts.n; i += step) {
    const dx = pts.xyz[3 * i] - C[0], dy = pts.xyz[3 * i + 1] - C[1], dz = pts.xyz[3 * i + 2] - C[2];
    const z = R[6] * dx + R[7] * dy + R[8] * dz;
    if (z <= 0.2) continue;
    const u = (f * (R[0] * dx + R[1] * dy + R[2] * dz)) / z + cx, v = (f * (R[3] * dx + R[4] * dy + R[5] * dz)) / z + cy;
    if (u < 0 || v < 0 || u >= w || v >= h) continue;
    us.push(u); vs.push(v);
  }
  if (us.length < 16) return null;
  us.sort((a, b) => a - b); vs.sort((a, b) => a - b);
  const q = (a, t) => a[Math.min(a.length - 1, Math.floor(t * a.length))], m = 0.05 * Math.max(w, h);
  const sx = Math.max(0, Math.floor(q(us, 0.005) - m)), sy = Math.max(0, Math.floor(q(vs, 0.005) - m));
  const ex = Math.min(w, Math.ceil(q(us, 0.995) + m)), ey = Math.min(h, Math.ceil(q(vs, 0.995) + m));
  const cw = ex - sx, ch = ey - sy;
  // Magnify the median projected part of the subject, keeping the same
  // pixel budget and enough context for exposure and depth estimation.
  if (detailSide) {
    const span = cw * ch > keep * w * h ? Math.max(w, h) : Math.max(cw, ch);
    if (span < 1.25 * detailSide) return null;
    const factor = Math.max(detailSide / span, 0.67);
    const width = Math.min(cw, Math.round(span * factor)), height = Math.min(ch, Math.round(span * factor));
    if (Math.min(width,height) < 32) return null;
    return { sx: Math.max(sx,Math.min(ex-width,Math.round(q(us,0.5)-width/2))),
      sy: Math.max(sy,Math.min(ey-height,Math.round(q(vs,0.5)-height/2))), cw:width, ch:height };
  }
  return cw * ch > keep * w * h || cw < 32 || ch < 32 ? null : { sx, sy, cw, ch };
}

/**
 * A photo ready to fit splats to: rgba (w × h, the photo scaled to the camera K, which has its lens
 * distortion) redrawn as the undistorted pinhole camera with the same f, cx, cy, and a mask of where
 * the scene is (alpha 255): cells of `cell` px that some of the points pts (xyz, n) fall in, grown by
 * two cells and shrunk by one (closing small gaps), and within the photo. Returns Uint32Array (RGBA8).
 */
export function prepareView(rgba, w, h, K, R, C, pts, { cell = 8 } = {}) {
  const out = new Uint32Array(w * h), cw = Math.ceil(w / cell), ch = Math.ceil(h / cell), hit = new Uint8Array(cw * ch);
  const { f, cx, cy } = K, k1 = K.k1 || 0, k2 = K.k2 || 0, k3 = K.k3 || 0, p1 = K.p1 || 0, p2 = K.p2 || 0;
  const step = Math.max(1, Math.floor(pts.n / 400000));
  for (let i = 0; i < pts.n; i += step) {
    const dx = pts.xyz[3 * i] - C[0], dy = pts.xyz[3 * i + 1] - C[1], dz = pts.xyz[3 * i + 2] - C[2];
    const z = R[6] * dx + R[7] * dy + R[8] * dz;
    if (z <= 0.2) continue;
    const u = (f * (R[0] * dx + R[1] * dy + R[2] * dz)) / z + cx, v = (f * (R[3] * dx + R[4] * dy + R[5] * dz)) / z + cy;
    if (u < 0 || v < 0 || u >= w || v >= h) continue;
    hit[Math.floor(v / cell) * cw + Math.floor(u / cell)] = 1;
  }
  const grow = (a, r) => {
    const b = new Uint8Array(a.length);
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
      let any = 0;
      for (let j = Math.max(0, y - r); j <= Math.min(ch - 1, y + r) && !any; j++) for (let i = Math.max(0, x - r); i <= Math.min(cw - 1, x + r); i++) if (a[j * cw + i]) { any = 1; break; }
      b[y * cw + x] = any;
    }
    return b;
  };
  const shrink = (a, r) => { const inv = a.map((v) => 1 - v); return grow(inv, r).map((v) => 1 - v); };
  const mask = shrink(grow(hit, 2), 1);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    // where this pinhole pixel lies in the photo
    const xn = (x - cx) / f, yn = (y - cy) / f, r2 = xn * xn + yn * yn, rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
    const u = f * (xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)) + cx, v = f * (yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn) + cy;
    if (!(u >= 0 && v >= 0 && u <= w - 1 && v <= h - 1)) continue;
    const iu = Math.min(w - 2, Math.floor(u)), iv = Math.min(h - 2, Math.floor(v)), fu = u - iu, fv = v - iv, q = 4 * (iv * w + iu);
    let px = 0;
    for (let c = 0; c < 3; c++) {
      const a = rgba[q + c] * (1 - fu) + rgba[q + 4 + c] * fu, b = rgba[q + 4 * w + c] * (1 - fu) + rgba[q + 4 * w + 4 + c] * fu;
      px |= Math.round(a * (1 - fv) + b * fv) << (8 * c);
    }
    const m = mask[Math.floor(y / cell) * cw + Math.floor(x / cell)] ? 255 : 0;
    out[y * w + x] = (px | (m << 24)) >>> 0;
  }
  return out;
}

/**
 * Where a training's time went (trainSplats' timing), in a line for the log: the time a step, the
 * photos' preparation and the GPU's set-up, the GPU's stages on the steps timed (by its timestamps,
 * else each part waited for: a little more), the waits a step for the photos, and the work every so
 * many steps.
 */
export function timingText(T) {
  if (!T || !T.steps) return '';
  const ms = (x) => (x >= 100 ? Math.round(x).toLocaleString('en-GB') : x >= 1 ? x.toFixed(1) : x.toFixed(2));
  // (a step's time without the work every so many steps, listed after)
  const every0 = (T.back?.[0] || 0) + (T.grow?.[0] || 0) + (T.send?.[0] || 0) + (T.prune?.[0] || 0), step = Math.max(0, T.ms - (T.setup || 0) - every0) / T.steps;
  const parts = [`${ms(step)} ms a step (${T.steps.toLocaleString('en-GB')} steps; ${Math.round(T.ms / 1000)} s in all)`];
  if (T.prep || T.setup) parts.push([T.prep ? `photos made ready in ${(T.prep / 1000).toFixed(1)} s` : '', T.setup ? `the GPU set up in ${(T.setup / 1000).toFixed(1)} s` : ''].filter(Boolean).join(', '));
  if (T.sampled) {
    const st = Object.entries(T.gpu).sort((a, b) => b[1] - a[1]).map(([k, v], i) => `${k} ${ms(v / T.sampled)}${i ? '' : ' ms'}`);
    const sum = Object.values(T.gpu).reduce((a, b) => a + b, 0) / T.sampled;
    parts.push(`on the GPU, ${ms(sum)} ms a step: ${st.join(', ')} (${T.how === 'timestamps' ? 'its timestamps' : 'each part waited for'}, ${T.sampled} steps)`);
    // (the rest of a step: the GPU waiting on the page, for the splat count and what the CPU does)
    if (T.how === 'timestamps') parts.push(`the GPU idle about ${ms(Math.max(0, step - sum))} ms a step`);
  }
  parts.push(`waiting for photos ${ms(T.photo / T.steps)} ms a step`);
  const every = [['splats read back', T.back], ['growing', T.grow], ['sent back', T.send], ['scored for pruning', T.prune]].filter(([, v]) => v?.[1]).map(([k, v]) => `${k} ${ms(v[0] / v[1])} ms × ${v[1]}`);
  if (T.resident) parts.push('kept on GPU for ' + T.resident + ' growth checks');
  if (T.pruned) every.push(`${T.pruned.toLocaleString('en-GB')} splats pruned by their scores`);
  if (every.length) parts.push(every.join(', '));
  if (T.over) parts.push(`${T.over} steps' lists past their room (their farthest splats left out)`);
  if (T.shorten) parts.push(`${T.shorten.shortened.toLocaleString('en-GB')} of ${T.shorten.of.toLocaleString('en-GB')} splats shortened along the photos' line of sight (to ${Math.round(100 * T.shorten.mean)}% on average) in ${(T.shorten.ms / 1000).toFixed(1)} s`);
  if (T.depth?.guided) parts.push(`depth guide: targets in ${(100 * (T.depth.share || 0)).toFixed(0)}% of the photos' blocks, ${((100 * T.depth.pulled) / T.depth.guided).toFixed(0)}% of those off the points' surface`);
  return parts.join('; ');
}

/**
 * The splats to leave out for a tidy look (the 3D view's Edges setting): the ones that are plainly
 * off, mostly round the edge of what the photos saw well, where few photos pinned them down. Level 1
 * (tidy) or 2 (tidy more). A splat is left out when it is
 * - huge: its longest axis many times the usual (a haze or smear over the edge);
 * - a needle: long and thin, and long for its kind (streaks pointing away from the photos);
 * - in the thin fringe: where the splats on the ground plan are few for the site (opacity counted);
 * - a floater: far above or below nearly all the others.
 * Returns a Uint8Array, 1 for each splat to hide. S: SF floats a splat (log sizes at 4…6).
 */
export function tidySplats(S, n, level = 1) {
  const hide = new Uint8Array(n);
  if (!(level > 0) || n < 64) return hide;
  const more = level >= 2;
  // the usual size and the site's extent, from a sample
  const step = Math.max(1, Math.floor(n / 60000)), big = [], xs = [], ys = [], zs = [];
  for (let i = 0; i < n; i += step) {
    const o = i * SF;
    big.push(Math.max(S[o + 4], S[o + 5], S[o + 6])); xs.push(S[o]); ys.push(S[o + 1]); zs.push(S[o + 2]);
  }
  const q = (a, t) => { const s = Float64Array.from(a).sort(); return s[Math.min(s.length - 1, Math.max(0, Math.floor(t * (s.length - 1))))]; };
  const usual = Math.exp(q(big, 0.5));
  const kBig = more ? 4 : 7, kThin = more ? 5 : 8, kLong = more ? 1.5 : 2.5;
  const x0 = q(xs, 0.01), x1 = q(xs, 0.99), y0 = q(ys, 0.01), y1 = q(ys, 0.99), z0 = q(zs, 0.005), z1 = q(zs, 0.995);
  const zm = (more ? 0.15 : 0.3) * Math.max(z1 - z0, 1e-6);
  // the ground plan: a grid over the middle 98% (and a margin), the splats' opacity summed in each cell
  const pad = (more ? 0.04 : 0.1) * Math.max(x1 - x0, y1 - y0, 1e-6);
  const gx0 = x0 - pad, gy0 = y0 - pad, side = Math.max(x1 - x0, y1 - y0) + 2 * pad, G = 96, cell = side / G;
  const sum = new Float32Array(G * G);
  const at = (o) => {
    const i = Math.floor((S[o] - gx0) / cell), j = Math.floor((S[o + 1] - gy0) / cell);
    return i >= 0 && j >= 0 && i < G && j < G ? j * G + i : -1;
  };
  for (let i = 0; i < n; i++) { const o = i * SF, c = at(o); if (c >= 0) sum[c] += sigmoid(S[o + 3]); }
  const near = new Float32Array(G * G); // (each cell with its eight neighbours)
  for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
    let s = 0;
    for (let b = Math.max(0, j - 1); b <= Math.min(G - 1, j + 1); b++) for (let a = Math.max(0, i - 1); a <= Math.min(G - 1, i + 1); a++) s += sum[b * G + a];
    // (tidy more: the cell's own splats too, so a stray one just past the edge of the site goes)
    near[j * G + i] = more ? Math.min(s, 9 * sum[j * G + i]) : s;
  }
  const filled = [];
  for (let c = 0; c < G * G; c++) if (near[c] > 0) filled.push(near[c]);
  const thin = (more ? 0.2 : 0.12) * (filled.length ? q(filled, 0.5) : 0);
  for (let i = 0; i < n; i++) {
    const o = i * SF, z = S[o + 2];
    let a = S[o + 4], b = S[o + 5], c = S[o + 6];
    if (a < b) [a, b] = [b, a];
    if (b < c) [b, c] = [c, b];
    if (a < b) [a, b] = [b, a];
    const L = Math.exp(a), M = Math.exp(b), cl = at(o);
    if (L > kBig * usual || (L > kThin * M && L > kLong * usual) || z > z1 + zm || z < z0 - zm || cl < 0 || near[cl] < thin) hide[i] = 1;
  }
  return hide;
}
