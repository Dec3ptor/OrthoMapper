// Pinhole camera with Brown–Conrady distortion (OpenCV convention), DJI attitude conventions,
// projection with analytic Jacobians for bundle adjustment.
import { DEG, } from './geo.js';
import { mat3Mul, mat3T, rotX, rotZ } from './linalg.js';

/** Intrinsics parameter order used by the bundle adjuster. */
export const KPARAMS = ['f', 'cx', 'cy', 'k1', 'k2', 'k3', 'p1', 'p2'];

export function makeIntrinsics(w, h, f, o = {}) {
  return { w, h, f, cx: o.cx ?? (w - 1) / 2, cy: o.cy ?? (h - 1) / 2, k1: o.k1 || 0, k2: o.k2 || 0, k3: o.k3 || 0, p1: o.p1 || 0, p2: o.p2 || 0 };
}
export function scaleIntrinsics(K, s) {
  // pixel-centre convention: u' = (u + 0.5) * s - 0.5
  return { ...K, w: Math.round(K.w * s), h: Math.round(K.h * s), f: K.f * s, cx: (K.cx + 0.5) * s - 0.5, cy: (K.cy + 0.5) * s - 0.5 };
}

// R0 maps camera axes (x right, y down, z forward) to ENU for a level camera facing north.
const R0 = [1, 0, 0, 0, 0, 1, 0, -1, 0];
/**
 * DJI gimbal angles (degrees) -> world-to-camera rotation (row-major).
 * yaw: clockwise from true north; pitch: 0 level, -90 straight down; roll: right side down positive.
 */
export function rotationFromYPR(yaw, pitch, roll = 0) {
  const c2w = mat3Mul(mat3Mul(rotZ(-yaw * DEG), R0), mat3Mul(rotX(pitch * DEG), rotZ(roll * DEG)));
  return mat3T(c2w);
}
/** Inverse of rotationFromYPR (approximate near gimbal lock; yaw resolved from image 'up'). */
export function yprFromRotation(Rw2c) {
  // optical axis in world = third row of Rw2c; image 'up' (-y) in world = -second row
  const zx = Rw2c[6], zy = Rw2c[7], zz = Rw2c[8];
  const pitch = Math.asin(Math.max(-1, Math.min(1, zz))) / DEG;
  // image top direction projected on ground gives heading when looking down
  const ux = -Rw2c[3], uy = -Rw2c[4];
  let yaw;
  if (pitch < -45) yaw = Math.atan2(ux, uy) / DEG; else yaw = Math.atan2(zx, zy) / DEG;
  const R = rotationFromYPR(yaw, pitch, 0);
  // roll from residual about optical axis
  const xr = [Rw2c[0], Rw2c[1], Rw2c[2]], x0 = [R[0], R[1], R[2]], y0 = [R[3], R[4], R[5]];
  const roll = Math.atan2(xr[0] * y0[0] + xr[1] * y0[1] + xr[2] * y0[2], xr[0] * x0[0] + xr[1] * x0[1] + xr[2] * x0[2]) / DEG;
  return { yaw: ((yaw % 360) + 360) % 360, pitch, roll };
}

/** Distort normalised coords. Returns [xd, yd]. */
export function distort(K, x, y) {
  const r2 = x * x + y * y;
  const rad = 1 + r2 * (K.k1 + r2 * (K.k2 + r2 * K.k3));
  return [x * rad + 2 * K.p1 * x * y + K.p2 * (r2 + 2 * x * x), y * rad + K.p1 * (r2 + 2 * y * y) + 2 * K.p2 * x * y];
}
/** Pixel -> undistorted normalised coords (iterative). */
export function undistortPixel(K, u, v) {
  const xd = (u - K.cx) / K.f, yd = (v - K.cy) / K.f;
  let x = xd, y = yd;
  for (let i = 0; i < 20; i++) {
    const r2 = x * x + y * y;
    const rad = 1 + r2 * (K.k1 + r2 * (K.k2 + r2 * K.k3));
    const dx = 2 * K.p1 * x * y + K.p2 * (r2 + 2 * x * x), dy = K.p1 * (r2 + 2 * y * y) + 2 * K.p2 * x * y;
    const nx = (xd - dx) / rad, ny = (yd - dy) / rad;
    if (Math.abs(nx - x) + Math.abs(ny - y) < 1e-12) { x = nx; y = ny; break; }
    x = nx; y = ny;
  }
  return [x, y];
}
/** Max normalised radius² where the distortion model is still monotonic/valid (slightly beyond corners). */
export function validR2(K) {
  const cx = Math.max(K.cx, K.w - K.cx), cy = Math.max(K.cy, K.h - K.cy);
  const r2 = (cx * cx + cy * cy) / (K.f * K.f);
  return r2 * 1.3;
}

/** Project world point. Returns [u, v, depth] or null if behind camera. */
export function project(K, R, C, X, Y, Z, r2max = Infinity, out = null) {
  const dx = X - C[0], dy = Y - C[1], dz = Z - C[2];
  const zc = R[6] * dx + R[7] * dy + R[8] * dz;
  if (zc <= 1e-6) return null;
  const x = (R[0] * dx + R[1] * dy + R[2] * dz) / zc, y = (R[3] * dx + R[4] * dy + R[5] * dz) / zc;
  const r2 = x * x + y * y;
  if (r2 > r2max) return null;
  const rad = 1 + r2 * (K.k1 + r2 * (K.k2 + r2 * K.k3));
  const xd = x * rad + 2 * K.p1 * x * y + K.p2 * (r2 + 2 * x * x);
  const yd = y * rad + K.p1 * (r2 + 2 * y * y) + 2 * K.p2 * x * y;
  if (out) { out[0] = K.f * xd + K.cx; out[1] = K.f * yd + K.cy; out[2] = zc; return out; }
  return [K.f * xd + K.cx, K.f * yd + K.cy, zc];
}

/** World ray (unit-ish direction) for a pixel. */
export function pixelRay(K, R, u, v) {
  const [x, y] = undistortPixel(K, u, v);
  // R^T [x y 1]
  return [R[0] * x + R[3] * y + R[6], R[1] * x + R[4] * y + R[7], R[2] * x + R[5] * y + R[8]];
}
/** Intersect pixel ray with horizontal plane z = z0. Returns [X,Y] or null. */
export function pixelToPlane(K, R, C, u, v, z0, maxRange = Infinity) {
  const d = pixelRay(K, R, u, v);
  if (d[2] >= -1e-9) return null;
  const t = (z0 - C[2]) / d[2];
  if (t <= 0) return null;
  if (t * Math.hypot(d[0], d[1], d[2]) > maxRange) return null;
  return [C[0] + t * d[0], C[1] + t * d[1]];
}
/** Intersect pixel ray with a height function z = hf(x,y) by fixed-point iteration. */
export function pixelToSurface(K, R, C, u, v, hf, z0 = 0) {
  const d = pixelRay(K, R, u, v);
  if (d[2] >= -1e-9) return null;
  let z = z0, X = 0, Y = 0;
  for (let i = 0; i < 12; i++) {
    const t = (z - C[2]) / d[2];
    if (t <= 0) return null;
    X = C[0] + t * d[0]; Y = C[1] + t * d[1];
    const zn = hf(X, Y);
    if (!isFinite(zn)) break;
    if (Math.abs(zn - z) < 1e-3) { z = zn; break; }
    z = 0.5 * z + 0.5 * zn;
  }
  return [X, Y, z];
}

/**
 * Projection with Jacobians.
 * out: { u, v, Jw[6] (2×3 wrt rotation increment), JC[6], JX[6], JK[16] (2×8 wrt KPARAMS) }.
 * Rotation update convention: R_new = exp([w]x) R.
 * Returns false if behind the camera.
 */
export function projectJac(K, R, C, X, out) {
  const dx = X[0] - C[0], dy = X[1] - C[1], dz = X[2] - C[2];
  const xc = R[0] * dx + R[1] * dy + R[2] * dz;
  const yc = R[3] * dx + R[4] * dy + R[5] * dz;
  const zc = R[6] * dx + R[7] * dy + R[8] * dz;
  if (zc <= 1e-6) return false;
  const iz = 1 / zc, x = xc * iz, y = yc * iz;
  const r2 = x * x + y * y;
  const { f, k1, k2, k3, p1, p2 } = K;
  const rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
  const dr = k1 + 2 * k2 * r2 + 3 * k3 * r2 * r2;
  const xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
  const yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
  out.u = f * xd + K.cx; out.v = f * yd + K.cy;
  // d(xd,yd)/d(x,y)
  const a = rad + 2 * x * x * dr + 2 * p1 * y + 6 * p2 * x;
  const b = 2 * x * y * dr + 2 * p1 * x + 2 * p2 * y;
  const c = 2 * x * y * dr + 2 * p1 * x + 2 * p2 * y;
  const d = rad + 2 * y * y * dr + 6 * p1 * y + 2 * p2 * x;
  // d(u,v)/d(xc,yc,zc) = f * D * [[iz,0,-x iz],[0,iz,-y iz]]
  const m00 = f * a * iz, m01 = f * b * iz, m02 = -f * (a * x + b * y) * iz;
  const m10 = f * c * iz, m11 = f * d * iz, m12 = -f * (c * x + d * y) * iz;
  // wrt X: M R
  const JX = out.JX;
  JX[0] = m00 * R[0] + m01 * R[3] + m02 * R[6];
  JX[1] = m00 * R[1] + m01 * R[4] + m02 * R[7];
  JX[2] = m00 * R[2] + m01 * R[5] + m02 * R[8];
  JX[3] = m10 * R[0] + m11 * R[3] + m12 * R[6];
  JX[4] = m10 * R[1] + m11 * R[4] + m12 * R[7];
  JX[5] = m10 * R[2] + m11 * R[5] + m12 * R[8];
  const JC = out.JC;
  for (let i = 0; i < 6; i++) JC[i] = -JX[i];
  // wrt rotation: d xc / dw = -[xc]x  =>  M * (-[p]x), [p]x = [[0,-z,y],[z,0,-x],[-y,x,0]]
  const Jw = out.Jw;
  Jw[0] = -(m01 * zc - m02 * yc); Jw[1] = -(-m00 * zc + m02 * xc); Jw[2] = -(m00 * yc - m01 * xc);
  Jw[3] = -(m11 * zc - m12 * yc); Jw[4] = -(-m10 * zc + m12 * xc); Jw[5] = -(m10 * yc - m11 * xc);
  // intrinsics: f, cx, cy, k1, k2, k3, p1, p2
  const JK = out.JK;
  JK[0] = xd; JK[1] = 1; JK[2] = 0; JK[3] = f * x * r2; JK[4] = f * x * r2 * r2; JK[5] = f * x * r2 * r2 * r2;
  JK[6] = f * 2 * x * y; JK[7] = f * (r2 + 2 * x * x);
  JK[8] = yd; JK[9] = 0; JK[10] = 1; JK[11] = f * y * r2; JK[12] = f * y * r2 * r2; JK[13] = f * y * r2 * r2 * r2;
  JK[14] = f * (r2 + 2 * y * y); JK[15] = f * 2 * x * y;
  out.depth = zc;
  return true;
}
export function newJacOut() {
  return { u: 0, v: 0, depth: 0, Jw: new Float64Array(6), JC: new Float64Array(6), JX: new Float64Array(6), JK: new Float64Array(16) };
}

/** Ground footprint polygon of an image on plane z0 (clipped to maxRange). */
export function footprint(K, R, C, z0, n = 4, maxRange = Infinity) {
  const pts = [];
  const edge = (u0, v0, u1, v1) => {
    for (let i = 0; i < n; i++) {
      const t = i / n;
      const p = pixelToPlane(K, R, C, u0 + (u1 - u0) * t, v0 + (v1 - v0) * t, z0, maxRange);
      if (p) pts.push(p);
    }
  };
  const W = K.w - 1, H = K.h - 1;
  edge(0, 0, W, 0); edge(W, 0, W, H); edge(W, H, 0, H); edge(0, H, 0, 0);
  return pts;
}

/** Triangulate a point from ≥2 observations [{K,R,C,u,v}] (linear least squares on rays). */
export function triangulate(obs) {
  // minimise sum of squared distances to rays: (I - dd^T)(X - C)
  const A = new Float64Array(9), b = new Float64Array(3);
  for (const o of obs) {
    const d = pixelRay(o.K, o.R, o.u, o.v);
    const n = Math.hypot(d[0], d[1], d[2]);
    const dd = [d[0] / n, d[1] / n, d[2] / n];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      const m = (i === j ? 1 : 0) - dd[i] * dd[j];
      A[i * 3 + j] += m;
      b[i] += m * o.C[j];
    }
  }
  // solve 3×3
  const det = A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);
  if (Math.abs(det) < 1e-12) return null;
  const inv = [
    (A[4] * A[8] - A[5] * A[7]), (A[2] * A[7] - A[1] * A[8]), (A[1] * A[5] - A[2] * A[4]),
    (A[5] * A[6] - A[3] * A[8]), (A[0] * A[8] - A[2] * A[6]), (A[2] * A[3] - A[0] * A[5]),
    (A[3] * A[7] - A[4] * A[6]), (A[1] * A[6] - A[0] * A[7]), (A[0] * A[4] - A[1] * A[3])];
  return [(inv[0] * b[0] + inv[1] * b[1] + inv[2] * b[2]) / det, (inv[3] * b[0] + inv[4] * b[1] + inv[5] * b[2]) / det, (inv[6] * b[0] + inv[7] * b[1] + inv[8] * b[2]) / det];
}
