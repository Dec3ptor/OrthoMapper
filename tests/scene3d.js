// A synthetic scene for the full-3D tests: textured ground with a box-shaped building on it, seen
// by cameras on an orbit (tilted towards the middle), rendered by ray casting.
import { makeIntrinsics, rotationFromYPR } from '../js/camera.js';

// value noise: smooth random texture
const hash = (i, j, k) => { let h = (i * 374761393 + j * 668265263 + k * 2147483647) | 0; h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; };
function noise(x, y, k) {
  const i = Math.floor(x), j = Math.floor(y), fx = x - i, fy = y - j;
  const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
  const a = hash(i, j, k), b = hash(i + 1, j, k), c = hash(i, j + 1, k), d = hash(i + 1, j + 1, k);
  return (a * (1 - sx) + b * sx) * (1 - sy) + (c * (1 - sx) + d * sx) * sy;
}
const tex = (u, v, k) => 40 + 100 * noise(u / 0.35, v / 0.35, k) + 80 * noise(u / 1.3, v / 1.3, k + 7) + 30 * noise(u / 4, v / 4, k + 3);

/** The building: a box [x0, x1] × [y0, y1] × [0, top]. */
export const BOX = { x0: -5, x1: 5, y0: -4, y1: 4, top: 6 };

/** Distance from a point to the scene's surface (ground z = 0 outside the box, the box's faces). */
export function sceneDistance(x, y, z) {
  const { x0, x1, y0, y1, top } = BOX;
  const dx = Math.max(x0 - x, 0, x - x1), dy = Math.max(y0 - y, 0, y - y1), dz = Math.max(-z, 0, z - top);
  const inside = dx === 0 && dy === 0 && dz === 0;
  const box = inside ? -Math.min(x - x0, x1 - x, y - y0, y1 - y, z, top - z) : Math.hypot(dx, dy, dz);
  const outsideFoot = x < x0 || x > x1 || y < y0 || y > y1;
  const ground = outsideFoot ? Math.abs(z) : Infinity;
  return Math.min(Math.abs(box), ground);
}

/** Ray (origin o, direction d) against the scene: { t, v (brightness) } or null. */
function cast(o, d) {
  const { x0, x1, y0, y1, top } = BOX;
  let best = null;
  // box (slabs)
  let tmin = -Infinity, tmax = Infinity, face = -1;
  const lo = [x0, y0, 0], hi = [x1, y1, top];
  for (let a = 0; a < 3; a++) {
    if (Math.abs(d[a]) < 1e-12) { if (o[a] < lo[a] || o[a] > hi[a]) { tmin = Infinity; break; } continue; }
    let t0 = (lo[a] - o[a]) / d[a], t1 = (hi[a] - o[a]) / d[a];
    if (t0 > t1) [t0, t1] = [t1, t0];
    if (t0 > tmin) { tmin = t0; face = a; }
    tmax = Math.min(tmax, t1);
  }
  if (tmin <= tmax && tmin > 0) {
    const p = [o[0] + tmin * d[0], o[1] + tmin * d[1], o[2] + tmin * d[2]];
    const v = face === 2 ? tex(p[0], p[1], 2) : face === 0 ? tex(p[1], p[2], 3) : tex(p[0], p[2], 4);
    best = { t: tmin, v };
  }
  if (d[2] < 0) {
    const t = -o[2] / d[2];
    if (t > 0 && (!best || t < best.t)) best = { t, v: tex(o[0] + t * d[0], o[1] + t * d[1], 1) };
  }
  return best;
}

/**
 * Cameras on an orbit of radius r at height hgt, looking at the middle; images w × h with focal f.
 * Returns [{ K, R, C, img (grey Uint8), depth (true depth along the optical axis, Float32) }].
 */
export function orbit({ n = 12, r = 30, hgt = 20, w = 240, h = 180, f = 200, look = 1 } = {}) {
  const K = makeIntrinsics(w, h, f);
  const cams = [];
  for (let c = 0; c < n; c++) {
    const a = (2 * Math.PI * c) / n, C = [r * Math.sin(a), r * Math.cos(a), hgt];
    const yaw = ((a * 180) / Math.PI + 180) % 360, pitch = (-Math.atan2(hgt - look, r) * 180) / Math.PI;
    const R = rotationFromYPR(yaw, pitch, 0);
    const img = new Uint8Array(w * h), depth = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let s = 0, dsum = 0, dn = 0;
      for (let sy = 0; sy < 2; sy++) for (let sx = 0; sx < 2; sx++) {
        const u = x - 0.25 + 0.5 * sx, v = y - 0.25 + 0.5 * sy;
        const cx = (u - K.cx) / f, cy = (v - K.cy) / f;
        const d = [R[0] * cx + R[3] * cy + R[6], R[1] * cx + R[4] * cy + R[7], R[2] * cx + R[5] * cy + R[8]];
        const hit = cast(C, d);
        if (hit) { s += hit.v; if (sx === 0 && sy === 0) { /* depth at the centre ray below */ } } else s += 200;
      }
      const cx = (x - K.cx) / f, cy = (y - K.cy) / f;
      const d = [R[0] * cx + R[3] * cy + R[6], R[1] * cx + R[4] * cy + R[7], R[2] * cx + R[5] * cy + R[8]];
      const hit = cast(C, d);
      if (hit) { dsum = hit.t; dn = 1; }
      img[y * w + x] = Math.max(0, Math.min(255, Math.round(s / 4)));
      depth[y * w + x] = dn ? dsum : 0;
    }
    cams.push({ K, R, C, img, depth, w, h });
  }
  return cams;
}

/** Tie points: random spots on the ground and the building's faces. */
export function tiePoints(n = 2000, seed = 1) {
  let s = seed;
  const rnd = () => { s = (s * 1103515245 + 12345) & 0x7fffffff; return s / 0x7fffffff; };
  const xyz = new Float32Array(3 * n), { x0, x1, y0, y1, top } = BOX;
  for (let i = 0; i < n; i++) {
    let p;
    const k = rnd();
    if (k < 0.6) { do { p = [(rnd() - 0.5) * 40, (rnd() - 0.5) * 40, 0]; } while (p[0] > x0 && p[0] < x1 && p[1] > y0 && p[1] < y1); }
    else if (k < 0.75) p = [x0 + rnd() * (x1 - x0), y0 + rnd() * (y1 - y0), top];
    else { const side = Math.floor(rnd() * 4), t = rnd(), z = rnd() * top; p = side === 0 ? [x0, y0 + t * (y1 - y0), z] : side === 1 ? [x1, y0 + t * (y1 - y0), z] : side === 2 ? [x0 + t * (x1 - x0), y0, z] : [x0 + t * (x1 - x0), y1, z]; }
    xyz.set(p, 3 * i);
  }
  return xyz;
}
