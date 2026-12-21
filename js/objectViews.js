// Each thing AI Detect outlined, drawn from the splats themselves: close up from straight above and
// from three sides at an angle, as a drone would see it on a pass round it. The namer (CLIP, in
// aiDetectWorker.js) looks at all four and the answers are pooled, as 3D open-vocabulary methods
// do (OpenMask3D: one 3D mask, CLIP on its best views, averaged). From the side a car shows its
// windows and wheels, a tree its trunk, a shed its walls and door: much more than its top seen in a
// picture of the whole site, and drawn at full detail, not at the site picture's size.
//
// The drawing is the splats' own (each projected as renderCPU in splat.js does, as the trainer),
// on only the splats near the thing, nearest first, each into just the pixels it reaches (quicker
// than the trainer's tiles for a small picture; the same picture); those not part of it (outside its outline, or above or below it) are faded to grey, so
// the namer looks at the thing in its place.

import { SF, projectSplats, sigmoid } from './splat.js';

export const VIEW = 224; // CLIP's picture size

/** Splats bucketed by where they stand (x, y), for picking those near a thing quickly. */
export function splatGrid(S, n, cell) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < n; i++) { const x = S[i * SF], y = S[i * SF + 1]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  const gw = Math.max(1, Math.ceil((x1 - x0) / cell) + 1), gh = Math.max(1, Math.ceil((y1 - y0) / cell) + 1);
  const at = (i) => Math.min(gh - 1, Math.floor((S[i * SF + 1] - y0) / cell)) * gw + Math.min(gw - 1, Math.floor((S[i * SF] - x0) / cell));
  const start = new Int32Array(gw * gh + 1);
  for (let i = 0; i < n; i++) start[at(i) + 1]++;
  for (let c = 0; c < gw * gh; c++) start[c + 1] += start[c];
  const fill = start.slice(0, gw * gh), ids = new Int32Array(n);
  for (let i = 0; i < n; i++) ids[fill[at(i)]++] = i;
  return { x0, y0, cell, gw, gh, start, ids };
}

/** The splats standing in the box [X0, Y0, X1, Y1] (world x, y), by number. */
export function gather(grid, S, [X0, Y0, X1, Y1]) {
  const { x0, y0, cell, gw, gh, start, ids } = grid, out = [];
  const c0 = Math.max(0, Math.floor((X0 - x0) / cell)), c1 = Math.min(gw - 1, Math.floor((X1 - x0) / cell));
  const r0 = Math.max(0, Math.floor((Y0 - y0) / cell)), r1 = Math.min(gh - 1, Math.floor((Y1 - y0) / cell));
  for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) for (let k = start[r * gw + c]; k < start[r * gw + c + 1]; k++) {
    const i = ids[k], x = S[i * SF], y = S[i * SF + 1];
    if (x >= X0 && x <= X1 && y >= Y0 && y <= Y1) out.push(i);
  }
  return out;
}

/** A camera at eye looking at target (z up; image rows downwards), f in pixels, size × size. */
export function lookAt(eye, target, f, size = VIEW) {
  const d = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]], L = Math.hypot(...d);
  const fw = d.map((v) => v / L);
  // right = forward × up (north as "up" when looking straight down), down = forward × right
  const up = Math.abs(fw[2]) > 0.999 ? [0, 1, 0] : [0, 0, 1];
  let r = [fw[1] * up[2] - fw[2] * up[1], fw[2] * up[0] - fw[0] * up[2], fw[0] * up[1] - fw[1] * up[0]];
  const rl = Math.hypot(...r); r = r.map((v) => v / rl);
  const dn = [fw[1] * r[2] - fw[2] * r[1], fw[2] * r[0] - fw[0] * r[2], fw[0] * r[1] - fw[1] * r[0]];
  return { f, cx: size / 2, cy: size / 2, w: size, h: size, R: [...r, ...dn, ...fw], C: eye.slice() };
}

/**
 * The cameras for a thing: its middle `target` and the radius `rho` of a ball round it. First from
 * straight above, then from three sides (azimuths 120° apart, `elev` degrees above the horizon),
 * each far enough that the ball fills the middle of the picture with some of its surroundings.
 */
export function objectCameras(target, rho, { size = VIEW, fov = 40, elev = 40, azimuths = [30, 150, 270], margin = 1.25 } = {}) {
  const half = (fov * Math.PI) / 360, f = size / 2 / Math.tan(half), dist = (margin * rho) / Math.sin(half);
  const cams = [lookAt([target[0], target[1], target[2] + dist], target, f, size)];
  const e = (elev * Math.PI) / 180;
  for (const a of azimuths) {
    const t = (a * Math.PI) / 180;
    cams.push(lookAt([target[0] + dist * Math.cos(e) * Math.sin(t), target[1] + dist * Math.cos(e) * Math.cos(t), target[2] + dist * Math.sin(e)], target, f, size));
  }
  return cams;
}

/**
 * Draw the splats `ids` of S from cam, those for which member(i) is false faded to grey (the thing
 * in its place, as the site picture's crops). Returns rgb bytes, size × size.
 */
export function drawObject(S, ids, member, cam, { minOpacity = 0.02, fade = 0.65 } = {}) {
  const keep = ids.filter((i) => sigmoid(S[i * SF + 3]) >= minOpacity), m = keep.length;
  const sub = new Float64Array(m * SF);
  for (let k = 0; k < m; k++) {
    const i = keep[k];
    for (let q = 0; q < SF; q++) sub[k * SF + q] = S[i * SF + q];
    if (!member(i)) for (let c = 12; c < 15; c++) sub[k * SF + c] = (1 - fade) * sub[k * SF + c] + fade * 0.5;
  }
  return splatPicture(sub, m, cam, [0.5, 0.5, 0.5]);
}

/**
 * The splats S (n) as cam sees them, as rgb bytes: renderCPU's picture (splat.js: the same
 * projection, alphas and front-to-back blending, nearest first, stopping where under 1e−4 of the
 * light is left), but splat by splat over the pixels each reaches.
 */
export function splatPicture(S, n, cam, bg = [0, 0, 0]) {
  const P = projectSplats(S, n, cam), { w, h } = cam;
  const order = [];
  for (let i = 0; i < n; i++) if (P.radius[i]) order.push(i);
  const key = Float32Array.from(P.depth); // (as renderCPU: 32-bit depths, then number)
  order.sort((a, b) => key[a] - key[b] || a - b);
  const T = new Float32Array(w * h).fill(1), img = new Float32Array(3 * w * h);
  for (const i of order) {
    const u = P.u[i], v = P.v[i], A = P.A[i], B = P.B[i], C = P.Cc[i], a0 = P.a0[i];
    // the pixels where its alpha reaches 1/255: −½(A dx² + 2B dx dy + C dy²) ≥ ln(1/255 / a0), the
    // ellipse A dx² + 2B dx dy + C dy² ≤ t; row by row, just the span inside it
    const t = 2 * Math.log(a0 * 255), D = A * C - B * B;
    if (!(t > 0) || !(D > 0)) continue;
    const hy = Math.sqrt((t * A) / D);
    const y0 = Math.max(0, Math.ceil(v - hy)), y1 = Math.min(h - 1, Math.floor(v + hy));
    const cr = P.col[3 * i], cg = P.col[3 * i + 1], cb = P.col[3 * i + 2];
    for (let py = y0; py <= y1; py++) {
      const dy = v - py, disc = B * B * dy * dy - A * (C * dy * dy - t);
      if (disc < 0) continue;
      const sq = Math.sqrt(disc), dxa = (-B * dy - sq) / A, dxb = (-B * dy + sq) / A;
      // (dx = u − px)
      const x0 = Math.max(0, Math.ceil(u - dxb)), x1 = Math.min(w - 1, Math.floor(u - dxa));
      for (let px = x0; px <= x1; px++) {
        const p = py * w + px, tt = T[p];
        if (tt < 1e-4) continue; // (that pixel is done)
        const dx = u - px, power = -0.5 * (A * dx * dx + C * dy * dy) - B * dx * dy;
        if (power > 0) continue;
        const al = Math.min(0.99, a0 * Math.exp(power));
        if (al < 1 / 255) continue;
        const tn = tt * (1 - al);
        if (tn < 1e-4) { T[p] = -tt; continue; } // (renderCPU stops before this splat: done, its light kept)
        const wt = al * tt;
        img[3 * p] += cr * wt; img[3 * p + 1] += cg * wt; img[3 * p + 2] += cb * wt;
        T[p] = tn;
      }
    }
  }
  const rgb = new Uint8ClampedArray(3 * w * h);
  for (let p = 0; p < w * h; p++) for (let c = 0; c < 3; c++) rgb[3 * p + c] = Math.round(255 * (img[3 * p + c] + Math.abs(T[p]) * bg[c]));
  return rgb;
}
