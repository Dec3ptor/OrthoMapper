// A picture of splats from straight above, as a camera far overhead would see them: each splat's
// footprint (its covariance seen from above) blended front to back by opacity, so faint layered
// splats (a lawn is often many) add up as they do in the viewer. Also the height of the surface
// seen in each pixel. For the AI detector (aiDetect.js), which looks at pictures.

const sig = (x) => 1 / (1 + Math.exp(-x));

/**
 * { rgba (Uint8ClampedArray, row 0 the north edge), z (Float32Array, NaN where nothing), w, h,
 * x0, y1 (the top-left pixel's centre), px (metres a pixel) }. side: the longer side in pixels.
 * visible(i): splats to leave out. box: [x0, y0, x1, y1] to draw (else the splats' extent).
 */
export function topImage(S, n, { side = 1024, visible = () => true, box = null, minOpacity = 0.02 } = {}) {
  const ids = [];
  for (let i = 0; i < n; i++) { const o = i * 16; if (sig(S[o + 3]) >= minOpacity && visible(i) && Number.isFinite(S[o] + S[o + 1] + S[o + 2])) ids.push(i); }
  if (ids.length < 100) throw Error('Too few splats to make a picture from.');
  let [x0, y0, x1, y1] = box || (() => {
    // the extent, without the stray 0.5% at each side
    const xs = [], ys = [], step = Math.max(1, Math.floor(ids.length / 50000));
    for (let t = 0; t < ids.length; t += step) { xs.push(S[ids[t] * 16]); ys.push(S[ids[t] * 16 + 1]); }
    xs.sort((a, b) => a - b); ys.sort((a, b) => a - b);
    const q = (a, f) => a[Math.floor(f * (a.length - 1))];
    return [q(xs, 0.005), q(ys, 0.005), q(xs, 0.995), q(ys, 0.995)];
  })();
  const px = Math.max(x1 - x0, y1 - y0) / (side - 1);
  const w = Math.max(2, Math.round((x1 - x0) / px) + 1), h = Math.max(2, Math.round((y1 - y0) / px) + 1), N = w * h;
  // front to back: highest first
  ids.sort((a, b) => S[b * 16 + 2] - S[a * 16 + 2]);
  const T = new Float32Array(N).fill(1), col = new Float32Array(3 * N), z = new Float32Array(N).fill(NaN);
  for (const i of ids) {
    const o = i * 16;
    // the covariance seen from above: the x–y block of R diag(s²) Rᵀ
    const qw = S[o + 8], qx = S[o + 9], qy = S[o + 10], qz = S[o + 11], L = Math.hypot(qw, qx, qy, qz) || 1;
    const w_ = qw / L, a = qx / L, b = qy / L, c = qz / L;
    const R00 = 1 - 2 * (b * b + c * c), R01 = 2 * (a * b - w_ * c), R02 = 2 * (a * c + w_ * b);
    const R10 = 2 * (a * b + w_ * c), R11 = 1 - 2 * (a * a + c * c), R12 = 2 * (b * c - w_ * a);
    const s0 = Math.exp(2 * S[o + 4]), s1 = Math.exp(2 * S[o + 5]), s2 = Math.exp(2 * S[o + 6]);
    // (plus a third of a pixel each way, so splats finer than a pixel still show)
    const f = (px * px) / 9;
    const cxx = R00 * R00 * s0 + R01 * R01 * s1 + R02 * R02 * s2 + f, cyy = R10 * R10 * s0 + R11 * R11 * s1 + R12 * R12 * s2 + f;
    const cxy = R00 * R10 * s0 + R01 * R11 * s1 + R02 * R12 * s2;
    const det = cxx * cyy - cxy * cxy;
    if (!(det > 0)) continue;
    const ixx = cyy / det, iyy = cxx / det, ixy = -cxy / det;
    const rx = Math.min(40, Math.ceil((3 * Math.sqrt(cxx)) / px)), ry = Math.min(40, Math.ceil((3 * Math.sqrt(cyy)) / px));
    const cx = (S[o] - x0) / px, cy = (y1 - S[o + 1]) / px; // (row 0 north)
    const op = sig(S[o + 3]), r = S[o + 12], g = S[o + 13], bl = S[o + 14], zz = S[o + 2];
    const i0 = Math.max(0, Math.floor(cx - rx)), i1 = Math.min(w - 1, Math.ceil(cx + rx)), j0 = Math.max(0, Math.floor(cy - ry)), j1 = Math.min(h - 1, Math.ceil(cy + ry));
    for (let j = j0; j <= j1; j++) {
      const dy = (cy - j) * px; // (north positive)
      for (let ii = i0; ii <= i1; ii++) {
        const k = j * w + ii, t = T[k];
        if (t < 0.01) continue;
        const dx = (ii - cx) * px;
        const e = 0.5 * (ixx * dx * dx + 2 * ixy * dx * dy + iyy * dy * dy);
        if (e > 4.5) continue;
        const al = Math.min(0.99, op * Math.exp(-e));
        if (al < 1 / 255) continue;
        const wt = t * al;
        col[3 * k] += wt * r; col[3 * k + 1] += wt * g; col[3 * k + 2] += wt * bl;
        T[k] = t * (1 - al);
        if (Number.isNaN(z[k]) && T[k] < 0.5) z[k] = zz; // (the surface: where the view is half covered)
      }
    }
  }
  const rgba = new Uint8ClampedArray(4 * N);
  for (let k = 0; k < N; k++) {
    const cover = 1 - T[k];
    if (cover < 0.05) { rgba[4 * k + 3] = 0; continue; }
    // (shown against mid grey where the splats do not quite cover)
    for (let c = 0; c < 3; c++) rgba[4 * k + c] = Math.round(255 * (col[3 * k + c] + T[k] * 0.5));
    rgba[4 * k + 3] = 255;
  }
  return { rgba, z, w, h, x0, y1, px };
}
