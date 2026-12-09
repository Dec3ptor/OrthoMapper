// Image processing on typed arrays: grey conversion, Gaussian pyramids, Harris corners,
// bilinear sampling, NCC template search, sharpness and exposure metrics.

export function rgbaToGray(rgba, w, h) {
  const g = new Uint8Array(w * h);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29 + 128) >> 8;
  return g;
}

/** 2× downsample with 5-tap binomial filter [1 4 6 4 1]/16 (separable). Works for Uint8/Float32. */
export function downsample2(src, w, h) {
  const W = Math.max(1, w >> 1), H = Math.max(1, h >> 1);
  const tmp = new Float32Array(W * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let X = 0; X < W; X++) {
      const x = 2 * X;
      const a = src[row + Math.max(0, x - 2)], b = src[row + Math.max(0, x - 1)], c = src[row + x];
      const d = src[row + Math.min(w - 1, x + 1)], e = src[row + Math.min(w - 1, x + 2)];
      tmp[y * W + X] = (a + 4 * b + 6 * c + 4 * d + e) / 16;
    }
  }
  const out = src instanceof Uint8Array ? new Uint8Array(W * H) : new Float32Array(W * H);
  const round = src instanceof Uint8Array ? 0.5 : 0;
  for (let Y = 0; Y < H; Y++) {
    const y = 2 * Y;
    const r0 = Math.max(0, y - 2) * W, r1 = Math.max(0, y - 1) * W, r2 = y * W, r3 = Math.min(h - 1, y + 1) * W, r4 = Math.min(h - 1, y + 2) * W;
    for (let X = 0; X < W; X++) out[Y * W + X] = (tmp[r0 + X] + 4 * tmp[r1 + X] + 6 * tmp[r2 + X] + 4 * tmp[r3 + X] + tmp[r4 + X]) / 16 + round;
  }
  return { data: out, w: W, h: H };
}

export function buildPyramid(data, w, h, minSize = 24) {
  const levels = [{ data, w, h }];
  while (Math.min(levels[levels.length - 1].w, levels[levels.length - 1].h) >= minSize * 2) {
    const l = levels[levels.length - 1];
    levels.push(downsample2(l.data, l.w, l.h));
  }
  return levels;
}

export function sampleBilinear(img, w, h, x, y) {
  if (x < 0) x = 0; else if (x > w - 1) x = w - 1;
  if (y < 0) y = 0; else if (y > h - 1) y = h - 1;
  const x0 = x | 0, y0 = y | 0, x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
  const fx = x - x0, fy = y - y0;
  const a = img[y0 * w + x0], b = img[y0 * w + x1], c = img[y1 * w + x0], d = img[y1 * w + x1];
  return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy;
}

/**
 * Harris/Shi–Tomasi corners, bucketed on a grid for even coverage.
 * Returns Float32Array [x, y, score, ...] (pixel centres).
 */
export function detectCorners(img, w, h, { cell = 32, perCell = 3, border = 12, minRel = 0.01, max = 8000 } = {}) {
  // Structure tensor with a 5×5 box (separable sums) and its smaller eigenvalue R. Gradients are
  // taken on the fly and the horizontal sums kept for the last six rows only: the only full-size
  // image held is R (a phone has little memory to spare at Max match size).
  const rad = 2, RB = 2 * rad + 2;
  const gxAt = (i) => (img[i + 1] - img[i - 1]) * 0.5, gyAt = (i) => (img[i + w] - img[i - w]) * 0.5;
  const hxx = new Float32Array(RB * w), hyy = new Float32Array(RB * w), hxy = new Float32Array(RB * w);
  // horizontal box sums of gx², gy², gx·gy along row y (gradients are 0 on the image border)
  const rowSums = (y) => {
    const o = (y % RB) * w, inner = y >= 1 && y < h - 1;
    let a = 0, b = 0, c = 0;
    for (let x = -rad; x < w; x++) {
      const xi = x + rad;
      if (xi < w && inner && xi >= 1 && xi < w - 1) { const i = y * w + xi, gx = gxAt(i), gy = gyAt(i); a += gx * gx; b += gy * gy; c += gx * gy; }
      const xo = x - rad - 1;
      if (xo >= 0 && inner && xo >= 1 && xo < w - 1) { const i = y * w + xo, gx = gxAt(i), gy = gyAt(i); a -= gx * gx; b -= gy * gy; c -= gx * gy; }
      if (x >= 0) { hxx[o + x] = a; hyy[o + x] = b; hxy[o + x] = c; }
    }
  };
  const R = new Float32Array(w * h);
  const ca = new Float64Array(w), cb = new Float64Array(w), cc = new Float64Array(w);
  let maxR = 0;
  for (let y = -rad; y < h; y++) {
    const yi = y + rad;
    if (yi < h) {
      rowSums(yi);
      const o = (yi % RB) * w;
      for (let x = 0; x < w; x++) { ca[x] += hxx[o + x]; cb[x] += hyy[o + x]; cc[x] += hxy[o + x]; }
    }
    const yo = y - rad - 1;
    if (yo >= 0) {
      const o = (yo % RB) * w;
      for (let x = 0; x < w; x++) { ca[x] -= hxx[o + x]; cb[x] -= hyy[o + x]; cc[x] -= hxy[o + x]; }
    }
    if (y >= 0) {
      for (let x = 0; x < w; x++) {
        // min eigenvalue
        const a = ca[x], b = cb[x], c = cc[x];
        const tr = a + b, det = a * b - c * c;
        const disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
        const v = tr / 2 - disc;
        R[y * w + x] = v;
        if (v > maxR) maxR = v;
      }
    }
  }
  const thr = maxR * minRel;
  const out = [];
  const cw = Math.ceil(w / cell), ch = Math.ceil(h / cell);
  for (let cy = 0; cy < ch; cy++) for (let cx = 0; cx < cw; cx++) {
    const cand = [];
    const x0 = Math.max(border, cx * cell), x1 = Math.min(w - border, (cx + 1) * cell);
    const y0 = Math.max(border, cy * cell), y1 = Math.min(h - border, (cy + 1) * cell);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const i = y * w + x, v = R[i];
      if (v < thr) continue;
      // 3×3 non-maximum suppression
      if (v < R[i - 1] || v < R[i + 1] || v < R[i - w] || v < R[i + w] || v < R[i - w - 1] || v < R[i - w + 1] || v < R[i + w - 1] || v < R[i + w + 1]) continue;
      cand.push([x, y, v]);
    }
    cand.sort((a, b) => b[2] - a[2]);
    // keep spread within a cell
    const kept = [];
    for (const c of cand) {
      if (kept.length >= perCell) break;
      if (kept.every((k) => Math.abs(k[0] - c[0]) + Math.abs(k[1] - c[1]) > cell / 3)) kept.push(c);
    }
    out.push(...kept);
  }
  out.sort((a, b) => b[2] - a[2]);
  const n = Math.min(out.length, max);
  const res = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { res[i * 3] = out[i][0]; res[i * 3 + 1] = out[i][1]; res[i * 3 + 2] = out[i][2]; }
  return res;
}

/**
 * Build a zero-mean unit-norm template of size (2h+1)² from img around (x, y), sampled through
 * a 2×2 linear map A (template offset (a,b) -> image offset A·(a,b)). Returns {t, mean, std} or null.
 */
export function makeTemplate(img, w, h, x, y, half, A, out) {
  const n = 2 * half + 1;
  const t = out || new Float32Array(n * n);
  let s = 0, s2 = 0, k = 0;
  for (let b = -half; b <= half; b++) for (let a = -half; a <= half; a++) {
    const px = x + A[0] * a + A[1] * b, py = y + A[2] * a + A[3] * b;
    if (px < 0 || py < 0 || px > w - 1 || py > h - 1) return null;
    const v = sampleBilinear(img, w, h, px, py);
    t[k++] = v; s += v; s2 += v * v;
  }
  const N = n * n, mean = s / N;
  const varr = s2 / N - mean * mean;
  if (varr < 4) return null; // texture too weak
  const inv = 1 / Math.sqrt(varr * N);
  for (let i = 0; i < N; i++) t[i] = (t[i] - mean) * inv;
  return { t, mean, std: Math.sqrt(varr) };
}

/**
 * Exhaustive NCC search of template t (size n=2h+1) in img around integer centre (cx, cy) ± r.
 * Returns { x, y, score, second } with subpixel x,y, or null.
 */
export function nccSearch(img, w, h, t, half, cx, cy, r, scores) {
  const n = 2 * half + 1, N = n * n;
  const S = 2 * r + 1;
  const sc = scores || new Float32Array(S * S);
  cx = Math.round(cx); cy = Math.round(cy);
  if (cx - r - half < 0 || cy - r - half < 0 || cx + r + half > w - 1 || cy + r + half > h - 1) return null;
  let best = -2, bi = 0;
  for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
    const ox = cx + dx - half, oy = cy + dy - half;
    let s = 0, s2 = 0, st = 0, k = 0;
    for (let b = 0; b < n; b++) {
      let p = (oy + b) * w + ox;
      for (let a = 0; a < n; a++, p++, k++) { const v = img[p]; s += v; s2 += v * v; st += v * t[k]; }
    }
    const varr = s2 - s * s / N;
    const v = varr > 1e-6 ? st / Math.sqrt(varr) : 0;
    const idx = (dy + r) * S + (dx + r);
    sc[idx] = v;
    if (v > best) { best = v; bi = idx; }
  }
  const bx = bi % S, by = (bi / S) | 0;
  // second best outside the 3×3 around the peak
  let second = -2;
  for (let i = 0; i < S * S; i++) {
    const x = i % S, y = (i / S) | 0;
    if (Math.abs(x - bx) <= 1 && Math.abs(y - by) <= 1) continue;
    if (sc[i] > second) second = sc[i];
  }
  let sx = 0, sy = 0;
  if (bx > 0 && bx < S - 1) { const l = sc[bi - 1], c = sc[bi], rr = sc[bi + 1], d = l - 2 * c + rr; if (d < 0) sx = Math.max(-0.5, Math.min(0.5, 0.5 * (l - rr) / d)); }
  if (by > 0 && by < S - 1) { const l = sc[bi - S], c = sc[bi], rr = sc[bi + S], d = l - 2 * c + rr; if (d < 0) sy = Math.max(-0.5, Math.min(0.5, 0.5 * (l - rr) / d)); }
  const onEdge = bx === 0 || by === 0 || bx === S - 1 || by === S - 1;
  return { x: cx + bx - r + sx, y: cy + by - r + sy, score: best, second, onEdge };
}

/**
 * Sharpness that is mostly independent of scene content: the share of Laplacian energy removed
 * by a light blur (σ≈1). Sharp images lose much more. Input: grey Uint8 at full resolution crop.
 */
export function sharpnessScore(img, w, h) {
  const lap = (src, x, y) => 4 * src[y * w + x] - src[y * w + x - 1] - src[y * w + x + 1] - src[(y - 1) * w + x] - src[(y + 1) * w + x];
  const blur = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    blur[i] = (4 * img[i] + 2 * (img[i - 1] + img[i + 1] + img[i - w] + img[i + w]) + img[i - w - 1] + img[i - w + 1] + img[i + w - 1] + img[i + w + 1]) / 16;
  }
  let e0 = 0, e1 = 0;
  for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
    const a = lap(img, x, y), b = lap(blur, x, y);
    e0 += a * a; e1 += b * b;
  }
  if (e0 < 1e-6) return { score: 0, energy: 0 };
  return { score: 1 - e1 / e0, energy: e0 / ((w - 4) * (h - 4)) };
}

/** Luminance statistics from RGBA. */
export function exposureStats(rgba, w, h, step = 4) {
  let n = 0, sum = 0, hi = 0, lo = 0;
  const hist = new Uint32Array(64);
  for (let y = 0; y < h; y += step) for (let x = 0; x < w; x += step) {
    const j = (y * w + x) * 4;
    const v = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
    sum += v; n++; hist[v >> 2]++;
    if (rgba[j] >= 250 || rgba[j + 1] >= 250 || rgba[j + 2] >= 250) hi++;
    if (v <= 6) lo++;
  }
  return { mean: sum / n, clipHigh: hi / n, clipLow: lo / n, hist: Array.from(hist) };
}

let bandScores = new Float32Array(65536), bandStamp = new Int32Array(65536), bandGen = 1;
const cpuPlan = { pos: new Int32Array(4096), n: 0 };
let cpuScores = new Float64Array(2048);

/** NCC of template t (2·half+1 square, zero mean, unit norm) centred at integer (X, Y) of img. */
export function nccAt(img, w, t, half, X, Y) {
  const n = 2 * half + 1, N = n * n;
  let s = 0, s2 = 0, stt = 0, kk = 0;
  for (let b = -half; b <= half; b++) {
    let p = (Y + b) * w + X - half;
    for (let a = 0; a < n; a++, p++, kk++) { const v = img[p]; s += v; s2 += v * v; stt += v * t[kk]; }
  }
  const varr = s2 - s * s / N;
  return varr > 1e-6 ? stt / Math.sqrt(varr) : 0;
}

/**
 * NCC search over integer positions near the line q + t·e (t ∈ [tmin, tmax]), within rp pixels
 * across it. Only band positions are evaluated. Returns { x, y, score, second, onEdge } or null.
 * In three steps, so that the scoring can run elsewhere (the GPU, see gpumatch.js): bandPlan lists
 * the positions, each is scored (nccAt), bandFinish picks the peak.
 */
export function nccSearchBand(img, w, h, t, half, qx, qy, ex, ey, tmin, tmax, rp, _unused, excl = 3) {
  cpuPlan.n = 0;
  const B = bandPlan(w, h, half, qx, qy, ex, ey, tmin, tmax, rp, cpuPlan);
  if (!B) return null;
  if (cpuScores.length < B.n) cpuScores = new Float64Array(B.n * 2);
  const pos = cpuPlan.pos;
  for (let i = 0; i < B.n; i++) cpuScores[i] = nccAt(img, w, t, half, pos[2 * i], pos[2 * i + 1]);
  return bandFinish(B, pos, cpuScores, img, t, excl);
}

/**
 * The positions a band search scores, in the order it visits them, each once: appended to
 * out = { pos: Int32Array of X, Y pairs, n }. Returns the band (with start and n, its share of
 * out), or null when there is no room for it in the image.
 */
export function bandPlan(w, h, half, qx, qy, ex, ey, tmin, tmax, rp, out) {
  const nx = -ey, ny = ex;
  const lo = half + 1, hiX = w - half - 2, hiY = h - half - 2;
  const ext = Math.ceil(Math.max(Math.abs(tmin), Math.abs(tmax)) + rp) + 2;
  const x0 = Math.max(lo - 1, Math.floor(qx) - ext), x1 = Math.min(hiX + 1, Math.ceil(qx) + ext);
  const y0 = Math.max(lo - 1, Math.floor(qy) - ext), y1 = Math.min(hiY + 1, Math.ceil(qy) + ext);
  if (x1 - x0 < 2 || y1 - y0 < 2) return null;
  const BW = x1 - x0 + 1, BH = y1 - y0 + 1;
  if (BW * BH > bandScores.length) { const sz = Math.min(1 << 24, BW * BH * 2); bandScores = new Float32Array(sz); bandStamp = new Int32Array(sz); }
  const gen = ++bandGen, st = bandStamp, start = out.n;
  for (let ta = Math.floor(tmin); ta <= Math.ceil(tmax); ta += 0.5) {
    for (let b = -rp; b <= rp + 1e-9; b += 0.5) {
      const X = Math.round(qx + ta * ex + b * nx), Y = Math.round(qy + ta * ey + b * ny);
      if (X < x0 || Y < y0 || X > x1 || Y > y1 || X < lo || Y < lo || X > hiX || Y > hiY) continue;
      const k = (Y - y0) * BW + (X - x0);
      if (st[k] === gen) continue;
      st[k] = gen;
      if (2 * out.n + 2 > out.pos.length) { const g = new Int32Array(out.pos.length * 2); g.set(out.pos); out.pos = g; }
      out.pos[2 * out.n] = X; out.pos[2 * out.n + 1] = Y; out.n++;
    }
  }
  if (out.n === start) return null;
  return { w, h, half, qx, qy, ex, ey, tmin, tmax, rp, x0, y0, x1, y1, BW, start, n: out.n - start };
}

/**
 * The peak of a planned band search, from the scores of its positions (scores[i] for pos pair i,
 * from B.start): best (the first visited of the highest), second (the highest other local maximum
 * outside ±excl), and the sub-pixel position from the four neighbours of the peak (scored here).
 */
export function bandFinish(B, pos, scores, img, t, excl = 3) {
  const { w, h, half, qx, qy, ex, ey, tmin, tmax, rp, x0, y0, x1, y1, BW, start, n } = B;
  const nx = -ey, ny = ex;
  const lo = half + 1, hiX = w - half - 2, hiY = h - half - 2;
  if ((y1 - y0 + 1) * BW > bandScores.length) { const sz = Math.min(1 << 24, (y1 - y0 + 1) * BW * 2); bandScores = new Float32Array(sz); bandStamp = new Int32Array(sz); }
  const gen = ++bandGen;
  const sc = bandScores, st = bandStamp;
  const valid = (X, Y) => X >= lo && Y >= lo && X <= hiX && Y <= hiY;
  const score = (X, Y) => {
    const k = (Y - y0) * BW + (X - x0);
    if (st[k] === gen) return sc[k];
    const v = nccAt(img, w, t, half, X, Y);
    sc[k] = v; st[k] = gen;
    return v;
  };
  const inBand = (X, Y) => {
    const dx = X - qx, dy = Y - qy;
    const a = dx * ex + dy * ey, b = dx * nx + dy * ny;
    return a >= tmin - 0.5 && a <= tmax + 0.5 && Math.abs(b) <= rp + 0.5 && valid(X, Y);
  };
  let best = -2, bx = 0, by = 0;
  for (let i = 0; i < n; i++) {
    const X = pos[2 * (start + i)], Y = pos[2 * (start + i) + 1], v = scores[start + i];
    const k = (Y - y0) * BW + (X - x0);
    sc[k] = v; st[k] = gen;
    if (v > best) { best = v; bx = X; by = Y; }
  }
  let second = -2;
  for (let i = 0; i < n; i++) {
    const X = pos[2 * (start + i)], Y = pos[2 * (start + i) + 1];
    if (Math.abs(X - bx) <= excl && Math.abs(Y - by) <= excl) continue;
    const v = sc[(Y - y0) * BW + (X - x0)];
    if (v <= second) continue;
    let isMax = true;
    for (let dy = -1; dy <= 1 && isMax; dy++) for (let dx = -1; dx <= 1; dx++) {
      if (!dx && !dy) continue;
      const XX = X + dx, YY = Y + dy;
      if (XX < x0 || YY < y0 || XX > x1 || YY > y1) continue;
      const kk = (YY - y0) * BW + (XX - x0);
      if (st[kk] === gen && sc[kk] > v) { isMax = false; break; }
    }
    if (isMax) second = v;
  }
  const c = best;
  if (!valid(bx - 1, by) || !valid(bx + 1, by) || !valid(bx, by - 1) || !valid(bx, by + 1)) return { x: bx, y: by, score: c, second, onEdge: true };
  const l = score(bx - 1, by), r = score(bx + 1, by), u = score(bx, by - 1), d = score(bx, by + 1);
  const onEdge = !inBand(bx - 1, by) || !inBand(bx + 1, by) || !inBand(bx, by - 1) || !inBand(bx, by + 1);
  if (l > c || r > c || u > c || d > c) return { x: bx, y: by, score: c, second, onEdge: true };
  const ddx = l - 2 * c + r, ddy = u - 2 * c + d;
  const sx = ddx < 0 ? Math.max(-0.5, Math.min(0.5, 0.5 * (l - r) / ddx)) : 0;
  const sy = ddy < 0 ? Math.max(-0.5, Math.min(0.5, 0.5 * (u - d) / ddy)) : 0;
  return { x: bx + sx, y: by + sy, score: c, second, onEdge };
}
