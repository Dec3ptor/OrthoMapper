// Radix-2 complex FFT (in place) and 2D helpers for phase correlation.

const twiddles = new Map();
function getTw(n) {
  let t = twiddles.get(n);
  if (!t) {
    t = { cos: new Float64Array(n / 2), sin: new Float64Array(n / 2), rev: new Uint32Array(n) };
    for (let i = 0; i < n / 2; i++) { t.cos[i] = Math.cos(2 * Math.PI * i / n); t.sin[i] = Math.sin(2 * Math.PI * i / n); }
    const bits = Math.log2(n);
    for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); t.rev[i] = r; }
    twiddles.set(n, t);
  }
  return t;
}

/** In-place FFT of length n (power of two). inverse=true computes the unscaled inverse. */
export function fft(re, im, n, inverse = false, off = 0, stride = 1) {
  const t = getTw(n);
  for (let i = 0; i < n; i++) {
    const j = t.rev[i];
    if (j > i) {
      const a = off + i * stride, b = off + j * stride;
      let x = re[a]; re[a] = re[b]; re[b] = x;
      x = im[a]; im[a] = im[b]; im[b] = x;
    }
  }
  const sgn = inverse ? 1 : -1;
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1, step = n / size;
    for (let s = 0; s < n; s += size) {
      for (let k = 0; k < half; k++) {
        const c = t.cos[k * step], sn = sgn * t.sin[k * step];
        const a = off + (s + k) * stride, b = off + (s + k + half) * stride;
        const xr = re[b] * c - im[b] * sn, xi = re[b] * sn + im[b] * c;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
      }
    }
  }
}

export function fft2(re, im, n, inverse = false) {
  for (let y = 0; y < n; y++) fft(re, im, n, inverse, y * n, 1);
  for (let x = 0; x < n; x++) fft(re, im, n, inverse, x, n);
}

/**
 * Phase correlation of two n×n real images (already windowed).
 * Returns { dx, dy, peak, ratio } where b(x) ≈ a(x - d), i.e. content of a appears shifted by d in b.
 */
export function phaseCorrelate(a, b, n) {
  const N = n * n;
  const ar = new Float64Array(a), ai = new Float64Array(N), br = new Float64Array(b), bi = new Float64Array(N);
  fft2(ar, ai, n); fft2(br, bi, n);
  // cross power spectrum: B * conj(A)
  for (let i = 0; i < N; i++) {
    const r = br[i] * ar[i] + bi[i] * ai[i];
    const m = bi[i] * ar[i] - br[i] * ai[i];
    const mag = Math.hypot(r, m) + 1e-12;
    ar[i] = r / mag; ai[i] = m / mag;
  }
  fft2(ar, ai, n, true);
  let best = -Infinity, bx = 0, by = 0;
  for (let i = 0; i < N; i++) { if (ar[i] > best) { best = ar[i]; bx = i % n; by = (i / n) | 0; } }
  // second peak away from the first
  let second = -Infinity;
  const excl = Math.max(2, n >> 5);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    let ddx = Math.abs(x - bx), ddy = Math.abs(y - by);
    ddx = Math.min(ddx, n - ddx); ddy = Math.min(ddy, n - ddy);
    if (ddx <= excl && ddy <= excl) continue;
    if (ar[y * n + x] > second) second = ar[y * n + x];
  }
  const at = (x, y) => ar[((y + n) % n) * n + ((x + n) % n)];
  // subpixel via parabola
  const sx = (() => { const l = at(bx - 1, by), c = at(bx, by), r = at(bx + 1, by); const d = l - 2 * c + r; return d < 0 ? 0.5 * (l - r) / d : 0; })();
  const sy = (() => { const l = at(bx, by - 1), c = at(bx, by), r = at(bx, by + 1); const d = l - 2 * c + r; return d < 0 ? 0.5 * (l - r) / d : 0; })();
  let dx = bx + sx, dy = by + sy;
  if (dx > n / 2) dx -= n; if (dy > n / 2) dy -= n;
  return { dx, dy, peak: best / N, ratio: best / Math.max(1e-9, second) };
}
