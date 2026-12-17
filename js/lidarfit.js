// How a map's heights line up with lidar of the same ground. The map's heights are measured from the
// drone's take-off (so off by the take-off's height above sea level) and can lean a little (the
// drone's GPS heights drift); lidar is bare earth above sea level. Over blocks of the map, the
// lidar minus the map's height at its upper end (trees and roofs only make the map higher, so that
// end is the open ground), then a plane through those, robustly: lidar ≈ map + a + b·E + c·N.

const quant = (v, q) => { const s = Float64Array.from(v).sort(); return s.length ? s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))] : NaN; };

/**
 * mapAt(E, N) → the map's height or null; lidarAt(E, N) → lidar height or null; box [E0, N0, E1, N1];
 * inside(E, N) → whether the map has measured heights there. Returns null when too little overlaps,
 * else { a, b, c (lidar = map + a + bE + cN), n (blocks), spread (typical difference left, m), p90,
 * tilt (m per 100 m), towards (bearing, degrees, of the rise), blocks: [{ E, N, d, res }], tiltFitted }.
 */
export function lidarFit({ mapAt, lidarAt, box, inside = () => true, block = 0, per = 4 }) {
  const [E0, N0, E1, N1] = box, W = E1 - E0, Hh = N1 - N0;
  if (!(W > 0 && Hh > 0)) return null;
  block = block || Math.max(8, Math.sqrt((W * Hh) / 12000));
  const nx = Math.max(1, Math.round(W / block)), ny = Math.max(1, Math.round(Hh / block)), bw = W / nx, bh = Hh / ny;
  const blocks = [];
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const d = [];
    for (let v = 0; v < per; v++) for (let u = 0; u < per; u++) {
      const E = E0 + (i + (u + 0.5) / per) * bw, N = N0 + (j + (v + 0.5) / per) * bh;
      if (!inside(E, N)) continue;
      const m = mapAt(E, N);
      if (m == null || !Number.isFinite(m)) continue;
      const l = lidarAt(E, N);
      if (l == null || !Number.isFinite(l)) continue;
      d.push(l - m);
    }
    if (d.length >= Math.max(2, (per * per) / 2)) blocks.push({ E: E0 + (i + 0.5) * bw, N: N0 + (j + 0.5) * bh, d: quant(d, 0.8) });
  }
  if (blocks.length < 3) return null;
  // a plane only when the blocks spread over at least 60 m both ways; else an offset alone
  const sE = quant(blocks.map((q) => q.E), 0.9) - quant(blocks.map((q) => q.E), 0.1);
  const sN = quant(blocks.map((q) => q.N), 0.9) - quant(blocks.map((q) => q.N), 0.1);
  const tiltFitted = sE > 60 && sN > 60 && blocks.length >= 12;
  let a = quant(blocks.map((q) => q.d), 0.5), b = 0, c = 0;
  const cE = blocks.reduce((s, q) => s + q.E, 0) / blocks.length, cN = blocks.reduce((s, q) => s + q.N, 0) / blocks.length;
  for (let it = 0; it < 10; it++) {
    const r = blocks.map((q) => q.d - (a + b * q.E + c * q.N));
    const sig = Math.max(0.05, 1.4826 * quant(r.map(Math.abs), 0.5)), k = 4.685 * sig;
    // weighted least squares (Tukey), about the blocks' centre for good conditioning
    let S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], t = [0, 0, 0];
    blocks.forEach((q, i) => {
      const u = r[i] / k, w = Math.abs(u) < 1 ? (1 - u * u) ** 2 : 0;
      if (!w) return;
      const x = [1, q.E - cE, q.N - cN];
      for (let p = 0; p < 3; p++) { t[p] += w * x[p] * q.d; for (let s = 0; s < 3; s++) S[p][s] += w * x[p] * x[s]; }
    });
    if (!tiltFitted) { if (S[0][0] > 0) { a = t[0] / S[0][0]; } continue; }
    const sol = solve3(S, t);
    if (!sol) break;
    b = sol[1]; c = sol[2]; a = sol[0] - b * cE - c * cN;
  }
  const res = blocks.map((q) => q.d - (a + b * q.E + c * q.N));
  blocks.forEach((q, i) => { q.res = res[i]; });
  const absr = res.map(Math.abs);
  return {
    a, b, c, n: blocks.length, block, tiltFitted,
    spread: 1.4826 * quant(absr, 0.5), p90: quant(absr, 0.9),
    tilt: Math.hypot(b, c) * 100, towards: ((Math.atan2(b, c) * 180) / Math.PI + 360) % 360,
    blocks,
  };
}

function solve3(A, y) {
  const M = A.map((r, i) => [...r, y[i]]);
  for (let c = 0; c < 3; c++) {
    let p = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-12) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < 3; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k < 4; k++) M[r][k] -= f * M[c][k]; }
  }
  return [M[0][3] / M[0][0], M[1][3] / M[1][1], M[2][3] / M[2][2]];
}

const DIRS = ['north', 'north-east', 'east', 'south-east', 'south', 'south-west', 'west', 'north-west'];
/** A bearing in words. */
export const bearingWord = (deg) => DIRS[Math.round(deg / 45) % 8];
