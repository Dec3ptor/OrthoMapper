// The take-off spot's height, measured with the drone itself. The drone's barometer gives each
// photo's height above where it took off (RelativeAltitude); where the camera was in the map's own
// frame comes from matching the photo to the map: the map is drawn as the camera would have seen
// it from where the photo's GPS and gimbal angles say it was, the photo's corners are found in that
// drawing (each with its 3D point on the map), and the camera's position and turn are solved from
// those, three times from coarse to fine. The take-off's height in the map's frame is then the
// camera's height minus its RelativeAltitude: one number per photo, and photos from different
// heights and angles check each other.
import { rotationFromYPR, projectJac, newJacOut, pixelToSurface, scaleIntrinsics } from '../camera.js';
import { expSO3, mat3Mul, choleskySolve } from '../linalg.js';
import { downsample2, detectCorners, makeTemplate, nccSearch } from '../imgproc.js';

/**
 * The map drawn from a camera: grey (Float32Array, NaN where the map has nothing) and each pixel's
 * point on the map (X, 3 per pixel). ground: { height(E, N) → z | NaN, grey(E, N) → 0–255 | null, z0 }.
 */
export function renderView(K, R, C, w, h, ground) {
  const G = new Float32Array(w * h).fill(NaN), X = new Float32Array(3 * w * h).fill(NaN);
  const hf = (E, N) => { const z = ground.height(E, N); return z == null ? NaN : z; };
  for (let v = 0; v < h; v++) for (let u = 0; u < w; u++) {
    const p = pixelToSurface(K, R, C, u, v, hf, ground.z0 ?? 0);
    if (!p || !Number.isFinite(p[2])) continue;
    const g = ground.grey(p[0], p[1]);
    if (g == null) continue;
    const k = v * w + u;
    G[k] = g; X[3 * k] = p[0]; X[3 * k + 1] = p[1]; X[3 * k + 2] = p[2];
  }
  return { G, X };
}

/** Halve a grey image with NaN holes (a hole stays where most of its 2×2 is one). */
function half(G, w, h) {
  const W = Math.max(1, w >> 1), H = Math.max(1, h >> 1), o = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let s = 0, n = 0;
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) { const v = G[(2 * y + dy) * w + 2 * x + dx]; if (Number.isFinite(v)) { s += v; n++; } }
    o[y * W + x] = n >= 3 ? s / n : NaN;
  }
  return { data: o, w: W, h: H };
}

/**
 * The shift (dx, dy) that best lines picture b (NaN = nothing) up with a: a(x, y) ≈ b(x + dx, y + dy),
 * by normalised correlation over where both have something, within ±r pixels (every other step,
 * then the best's neighbours).
 */
export function wholeShift(a, b, w, h, r) {
  const ncc = (dx, dy) => {
    let n = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    for (let y = Math.max(0, -dy); y < Math.min(h, h - dy); y += 2) for (let x = Math.max(0, -dx); x < Math.min(w, w - dx); x += 2) {
      const q = b[(y + dy) * w + x + dx];
      if (!Number.isFinite(q)) continue;
      const p = a[y * w + x];
      n++; sa += p; sb += q; saa += p * p; sbb += q * q; sab += p * q;
    }
    if (n < (w * h) / 4 / 5) return -2; // under a fifth overlapping
    const va = saa - (sa * sa) / n, vb = sbb - (sb * sb) / n;
    return va > 0 && vb > 0 ? (sab - (sa * sb) / n) / Math.sqrt(va * vb) : -2;
  };
  let best = -3, bx = 0, by = 0;
  for (let dy = -r; dy <= r; dy += 2) for (let dx = -r; dx <= r; dx += 2) { const c = ncc(dx, dy); if (c > best) { best = c; bx = dx; by = dy; } }
  const cx = bx, cy = by;
  for (let dy = cy - 1; dy <= cy + 1; dy++) for (let dx = cx - 1; dx <= cx + 1; dx++) { const c = ncc(dx, dy); if (c > best) { best = c; bx = dx; by = dy; } }
  return [bx, by, best];
}

/**
 * Where a photo was taken, in the map's frame. img: grey (Float32Array or Uint8Array) w × h; K its
 * intrinsics at that size; C0, R0 the first guess (GPS, gimbal); ground as for renderView.
 * Returns { C, R, n (matches used), rms (pixels at w), sigma ([E, N, z] metres, 1σ), moved ([E, N, z]
 * from the guess), turned (degrees) } or { fail: why }.
 */
export function locatePhoto(img, w, h, K, C0, R0, ground, { levels = 3, radius = [24, 8, 4], half: hw = 7, log = () => {} } = {}) {
  // the photo's pyramid
  const P = [{ data: Float32Array.from(img), w, h }];
  for (let l = 1; l < levels; l++) { const d = downsample2(P[l - 1].data, P[l - 1].w, P[l - 1].h); P.push(d); }
  let C = C0.slice(), R = R0.slice();
  let last = null;
  const J = newJacOut();
  for (let l = levels - 1; l >= 0; l--) {
    const s = 2 ** l, L = P[l], Kl = scaleIntrinsics(K, 1 / s);
    // the map from the current guess, at this level's size (drawn at it, then halved once for smoothness)
    const big = l > 0 ? scaleIntrinsics(K, 2 / s) : K, bw = l > 0 ? L.w * 2 : L.w, bh = l > 0 ? L.h * 2 : L.h;
    const V = renderView(big, R, C, bw, bh, ground);
    let Q = { data: V.G, w: bw, h: bh }, XS = V.X, xs = bw;
    if (l > 0) Q = half(V.G, bw, bh);
    let have = 0;
    for (const v of Q.data) if (Number.isFinite(v)) have++;
    if (have < Q.data.length * 0.05) return { fail: 'the photo does not look at the mapped area (from where its GPS and gimbal say it was taken)' };
    // fill the holes with mid grey so searches near them still work (matches on them are dropped)
    const Qf = Float32Array.from(Q.data, (v) => (Number.isFinite(v) ? v : 128));
    const corners = detectCorners(L.data, L.w, L.h, { cell: Math.max(12, Math.round(48 / s)), perCell: 2, border: hw + 2 });
    const obs = [], t = new Float32Array((2 * hw + 1) ** 2), sc = new Float32Array((2 * radius[levels - 1 - l] + 1) ** 2);
    const r = radius[levels - 1 - l];
    // at the coarsest level, first the shift of the whole picture (the GPS can be metres off)
    const [sx, sy] = l === levels - 1 ? wholeShift(L.data, Q.data, L.w, L.h, Math.ceil(0.2 * L.w)) : [0, 0];
    for (let k = 0; k < corners.length; k += 3) {
      const x = corners[k], y = corners[k + 1];
      const T = makeTemplate(L.data, L.w, L.h, x, y, hw, [1, 0, 0, 1], t);
      if (!T) continue;
      const m = nccSearch(Qf, Q.w, Q.h, t, hw, x + sx, y + sy, r, sc);
      if (!m || m.onEdge || m.score < 0.6 || m.score - m.second < 0.05) continue;
      // its point on the map: the drawing's pixel (at the drawn size)
      const f = l > 0 ? 2 : 1, qx = Math.round((m.x + 0.5) * f - 0.5), qy = Math.round((m.y + 0.5) * f - 0.5);
      if (qx < 0 || qy < 0 || qx >= bw || qy >= bh) continue;
      const q = qy * xs + qx;
      if (!Number.isFinite(XS[3 * q])) continue;
      // (a hole in the drawing near it: the match may be on the filler)
      if (!Number.isFinite(Q.data[Math.round(m.y) * Q.w + Math.round(m.x)])) continue;
      obs.push({ u: (x + 0.5) * s - 0.5, v: (y + 0.5) * s - 0.5, X: [XS[3 * q], XS[3 * q + 1], XS[3 * q + 2]] });
    }
    log(`level ${l}: ${corners.length / 3} corners, ${obs.length} matched`);
    // (too little at a finer level, where the map is blurrier than the photo: keep the coarser answer)
    if (obs.length < 12 && last) break;
    if (obs.length < 12) return { fail: `too few of the photo's details were found on the map (${obs.length})` };
    const sol = resect(K, R, C, obs, { C0, R0, thresh: 2.5 * s, J });
    if ((!sol || sol.n < 12) && last) break;
    if (!sol) return { fail: 'its position could not be worked out' };
    ({ C, R } = sol);
    last = { ...sol, level: l };
  }
  const dr = mat3Mul(R, [R0[0], R0[3], R0[6], R0[1], R0[4], R0[7], R0[2], R0[5], R0[8]]);
  const turned = (Math.acos(Math.max(-1, Math.min(1, (dr[0] + dr[4] + dr[8] - 1) / 2))) * 180) / Math.PI;
  return { C, R, n: last.n, rms: last.rms, sigma: last.sigma, level: last.level, moved: [C[0] - C0[0], C[1] - C0[1], C[2] - C0[2]], turned };
}

/**
 * The camera from points on the map and where they are in the photo: Gauss–Newton over its turn and
 * position, robust (Tukey past `thresh` pixels), with a weak pull towards the GPS position (8 m) and
 * the gimbal's angles (10°) and none on the height.
 */
export function resect(K, R, C, obs, { C0 = C, R0 = R, thresh = 3, J = newJacOut(), iters = 20 } = {}) {
  R = R.slice(); C = C.slice();
  let rms = Infinity, n = 0, Hm = null;
  const res = () => obs.map((o) => (projectJac(K, R, C, o.X, J) ? [J.u - o.u, J.v - o.v] : null));
  for (let it = 0; it < iters; it++) {
    const H = new Float64Array(36), g = new Float64Array(6);
    let s2 = 0, used = 0;
    // the scale for the weights: the residuals' median, at least the threshold
    const rr = res().map((e) => (e ? Math.hypot(e[0], e[1]) : Infinity)).filter(Number.isFinite).sort((a, b) => a - b);
    const c = Math.max(thresh, 3 * (rr[rr.length >> 1] || thresh)) * (it < 5 ? 2 : 1);
    for (const o of obs) {
      if (!projectJac(K, R, C, o.X, J)) continue;
      const ex = J.u - o.u, ey = J.v - o.v, e = Math.hypot(ex, ey);
      const u = e / c, wt = u < 1 ? (1 - u * u) ** 2 : 0;
      if (!wt) continue;
      used++; s2 += e * e;
      const row = (jw, jc) => [jw[0], jw[1], jw[2], jc[0], jc[1], jc[2]];
      const a = row([J.Jw[0], J.Jw[1], J.Jw[2]], [J.JC[0], J.JC[1], J.JC[2]]), b = row([J.Jw[3], J.Jw[4], J.Jw[5]], [J.JC[3], J.JC[4], J.JC[5]]);
      for (let p = 0; p < 6; p++) { g[p] += wt * (a[p] * ex + b[p] * ey); for (let q = 0; q < 6; q++) H[p * 6 + q] += wt * (a[p] * a[q] + b[p] * b[q]); }
    }
    if (used < 8) return null;
    // the pulls: 8 m from the GPS position, or 10° from the gimbal's angles, cost as much as one
    // point a pixel off (enough to hold what the points leave loose, and no more)
    const wC = 1 / 64, wR = 1 / (10 * Math.PI / 180) ** 2;
    for (let p = 3; p < 5; p++) { H[p * 6 + p] += wC; g[p] += wC * (C[p - 3] - C0[p - 3]); }
    const dR = mat3Mul(R, [R0[0], R0[3], R0[6], R0[1], R0[4], R0[7], R0[2], R0[5], R0[8]]);
    const wv = [(dR[7] - dR[5]) / 2, (dR[2] - dR[6]) / 2, (dR[3] - dR[1]) / 2];
    for (let p = 0; p < 3; p++) { H[p * 6 + p] += wR; g[p] += wR * wv[p]; }
    for (let p = 0; p < 6; p++) H[p * 6 + p] *= 1 + 1e-6;
    const d = choleskySolve(H, g.map((x) => -x), 6);
    if (!d || !d.every(Number.isFinite)) return null;
    R = mat3Mul(expSO3([d[0], d[1], d[2]]), R);
    C = [C[0] + d[3], C[1] + d[4], C[2] + d[5]];
    rms = Math.sqrt(s2 / used); n = used; Hm = H;
    if (Math.hypot(d[3], d[4], d[5]) < 1e-4 && Math.hypot(d[0], d[1], d[2]) < 1e-7) break;
  }
  // 1σ of the position: from the normal matrix, scaled by the residuals
  let sigma = [NaN, NaN, NaN];
  if (Hm) {
    const inv = (k) => { const e = new Float64Array(6); e[k] = 1; return choleskySolve(Hm, e, 6)?.[k]; };
    const v = Math.max(0.25, rms * rms);
    sigma = [3, 4, 5].map((k) => Math.sqrt(Math.max(0, (inv(k) || 0) * v)));
  }
  return { R, C, rms, n, sigma };
}

/** Several photos' take-off heights into one: { z, spread, n, used: those kept }. */
export function combineTakeoff(list) {
  const ok = list.filter((x) => x && Number.isFinite(x.z));
  if (!ok.length) return null;
  const zs = ok.map((x) => x.z).sort((a, b) => a - b), med = zs[zs.length >> 1];
  // drop a photo more than 1.5 m from the others' middle (a bad match), when there are three or more
  const kept = ok.length >= 3 ? ok.filter((x) => Math.abs(x.z - med) <= 1.5) : ok;
  const wsum = kept.reduce((s, x) => s + 1 / Math.max(0.05, x.sz || 0.3) ** 2, 0);
  const z = kept.reduce((s, x) => s + x.z / Math.max(0.05, x.sz || 0.3) ** 2, 0) / wsum;
  const spread = kept.length > 1 ? Math.max(...kept.map((x) => x.z)) - Math.min(...kept.map((x) => x.z)) : null;
  return { z, spread, n: kept.length, used: kept };
}

/**
 * The shots of a calibration flight from take-off spot T over the mapped point P (both [E, N] in a
 * frame with north up): straight down from 40 and 25 m over P, then from 30 m, 20 m back towards
 * the take-off, looking at P. Each { e, n, height, heading, pitch }. Heights are above take-off.
 */
export function calibShots(T, P, { high = 40, low = 25 } = {}) {
  const dx = T[0] - P[0], dy = T[1] - P[1], d = Math.hypot(dx, dy);
  const ux = d > 1 ? dx / d : 0, uy = d > 1 ? dy / d : -1;
  const back = [P[0] + 20 * ux, P[1] + 20 * uy], mid = (high + low) / 2;
  const toP = (Math.atan2(P[0] - back[0], P[1] - back[1]) * 180) / Math.PI;
  return [
    { e: P[0], n: P[1], height: high, heading: 0, pitch: -90 },
    { e: P[0], n: P[1], height: low, heading: 90, pitch: -90 },
    { e: back[0], n: back[1], height: mid, heading: Math.round(toP * 10) / 10, pitch: -Math.round((Math.atan2(mid, 20) * 180) / Math.PI) },
  ];
}

/** A photo for the check: its metadata and its grey pixels at most `side` px wide. */
async function readPhoto(file, side) {
  const { readMeta, normalizeMeta } = await import('../exif.js');
  const meta = normalizeMeta(await readMeta(file));
  const bmp = await createImageBitmap(file);
  const f = Math.min(1, side / Math.max(bmp.width, bmp.height)), w = Math.round(bmp.width * f), h = Math.round(bmp.height * f);
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const g = cv.getContext('2d', { willReadFrequently: true });
  g.drawImage(bmp, 0, 0, w, h);
  const d = g.getImageData(0, 0, w, h).data, img = new Float32Array(w * h);
  for (let k = 0; k < img.length; k++) img[k] = 0.299 * d[4 * k] + 0.587 * d[4 * k + 1] + 0.114 * d[4 * k + 2];
  cv.width = cv.height = 0;
  const full = [bmp.width, bmp.height];
  bmp.close?.();
  return { meta: { ...meta, width: meta.width || full[0], height: meta.height || full[1] }, img, w, h, full };
}

/** The project's map as the check sees it: heights and the ortho's grey, by east/north in its frame. */
async function mapGround(project, maxSide) {
  const { projectSite } = await import('./site.js');
  const { heightFn } = await import('../surface.js');
  const { projectDSM } = await import('../meshdsm.js');
  const { dsmOf } = await import('../exports.js');
  const { LocalFrame } = await import('../geo.js');
  const site = await projectSite(project, { maxSide });
  if (!site?.image) throw new Error('this project has no map yet');
  const S = projectDSM(project) || dsmOf(project.recon);
  if (!S || S.plane) throw new Error('the map has no heights (a Draft build): build it at Standard or above');
  const hf = heightFn(S), inS = (x, y) => x >= S.x0 && y >= S.y0 && x <= S.x0 + (S.w - 1) * S.cell && y <= S.y0 + (S.h - 1) * S.cell;
  const fr = project.ds.frame, F = new LocalFrame(fr.lat0, fr.lon0, fr.h0 || 0);
  // the ortho's pixels: an affine map from east/north (exact enough over a site)
  const cv = site.image.canvas, W = cv.width, H = cv.height;
  const px = (E, N) => { const g = F.toGeodetic(E, N, 0), uv = site.image.uv(g[0], g[1]); return [uv[0] * W - 0.5, uv[1] * H - 0.5]; };
  const o = px(0, 0), ex = px(100, 0), ny = px(0, 100);
  const a = [(ex[0] - o[0]) / 100, (ny[0] - o[0]) / 100, (ex[1] - o[1]) / 100, (ny[1] - o[1]) / 100];
  const d = cv.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, W, H).data;
  const grey = new Uint8Array(W * H), alpha = new Uint8Array(W * H);
  for (let k = 0; k < grey.length; k++) { grey[k] = (77 * d[4 * k] + 150 * d[4 * k + 1] + 29 * d[4 * k + 2]) >> 8; alpha[k] = d[4 * k + 3]; }
  return {
    F, site, S,
    height: (E, N) => (inS(E, N) ? hf(E, N) : NaN),
    grey(E, N) {
      const x = o[0] + a[0] * E + a[1] * N, y = o[1] + a[2] * E + a[3] * N;
      if (!(x >= 0 && y >= 0 && x < W - 1 && y < H - 1)) return null;
      const i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j, k = j * W + i;
      if (alpha[k] < 128 || alpha[k + 1] < 128 || alpha[k + W] < 128 || alpha[k + W + 1] < 128) return null;
      return (grey[k] * (1 - u) + grey[k + 1] * u) * (1 - v) + (grey[k + W] * (1 - u) + grey[k + W + 1] * u) * v;
    },
  };
}

/**
 * Take-off heights from calibration photos (Files) against a project's map. zGuess: the take-off's
 * height in the map's frame to start from (0: level with the photo flight's). Returns { photos: [{ name,
 * z, sz, relAlt, moved, n, rms, fail }], best: combineTakeoff(...) | null, frameKey, agree: { sd, n }
 * (how far the map's own photos' heights stray from their barometer's) | null }.
 */
export async function takeoffFromPhotos(files, project, { zGuess = 0, side = 1024, onStatus = () => {} } = {}) {
  const { intrinsicsFromMeta, cameraKey } = await import('../cameras.js');
  onStatus('Reading the map…');
  const lowMem = project.mobile || project.lowMem;
  const G = await mapGround(project, lowMem ? 2048 : 4096);
  const fr = project.ds.frame, frameKey = `${fr.lat0.toFixed(7)},${fr.lon0.toFixed(7)}`;
  const out = [];
  let k = 0;
  for (const file of files) {
    k++;
    onStatus(`Photo ${k} of ${files.length}: matching it to the map…`);
    await new Promise((res) => setTimeout(res, 30));
    const row = { name: file.name };
    out.push(row);
    try {
      const P = await readPhoto(file, side), m = P.meta;
      if (m.lat == null || m.relAlt == null) { row.fail = 'it has no GPS position or height above take-off (RelativeAltitude): use a photo straight from the drone'; continue; }
      if (m.gimbalPitch == null) { row.fail = 'it has no gimbal angles'; continue; }
      row.relAlt = m.relAlt;
      // the lens: this project's own calibration for the camera when it is the same, else the photo's
      const cam = project.ds.cameras?.[cameraKey(m)];
      const Kfull = cam?.K && cam.K.w === m.width ? cam.K : intrinsicsFromMeta(m)?.K;
      if (!Kfull) { row.fail = 'its size is unknown'; continue; }
      const K = scaleIntrinsics(Kfull, P.w / Kfull.w);
      const e = G.F.toENU(m.lat, m.lon, fr.h0 || 0);
      const zg = G.height(e[0], e[1]);
      const C0 = [e[0], e[1], zGuess + m.relAlt], R0 = rotationFromYPR(m.gimbalYaw ?? m.flightYaw ?? 0, m.gimbalPitch, m.gimbalRoll || 0);
      const r = locatePhoto(P.img, P.w, P.h, K, C0, R0, { height: G.height, grey: G.grey, z0: Number.isFinite(zg) ? zg : zGuess });
      if (r.fail) { row.fail = r.fail; continue; }
      if (Math.hypot(r.moved[0], r.moved[1]) > 40) { row.fail = `it matched ${Math.round(Math.hypot(r.moved[0], r.moved[1]))} m from its GPS position: not believable`; continue; }
      if (r.rms > 3) { row.fail = `the match is loose (${r.rms.toFixed(1)} px)`; continue; }
      Object.assign(row, { z: r.C[2] - m.relAlt, sz: r.sigma[2], C: r.C, moved: r.moved, n: r.n, rms: r.rms, turned: r.turned, time: m.time, lat: m.lat, lon: m.lon });
    } catch (err) { row.fail = err.message; }
  }
  // how well the map's own photos agree with their barometer heights: the check cannot do better
  const own = (project.ds.images || []).filter((im) => im.aligned !== false && im.C && im.meta?.relAlt != null).map((im) => im.C[2] - im.meta.relAlt);
  let agree = null;
  if (own.length >= 3) {
    const m = own.reduce((a, b) => a + b, 0) / own.length;
    agree = { sd: Math.sqrt(own.reduce((a, b) => a + (b - m) ** 2, 0) / (own.length - 1)), n: own.length };
  }
  return { photos: out, best: combineTakeoff(out), frameKey, agree };
}
