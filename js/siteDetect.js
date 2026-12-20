// Finds the things on a site from its splats, seen from above: buildings (roofs), trees, pools and
// solar panels, each with an outline and a label (size, height, roof pitch, which way roof slopes face).
// Works on a grid of the top surface: the ground is estimated from the lowest open parts of the site,
// heights are above that ground, and each cell is sorted by its height, how smooth it is and its colour.
// Rough by nature: good for a first look, not a survey.

import { quatRot } from './splat.js';

const sig = (x) => 1 / (1 + Math.exp(-x));

/**
 * S: splats (16 floats each: x y z opacity-logit … r g b at 12..14), n: how many, visible(i): shown.
 * k: metres per model unit (1 for a metric model). compass: the model's x is east and y north.
 * Returns { cell, k, items: [{ id, type, name, label, lines, outline: [[x,y,z]…], top: [x,y,z], area, … }], totals }.
 */
export function detectSite({ S, n, visible = () => true }, { k = 1, compass = false, minOpacity = 0.15 } = {}) {
  // ---- the splats that make the surface, and the site's extent ----
  const keep = [];
  for (let i = 0; i < n; i++) {
    const o = i * 16;
    if (sig(S[o + 3]) < minOpacity || !visible(i) || !Number.isFinite(S[o] + S[o + 1] + S[o + 2])) continue;
    keep.push(i);
  }
  if (keep.length < 500) throw Error('Too few solid splats to look for anything.');
  const pct = (a, q) => a[Math.min(a.length - 1, Math.max(0, Math.floor(q * (a.length - 1))))];
  const sample = (j) => { const a = []; for (let t = 0; t < keep.length; t += Math.max(1, Math.floor(keep.length / 40000))) a.push(S[keep[t] * 16 + j]); return a.sort((x, y) => x - y); };
  const xs = sample(0), ys = sample(1);
  const x0 = pct(xs, 0.01), x1 = pct(xs, 0.99), y0 = pct(ys, 0.01), y1 = pct(ys, 0.99);
  const span = Math.max(x1 - x0, y1 - y0);
  if (!(span > 0)) throw Error('The model has no width.');
  const C = Math.max(0.25 / k, span / 420); // cell size (model units)
  const W = Math.ceil((x1 - x0) / C) + 1, H = Math.ceil((y1 - y0) / C) + 1, NC = W * H;
  const m = (v) => v * k; // model units → metres

  // ---- each cell's heights: the top surface (90th percentile) and the low surface (10th) ----
  const cellOf = new Int32Array(keep.length).fill(-1), count = new Int32Array(NC + 1);
  keep.forEach((i, t) => {
    const o = i * 16, a = Math.floor((S[o] - x0) / C), b = Math.floor((S[o + 1] - y0) / C);
    if (a < 0 || a >= W || b < 0 || b >= H) return;
    cellOf[t] = b * W + a; count[cellOf[t] + 1]++;
  });
  for (let c = 0; c < NC; c++) count[c + 1] += count[c];
  const zs = new Float32Array(count[NC]), fill = count.slice(0, NC);
  keep.forEach((i, t) => { if (cellOf[t] >= 0) zs[fill[cellOf[t]]++] = S[i * 16 + 2]; });
  const top = new Float32Array(NC).fill(NaN), low = new Float32Array(NC).fill(NaN);
  for (let c = 0; c < NC; c++) {
    const a = count[c], b = count[c + 1];
    if (b - a < 2) continue;
    const z = zs.subarray(a, b).sort();
    top[c] = z[Math.floor((b - a - 1) * 0.9)]; low[c] = z[Math.floor((b - a - 1) * 0.1)];
  }
  // colour of the top surface: splats within 30 cm of it
  const rgb = new Float32Array(NC * 3), wsum = new Float32Array(NC);
  keep.forEach((i, t) => {
    const c = cellOf[t], o = i * 16;
    if (c < 0 || !(S[o + 2] > top[c] - 0.3 / k)) return;
    rgb[3 * c] += S[o + 12]; rgb[3 * c + 1] += S[o + 13]; rgb[3 * c + 2] += S[o + 14]; wsum[c]++;
  });
  for (let c = 0; c < NC; c++) if (wsum[c]) for (let j = 0; j < 3; j++) rgb[3 * c + j] /= wsum[c];

  const ground = groundModel(top, W, H, C, k);
  const ndsm = new Float32Array(NC);
  for (let c = 0; c < NC; c++) ndsm[c] = m(top[c] - ground[c]);

  // ---- a plane through each 5 × 5 patch: slope, downhill direction and roughness ----
  const R = 2, slope = new Float32Array(NC).fill(NaN), aspect = new Float32Array(NC), rough = new Float32Array(NC).fill(NaN);
  let sxx = 0; for (let d = -R; d <= R; d++) sxx += d * d * C * C * (2 * R + 1);
  for (let b = R; b < H - R; b++) for (let a = R; a < W - R; a++) {
    let s = 0, sx = 0, sy = 0, ok = true;
    for (let v = -R; v <= R && ok; v++) for (let u = -R; u <= R; u++) {
      const z = top[(b + v) * W + a + u];
      if (Number.isNaN(z)) { ok = false; break; }
      s += z; sx += u * C * z; sy += v * C * z;
    }
    if (!ok) continue;
    const mean = s / ((2 * R + 1) ** 2), gx = sx / sxx, gy = sy / sxx;
    let e = 0;
    for (let v = -R; v <= R; v++) for (let u = -R; u <= R; u++) { const r = top[(b + v) * W + a + u] - (mean + gx * u * C + gy * v * C); e += r * r; }
    const c = b * W + a;
    rough[c] = m(Math.sqrt(e / ((2 * R + 1) ** 2)));
    slope[c] = Math.atan(Math.hypot(gx, gy)) * 180 / Math.PI;
    aspect[c] = (Math.atan2(-gx, -gy) * 180 / Math.PI + 360) % 360; // the way the surface faces (downhill), 0 = +y
  }

  // ---- what the splats themselves say: their shape and the way they face ----
  // Hard surfaces (roofs, paving, water) are made of flat splats lying along the surface, all facing
  // the same way; leaves are small splats facing every way, with the colour flickering between them.
  const nsum = new Float32Array(NC * 3), ncount = new Float32Array(NC), flat = new Float32Array(NC), lum = new Float32Array(NC), lum2 = new Float32Array(NC);
  const Rq = new Float64Array(9);
  keep.forEach((i, t) => {
    const c = cellOf[t], o = i * 16;
    if (c < 0 || !(S[o + 2] > top[c] - 0.5 / k)) return;
    const L = 0.3 * S[o + 12] + 0.59 * S[o + 13] + 0.11 * S[o + 14];
    lum[c] += L; lum2[c] += L * L;
    const sx = S[o + 4], sy = S[o + 5], sz = S[o + 6];
    const a = sx <= sy && sx <= sz ? 0 : sy <= sz ? 1 : 2, small = [sx, sy, sz][a], mid = Math.min(...[sx, sy, sz].filter((_, j) => j !== a));
    if (mid - small < Math.log(1.6)) return; // round: no facing to read
    flat[c]++;
    quatRot(S[o + 8], S[o + 9], S[o + 10], S[o + 11], Rq);
    let nx = Rq[a], ny = Rq[3 + a], nz = Rq[6 + a];
    if (nz < 0) { nx = -nx; ny = -ny; nz = -nz; }
    nsum[3 * c] += nx; nsum[3 * c + 1] += ny; nsum[3 * c + 2] += nz; ncount[c]++;
  });
  // per cell, over its 3 × 3 neighbourhood: how well the splats agree on a facing (1 = all the same),
  // how many are flat, how much the brightness varies; and the smoothed colour
  const align = new Float32Array(NC).fill(NaN), flatShare = new Float32Array(NC).fill(NaN), texture = new Float32Array(NC).fill(NaN), sm = new Float32Array(NC * 3).fill(NaN);
  for (let b = 0; b < H; b++) for (let a = 0; a < W; a++) {
    let X = 0, Y = 0, Z = 0, nc = 0, fl = 0, l = 0, l2 = 0, cnt = 0, r = 0, g = 0, bl = 0, cc = 0;
    for (let v = -1; v <= 1; v++) for (let u = -1; u <= 1; u++) {
      const x = a + u, y = b + v; if (x < 0 || y < 0 || x >= W || y >= H) continue;
      const d = y * W + x; if (Number.isNaN(top[d])) continue;
      X += nsum[3 * d]; Y += nsum[3 * d + 1]; Z += nsum[3 * d + 2]; nc += ncount[d]; fl += flat[d];
      l += lum[d]; l2 += lum2[d]; cnt += count[d + 1] - count[d];
      if (wsum[d]) { r += rgb[3 * d]; g += rgb[3 * d + 1]; bl += rgb[3 * d + 2]; cc++; }
    }
    const c = b * W + a;
    if (Number.isNaN(top[c])) continue;
    if (nc >= 4) align[c] = Math.hypot(X, Y, Z) / nc;
    if (cnt >= 4) { flatShare[c] = fl / cnt; const mu = l / cnt; texture[c] = Math.sqrt(Math.max(0, l2 / cnt - mu * mu)); }
    if (cc) { sm[3 * c] = r / cc; sm[3 * c + 1] = g / cc; sm[3 * c + 2] = bl / cc; }
  }
  const exg = (c) => { const r = sm[3 * c], g = sm[3 * c + 1], bl = sm[3 * c + 2], t = r + g + bl; return t > 0 ? (2 * g - r - bl) / t : 0; };
  const cdist = (c, d) => Math.hypot(sm[3 * c] - sm[3 * d], sm[3 * c + 1] - sm[3 * d + 1], sm[3 * c + 2] - sm[3 * d + 2]);

  // ---- regions: grown out from each cell until a height edge (a wall, an eave) or a colour edge ----
  const region = new Int32Array(NC).fill(-1), regions = [];
  const STEP = 0.3 / k, EDGE = 0.09, DRIFT = 0.17;
  for (let s0 = 0; s0 < NC; s0++) {
    if (region[s0] >= 0 || Number.isNaN(top[s0]) || Number.isNaN(sm[3 * s0])) continue;
    const id = regions.length, cells = [s0], mean = [sm[3 * s0], sm[3 * s0 + 1], sm[3 * s0 + 2]];
    region[s0] = id;
    for (let q = 0; q < cells.length; q++) {
      const c = cells[q], a = c % W;
      for (const d of [a > 0 ? c - 1 : -1, a < W - 1 ? c + 1 : -1, c - W, c + W]) {
        if (d < 0 || d >= NC || region[d] >= 0 || Number.isNaN(top[d]) || Number.isNaN(sm[3 * d])) continue;
        if (Math.abs(top[d] - top[c]) > STEP || cdist(c, d) > EDGE) continue;
        if (Math.hypot(sm[3 * d] - mean[0], sm[3 * d + 1] - mean[1], sm[3 * d + 2] - mean[2]) > DRIFT) continue;
        region[d] = id; cells.push(d);
        const w = 1 / cells.length;
        for (let j = 0; j < 3; j++) mean[j] += (sm[3 * d + j] - mean[j]) * w;
      }
    }
    regions.push({ cells, rgb: mean });
  }
  // each region's character
  const avg = (cells, f) => { let s = 0, n = 0; for (const c of cells) { const v = f(c); if (Number.isFinite(v)) { s += v; n++; } } return n ? s / n : NaN; };
  const clamp = (v) => (Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0.5);
  /** How leafy a set of cells looks, 0–1: green, splats facing every way, rough, flickering. */
  const leafiness = (cells) => {
    // measured on a drone splat of houses: leaves' splats agree 0.6–0.8, roofs' 0.8–1 (brightness
    // flicker turned out much the same for both, so it is not used)
    const G = avg(cells, exg), A = avg(cells, (c) => align[c]), Rg = avg(cells, (c) => rough[c]);
    const lf = 0.45 * clamp((0.86 - A) / 0.16) + 0.35 * clamp(G / 0.08) + 0.2 * clamp((Rg - 0.1) / 0.3);
    return A > 0.9 ? Math.min(lf, 0.4) : lf; // splats this much in agreement are a hard surface, whatever its colour
  };
  const TYPE = { none: 0, roof: 1, tree: 2, pool: 3, lawn: 4, paved: 5 };
  const kind = new Uint8Array(NC), panel = new Uint8Array(NC), leafy = new Float32Array(NC);
  const minRegion = Math.ceil(1 / A1c());
  function A1c() { return m(C) ** 2; }
  for (const R of regions) {
    // small regions (clutter, edges) are judged with their neighbourhood instead
    const judge = R.cells.length >= minRegion ? R.cells : null;
    const hs = R.cells.map((c) => ndsm[c]).sort((p, q) => p - q), h = hs[hs.length >> 1];
    const lf = judge ? leafiness(judge) : NaN;
    for (const c of R.cells) leafy[c] = lf;
    if (!judge) continue;
    const [r, g, bl] = R.rgb, A = avg(judge, (c) => align[c]);
    let t = TYPE.none;
    if (h > 2.2) t = lf > 0.45 ? TYPE.tree : TYPE.roof;
    else if (h < 1) {
      if (bl - r > 0.08 && g - r > 0.03 && bl > 0.3 && !(A < 0.6)) t = TYPE.pool; // blue to cyan water, flat
      else if (lf > 0.45 || (g > r * 1.05 && g > bl * 1.02)) t = TYPE.lawn;
      else if (Math.abs(r - bl) < 0.07 && lf < 0.35) t = TYPE.paved;
    }
    for (const c of R.cells) kind[c] = t;
    // solar panels: a dark, blue-black or black region of flat, agreeing splats on a roof, cut off by colour edges
    const dark = Math.max(r, g, bl);
    if (t === TYPE.roof && bl >= r - 0.01 && bl >= g * 0.95 && (dark < 0.26 || (dark < 0.42 && bl - r > 0.06)) && !(A < 0.8)) for (const c of R.cells) panel[c] = 1;
  }
  // the small regions: each cell by its own look and its neighbourhood's leafiness
  for (let c = 0; c < NC; c++) {
    if (Number.isNaN(top[c]) || !Number.isNaN(leafy[c]) || region[c] < 0) continue;
    const lf = leafiness([c]), h = ndsm[c];
    if (h > 2.2) kind[c] = lf > 0.5 ? TYPE.tree : TYPE.roof;
  }
  // a roof's edges and ridges break the surface: raised cells next to a roof that are not leafy belong to it
  for (let pass = 0; pass < 4; pass++) {
    const grow = [];
    for (let c = 0; c < NC; c++) {
      if (kind[c] !== TYPE.tree || !(leafiness([c]) < 0.5)) continue;
      const a = c % W;
      if ((a > 0 && kind[c - 1] === TYPE.roof) || (a < W - 1 && kind[c + 1] === TYPE.roof) || kind[c - W] === TYPE.roof || kind[c + W] === TYPE.roof) grow.push(c);
    }
    if (!grow.length) break;
    for (const c of grow) kind[c] = TYPE.roof;
  }
  const isGreen = (c) => exg(c) > 0.03;
  const A1 = m(C) ** 2; // m² per cell
  const totals = { roof: 0, tree: 0, pool: 0, lawn: 0, paved: 0, solar: 0 };
  for (let c = 0; c < NC; c++) {
    if (kind[c] === TYPE.roof) totals.roof += A1; else if (kind[c] === TYPE.tree) totals.tree += A1;
    else if (kind[c] === TYPE.pool) totals.pool += A1; else if (kind[c] === TYPE.lawn) totals.lawn += A1;
    else if (kind[c] === TYPE.paved) totals.paved += A1;
    if (panel[c]) totals.solar += A1;
  }

  // ---- pieces, outlines and labels ----
  const items = [];
  const at = (c) => [x0 + ((c % W) + 0.5) * C, y0 + (Math.floor(c / W) + 0.5) * C];
  const outline = (mask, cells, lift = 0) => trace(mask, W, H, cells).map((c) => { const [x, y] = at(c); return [x, y, top[c] + lift / k]; });
  const facing = ['north', 'north-east', 'east', 'south-east', 'south', 'south-west', 'west', 'north-west'];
  const fmt = (v, d = 0) => v.toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });

  // buildings: roof cells, closed a cell so ridges and small gaps join
  const roofMask = close(Uint8Array.from(kind, (t) => (t === TYPE.roof ? 1 : 0)), W, H);
  for (const cells of pieces(roofMask, W, H)) {
    const ring = outline(roofMask, cells);
    const area = Math.max(cells.length * A1, ringArea(ring) * k * k);
    if (area < 20) continue;
    const hs = cells.map((c) => ndsm[c]).filter(Number.isFinite).sort((a, b) => a - b);
    const eaves = pct(hs, 0.1), ridge = pct(hs, 0.98);
    const pitched = cells.filter((c) => slope[c] > 8);
    const pitch = pitched.length ? pitched.map((c) => slope[c]).sort((a, b) => a - b)[pitched.length >> 1] : 0;
    const faces = new Array(8).fill(0);
    for (const c of pitched) faces[Math.floor((aspect[c] + 22.5) / 45) % 8] += A1;
    const facets = faces.map((a, i) => [a, i]).filter(([a]) => a >= Math.max(6, area * 0.08)).sort((p, q) => q[0] - p[0]);
    const solarArea = cells.reduce((s, c) => s + panel[c], 0) * A1;
    const size = extent(cells.map(at));
    const it = {
      type: 'building', area, eaves, ridge, pitch, solarArea, size: size.map(m),
      storeys: ridge - eaves > 0 ? Math.max(1, Math.round((eaves + 0.3) / 3)) : 1,
      facing: compass ? facets.map(([, i]) => facing[i]) : [],
      outline: ring, top: topOf(cells),
    };
    it.lines = [`${fmt(area)} m² roof · ${fmt(it.size[0])} × ${fmt(it.size[1])} m`, `${fmt(ridge, 1)} m high${pitch ? ` · ${fmt(pitch)}° roof` : ' · flat roof'}`];
    if (it.facing.length) it.lines.push(`slopes face ${it.facing.slice(0, 4).join(', ')}`);
    if (solarArea >= 2) it.lines.push(`solar about ${fmt(solarArea)} m² (≈${Math.max(1, Math.round(solarArea / 1.9))} panels)`);
    items.push(it);
  }
  // trees: canopy split into crowns, one per high point (a crown's top is the highest point within 1.5 m)
  const treeMask = Uint8Array.from(kind, (t) => (t === TYPE.tree ? 1 : 0));
  for (const canopy of pieces(treeMask, W, H)) {
    if (canopy.length * A1 < 4 || avg(canopy, (c) => leafy[c]) < 0.3 && canopy.filter(isGreen).length < canopy.length * 0.25) continue; // not leafy: a wall, a fence, clutter
    for (const cells of crowns(canopy)) {
      const area = cells.length * A1;
      if (area < 2) continue;
      const hs = cells.map((c) => ndsm[c]).sort((a, b) => a - b), height = pct(hs, 0.95);
      const across = 2 * Math.sqrt(area / Math.PI);
      items.push({ type: 'tree', area, height, across, outline: outline(null, cells), top: topOf(cells),
        lines: [`${fmt(height, 1)} m tall · ${fmt(across, 1)} m across`] });
    }
  }
  // pools: reflections cut the water into pieces, so pieces a cell apart join
  for (const cells of pieces(close(close(Uint8Array.from(kind, (t) => (t === TYPE.pool ? 1 : 0)), W, H), W, H), W, H)) {
    const area = cells.length * A1;
    if (area < 4) continue;
    items.push({ type: 'pool', area, outline: outline(null, cells), top: topOf(cells), lines: [`${fmt(area)} m²`] });
  }
  for (const cells of pieces(panel, W, H)) {
    const area = cells.length * A1;
    if (area < 1.5) continue;
    items.push({ type: 'solar', area, panels: Math.max(1, Math.round(area / 1.9)), outline: outline(null, cells, 0.15), top: topOf(cells),
      lines: [`${fmt(area)} m² · ≈${Math.max(1, Math.round(area / 1.9))} panels`] });
  }
  const names = { building: 'Building', tree: 'Tree', pool: 'Pool', solar: 'Solar panels' };
  const order = { building: 0, pool: 1, solar: 2, tree: 3 };
  items.sort((a, b) => order[a.type] - order[b.type] || b.area - a.area);
  const seen = {};
  items.forEach((it, i) => { it.id = i + 1; seen[it.type] = (seen[it.type] || 0) + 1; it.name = `${names[it.type]} ${seen[it.type]}`; it.label = `${it.name}: ${it.lines[0]}`; });
  return { cell: m(C), k, compass, items, totals, slope: siteSlope(ground, W, H, C, compass) };

  function crowns(canopy) {
    const inC = new Set(canopy), hsm = new Map(), r = Math.max(2, Math.round(1.5 / m(C)));
    for (const c of canopy) { let s = 0, n = 0; const a = c % W; for (let v = -1; v <= 1; v++) for (let u = -1; u <= 1; u++) { const d = c + v * W + u; if (a + u >= 0 && a + u < W && inC.has(d)) { s += ndsm[d]; n++; } } hsm.set(c, s / n); }
    const tops = [];
    for (const c of canopy) {
      const h = hsm.get(c), a = c % W, b = (c - a) / W;
      if (h < 3) continue;
      let best = true;
      for (let v = -r; v <= r && best; v++) for (let u = -r; u <= r; u++) {
        if (u * u + v * v > r * r) continue;
        const d = (b + v) * W + a + u;
        if (a + u < 0 || a + u >= W || !inC.has(d) || d === c) continue;
        const g = hsm.get(d);
        if (g > h || (g === h && d < c)) { best = false; break; }
      }
      if (best) tops.push(c);
    }
    if (tops.length < 2) return [canopy];
    // every canopy cell goes to the crown it is reached from first, walking outward from all tops at once
    const owner = new Map(), q = [];
    tops.forEach((c, i) => { owner.set(c, i); q.push(c); });
    for (let h = 0; h < q.length; h++) {
      const c = q[h], a = c % W;
      for (const d of [a > 0 ? c - 1 : -1, a < W - 1 ? c + 1 : -1, c - W, c + W]) if (inC.has(d) && !owner.has(d)) { owner.set(d, owner.get(c)); q.push(d); }
    }
    const out = tops.map(() => []);
    for (const c of canopy) out[owner.get(c) ?? 0].push(c);
    return out;
  }
  function topOf(cells) {
    let best = cells[0];
    for (const c of cells) if (top[c] > top[best]) best = c;
    let sx = 0, sy = 0; for (const c of cells) { const [x, y] = at(c); sx += x; sy += y; }
    return [sx / cells.length, sy / cells.length, top[best]];
  }
}

/** The ground under every cell: the low parts of 12 m blocks, blocks that are all roof or trees dropped. */
export function groundModel(top, W, H, C, k) {
  const B = Math.max(4, Math.round(12 / k / C)), step = Math.max(2, B >> 1);
  const GW = Math.ceil(W / step) + 1, GH = Math.ceil(H / step) + 1, g = new Float32Array(GW * GH).fill(NaN);
  for (let j = 0; j < GH; j++) for (let i = 0; i < GW; i++) {
    const v = [];
    for (let b = Math.max(0, j * step - (B >> 1)); b < Math.min(H, j * step + (B >> 1)); b++)
      for (let a = Math.max(0, i * step - (B >> 1)); a < Math.min(W, i * step + (B >> 1)); a++) { const z = top[b * W + a]; if (!Number.isNaN(z)) v.push(z); }
    if (v.length > B * B * 0.15) { v.sort((p, q) => p - q); g[j * GW + i] = v[Math.floor(v.length * 0.08)]; }
  }
  // a block well above its neighbours is roof or canopy all over: take its neighbours' ground
  for (let pass = 0; pass < 2; pass++) {
    const out = g.slice();
    for (let j = 0; j < GH; j++) for (let i = 0; i < GW; i++) {
      const v = [];
      for (let b = j - 1; b <= j + 1; b++) for (let a = i - 1; a <= i + 1; a++) if (a >= 0 && b >= 0 && a < GW && b < GH && (a !== i || b !== j) && !Number.isNaN(g[b * GW + a])) v.push(g[b * GW + a]);
      if (!v.length) continue;
      v.sort((p, q) => p - q);
      const med = v[v.length >> 1], c = j * GW + i;
      if (Number.isNaN(g[c]) || g[c] > med + 1 / k) out[c] = med;
    }
    g.set(out);
  }
  let fallback = 0, nf = 0; for (const z of g) if (!Number.isNaN(z)) { fallback += z; nf++; }
  fallback = nf ? fallback / nf : 0;
  const G = new Float32Array(W * H);
  for (let b = 0; b < H; b++) for (let a = 0; a < W; a++) {
    const u = a / step, v = b / step, i = Math.min(GW - 2, Math.floor(u)), j = Math.min(GH - 2, Math.floor(v)), fu = u - i, fv = v - j;
    let s = 0, w = 0;
    for (const [di, dj, wt] of [[0, 0, (1 - fu) * (1 - fv)], [1, 0, fu * (1 - fv)], [0, 1, (1 - fu) * fv], [1, 1, fu * fv]]) {
      const z = g[(j + dj) * GW + i + di];
      if (!Number.isNaN(z) && wt > 0) { s += z * wt; w += wt; }
    }
    G[b * W + a] = w ? s / w : fallback;
  }
  return G;
}

function siteSlope(G, W, H, C, compass) {
  const a = Math.floor(W / 4), b = Math.floor(H / 4);
  const gx = (G[b * 2 * W + W - 1 - a] - G[b * 2 * W + a]) / ((W - 1 - 2 * a) * C);
  const gy = (G[(H - 1 - b) * W + a * 2] - G[b * W + a * 2]) / ((H - 1 - 2 * b) * C);
  const deg = Math.atan(Math.hypot(gx, gy)) * 180 / Math.PI;
  const dir = ['north', 'north-east', 'east', 'south-east', 'south', 'south-west', 'west', 'north-west'][Math.floor(((Math.atan2(-gx, -gy) * 180 / Math.PI + 360) % 360 + 22.5) / 45) % 8];
  return { degrees: deg, towards: compass ? dir : null };
}

/** Fill gaps one cell wide (dilate then erode). */
function close(mask, W, H) {
  const grow = (src, on) => {
    const out = new Uint8Array(src.length);
    for (let b = 0; b < H; b++) for (let a = 0; a < W; a++) {
      let any = !on;
      for (let v = -1; v <= 1; v++) for (let u = -1; u <= 1; u++) {
        const x = a + u, y = b + v, s = x >= 0 && y >= 0 && x < W && y < H ? src[y * W + x] : 0;
        if (on && s) any = true; if (!on && !s) any = false;
      }
      out[b * W + a] = any ? 1 : 0;
    }
    return out;
  };
  const shut = grow(grow(mask, true), false);
  for (let c = 0; c < mask.length; c++) shut[c] |= mask[c];
  return shut;
}

/** Connected pieces (4-neighbours) of a mask, each a list of cells. */
export function pieces(mask, W, H) {
  const seen = new Uint8Array(mask.length), out = [];
  for (let s = 0; s < mask.length; s++) {
    if (!mask[s] || seen[s]) continue;
    const cells = [s]; seen[s] = 1;
    for (let q = 0; q < cells.length; q++) {
      const c = cells[q], a = c % W, b = (c - a) / W;
      for (const d of [a > 0 ? c - 1 : -1, a < W - 1 ? c + 1 : -1, b > 0 ? c - W : -1, b < H - 1 ? c + W : -1])
        if (d >= 0 && mask[d] && !seen[d]) { seen[d] = 1; cells.push(d); }
    }
    out.push(cells);
  }
  return out;
}

/**
 * The outer boundary of a piece (cells), as boundary cells in order, simplified (Douglas–Peucker,
 * 1.5 cells). Moore-neighbour tracing from the piece's first cell (its lowest row's leftmost).
 */
export function trace(mask, W, H, cells) {
  const inPiece = new Set(cells), on = (a, b) => a >= 0 && b >= 0 && a < W && b < H && inPiece.has(b * W + a);
  let start = cells[0];
  for (const c of cells) if (c < start) start = c;
  const sa = start % W, sb = (start - sa) / W;
  const dirs = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
  const path = [[sa, sb]];
  let [a, b] = [sa, sb], back = 4; // came from the left (start is leftmost in its row)
  for (let guard = 0; guard < cells.length * 8 + 16; guard++) {
    let moved = false;
    for (let t = 1; t <= 8; t++) {
      const d = (back + t) % 8, na = a + dirs[d][0], nb = b + dirs[d][1];
      if (on(na, nb)) { a = na; b = nb; back = (d + 4) % 8; moved = true; break; }
    }
    if (!moved || (a === sa && b === sb)) break;
    path.push([a, b]);
  }
  const keep = simplify(path, 1.5);
  return keep.map(([x, y]) => y * W + x);
}

function simplify(pts, tol) {
  if (pts.length < 4) return pts;
  // split the closed ring at the point farthest from the start, then simplify both halves
  let far = 0, best = -1;
  pts.forEach(([x, y], i) => { const d = (x - pts[0][0]) ** 2 + (y - pts[0][1]) ** 2; if (d > best) { best = d; far = i; } });
  const dp = (p) => {
    if (p.length < 3) return p;
    const [ax, ay] = p[0], [bx, by] = p[p.length - 1], L = Math.hypot(bx - ax, by - ay) || 1;
    let worst = 0, at = 0;
    for (let i = 1; i < p.length - 1; i++) { const d = Math.abs((bx - ax) * (ay - p[i][1]) - (ax - p[i][0]) * (by - ay)) / L; if (d > worst) { worst = d; at = i; } }
    return worst <= tol ? [p[0], p[p.length - 1]] : [...dp(p.slice(0, at + 1)).slice(0, -1), ...dp(p.slice(at))];
  };
  const one = dp(pts.slice(0, far + 1)), two = dp([...pts.slice(far), pts[0]]);
  return [...one.slice(0, -1), ...two.slice(0, -1)];
}

/** Area inside a closed outline (shoelace). */
export function ringArea(P) { let a = 0; for (let i = 0; i < P.length; i++) { const p = P[i], q = P[(i + 1) % P.length]; a += p[0] * q[1] - q[0] * p[1]; } return Math.abs(a) / 2; }

/** Length and width of a set of points (principal axes). */
export function extent(P) {
  let mx = 0, my = 0; for (const [x, y] of P) { mx += x; my += y; } mx /= P.length; my /= P.length;
  let xx = 0, xy = 0, yy = 0; for (const [x, y] of P) { xx += (x - mx) ** 2; xy += (x - mx) * (y - my); yy += (y - my) ** 2; }
  const ang = 0.5 * Math.atan2(2 * xy, xx - yy), c = Math.cos(ang), s = Math.sin(ang);
  let a0 = Infinity, a1 = -Infinity, b0 = Infinity, b1 = -Infinity;
  for (const [x, y] of P) { const u = (x - mx) * c + (y - my) * s, v = -(x - mx) * s + (y - my) * c; a0 = Math.min(a0, u); a1 = Math.max(a1, u); b0 = Math.min(b0, v); b1 = Math.max(b1, v); }
  return [a1 - a0, b1 - b0].sort((p, q) => q - p);
}

/** The detections as GeoJSON (model coordinates; the caller adds a CRS note). */
export function siteGeoJSON(result, toLonLat = null) {
  const pt = (p) => (toLonLat ? toLonLat(p[0], p[1]) : [p[0], p[1]]);
  return {
    type: 'FeatureCollection', name: 'detected',
    features: result.items.map((it) => ({
      type: 'Feature',
      properties: { id: it.id, type: it.type, name: it.name, area_m2: +it.area.toFixed(1), ...(it.ridge != null && { height_m: +it.ridge.toFixed(2), eaves_m: +it.eaves.toFixed(2), pitch_deg: +it.pitch.toFixed(1), solar_m2: +it.solarArea.toFixed(1), facing: it.facing.join(' ') }), ...(it.height != null && { height_m: +it.height.toFixed(2) }), ...(it.panels && { panels: it.panels }), label: it.lines.join('; ') },
      geometry: { type: 'Polygon', coordinates: [[...it.outline.map(pt), pt(it.outline[0])]] },
    })),
  };
}
