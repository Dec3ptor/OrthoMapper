// Your own map of the site, for the flight simulator's ground: an ortho map (this project's, or a
// GeoTIFF from here or elsewhere), its heights (the project's surface, or a DSM GeoTIFF: trees and
// roofs included, so the height above the ground counts them), and this project's full 3D model
// when one is made. Everything is looked up by latitude and longitude, so the simulator's own
// frame does not matter.
//
// A site: { name, kind ('project' | 'file'), bbox [[s, w], [n, e]], image: { canvas, uv(lat, lon,
// out) → [u, v] } | null, valid(lat, lon) → whether the map shows that spot, height(lat, lon) →
// metres in the map's own height system, or null, model: { mesh, canvas, toLL(x, y) } | null,
// splats: { S, n, toLL(x, y) } (this project's Gaussian splats, when made) | undefined,
// heights ('surface' | 'file' | null), note (what its heights are), coarse (too coarse for trees and roofs) }.
import { openGeoTiff } from '../geotiff.js';
import { LocalFrame, lonLatToPx, pxToLonLat } from '../geo.js';
import { heightFn } from '../surface.js';
import { projectDSM } from '../meshdsm.js';

/** Where an image has content: its alpha at up to 512 px a side. */
function maskOf(src, w, h) {
  const f = Math.max(1, Math.max(w, h) / 512), mw = Math.max(1, Math.round(w / f)), mh = Math.max(1, Math.round(h / f));
  const c = document.createElement('canvas');
  c.width = mw; c.height = mh;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(src, 0, 0, mw, mh);
  const d = g.getImageData(0, 0, mw, mh).data, a = new Uint8Array(mw * mh);
  for (let k = 0; k < a.length; k++) a[k] = d[4 * k + 3];
  c.width = c.height = 0;
  return { w: mw, h: mh, a, at(u, v) { if (!(u >= 0 && v >= 0 && u < 1 && v < 1)) return 0; return a[Math.floor(v * mh) * mw + Math.floor(u * mw)]; } };
}

/** This project's map, its surface and (when made) its full 3D model; null without a map, or when it is not within near ([[s, w], [n, e]]). */
export async function projectSite(project, { maxSide = 4096, near = null, splat = null } = {}) {
  if (project?.splatFile?.placed) return splatFileSite(project.splatFile, { near });
  const r = project?.recon, m = project?.map;
  if (!r || !m?.bounds || !project.store) return null;
  // (not near the flight: nothing to draw)
  if (near) {
    const [bx0, by0, bx1, by1] = m.bounds, [w, n] = pxToLonLat(bx0 * 256, by0 * 256, m.z), [e, s] = pxToLonLat((bx1 + 1) * 256, (by1 + 1) * 256, m.z);
    if (s > near[1][0] || n < near[0][0] || w > near[1][1] || e < near[0][1]) return null;
  }
  const { composeOrtho, dsmOf } = await import('../exports.js');
  const { canvas, z, px0, py0 } = await composeOrtho(project, maxSide, 40);
  const W = canvas.width, H = canvas.height;
  const f = project.ds.frame, F = new LocalFrame(f.lat0, f.lon0, f.h0);
  const S = projectDSM(project) || dsmOf(r), hf = heightFn(S);
  const inside = !S ? () => false : S.plane ? () => true : (x, y) => x >= S.x0 && y >= S.y0 && x <= S.x0 + (S.w - 1) * S.cell && y <= S.y0 + (S.h - 1) * S.cell;
  const mask = maskOf(canvas, W, H), uvA = [0, 0];
  const uv = (lat, lon, out = [0, 0]) => { const [x, y] = lonLatToPx(lon, lat, z); out[0] = (x - px0) / W; out[1] = (y - py0) / H; return out; };
  const [w0, n0] = pxToLonLat(px0, py0, z), [e0, s0] = pxToLonLat(px0 + W, py0 + H, z);
  const site = {
    name: project.name || 'this project', kind: 'project', bbox: [[s0, w0], [n0, e0]],
    image: { canvas, uv },
    valid: (lat, lon) => { uv(lat, lon, uvA); return mask.at(uvA[0], uvA[1]) > 127; },
    height: (lat, lon) => { const [x, y] = F.toENU(lat, lon, f.h0); return inside(x, y) ? hf(x, y) : null; },
    heights: S ? 'surface' : null, model: null,
    note: r.dense ? 'its dense surface' : 'its surface from the tie points', coarse: !r.dense,
  };
  // the full 3D model, when made and textured
  const c = project.cache3d, ft = c?.fullTex;
  if (ft?.tex?.mesh && ft.tex.canvas?.width && c.fullMesh?.mesh === ft.mesh) {
    site.model = { mesh: ft.tex.mesh, canvas: ft.tex.canvas, toLL: (x, y) => { const g = F.toGeodetic(x, y, 0); return [g[0], g[1]]; } };
  }
  // its Gaussian splats, when made: those asked for (splat: their key), else the most of those made
  // from these photos (as they are now)
  const src = project.scan || project.recon, cap = project.photoCap || 0;
  let best = null;
  const want = splat && c?.splats?.[splat];
  if (want?.res?.n && want.r === src && (want.cap ?? cap) === cap) best = want.res;
  if (!best) for (const d of Object.values(c?.splats || {})) if (d?.res?.n && d.r === src && (d.cap ?? cap) === cap && (!best || d.res.n > best.n)) best = d.res;
  if (best && !project.scan) site.splats = { S: best.S, n: best.n, toLL: (x, y) => { const g = F.toGeodetic(x, y, 0); return [g[0], g[1]]; } };
  return site;
}

/**
 * A splat file placed on the map (app.js, splatfile.js): its view from above as the picture, its
 * top as the heights (above its ground, as a project's are above the take-off point), its splats.
 * sf: { name, frame, placed: { S, n, top (topView) } }.
 */
export function splatFileSite(sf, { near = null } = {}) {
  const P = sf.placed, v = P.top, f = sf.frame, F = new LocalFrame(f.lat0, f.lon0, f.h0 || 0);
  const ll = (x, y) => { const g = F.toGeodetic(x, y, 0); return [g[0], g[1]]; };
  const x0 = v.x0 - v.cell / 2, y0 = v.y0 - v.cell / 2, x1 = v.x1 + v.cell / 2, y1 = v.y1 + v.cell / 2;
  const cs = [ll(x0, y0), ll(x1, y0), ll(x0, y1), ll(x1, y1)];
  const bbox = [[Math.min(...cs.map((c) => c[0])), Math.min(...cs.map((c) => c[1]))], [Math.max(...cs.map((c) => c[0])), Math.max(...cs.map((c) => c[1]))]];
  if (near && (bbox[0][0] > near[1][0] || bbox[1][0] < near[0][0] || bbox[0][1] > near[1][1] || bbox[1][1] < near[0][1])) return null;
  if (!P.canvas) { P.canvas = document.createElement('canvas'); P.canvas.width = v.w; P.canvas.height = v.h; P.canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(v.rgba), v.w, v.h), 0, 0); }
  const W = v.w * v.cell, H = v.h * v.cell;
  const uv = (lat, lon, out = [0, 0]) => { const e = F.toENU(lat, lon, f.h0 || 0); out[0] = (e[0] - x0) / W; out[1] = (y1 - e[1]) / H; return out; };
  const cellOf = (lat, lon) => { const e = F.toENU(lat, lon, f.h0 || 0), i = Math.round((e[0] - v.x0) / v.cell), j = Math.round((v.y1 - e[1]) / v.cell); return i >= 0 && j >= 0 && i < v.w && j < v.h ? j * v.w + i : -1; };
  return {
    name: sf.name, kind: 'splatfile', bbox, image: { canvas: P.canvas, uv },
    valid: (lat, lon) => { const k = cellOf(lat, lon); return k >= 0 && v.rgba[4 * k + 3] > 127; },
    height: (lat, lon) => { const k = cellOf(lat, lon); return k >= 0 && Number.isFinite(v.z[k]) ? v.z[k] : null; },
    heights: 'surface', model: P.mesh ? { mesh: P.mesh, canvas: P.tex || null, toLL: ll } : null, splats: P.S ? { S: P.S, n: P.n, toLL: ll } : undefined,
    note: P.mesh ? 'its 3D model' : 'the top of its splats', coarse: false,
  };
}

/**
 * A map from GeoTIFF files: an ortho image, a height model (DSM or DTM), or one of each. The
 * heights may be in any height system: the simulator lines them up with the elevation tiles.
 */
export async function siteFromFiles(files, { maxSide = 4096 } = {}) {
  let img = null, dem = null;
  for (const file of files) {
    const gt = await openGeoTiff(file);
    if (gt.isImage) { if (!img) img = { gt, file }; } else if (!dem) dem = { gt, file };
  }
  if (!img && !dem) throw new Error('no GeoTIFF map or height model in these files');
  const site = { name: [img, dem].filter(Boolean).map((x) => x.file.name).join(' + '), kind: 'file', image: null, valid: () => true, height: () => null, heights: null, model: null };
  const boxOf = (gt) => {
    const cs = gt.corners();
    return [[Math.min(...cs.map((q) => q[0])), Math.min(...cs.map((q) => q[1]))], [Math.max(...cs.map((q) => q[0])), Math.max(...cs.map((q) => q[1]))]];
  };
  if (img) {
    const { gt } = img, R = await gt.raster({ maxSide });
    const canvas = document.createElement('canvas');
    canvas.width = R.w; canvas.height = R.h;
    canvas.getContext('2d').putImageData(new ImageData(R.rgba, R.w, R.h), 0, 0);
    const uv = (lat, lon, out = [0, 0]) => { const [fi, fj] = gt.toPixel(lat, lon); out[0] = (fi + 0.5) / (R.w * R.kx); out[1] = (fj + 0.5) / (R.h * R.ky); return out; };
    const mask = maskOf(canvas, R.w, R.h), uvA = [0, 0];
    site.image = { canvas, uv };
    site.valid = (lat, lon) => { uv(lat, lon, uvA); return mask.at(uvA[0], uvA[1]) > 127; };
    site.bbox = boxOf(gt);
  }
  if (dem) {
    const { gt } = dem, R = await gt.raster({ maxSide: 2048 });
    site.height = (lat, lon) => {
      const [fi, fj] = gt.toPixel(lat, lon);
      const x = (fi + 0.5) / R.kx - 0.5, y = (fj + 0.5) / R.ky - 0.5;
      if (!(x >= 0 && y >= 0 && x <= R.w - 1 && y <= R.h - 1)) return null;
      const i = Math.min(R.w - 2, Math.floor(x)), j = Math.min(R.h - 2, Math.floor(y)), u = x - i, v = y - j, k = j * R.w + i;
      const a = R.z[k], b = R.z[k + 1], c = R.z[k + R.w], d = R.z[k + R.w + 1];
      if (!(Number.isFinite(a) && Number.isFinite(b) && Number.isFinite(c) && Number.isFinite(d))) return null;
      return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v;
    };
    site.heights = 'file';
    if (!img) { site.bbox = boxOf(gt); site.valid = (lat, lon) => site.height(lat, lon) != null; }
  }
  site.note = dem ? 'its height model' : null;
  return site;
}

/**
 * The offset that lines a site's heights up with the elevation tiles: over the spots both have,
 * the elevation minus the site's height, at its 80th percentile (the site's heights include trees
 * and roofs, which only lower that difference, so the upper part of it is the open ground).
 * samples: [[demHeight, siteHeight], ...]. Returns { offset, spread (m), n }.
 */
export function fitOffset(samples) {
  const d = samples.map(([a, b]) => a - b).filter(Number.isFinite).sort((x, y) => x - y);
  if (!d.length) return { offset: 0, spread: null, n: 0 };
  const q = (t) => d[Math.min(d.length - 1, Math.max(0, Math.round(t * (d.length - 1))))];
  return { offset: q(0.8), spread: q(0.9) - q(0.7), n: d.length };
}
