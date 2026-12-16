// This project's site as a model to plan flights around (obstacles.js): its surface (from its full
// 3D model when made, else its Gaussian splats; never the map's height map, which can be far off),
// its ground, and the trees and buildings on it, by
// latitude and longitude so the planner and the simulator (each with its own frame) can use it.
// Heights are the map's: above the take-off point of the flight that took the photos.
import { LocalFrame } from '../geo.js';
import { splatSurface, meshSurface, siteObstacles } from './obstacles.js';

/** An east-north frame's position to latitude and longitude over a site's size: exact to millimetres (an affine fit). */
function affineLL(F, x0, y0, x1, y1) {
  const P = (x, y) => F.toGeodetic(x, y, 0), a = P(x0, y0), b = P(x1, y0), c = P(x0, y1);
  const dx = x1 - x0 || 1, dy = y1 - y0 || 1;
  const toLL = (x, y) => [a[0] + ((b[0] - a[0]) * (x - x0)) / dx + ((c[0] - a[0]) * (y - y0)) / dy, a[1] + ((b[1] - a[1]) * (x - x0)) / dx + ((c[1] - a[1]) * (y - y0)) / dy];
  // (and back: the inverse of that 2 × 2)
  const m00 = (b[0] - a[0]) / dx, m01 = (c[0] - a[0]) / dy, m10 = (b[1] - a[1]) / dx, m11 = (c[1] - a[1]) / dy, det = m00 * m11 - m01 * m10;
  const toXY = (lat, lon) => { const p = lat - a[0], q = lon - a[1]; return [x0 + (m11 * p - m01 * q) / det, y0 + (-m10 * p + m00 * q) / det]; };
  return { toLL, toXY };
}

/**
 * The site model of a project (null without a map): { name, objects (each with outlineLL, wallsLL,
 * centreLL), toLL, toXY, at(lat, lon), objectAt(lat, lon, r), takeoffZ(lat, lon), check(pathLL
 * [[lat, lon, h above take-off]], margin, take-off [lat, lon] | null) → spans, coarse, source,
 * counts }.
 */
export async function siteModel(project, { splat = null, onStatus = () => {}, prefer = 'model' } = {}) {
  const r = project?.recon, sf = project?.splatFile?.placed ? project.splatFile : null;
  if (!sf && (!r || !project.map)) return null;
  onStatus('Reading the 3D model…');
  const { projectSite } = await import('./site.js');
  const site = await projectSite(project, { maxSide: 1024, splat });
  if (!site) return null;
  // the full 3D model (its textured copy when made: the same faces, with colours), else the splats
  const c3 = project.cache3d, ft = sf?.placed?.mesh ? { tex: { mesh: sf.placed.mesh, canvas: sf.placed.tex } } : c3?.fullTex;
  const mesh = sf?.placed?.mesh || (prefer === 'splats' && site.splats?.n ? null : ft?.tex?.mesh && c3?.fullMesh?.mesh === ft.mesh ? ft.tex.mesh : c3?.fullMesh?.mesh || null);
  if (!mesh?.nt && !site.splats?.n) throw Object.assign(new Error('Make the full 3D model or Gaussian splats of the site first (the 3D view): the site model is made from them, not the height map.'), { no3d: true });
  const f = sf ? sf.frame : project.ds.frame, F = new LocalFrame(f.lat0, f.lon0, f.h0 || 0);
  // the box: the map's corners in its frame
  const [[s, w], [n, e]] = site.bbox, cs = [[s, w], [s, e], [n, w], [n, e]].map(([la, lo]) => F.toENU(la, lo, f.h0 || 0));
  let x0 = Math.min(...cs.map((c) => c[0])), x1 = Math.max(...cs.map((c) => c[0])), y0 = Math.min(...cs.map((c) => c[1])), y1 = Math.max(...cs.map((c) => c[1]));
  const A = affineLL(F, x0, y0, x1, y1);
  // (where the map has a picture: looked up on a coarse grid, quick)
  const vc = Math.max(1, Math.sqrt(((x1 - x0) * (y1 - y0)) / 2e5)), vw = Math.ceil((x1 - x0) / vc) + 1, vh = Math.ceil((y1 - y0) / vc) + 1, V = new Uint8Array(vw * vh);
  for (let j = 0; j < vh; j++) for (let i = 0; i < vw; i++) { const [la, lo] = A.toLL(x0 + i * vc, y0 + j * vc); V[j * vw + i] = site.valid(la, lo) ? 1 : 0; }
  const valid = (x, y) => { const i = Math.round((x - x0) / vc), j = Math.round((y - y0) / vc); return i >= 0 && j >= 0 && i < vw && j < vh && V[j * vw + i] === 1; };
  onStatus('Finding the ground, trees and buildings…');
  await new Promise((res) => setTimeout(res, 0));
  const maxCells = (project.mobile || project.lowMem) ? 6e5 : 1.5e6;
  const G = mesh?.nt ? meshSurface({ bbox: [x0, y0, x1, y1], valid, mesh, maxCells, perCell: 4, color: mesh.uv && ft?.tex?.canvas ? texColour(ft.tex.mesh, ft.tex.canvas) : null })
    : splatSurface({ bbox: [x0, y0, x1, y1], valid, splats: site.splats, maxCells });
  const from = mesh?.nt ? `${sf ? sf.name : 'the full 3D model'} (${mesh.nt.toLocaleString('en')} faces)` : `${site.splats.n.toLocaleString('en')} splats`;
  const O = siteObstacles(G);
  const ll = (p) => A.toLL(p[0], p[1]);
  const objects = O.objects.map((o) => ({ ...o, centreLL: ll(o.centre), outlineLL: o.outline.map(ll), rectLL: o.rect?.map(ll) || null, wallsLL: o.walls.map((wl) => ({ ...wl, aLL: ll(wl.a), bLL: ll(wl.b) })) }));
  const counts = { tree: 0, building: 0, object: 0 };
  for (const o of objects) counts[o.kind]++;
  /** The ground's height where the drone takes off (the map's heights); 0 (as the photos' flight) outside the map. */
  // (or as measured with the drone: setCalibrated(fn(take-off) → height | null))
  let calibrated = null;
  const takeoffZ = (t) => {
    if (!t) return 0;
    const c = calibrated?.(t);
    if (c != null) return c;
    const [x, y] = A.toXY(t[0], t[1]), a = O.at(x, y);
    return a ? a.ground : 0;
  };
  return {
    name: site.name, objects, counts, coarse: false, kind: mesh?.nt ? 'model' : 'splats', used: G.used, floaters: G.floaters,
    source: `${from}${G.floaters > 50 ? ` (${G.floaters.toLocaleString('en')} stray points left out)` : ''}`,
    cell: G.cell, toLL: A.toLL, toXY: A.toXY, frame: F,
    at: (lat, lon) => { const [x, y] = A.toXY(lat, lon); return O.at(x, y); },
    /** The surface's height there (its top: roofs, crowns), in the map's frame, or null. */
    surfaceAt: (lat, lon) => { const [x, y] = A.toXY(lat, lon), a = O.at(x, y); return a ? a.z : null; },
    objectAt: (lat, lon, rr = 2) => { const [x, y] = A.toXY(lat, lon), o = O.objectAt(x, y, rr); return o ? objects[o.id - 1] : null; },
    clearAt: (lat, lon, z, margin, groundMargin = margin) => { const [x, y] = A.toXY(lat, lon), c = O.clear(x, y, z, margin, groundMargin); return c ? { ...c, object: c.object ? objects[c.object.id - 1] : null } : null; },
    takeoffZ,
    setCalibrated: (fn) => { calibrated = fn; },
    /** The spans of a path [[lat, lon, height above take-off]] too close to the site. */
    check(pathLL, margin, takeoff, groundMargin = margin) {
      const z0 = takeoffZ(takeoff);
      const pts = pathLL.map(([la, lo, h]) => { const [x, y] = A.toXY(la, lo); return [x, y, h + z0]; });
      return O.checkPath(pts, margin, undefined, groundMargin).map((c) => ({ ...c, object: c.worst.object ? objects[c.worst.object.id - 1] : null, d: c.worst.d, need: c.worst.need - z0, at: A.toLL(c.worst.x, c.worst.y), h: c.worst.z - z0 }));
    },
  };
}

/** A textured mesh's colour at a point on a face (t, barycentric u, v), from its texture at up to 1024 px. */
function texColour(m, canvas) {
  try {
    const f = Math.min(1, 1024 / Math.max(canvas.width, canvas.height)), w = Math.max(1, Math.round(canvas.width * f)), h = Math.max(1, Math.round(canvas.height * f));
    const c = document.createElement('canvas'); c.width = w; c.height = h;
    const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(canvas, 0, 0, w, h);
    const d = g.getImageData(0, 0, w, h).data, uv = m.uv, idx = m.idx, out = [0, 0, 0];
    c.width = c.height = 0;
    return (t, u, v) => {
      const a = idx[3 * t], b = idx[3 * t + 1], cc = idx[3 * t + 2], wA = 1 - u - v;
      const tu = wA * uv[2 * a] + u * uv[2 * b] + v * uv[2 * cc], tv = wA * uv[2 * a + 1] + u * uv[2 * b + 1] + v * uv[2 * cc + 1];
      const x = Math.min(w - 1, Math.max(0, Math.floor(tu * w))), y = Math.min(h - 1, Math.max(0, Math.floor(tv * h))), k = 4 * (y * w + x);
      out[0] = d[k]; out[1] = d[k + 1]; out[2] = d[k + 2];
      return out;
    };
  } catch { return null; }
}
