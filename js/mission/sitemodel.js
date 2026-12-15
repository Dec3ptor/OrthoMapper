// This project's site as a model to plan flights around (obstacles.js): its surface (the map's
// heights, and its Gaussian splats where made), its ground, and the trees and buildings on it, by
// latitude and longitude so the planner and the simulator (each with its own frame) can use it.
// Heights are the map's: above the take-off point of the flight that took the photos.
import { LocalFrame } from '../geo.js';
import { surfaceGrid, siteObstacles } from './obstacles.js';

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
export async function siteModel(project, { splat = null, onStatus = () => {} } = {}) {
  const r = project?.recon;
  if (!r || !project.map) return null;
  onStatus('Reading the map…');
  const { projectSite } = await import('./site.js');
  const { dsmOf } = await import('../exports.js');
  const site = await projectSite(project, { maxSide: 1024, splat });
  if (!site) return null;
  const f = project.ds.frame, F = new LocalFrame(f.lat0, f.lon0, f.h0 || 0), S = dsmOf(r);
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
  const G = surfaceGrid({ bbox: [x0, y0, x1, y1], dsm: S, valid, splats: site.splats || null, maxCells: (project.mobile || project.lowMem) ? 6e5 : 1.5e6 });
  const O = siteObstacles(G);
  const ll = (p) => A.toLL(p[0], p[1]);
  const objects = O.objects.map((o) => ({ ...o, centreLL: ll(o.centre), outlineLL: o.outline.map(ll), rectLL: o.rect?.map(ll) || null, wallsLL: o.walls.map((wl) => ({ ...wl, aLL: ll(wl.a), bLL: ll(wl.b) })) }));
  const counts = { tree: 0, building: 0, object: 0 };
  for (const o of objects) counts[o.kind]++;
  /** The ground's height where the drone takes off (the map's heights); 0 (as the photos' flight) outside the map. */
  const takeoffZ = (t) => { if (!t) return 0; const [x, y] = A.toXY(t[0], t[1]), a = O.at(x, y); return a ? a.ground : 0; };
  return {
    name: site.name, objects, counts, coarse: !r.dense && !site.splats, source: [r.dense ? 'the dense surface' : 'the surface from the tie points', site.splats ? `${site.splats.n.toLocaleString('en')} splats` : null].filter(Boolean).join(' and '),
    cell: G.cell, toLL: A.toLL, toXY: A.toXY, frame: F,
    at: (lat, lon) => { const [x, y] = A.toXY(lat, lon); return O.at(x, y); },
    objectAt: (lat, lon, rr = 2) => { const [x, y] = A.toXY(lat, lon), o = O.objectAt(x, y, rr); return o ? objects[o.id - 1] : null; },
    clearAt: (lat, lon, z, margin) => { const [x, y] = A.toXY(lat, lon), c = O.clear(x, y, z, margin); return c ? { ...c, object: c.object ? objects[c.object.id - 1] : null } : null; },
    takeoffZ,
    /** The spans of a path [[lat, lon, height above take-off]] too close to the site. */
    check(pathLL, margin, takeoff) {
      const z0 = takeoffZ(takeoff);
      const pts = pathLL.map(([la, lo, h]) => { const [x, y] = A.toXY(la, lo); return [x, y, h + z0]; });
      return O.checkPath(pts, margin).map((c) => ({ ...c, object: c.worst.object ? objects[c.worst.object.id - 1] : null, d: c.worst.d, need: c.worst.need - z0, at: A.toLL(c.worst.x, c.worst.y), h: c.worst.z - z0 }));
    },
  };
}
