// The area to map: a polygon drawn on the map or loaded from a file. Only the photos that see it are
// decoded, matched and aligned, and the map is cut to it. Polygons are [[x, y], ...] in metres
// (east, north) in the dataset's local frame unless the name says latitude/longitude.
import { polygonAreaXY, convexHull, insideFn } from './geo.js';
import { footprint } from './camera.js';
import { aglOf } from './dataset.js';
import { median } from './linalg.js';

export { insideFn };

function segDist(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy;
  const t = L2 > 0 ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / L2)) : 0;
  return Math.hypot(px - ax - t * dx, py - ay - t * dy);
}

/** Distance from a point to the nearest edge of a polygon. */
export function edgeDistance(poly, x, y) {
  let d = Infinity;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) d = Math.min(d, segDist(x, y, poly[j][0], poly[j][1], poly[i][0], poly[i][1]));
  return d;
}

const bbox = (p) => { const xs = p.map((q) => q[0]), ys = p.map((q) => q[1]); return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]; };

/**
 * Ground footprints of every photo with a position: where it points on a level ground at the
 * estimated ground height (aligned positions once the photo is aligned, else GPS and gimbal).
 */
export function photoFootprints(ds, groundZ = ds.groundZ ?? 0) {
  const out = new Map();
  for (const im of ds.images) {
    const C = im.C || im.C0, R = im.R || im.R0;
    if (!im.C0 || !C || !R) continue;
    const K = ds.cameras[im.cam].K, agl = aglOf({ C }, groundZ);
    const pts = footprint(K, R, C, groundZ, 4, agl * 6);
    if (pts.length >= 3) out.set(im.id, convexHull(pts));
  }
  return out;
}

/**
 * The photos to process for an area. Each spot of the area (sampled every few metres, out to
 * `margin` metres past its edge to allow for footprints estimated from GPS and gimbal angles before
 * alignment) keeps the `perSpot` photos that see it nearest the middle of their view: the photos a
 * full build would draw it from, with enough overlap for matching, heights and seams. Photos that
 * only catch the area at the edge of their view are left out. perSpot = Infinity keeps every photo
 * that sees any of it.
 */
export function photosForArea(feet, area, { margin, perSpot = 4, maxSpots = 20000 } = {}) {
  const list = [...feet].map(([id, f]) => {
    const [x0, y0, x1, y1] = bbox(f);
    let cx = 0, cy = 0;
    for (const p of f) { cx += p[0]; cy += p[1]; }
    return { id, x0, y0, x1, y1, cx: cx / f.length, cy: cy / f.length, size: Math.sqrt(polygonAreaXY(f)) || 1, inside: insideFn(f) };
  });
  const med = median(list.map((q) => q.size)) || 10;
  if (margin == null) margin = Math.max(3, 0.1 * med);
  const ids = new Set();
  if (!list.length) return { ids, margin };
  // spots: a grid over the area and the band around it, and points along its edge
  const [ax0, ay0, ax1, ay1] = bbox(area);
  const W = ax1 - ax0 + 2 * margin, H = ay1 - ay0 + 2 * margin;
  let step = Math.max(0.5, med / 12);
  if ((W / step) * (H / step) > maxSpots) step = Math.sqrt((W * H) / maxSpots);
  const inA = insideFn(area), spots = [];
  for (let y = ay0 - margin + step / 2; y < ay1 + margin; y += step) {
    for (let x = ax0 - margin + step / 2; x < ax1 + margin; x += step) if (inA(x, y) || edgeDistance(area, x, y) <= margin) spots.push([x, y]);
  }
  for (let i = 0, j = area.length - 1; i < area.length; j = i++) {
    const a = area[j], b = area[i], n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / step));
    for (let k = 0; k < n; k++) spots.push([a[0] + ((b[0] - a[0]) * k) / n, a[1] + ((b[1] - a[1]) * k) / n]);
  }
  // footprints by grid cell
  const cs = Math.max(step, med / 2), cells = new Map();
  for (const q of list) {
    for (let gy = Math.floor(q.y0 / cs); gy <= Math.floor(q.y1 / cs); gy++) for (let gx = Math.floor(q.x0 / cs); gx <= Math.floor(q.x1 / cs); gx++) {
      const k = gx + ',' + gy;
      if (!cells.has(k)) cells.set(k, []);
      cells.get(k).push(q);
    }
  }
  const cand = [];
  for (const [x, y] of spots) {
    cand.length = 0;
    for (const q of cells.get(Math.floor(x / cs) + ',' + Math.floor(y / cs)) || []) {
      if (x >= q.x0 && x <= q.x1 && y >= q.y0 && y <= q.y1 && q.inside(x, y)) cand.push([Math.hypot(x - q.cx, y - q.cy) / q.size, q.id]);
    }
    if (cand.length > perSpot) cand.sort((a, b) => a[0] - b[0]);
    for (let k = 0; k < Math.min(perSpot, cand.length); k++) ids.add(cand[k][1]);
  }
  return { ids, margin, spots: spots.length };
}

/**
 * Cut a coverage grid (see coverageMask: about 1 inside, 0 outside, the edge where it crosses ½)
 * to the area. Near the area's edge the value is ½ plus the distance inside in cells, so the
 * crossing of ½ lies on the edge itself.
 */
export function clipGrid(cov, area) {
  const { x0, y0, cell, w, h } = cov, inside = insideFn(area);
  const z = new Float32Array(w * h);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const k = j * w + i, v = cov.z[k];
    if (!(v > 0)) continue;
    const E = x0 + i * cell, N = y0 + j * cell, inn = inside(E, N);
    const d = edgeDistance(area, E, N);
    if (inn && d >= cell) { z[k] = v; continue; }
    z[k] = Math.min(v, Math.max(0, Math.min(1, 0.5 + ((inn ? d : -d) / cell))));
  }
  return { ...cov, z };
}

/** A coverage grid of the area alone (when there are too few tie points for one). */
export function areaGrid(area, cell) {
  const [ax0, ay0, ax1, ay1] = bbox(area);
  const x0 = ax0 - 2 * cell, y0 = ay0 - 2 * cell;
  const w = Math.ceil((ax1 - x0) / cell) + 3, h = Math.ceil((ay1 - y0) / cell) + 3;
  return clipGrid({ x0, y0, cell, w, h, z: new Float32Array(w * h).fill(1), mask: true }, area);
}

/** The first polygon in GeoJSON (a geometry, feature or collection) as [[lat, lon], ...]. */
export function geojsonArea(obj) {
  const rings = [];
  const walk = (g) => {
    if (!g || rings.length) return;
    if (g.type === 'FeatureCollection') g.features?.forEach(walk);
    else if (g.type === 'Feature') walk(g.geometry);
    else if (g.type === 'GeometryCollection') g.geometries?.forEach(walk);
    else if (g.type === 'Polygon') rings.push(g.coordinates?.[0]);
    else if (g.type === 'MultiPolygon') rings.push(g.coordinates?.[0]?.[0]);
    else if (g.type === 'LineString') rings.push(g.coordinates);
  };
  walk(obj);
  const pts = (rings[0] || []).filter((c) => Array.isArray(c) && Number.isFinite(+c[0]) && Number.isFinite(+c[1])).map((c) => [+c[1], +c[0]]);
  if (pts.length > 1 && pts[0][0] === pts[pts.length - 1][0] && pts[0][1] === pts[pts.length - 1][1]) pts.pop();
  if (pts.length < 3) throw new Error('No polygon with three or more points in that file.');
  if (pts.some(([la, lo]) => Math.abs(la) > 90 || Math.abs(lo) > 180)) throw new Error('The coordinates are not latitude and longitude (GeoJSON is WGS 84 degrees).');
  return pts;
}
