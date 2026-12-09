// The 3D model of a finished map, for the 3D view and the 3D model files: the surface as a
// simplified triangle mesh trimmed to the mapped ground (made in a worker), the map drawn as its
// texture, and the point cloud. Kept for the next use until the map or the area changes.
import { modelBounds } from './mesh.js';
import { renderOrtho, nativeRes } from './gridmap.js';
import { LocalFrame, insideFn } from './geo.js';
import { heightFn, quantile } from './surface.js';
import { RAMPS, rampLUT } from './measure.js';

/** Mesh detail: the triangle budget. */
export const DETAIL = {
  low: { label: 'Low', tris: 250e3 },
  medium: { label: 'Medium', tris: 1e6 },
  high: { label: 'High', tris: 3e6 },
};

/** The surface the model is made of: the dense surface when there is one, else the map's. */
export const modelSurface = (r) => r.dense?.surface || r.surface;

const areaKey = (a) => (a ? a.map((p) => p[0].toFixed(2) + ',' + p[1].toFixed(2)).join(';') : '');

/**
 * The mesh (see mesh.js), in the map's local frame (metres east, north and up from the take-off
 * point; x and y relative to mesh.origin), with .bounds: the box it was cut from.
 */
export async function modelMesh(project, detail = 'medium', onProgress) {
  const r = project.recon, S = modelSurface(r), area = project.areaENU?.() || null;
  const key = detail + '|' + areaKey(area), c = project.cache3d?.mesh;
  if (c && c.S === S && c.key === key) return c.mesh;
  const bounds = modelBounds(S, r.coverage, area);
  if (!bounds) throw new Error('nothing is mapped to make a 3D model of');
  const small = project.mobile || project.lowMem;
  const plain = S.plane ? { plane: S.plane } : { x0: S.x0, y0: S.y0, cell: S.cell, w: S.w, h: S.h, z: S.z };
  const cov = r.coverage ? { x0: r.coverage.x0, y0: r.coverage.y0, cell: r.coverage.cell, w: r.coverage.w, h: r.coverage.h, z: r.coverage.z } : null;
  const mesh = await project.pool.run('mesh', { S: plain, cov, area, bounds, maxCells: S.plane ? 1e6 : small ? 3e6 : 9e6, maxTris: (DETAIL[detail] || DETAIL.medium).tris }, [], onProgress);
  mesh.bounds = bounds;
  (project.cache3d ||= {}).mesh = { S, key, mesh };
  return mesh;
}

/** Texture sizes: for the 3D view, and for files (larger on a computer). */
export const texSize = (project, forFile) => (forFile && !project.mobile && !project.lowMem ? { side: 8192, pixels: 48e6 } : { side: 4096, pixels: 16e6 });

/**
 * The map drawn over the box [x0, y0, x1, y1] (local frame), at the map's own detail or as fine as
 * the size allows: { canvas, x0, y1, res, w, h } (gaps grey: model files have no transparency).
 */
export async function modelTexture(project, bounds, { side, pixels }, onProgress) {
  const [x0, y0, x1, y1] = bounds, m = project.map;
  const key = bounds.join(',') + '|' + side + '|' + pixels, c = project.cache3d?.tex;
  if (c && c.map === m && c.key === key) return c.tex;
  const f = project.ds.frame, F = new LocalFrame(f.lat0, f.lon0, f.h0);
  const res = Math.max(nativeRes(m.z, f.lat0), (x1 - x0) / side, (y1 - y0) / side, Math.sqrt(((x1 - x0) * (y1 - y0)) / pixels));
  const w = Math.max(1, Math.ceil((x1 - x0) / res)), h = Math.max(1, Math.ceil((y1 - y0) / res));
  const canvas = await renderOrtho({ store: project.store, z: m.z, minZ: m.minZ }, (x, y) => F.toGeodetic(x, y, 0), { x0, y1, res, w, h }, null, { block: 512, onProgress });
  const g = canvas.getContext('2d');
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.globalCompositeOperation = 'destination-over';
  g.fillStyle = '#808080'; g.fillRect(0, 0, w, h);
  g.globalCompositeOperation = 'source-over';
  const tex = { canvas, x0, y1, res, w, h };
  if (c) { c.tex.canvas.width = c.tex.canvas.height = 0; }
  (project.cache3d ||= {}).tex = { map: m, key, tex };
  return tex;
}

/** Forget the model (a new map, or memory needed). */
export function dropModel(project) {
  const t = project.cache3d?.tex?.tex;
  if (t) t.canvas.width = t.canvas.height = 0;
  project.cache3d = null;
}

/**
 * The point cloud for the 3D view, relative to origin: the dense points with their colours, else
 * the tie points coloured by height. At most maxN (an even spread). { pos, col (RGBA), n, dense, cell }.
 */
export function modelPoints(project, origin, maxN = 3e6) {
  const r = project.recon, D = r.dense, area = project.areaENU?.() || null, inA = area ? insideFn(area) : () => true;
  const [ox, oy] = origin;
  if (D) {
    const S = D.surface, { w, cell, x0, y0 } = S, N = w * S.h;
    let n = 0;
    for (let k = 0; k < N; k++) if (D.score[k] && inA(x0 + (k % w) * cell, y0 + Math.floor(k / w) * cell)) n++;
    const keep = Math.min(n, Math.floor(maxN)), pos = new Float32Array(3 * keep), col = new Uint8Array(4 * keep);
    let m = 0, acc = 0;
    for (let k = 0; k < N && m < keep; k++) {
      if (!D.score[k]) continue;
      const x = x0 + (k % w) * cell, y = y0 + Math.floor(k / w) * cell;
      if (!inA(x, y)) continue;
      acc += keep;
      if (acc < n) continue; // an even spread when there are too many
      acc -= n;
      pos[3 * m] = x - ox; pos[3 * m + 1] = y - oy; pos[3 * m + 2] = D.z[k];
      col[4 * m] = D.rgb[3 * k]; col[4 * m + 1] = D.rgb[3 * k + 1]; col[4 * m + 2] = D.rgb[3 * k + 2]; col[4 * m + 3] = 255;
      m++;
    }
    return { pos: pos.subarray(0, 3 * m), col: col.subarray(0, 4 * m), n: m, dense: true, cell: cell * Math.sqrt(n / Math.max(1, m)) };
  }
  const P = r.points, cov = r.coverage ? heightFn(r.coverage) : () => 1, ids = [];
  for (let i = 0; i < P.n; i++) { const x = P.xyz[3 * i], y = P.xyz[3 * i + 1]; if (cov(x, y) >= 0.5 && inA(x, y)) ids.push(i); }
  const zs = ids.map((i) => P.xyz[3 * i + 2]), lo = quantile(zs, 0.01) - 3, hi = quantile(zs, 0.99) + 3;
  const lut = rampLUT(RAMPS.height), kept = ids.filter((i) => P.xyz[3 * i + 2] >= lo && P.xyz[3 * i + 2] <= hi);
  const n = kept.length, pos = new Float32Array(3 * n), col = new Uint8Array(4 * n);
  kept.forEach((i, m) => {
    const z = P.xyz[3 * i + 2], t = Math.max(0, Math.min(255, Math.round(((z - lo) / Math.max(1e-6, hi - lo)) * 255)));
    pos[3 * m] = P.xyz[3 * i] - ox; pos[3 * m + 1] = P.xyz[3 * i + 1] - oy; pos[3 * m + 2] = z;
    col[4 * m] = lut[3 * t]; col[4 * m + 1] = lut[3 * t + 1]; col[4 * m + 2] = lut[3 * t + 2]; col[4 * m + 3] = 255;
  });
  return { pos, col, n, dense: false, cell: 0.5 };
}
