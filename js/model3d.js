// The 3D model of a finished map, for the 3D view and the 3D model files, made one of two ways:
// - height map: the surface seen from above (the dense or tie-point surface) as a simplified triangle
//   mesh trimmed to the mapped ground (made in a worker), with the map drawn as its texture. Quick,
//   and right for straight-down photos, but walls and the sides of things are only slopes.
// - full 3D: a depth map for every photo (mvs.js), fused into a 3D point cloud, meshed (mesh3d.js)
//   and textured from the photos themselves (texture3d.js): walls, vehicles and overhangs where the
//   photos saw them (angled photos, orbits). Slower.
// Kept for the next use until the alignment, the map or the area changes.
import { modelBounds } from './mesh.js';
import { renderOrtho, nativeRes } from './gridmap.js';
import { LocalFrame, insideFn } from './geo.js';
import { heightFn, quantile } from './surface.js';
import { projectDSM } from './meshdsm.js';
import { RAMPS, rampLUT } from './measure.js';
import { planViews, Fusion } from './mvs.js';
import { enabledImages } from './dataset.js';
import { mapLimit } from './pool.js';
import { newScratchSession, removeScratch } from './scratch.js';
import { regionCloud } from './regions.js';
import { timingText, SF, HF } from './splat.js';
import { siteBox, photoDetail, planTiles, areaSplats, areaCloud, areaViews, ownSplats, joinParts, mergeSplats, hashText } from './areas.js';

/** Mesh detail: the triangle budget, and for full 3D the depth maps' size (long side, pixels). */
export const DETAIL = {
  low: { label: 'Low', tris: 250e3, depth: 640 },
  medium: { label: 'Medium', tris: 1e6, depth: 960 },
  high: { label: 'High', tris: 3e6, depth: 1280 },
};

/** How the model is made: 'auto' picks full 3D when at least a quarter of the photos are tilted. */
export const METHODS = {
  auto: 'Auto',
  height: 'Height map',
  full: 'Full 3D',
};
const MB = 1024 * 1024;
/** A worker job's progress (fractions only: the pool also says when a job starts). */
const frac = (fn) => (fn ? (p) => { if (typeof p === 'number') fn(p); } : null);

/** 'height' or 'full' for a method setting (see METHODS). */
export function resolveMethod(project, method = 'auto') {
  if (method === 'height' || method === 'full') return method;
  const ims = enabledImages(project.ds).filter((im) => im.aligned);
  const tilted = ims.filter((im) => im.ypr0 && im.ypr0.pitch > -70).length;
  return ims.length && tilted >= 0.25 * ims.length ? 'full' : 'height';
}

/** The surface the model is made of: the dense surface when there is one, else the map's. */
export const modelSurface = (r) => r.dense?.surface || r.surface;

const areaKey = (a) => (a ? a.map((p) => p[0].toFixed(2) + ',' + p[1].toFixed(2)).join(';') : '');

/**
 * The mesh (see mesh.js), in the map's local frame (metres east, north and up from the take-off
 * point; x and y relative to mesh.origin), with .bounds: the box it was cut from.
 */
export async function modelMesh(project, detail = 'medium', onProgress) {
  const r = project.recon, S = projectDSM(project) || modelSurface(r), area = project.areaENU?.() || null;
  const key = detail + '|' + areaKey(area), c = project.cache3d?.mesh;
  if (c && c.S === S && c.key === key) return c.mesh;
  const bounds = modelBounds(S, r.coverage, area);
  if (!bounds) throw new Error('nothing is mapped to make a 3D model of');
  const small = project.mobile || project.lowMem;
  const plain = S.plane ? { plane: S.plane } : { x0: S.x0, y0: S.y0, cell: S.cell, w: S.w, h: S.h, z: S.z };
  const cov = r.coverage ? { x0: r.coverage.x0, y0: r.coverage.y0, cell: r.coverage.cell, w: r.coverage.w, h: r.coverage.h, z: r.coverage.z } : null;
  const mesh = await project.pool.run('mesh', { S: plain, cov, area, bounds, maxCells: S.plane ? 1e6 : small ? 3e6 : 9e6, maxTris: (DETAIL[detail] || DETAIL.medium).tris }, [], frac(onProgress));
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
  const c = project.cache3d;
  for (const t of [c?.tex?.tex, c?.fullTex?.tex]) if (t) t.canvas.width = t.canvas.height = 0;
  project.cache3d = null;
}

/**
 * The model for the 3D view or a file, either way (see the top): { kind ('height' | 'full'), mesh:
 * { pos (x, y relative to origin, z), idx, uv (texture, 0..1 from its top left), nv, nt, origin,
 * bounds, step, tolerance }, tex: { canvas, w, h }, cloud (full 3D: the fused points) }.
 * onProgress(what, fraction).
 */
export async function model3D(project, { detail = 'medium', method = 'auto', forFile = false, texture = true } = {}, onProgress = () => {}) {
  if (resolveMethod(project, method) === 'full') {
    const { mesh, cloud } = await fullMesh(project, detail, onProgress);
    const tex = texture ? await fullTexture(project, mesh, texSize(project, forFile), onProgress) : null;
    return { kind: 'full', mesh: tex ? tex.mesh : mesh, tex: tex && { canvas: tex.canvas, w: tex.w, h: tex.h }, cloud };
  }
  const mesh = await modelMesh(project, detail, (p) => onProgress('Making the 3D model', p));
  if (!texture) return { kind: 'height', mesh, tex: null };
  const tex = await modelTexture(project, mesh.bounds, texSize(project, forFile), (p) => onProgress('Drawing the map onto it', p));
  // the texture's place for each corner: the map's box
  if (mesh.uvFor !== tex) {
    const [ox, oy] = mesh.origin, uv = new Float32Array(2 * mesh.nv);
    for (let i = 0; i < mesh.nv; i++) { uv[2 * i] = (mesh.pos[3 * i] + ox - tex.x0) / (tex.w * tex.res); uv[2 * i + 1] = (tex.y1 - mesh.pos[3 * i + 1] - oy) / (tex.h * tex.res); }
    mesh.uv = uv; mesh.uvFor = tex;
  }
  return { kind: 'height', mesh, tex: { canvas: tex.canvas, w: tex.w, h: tex.h } };
}

/** The photos full 3D uses: aligned, with their grey copies (made again when the project was opened from a file). */
async function photos3D(project, what, grey = true, onProgress = null) {
  const ims = enabledImages(project.ds).filter((im) => im.aligned);
  if (project.readyPhotos) await project.readyPhotos(ims, what, { grey, onProgress });
  return grey ? ims.filter((im) => (project.hasGrey ? project.hasGrey(im.id) : project.prep.has(im.id))) : ims;
}

/**
 * Full 3D's point cloud: a depth map per photo (in the workers), fused as each map and its
 * neighbours are in (see mvs.js Fusion). Points beyond 1.6 times a photo's median tie-point
 * distance (the far background of an angled photo) are left out, as is everything outside the area
 * to map. Returns { xyz, rgb, nrm, views, n, spacing }.
 */
export async function fullCloud(project, detail = 'medium', onProgress = () => {}) {
  const r = project.recon, ds = project.ds, area = project.areaENU?.() || null;
  const small = project.mobile || project.lowMem;
  const target = Math.min((DETAIL[detail] || DETAIL.medium).depth, small ? 720 : Infinity);
  const key = target + '|' + areaKey(area), c = project.cache3d?.cloud;
  // (points made before they carried their sizes are made again: their mesh could be a lattice)
  if (c && c.r === r && c.key === key && c.cloud.size) return c.cloud;
  const ims = await photos3D(project, 'Full 3D', true, onProgress);
  if (ims.length < 2) throw new Error('full 3D needs at least two aligned photos');
  const cams = ims.map((im) => ({ K: ds.cameras[im.cam].K, R: im.R, C: im.C }));
  const plan = planViews(cams, r.points.xyz, r.points.n, { maxN: small ? 4 : 5 });
  const inA = area ? insideFn(area) : null;
  const F = new Fusion(plan.map((p) => p.nb), { minViews: 2, tol: 0.01, inside: inA ? (x, y) => inA(x, y) : null });
  const N = ims.length, part = new Float64Array(N);
  let fused = 0, gpuMaps = 0;
  const t0 = performance.now();
  const tell = () => onProgress(`Depth maps (${fused} of ${N} joined)`, part.reduce((a, b) => a + b, 0) / N);
  // one fusing run at a time, each until nothing more is ready
  let chain = Promise.resolve();
  const fuseReady = () => (chain = chain.then(async () => {
    for (let list = F.ready(); list.length; list = F.ready()) {
      for (const i of list) {
        if (F.fused[i]) continue;
        F.fuse(i); fused++; tell();
        await new Promise((res) => setTimeout(res, 0)); // (the page stays responsive)
      }
    }
    F.release();
  }));
  await mapLimit(ims.map((_, i) => i), project.poolSize, async (i) => {
    const P = plan[i], im = ims[i];
    if (!P.nb.length || !(P.dmax > P.dmin)) { F.add(i, { K: cams[i].K, R: im.R, C: im.C, w: 1, h: 1, depth: new Float32Array(1), rgb: null }); part[i] = 1; await fuseReady(); return; }
    const g = project.greyArg(im.id), G = Math.max(g.w, g.h);
    const halve = G > 1.3 * target ? (G > 2.6 * target ? 2 : 1) : 0, px = (g.w * g.h) / 4 ** halve;
    // (an angled photo looks far past the subject: keep its depths to a little past the tie points')
    const cap = Math.min(P.dmax, 1.6 * P.dmed);
    const job = {
      ref: { grey: g, K: cams[i].K, R: im.R, C: im.C, file: project.files.get(im.id) },
      nbs: P.nb.map((j) => ({ grey: project.greyArg(ims[j].id), K: cams[j].K, R: ims[j].R, C: ims[j].C })),
      halve, dmin: P.dmin, dmax: cap * 1.1, zlo: P.zlo, zhi: P.zhi, gpu: !!project.gpu?.dense,
    };
    const mem = ((P.nb.length + 1) * g.w * g.h * 6 + px * 110) / MB + 30;
    const res = await project.pool.run('depth3d', job, [], frac((f) => { part[i] = f; tell(); }), mem);
    part[i] = 1;
    if (res.gpuError && project.gpu) project.gpuFailed('full 3D depth maps', res.gpuError);
    if (res.gpu) gpuMaps++;
    F.add(i, { K: res.K, R: im.R, C: im.C, w: res.w, h: res.h, depth: res.depth, rgb: res.rgb, maxDepth: cap });
    await fuseReady();
  });
  await fuseReady();
  const cloud = F.result();
  project.log?.(`Full 3D: ${N} depth maps (${gpuMaps ? (gpuMaps === N ? 'on the GPU' : `${gpuMaps} on the GPU`) : 'on the CPU'}), ${cloud.n.toLocaleString('en-GB')} points, in ${((performance.now() - t0) / 1000).toFixed(0)} s.`);
  if (cloud.n < 200) throw new Error('the photos gave too few 3D points for a full 3D model (they may not overlap enough, or see too little texture); try the height map');
  (project.cache3d ||= {}).cloud = { r, key, cloud };
  return cloud;
}

/** An even share of the cloud's points, at most `most` (the mesh needs only a few per voxel face). */
function shareOf(cloud, most) {
  if (cloud.n <= most) return { xyz: cloud.xyz, nrm: cloud.nrm, size: cloud.size || null, n: cloud.n };
  const keep = Math.floor(most), xyz = new Float32Array(3 * keep), nrm = new Int8Array(3 * keep), size = cloud.size ? new Float32Array(keep) : null;
  for (let k = 0; k < keep; k++) {
    const i = Math.floor((k * cloud.n) / keep);
    xyz.set(cloud.xyz.subarray(3 * i, 3 * i + 3), 3 * k); nrm.set(cloud.nrm.subarray(3 * i, 3 * i + 3), 3 * k);
    if (size) size[k] = cloud.size[i];
  }
  return { xyz, nrm, size, n: keep };
}

/**
 * Full 3D's mesh (in a worker): the voxel about one and a half times the points' spacing, or
 * coarser so that the mesh before simplifying is at most about three times the triangle budget.
 * Gaps in the points next to the surface are bridged (mesh3d.js bridgeGaps); guesses running off
 * past the points are left out.
 */
export async function fullMesh(project, detail = 'medium', onProgress = () => {}) {
  const cloud = await fullCloud(project, detail, onProgress);
  const maxTris = (DETAIL[detail] || DETAIL.medium).tris, c = project.cache3d?.fullMesh;
  if (c && c.cloud === cloud && c.maxTris === maxTris) return { mesh: c.mesh, cloud };
  const spacing = cloud.spacing || 0.05, area = cloud.n * spacing * spacing;
  const voxel = Math.max(1.5 * spacing, Math.sqrt((2 * area) / (3 * maxTris)));
  onProgress('Making the mesh', 0);
  const P = shareOf(cloud, Math.min(project.mobile || project.lowMem ? 2.5e6 : 10e6, Math.max(1e6, (8 * area) / (voxel * voxel))));
  // (memory: the points, the grid with its bridged gaps, the mesh before simplifying)
  const mesh = await project.pool.run('mesh3d', { P, voxel, maxTris }, [], frac((p) => onProgress('Making the mesh', p)), (P.n * 160 + 3 * maxTris * 200) / MB + 120);
  if (!mesh.nt) throw new Error('the 3D points gave no surface');
  mesh.tolerance = 0;
  (project.cache3d ||= {}).fullMesh = { cloud, maxTris, mesh };
  return { mesh, cloud };
}

/**
 * Full 3D as a closed solid, for 3D printing (STL): the surface everywhere (the coarse surface where
 * there are no points), with flat sides and base where it meets the edges of its box, at a voxel
 * coarse enough that the box's footprint has at most about 250 000 (a phone: 120 000) voxels.
 */
export async function fullSolid(project, detail = 'medium', onProgress = () => {}) {
  const cloud = await fullCloud(project, detail, onProgress);
  const maxTris = (DETAIL[detail] || DETAIL.medium).tris, c = project.cache3d?.solid;
  if (c && c.cloud === cloud && c.maxTris === maxTris) return c.mesh;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < cloud.n; i += 7) { const x = cloud.xyz[3 * i], y = cloud.xyz[3 * i + 1]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  const spacing = cloud.spacing || 0.05, area = cloud.n * spacing * spacing, small = project.mobile || project.lowMem;
  const voxel = Math.max(1.5 * spacing, Math.sqrt((2 * area) / (3 * maxTris)), Math.sqrt(((x1 - x0) * (y1 - y0)) / (small ? 1.2e5 : 2.5e5)));
  onProgress('Making the closed solid', 0);
  const P = shareOf(cloud, Math.min(small ? 2e6 : 6e6, Math.max(1e6, (8 * area) / (voxel * voxel))));
  const mesh = await project.pool.run('mesh3d', { P, voxel, maxTris, closed: true }, [], frac((p) => onProgress('Making the closed solid', p)), (P.n * 160 + 3 * maxTris * 200) / MB + 200);
  if (!mesh.nt) throw new Error('the 3D points gave no surface');
  mesh.tolerance = 0;
  (project.cache3d ||= {}).solid = { cloud, maxTris, mesh };
  return mesh;
}

/**
 * drawImage of part of an image, with the part cut back to the image (and the place it goes cut in
 * the same proportion), as the canvas standard says. Safari draws nothing at all when the part
 * reaches past an ImageBitmap's edge, as a piece of the atlas near a photo's edge (with its margin)
 * can.
 */
export function drawClipped(g, img, sx, sy, sw, sh, dx, dy, dw, dh) {
  if (!(sw > 0 && sh > 0 && dw > 0 && dh > 0)) return;
  const kx = dw / sw, ky = dh / sh;
  const x0 = Math.max(0, sx), y0 = Math.max(0, sy), x1 = Math.min(img.width, sx + sw), y1 = Math.min(img.height, sy + sh);
  if (x1 <= x0 || y1 <= y0) return;
  g.drawImage(img, x0, y0, x1 - x0, y1 - y0, dx + (x0 - sx) * kx, dy + (y0 - sy) * ky, (x1 - x0) * kx, (y1 - y0) * ky);
}

/**
 * Full 3D's texture: which photos see each triangle (the workers share the photos), the atlas plan
 * (a worker), then the atlas drawn from the photos here. Returns { mesh (with uv: its vertices are
 * copied where pieces meet), canvas, w, h }.
 */
export async function fullTexture(project, mesh, { side }, onProgress = () => {}) {
  const c = project.cache3d?.fullTex, cap = project.photoCap || 0;
  if (c && c.mesh === mesh && c.side === side && (c.cap ?? cap) === cap) return c.tex;
  // (opened from a project file without its photos: the texture it has, at the size it has)
  if (c && c.mesh === mesh && project.opened && enabledImages(project.ds).some((im) => im.aligned && !project.files.get(im.id))) return c.tex;
  const ds = project.ds, ims = await photos3D(project, 'Texturing the full 3D model', false), small = project.mobile || project.lowMem;
  const cams = ims.map((im, i) => ({ i, K: ds.cameras[im.cam].K, R: im.R, C: im.C }));
  const M = { pos: mesh.pos, idx: mesh.idx, origin: mesh.origin };
  const k = Math.max(1, Math.min(project.poolSize, Math.ceil(cams.length / 4))), shares = Array.from({ length: k }, () => []);
  cams.forEach((cm, i) => shares[i % k].push(cm));
  let got = 0;
  onProgress('Choosing a photo for each triangle', 0);
  const meshMB = (mesh.pos.byteLength + mesh.idx.byteLength) / MB;
  const parts = await Promise.all(shares.map(async (cs) => {
    const V = await project.pool.run('faceViews', { M, cams: cs, raster: small ? 512 : 800 }, [], null, meshMB * 3 + 40);
    onProgress('Choosing a photo for each triangle', ++got / (k + 1));
    return V;
  }));
  const A = await project.pool.run('atlas3d', { M, parts, cams, side }, [], null, meshMB * 8 + 80);
  // the atlas: each photo decoded once (at the atlas's scale) and its pieces copied in
  const canvas = document.createElement('canvas');
  canvas.width = A.W; canvas.height = A.H;
  const g = canvas.getContext('2d');
  g.fillStyle = '#808080'; g.fillRect(0, 0, A.W, A.H);
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
  let n = 0;
  for (const [ci, list] of A.draws) {
    const im = ims[ci], K = cams[ci].K, f = Math.min(1, A.scale * 1.25, project.capScale?.(K.w, K.h) ?? 1);
    const opt = { colorSpaceConversion: 'none', premultiplyAlpha: 'none' };
    const bmp = await createImageBitmap(project.files.get(im.id), f < 0.95 ? { ...opt, resizeWidth: Math.max(1, Math.round(K.w * f)), resizeHeight: Math.max(1, Math.round(K.h * f)), resizeQuality: 'high' } : opt);
    const fx = bmp.width / K.w, fy = bmp.height / K.h;
    for (const d of list) drawClipped(g, bmp, d.sx * fx, d.sy * fy, d.sw * fx, d.sh * fy, d.dx, d.dy, d.dw, d.dh);
    bmp.close();
    onProgress('Texturing from the photos', ++n / A.draws.length);
  }
  const tex = { mesh: { ...mesh, pos: A.pos, idx: A.idx, uv: A.uv, nv: A.nv, nt: A.nt, pieces: A.pieces }, canvas, w: A.W, h: A.H };
  if (c) c.tex.canvas.width = c.tex.canvas.height = 0;
  (project.cache3d ||= {}).fullTex = { mesh, side, tex, cap };
  return tex;
}

/**
 * The point cloud for the 3D view, relative to origin: full 3D's points (cloud), or the dense points
 * with their colours, else the tie points coloured by height. At most maxN (an even spread).
 * { pos, col (RGBA), n, dense, full, cell }.
 */
export function modelPoints(project, origin, maxN = 3e6, cloud = null) {
  const r = project.recon, D = r?.dense, area = project.scan ? null : project.areaENU?.() || null, inA = area ? insideFn(area) : () => true;
  const [ox, oy] = origin;
  if (cloud) {
    // full 3D's fused points (already cut to the area)
    const n = cloud.n, keep = Math.min(n, Math.floor(maxN)), pos = new Float32Array(3 * keep), col = new Uint8Array(4 * keep);
    let m = 0, acc = 0;
    for (let k = 0; k < n && m < keep; k++) {
      acc += keep;
      if (acc < n) continue;
      acc -= n;
      pos[3 * m] = cloud.xyz[3 * k] - ox; pos[3 * m + 1] = cloud.xyz[3 * k + 1] - oy; pos[3 * m + 2] = cloud.xyz[3 * k + 2];
      col[4 * m] = cloud.rgb[3 * k]; col[4 * m + 1] = cloud.rgb[3 * k + 1]; col[4 * m + 2] = cloud.rgb[3 * k + 2]; col[4 * m + 3] = 255;
      m++;
    }
    return { pos: pos.subarray(0, 3 * m), col: col.subarray(0, 4 * m), n: m, dense: true, full: true, cell: (cloud.spacing || 0.05) * Math.sqrt(n / Math.max(1, m)) };
  }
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

/**
 * Gaussian splats' quality: the photos' size to learn from (long side, px), training steps and most
 * splats; `phone` the same on a phone or in low-memory mode. Finer: sharper close up, but slower.
 * Speedy: Standard with Speedy-Splat's pruning (gpusplat.js PRUNE): far fewer splats, quicker to
 * train, draw and load, but less fine detail where the scene is busy. Fast fine: Fine's photo size
 * with 75% of its splats and 70% of its steps, started denser (init: the share of the most made
 * from the points) and grown where the pictures are wrong (errGrow): as sharp as Fine on the test
 * scene in about two thirds of the time, and lighter to look at.
 */
// needle-like splats shortened along the photos' line of sight at 75% of training (project.splatShorten:
// true for this, or its own { tol, floor, at }); see shortenSplats in splat.js
export const SHORTEN = { tol: 1, floor: 1, at: 0.75 };
export const SPLATS = {
  speedy: { label: 'Speedy', side: 1280, steps: 3000, maxN: 7.5e5, prune: true, phone: { side: 960, steps: 3000, maxN: 3e5 } },
  standard: { label: 'Standard', side: 1280, steps: 3000, maxN: 7.5e5, phone: { side: 960, steps: 3000, maxN: 3e5 } },
  fine: { label: 'Fine', side: 2000, steps: 7000, maxN: 2e6, phone: { side: 1440, steps: 6000, maxN: 5e5 } },
  // Adaptive retains Fast fine's image dimensions and splat budget.
  surface: { label: 'Surface refined', adaptive: true, surface: true, side: 2000, steps: 4200, maxN: 1.5e6, init: 0.6, errGrow: true, phone: { side: 1440, steps: 3600, maxN: 3.75e5 } },
  adaptivePlus: { label: 'Adaptive+', adaptive: true, plus: true, surface: true, depth: 0.12, side: 2000, steps: 4200, maxN: 1.5e6, init: 0.6, errGrow: true, phone: { side: 1440, steps: 4200, maxN: 375000 } },
  // Adaptive+ (photos paged to temporary storage: light on a phone's memory; trains in quarters too)
  // with surface training (gpusplat.js SURFACE_TRAINING): flat, solid splats lying on the surfaces,
  // for clean meshes (Save mesh); a stronger depth guide from the points
  meshReady: { label: 'Surface (for meshes)', adaptive: true, plus: true, surface: true, meshReady: true, depth: 0.2, side: 2000, steps: 4200, maxN: 1.5e6, init: 0.6, errGrow: true, phone: { side: 1440, steps: 4200, maxN: 375000 } },
  // the site in areas, each trained as Adaptive+ from the photos cropped to it (areas.js, trainTiled)
  superDetail: { label: 'Super detail', tiled: true, adaptive: true, plus: true, surface: true, depth: 0.12, side: 2000, steps: 4200, maxN: 1.5e6, init: 0.6, errGrow: true, phone: { side: 1440, steps: 4200, maxN: 375000 } },
  adaptive: { label: 'Adaptive', adaptive: true, depth: 0.12, side: 2000, steps: 4200, maxN: 1.5e6, init: 0.6, errGrow: true, phone: { side: 1440, steps: 3600, maxN: 3.75e5 } },
  fastfine: { label: 'Fast fine', side: 2000, steps: 4900, maxN: 1.5e6, init: 0.6, errGrow: true, phone: { side: 1440, steps: 4200, maxN: 3.75e5 } },
  finest: { label: 'Finest', side: 2800, steps: 12000, maxN: 3.5e6, phone: { side: 1800, steps: 10000, maxN: 8e5 } },
};
// (the photos kept as they are in memory up to this; past it, as JPEGs, made whole when used)
const PHOTO_BUDGET = { phone: 160 * MB, other: 1024 * MB };

/**
 * Gaussian splats of the scene (splat.js, trained on the GPU in a worker, gpusplat.js): from full
 * 3D's points (made first if need be) and the aligned photos. Needs WebGPU (a software one only when
 * the processing option asks for the GPU: it is very slow). Returns { S (SF floats a splat, local
 * metres), n, loss }. onProgress(what, fraction).
 */
/** The name the splats of a quality are kept under (needles shortened: '+short'). */
export const splatKey = (quality, short) => `${quality}${short ? '+short' : ''}`;
/** Its words: 'Fast fine splats (needles shortened)'. */
export const splatKeyName = (key) => { const [q, sh] = key.split('+'); return `${SPLATS[q]?.label || q} splats${sh ? ' (needles shortened)' : ''}`; };
export function splatModel(project, quality = 'standard', onProgress = () => {}, rebuild = false) {
  // (a splat file opened: its own splats, whatever the quality)
  if (project.splatFile?.placed) { const P = project.splatFile.placed; return Promise.resolve({ S: P.S, n: P.n, H: P.H }); }
  if (!SPLATS[quality]) quality = 'standard';
  // (each quality's splats are kept, and saved with the project: see projectfile.js)
  // (made at another photo size cap: made again; those from a project file are kept)
  // (with needles shortened, kept apart: 'standard+short' beside 'standard', both saved, either shown
  // again without training)
  // (a phone scan's splats: from its frames and LiDAR points, scanio.js; else the aligned photos')
  const src = project.scan || project.recon;
  const short = project.splatShorten ? 1 : 0, key = splatKey(quality, short), cap = project.photoCap || 0;
  const done = project.cache3d?.splats?.[key], sd = SPLATS[quality].tiled ? superDetailOf(project) : null;
  if (!rebuild && done && done.r === src && (done.cap ?? cap) === cap && (done.short ?? short) === short && (done.detail ?? null) === sd) return Promise.resolve(done.res);
  // (one training at a time: a second ask, from the view or a download, waits for the first)
  const c = project.cache3d?.splatRun;
  if (c && !c.done && c.r === src && c.quality === quality && c.cap === cap && c.short === short) { c.listeners.add(onProgress); return c.p; }
  const run = { r: src, quality, cap, short, listeners: new Set([onProgress]) };
  // (another quality asked for while one trains: after it, never two at once)
  const before = c?.p ? c.p.catch(() => {}) : Promise.resolve();
  run.p = before.then(() => (SPLATS[quality].tiled ? trainTiled : trainModel)(project, quality, (what, f, preview) => { for (const fn of run.listeners) fn(what, f, preview); })).then((res) => {
    if ((project.scan || project.recon) === run.r) {
      ((project.cache3d ||= {}).splats ||= {})[key] = { r: run.r, res, cap, short, detail: sd };
    }
    return res;
  });
  (project.cache3d ||= {}).splatRun = run;
  const release = () => {
    run.done = true;
    run.listeners.clear();
    if (project.cache3d?.splatRun === run) project.cache3d.splatRun = null;
  };
  run.p.then(release, release);
  return run.p;
}

/** Whether the splats of a quality (needles shortened or not) are made and kept: showing them is quick. */
export function splatMade(project, quality, short = !!project.splatShorten) {
  if (project.splatFile?.placed) return true;
  const src = project.scan || project.recon, cap = project.photoCap || 0, sh = short ? 1 : 0, d = project.cache3d?.splats?.[splatKey(quality, sh)];
  return !!(src && d && d.r === src && (d.cap ?? cap) === cap && (d.short ?? sh) === sh && (d.detail ?? null) === (SPLATS[quality]?.tiled ? superDetailOf(project) : null));
}
/** The splats training now: { quality, short (0 or 1), listeners, p } or null. */
export function splatTraining(project) {
  const c = project.cache3d?.splatRun, src = project.scan || project.recon;
  if (project.splatFile) return null;
  return c && !c.done && c.r === src ? c : null;
}
/** Whether full 3D's model (at this detail, with its texture) is made and kept: showing it is quick. */
export function fullMade(project, detail = 'medium') {
  const c = project.cache3d, D = DETAIL[detail] || DETAIL.medium, small = project.mobile || project.lowMem;
  const key = Math.min(D.depth, small ? 720 : Infinity) + '|' + areaKey(project.areaENU?.() || null);
  if (!c?.cloud || c.cloud.r !== project.recon || c.cloud.key !== key || !c.cloud.cloud?.size) return false;
  const m = c.fullMesh;
  return !!(m && m.cloud === c.cloud.cloud && m.maxTris === D.tris && c.fullTex?.mesh === m.mesh);
}

export async function trainRegion(project,region,progress){
  if(project.splatFile||splatTraining(project))throw Error('Finish training and open the original photo project first.');
  // (quarters train as Adaptive+, or with surface training when that is the generation chosen)
  return trainModel(project,project.trainingQuality==='meshReady'?'meshReady':'adaptivePlus',progress,region);
}
async function trainModel(project, quality, onProgress, region=null) {
  const st = await project.gpuStatus();
  if (!st.ok) throw new Error(`Gaussian splats need a graphics processor through WebGPU (${st.why}); it is in Chrome and Edge, and Safari 26 on iPhone, iPad and Mac`);
  if (st.software && project.processing !== 'gpu') throw new Error('Gaussian splats need a graphics processor, and this browser offers only a software one (too slow); set Processing to GPU in the options to try anyway');
  const small = project.mobile || project.lowMem, Q = SPLATS[quality] || SPLATS.standard, D = small ? Q.phone : Q;
  // (the first splats come from full 3D's points: those made already, else a medium cloud; the
  // training adds the rest)
  // (a phone scan: its LiDAR points and frames)
  const scan = project.scan, cc = project.cache3d?.cloud, ak = '|' + areaKey(scan ? null : project.areaENU?.() || null);
  const sourceCloud = scan ? scan.cloud : cc && cc.r === project.recon && cc.key.endsWith(ak) ? cc.cloud : await fullCloud(project, 'medium', onProgress);
  const cloud = region?.own ? areaCloud(sourceCloud, region) : region ? regionCloud(sourceCloud, region) : sourceCloud;
  if (region?.own && cloud.n < 64) throw Error('Too few points in this area.');
  const side = Math.min(D.side, project.photoCap || Infinity), steps = project.splatSteps || D.steps, maxN = region?.maxN || (region ? (small ? 275000 : 700000) : D.maxN), budget = project.splatBudget ?? (small ? PHOTO_BUDGET.phone : PHOTO_BUDGET.other);
  let ims = scan ? scan.views : await photos3D(project, 'Training Gaussian splats', false), ds = project.ds;
  let views = scan ? scan.views.map((v) => ({ file: v.file, K: v.K, R: v.R, C: v.C })) : ims.map((im) => ({ file: project.files.get(im.id), K: ds.cameras[im.cam].K, R: im.R, C: im.C }));
  // (an area of a super detail run: only the photos that see it well)
  if (region?.own) { const keep = areaViews(views, cloud, region); ims = keep.map((i) => ims[i]); views = keep.map((i) => views[i]); }
  if (region?.own && views.length < 2) throw Error('Too few photos see this area.');
  // the scene's size: how far the cameras are spread (or the points, for one spot)
  let cx = 0, cy = 0, cz = 0;
  for (const im of ims) { cx += im.C[0] / ims.length; cy += im.C[1] / ims.length; cz += im.C[2] / ims.length; }
  let spread = 0;
  for (const im of ims) spread = Math.max(spread, Math.hypot(im.C[0] - cx, im.C[1] - cy, im.C[2] - cz));
  const b = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (let i = 0; i < cloud.n; i += 5) for (let k = 0; k < 3; k++) { const v = cloud.xyz[3 * i + k]; if (v < b[k]) b[k] = v; if (v > b[3 + k]) b[3 + k] = v; }
  const diag = Math.hypot(b[3] - b[0], b[4] - b[1], b[5] - b[2]), m = 0.1 * diag;
  const box = [b[0] - m, b[1] - m, b[2] - m, b[3] + m, b[4] + m, b[5] + m];
  const extent = Math.max(1.1 * spread, diag / 2, 1);
  // the first splats: an even share of the points (a third of the most; Fast fine starts denser,
  // as EDGS: most of the scene in place from the first step, less left to grow)
  const first = Math.min(cloud.n, Math.floor(maxN * (Q.init || 1 / 3))), init = shareOf(cloud, first);
  const rgb = new Uint8Array(3 * init.n);
  for (let k = 0; k < init.n; k++) {
    // Match shareOf's exact index, including rounding at integer boundaries.
    const i = Math.floor((k * cloud.n) / init.n);
    rgb.set(cloud.rgb.subarray(3 * i, 3 * i + 3), 3 * k);
  }
  init.sampleRatio = cloud.n / init.n;
  init.rgb = rgb; init.spacing = cloud.spacing;
  onProgress('Training the Gaussian splats', 0);
  const t0 = performance.now();
  const decodedBudget = small ? Math.min(budget, (Q.plus ? 24 : 64) * MB) : budget;
  const photos = views.length * side * side * 0.75 * 4;
  const mem = (init.n * 60 + maxN * SF_BYTES * 4 + Math.min(photos, budget) + views.length * side * side * 0.15) / MB + 100;
  // (the screen kept on: a phone that locks itself stops the page's GPU work)
  const awake = stayAwake();
  let res;
  const session = Q.plus ? newScratchSession() : null;
  try {
    res = await project.pool.run('splat', { plus: !!Q.plus, pageSession: session?.name, decodedBudget, previewLimit: !region && project.liveSplatPreview === true ? (small ? 32768 : 98304) : 0, views, pts: init, init, side, steps, maxN, extent, box, budget, adaptive: !!Q.adaptive, surface: !!Q.surface, meshReady: !!Q.meshReady, prune: !!Q.prune, errGrow: !!Q.errGrow, depth: project.splatDepth ?? (scan && Q.adaptive ? 0.25 : Q.depth ?? 0), sh: !!(project.splatSH ?? Q.sh), crop: !!region || project.splatCrop !== false, shorten: project.splatShorten === true ? SHORTEN : project.splatShorten || null, poses: project.splatPoses ?? !!region?.own }, [], (p) => {
      const label = `Training the Gaussian splats (${Q.label.toLowerCase()})`;
      if (typeof p === 'number') onProgress(label, p);
      else if (p?.preview) onProgress(label, p.f, p.preview);
    }, mem);
  } finally {
    awake();
    if (session) {
      session.release();
      await removeScratch(session.name);
    }
  }
  if (res.pages) {
    const p=res.pages;
    project.log?.(`Adaptive+ photo cache peaked at ${(p.peak/MB).toFixed(1)} MiB. ${p.decodes} original decodes, ${p.reads} lossless disk reads, ${p.hits} memory hits. Temporary files released.`);
  }
  project.log?.(`Gaussian splats (${Q.label.toLowerCase()}): ${res.n.toLocaleString('en-GB')} from ${ims.length} photos at ${res.side || side} px${res.cropGain > 1.05 ? ` (cropped to the area: ${res.cropGain.toFixed(1)} times the detail of whole photos)` : ''}, ${steps} steps, mean difference ${(res.loss * 100).toFixed(1)}%, in ${((performance.now() - t0) / 1000).toFixed(0)} s${res.note ? ` (${res.note})` : res.backward === 'reduce' ? ' (by the slower way: this GPU refused the quicker one)' : ''}.`);
  if (Q.adaptive && res.timing) {
    const t = res.timing;
    if (Q.plus) project.log?.(`Adaptive+ applied ${t.reinforced || 0} stronger plane constraints and skipped ${t.edges || 0} conflicting neighbourhoods.`);
    project.log?.(`Adaptive refinement: ${t.clipped || 0} edge trims, ${t.flattened || 0} thickness adjustments, ${t.removed || 0} faint splats removed, ${res.detailCrops || 0} detail crops.`);
  }
  if (res.surface) {
    const { removed, flattened, fill } = res.surface;
    project.log?.(`Surface refinement: ${removed} weak splats removed, ${flattened} thickness adjustments, ${fill.length / 16} optional gap fills. Confidence estimates use the sampled camera views.`);
  }
  const ps = res.timing?.poses;
  if (ps?.photos) project.log?.(`Photo places corrected while training (${ps.photos} photos): on average ${(ps.meanM * 100).toFixed(1)} cm and ${ps.meanDeg.toFixed(3)}°, at most ${(ps.maxM * 100).toFixed(1)} cm and ${ps.maxDeg.toFixed(3)}°.`);
  const tt = timingText(res.timing);
  if (tt) project.log?.(`Gaussian splats' timings: ${tt}.`);
  return res;
}
const SF_BYTES = 64;

// ---------------- super detail: the site in areas (areas.js) ----------------

/** The super detail asked for: 'full' (the photos' own detail), 'x4' or 'x2'. */
export function superDetailOf(project) {
  const v = project.superDetail || globalThis.localStorage?.getItem('orthomapper.superDetail');
  return v === 'x2' || v === 'x4' ? v : 'full';
}
// (seconds an area took last time, for the estimate; a first guess before any)
const AREA_SECS = 'orthomapper.areaSecs';
const areaSecs = (small) => +(globalThis.localStorage?.getItem(AREA_SECS + (small ? '.phone' : '')) || (small ? 900 : 300));
// how many splats can be shown at once (more are merged for showing; the full areas stay stored)
export const SHOW_MOST = { phone: 1.5e6, other: 6e6 };
/** How many splats this device shows at once (super detail: half merged for the whole site, half full detail near the view). */
export const showMost = (project) => project.splatShowMost || ((project.mobile || project.lowMem) ? SHOW_MOST.phone : SHOW_MOST.other);
const AREA_STORE = 'om-areas-v1';

/**
 * The super detail plan for this project (areas.js planTiles): from the 3D points made already (else
 * the tie points), the aligned photos, the device's memory and the detail asked for. Returns the
 * plan with { secs (a rough time for all), small } added, or null (no alignment).
 */
export function superPlan(project, cloud = null) {
  const small = project.mobile || project.lowMem, Q = SPLATS.superDetail, D = small ? Q.phone : Q;
  const src = project.scan || project.recon;
  if (!src) return null;
  const pts = cloud || (project.scan ? project.scan.cloud : project.cache3d?.cloud?.r === project.recon ? project.cache3d.cloud.cloud : project.recon.points);
  if (!pts?.n) return null;
  const views = project.scan ? project.scan.views.map((v) => ({ K: v.K, R: v.R, C: v.C }))
    : enabledImages(project.ds).filter((im) => im.aligned).map((im) => ({ K: project.ds.cameras[im.cam].K, R: im.R, C: im.C }));
  if (views.length < 2) return null;
  const box = siteBox(pts), middle = [(box[0] + box[3]) / 2, (box[1] + box[4]) / 2, (box[2] + box[5]) / 2];
  const sides = views.map((v) => Math.max(v.K.w, v.K.h)).sort((a, b) => a - b);
  const side = Math.min(D.side, project.photoCap || Infinity);
  const plan = planTiles(box, { detail: superDetailOf(project), side, g: photoDetail(views, middle), photoSide: sides[sides.length >> 1], maxN: areaSplats(project.memMB || (small ? 2048 : 8192), D.maxN, small), maxAreas: project.superMaxAreas || 36 });
  return { ...plan, box, side, small, secs: plan.areas.length * areaSecs(small) };
}

/** The stored areas' storage (the browser's Cache Storage) and each area's address there. */
async function areaStore(sigText) {
  if (!globalThis.caches) return null;
  const cache = await caches.open(AREA_STORE), base = new URL(`./areas-v1/${sigText}/`, globalThis.location?.href || 'http://localhost/').href;
  return { cache, base, url: (id, part = 's') => `${base}${id}.${part}` };
}
async function readArea(store, id) {
  const r = await store.cache.match(store.url(id));
  if (!r) return null;
  const S = new Float32Array(await r.arrayBuffer());
  if (!S.length || S.length % SF) return null;
  const h = await store.cache.match(store.url(id, 'h'));
  const H = h ? new Float32Array(await h.arrayBuffer()) : null;
  return { S, n: S.length / SF, H: H && H.length === HF * (S.length / SF) ? H : null };
}

/**
 * Super detail: the site in areas (superPlan), each trained as Adaptive+ from only the photos that
 * see it, cropped to it, and its own splats kept and stored as it finishes (so a run stopped part
 * way, by a closed page or a crash, carries on from the next area). Shown whole when the total fits
 * what the device can show, else merged for showing (areas.js mergeSplats) with the full areas kept
 * in storage (for downloads; res.tiles says where). Returns as trainModel, with { tiles }.
 */
async function trainTiled(project, quality, onProgress) {
  const small = project.mobile || project.lowMem;
  // a denser start on a computer: the splats' first places closer to the surface
  const cloud = project.scan ? project.scan.cloud : await fullCloud(project, small ? 'medium' : 'high', (w, f, ...x) => onProgress(w, 0.06 * (f || 0), ...x));
  const plan = superPlan(project, cloud);
  if (!plan) throw Error('Super detail needs aligned photos.');
  const N = plan.areas.length, detail = superDetailOf(project), at = (k, f = 0) => 0.06 + (0.94 * (k + f)) / N;
  const ims = project.scan ? project.scan.views : enabledImages(project.ds).filter((im) => im.aligned);
  const r3 = (v) => Math.round(v * 100);
  const sigText = hashText(JSON.stringify({ v: 1, detail, side: plan.side, steps: project.splatSteps || 0, sh: !!project.splatSH, short: !!project.splatShorten, n: cloud.n,
    cams: ims.map((im) => [im.id ?? im.file?.name ?? '', ...(im.C || []).map(r3)]), areas: plan.areas.map((a) => a.own.map((v) => (Number.isFinite(v) ? r3(v) : 0))) }));
  const store = await areaStore(sigText).catch(() => null);
  // (only the latest run's areas are kept: older ones let go)
  if (store) for (const req of await store.cache.keys()) if (!req.url.startsWith(store.base)) await store.cache.delete(req);
  const most = showMost(project), keepEach = Math.floor((0.5 * most) / N);
  const shown = [], counts = [];
  let stored = !!store, total = 0, t0 = performance.now(), trained = 0, resumed = 0, loss = 0;
  const label = (k, what) => {
    const left = trained ? ((performance.now() - t0) / trained) * (N - k) : areaSecs(small) * (N - k);
    const m = Math.round(left / (trained ? 60000 : 60));
    return `Area ${k + 1} of ${N}: ${what}${m >= 1 ? ` (about ${m >= 90 ? `${Math.round(m / 6) / 10} h` : `${m} min`} left)` : ''}`;
  };
  for (let k = 0; k < N; k++) {
    const area = { ...plan.areas[k], maxN: plan.maxN };
    let part = store ? await readArea(store, area.id).catch(() => null) : null;
    if (part) resumed++;
    else {
      const t = performance.now();
      onProgress(label(k, 'starting'), at(k));
      let res;
      try {
        res = await trainModel(project, 'adaptivePlus', (what, f) => onProgress(label(k, what.replace(/^Training the Gaussian splats.*$/, 'training')), at(k, f || 0)), area);
      } catch (e) {
        // (an area with too little in it: nothing of its own)
        if (/Too few/.test(e?.message || '')) { counts.push(0); shown.push({ S: new Float32Array(0), n: 0, H: null }); continue; }
        throw e;
      }
      part = ownSplats(res.S, res.n, area.own, res.H || null);
      loss += res.loss || 0;
      trained++;
      const secs = (performance.now() - t) / 1000;
      try { globalThis.localStorage?.setItem(AREA_SECS + (small ? '.phone' : ''), String(Math.round(0.5 * areaSecs(small) + 0.5 * secs))); } catch { /* (private mode) */ }
      if (store && stored) {
        try {
          await store.cache.put(store.url(area.id), new Response(new Blob([part.S])));
          if (part.H) await store.cache.put(store.url(area.id, 'h'), new Response(new Blob([part.H])));
        } catch { stored = false; project.log?.('Super detail: the browser\'s storage is full, so the areas are kept only as shown (merged where there are too many to show).'); }
      }
    }
    counts.push(part.n); total += part.n;
    shown.push(mergeSplats(part.S, part.n, keepEach, part.H));
  }
  if (!total) throw Error('No area had enough in it to train.');
  let J = joinParts(shown), full = J.n === total;
  // (all of it fits what can be shown: the full areas back from storage)
  if (!full && total <= most && store && stored) {
    const all = [];
    for (let k = 0; k < N; k++) all.push(counts[k] ? await readArea(store, plan.areas[k].id) : { S: new Float32Array(0), n: 0, H: null });
    if (all.every(Boolean)) { J = joinParts(all); full = true; for (let k = 0; k < N; k++) shown[k] = all[k]; }
  }
  const res = { S: J.S, n: J.n, H: J.H, loss: trained ? loss / trained : 0, trained: J.n, tiles: { sig: sigText, stored, full, total, counts, shown: shown.map((p) => p.n), nx: plan.nx, ny: plan.ny, own: plan.areas.map((a) => a.own.map((v) => Math.max(-1e9, Math.min(1e9, v)))), t: plan.t, gain: plan.gain } };
  project.log?.(`Super detail: ${N} areas (${plan.nx} × ${plan.ny}), ${total.toLocaleString('en-GB')} splats at ${(plan.t * 100).toFixed(1)} cm a training pixel (${plan.gain.toFixed(1)} times one training over the whole site${plan.capped ? `; lowered to keep within ${plan.maxAreas} areas` : ''})${resumed ? `, ${resumed} areas from an earlier run` : ''}${full ? '' : `; ${J.n.toLocaleString('en-GB')} shown (merged), the full areas kept for downloads`}.`);
  return res;
}

/** One area of a super detail result, in full from storage: { S, n, H } or null. */
export async function readTiledArea(res, id) {
  const store = res.tiles?.stored ? await areaStore(res.tiles.sig) : null;
  return store ? readArea(store, id) : null;
}

/**
 * Every splat of a super detail result, area by area (from storage where they were merged for
 * showing): calls fn({ S, n, H }) for each. Else the result as it is.
 */
export async function eachTiledPart(res, fn) {
  if (!res.tiles || res.tiles.full || !res.tiles.stored) { await fn({ S: res.S, n: res.n, H: res.H || null }); return; }
  const store = await areaStore(res.tiles.sig);
  for (let id = 0; id < res.tiles.counts.length; id++) {
    if (!res.tiles.counts[id]) continue;
    const part = await readArea(store, id);
    if (!part) throw Error('A stored area is missing (browser storage cleared?): generate super detail again.');
    await fn(part);
  }
}


/**
 * Keep the screen on (the Screen Wake Lock) until the function returned is called; taken again when
 * the page comes back to the front (the browser lets it go when the page is hidden). Where there is
 * no wake lock, or it is refused (low battery), nothing happens.
 */
export function stayAwake() {
  if (typeof navigator === 'undefined' || !navigator.wakeLock || typeof document === 'undefined') return () => {};
  let lock = null, done = false;
  const take = async () => {
    if (done || document.hidden || (lock && !lock.released)) return;
    try { lock = await navigator.wakeLock.request('screen'); if (done) lock.release().catch(() => {}); } catch { /* (refused) */ }
  };
  const onShow = () => { if (!document.hidden) take(); };
  document.addEventListener('visibilitychange', onShow);
  take();
  return () => { done = true; document.removeEventListener('visibilitychange', onShow); lock?.release().catch(() => {}); };
}
