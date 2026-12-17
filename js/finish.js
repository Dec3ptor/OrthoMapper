// After the alignment: photo footprints, the surface model, the coverage mask and the brightness
// balance. Runs in a worker (reconFinish), or on the page itself in low-memory mode.
import { computeFootprints, enabledImages } from './dataset.js';
import { buildSurface, fitPlane, coverageMask, heightFn } from './surface.js';
import { solveRadiometry, exposurePrior } from './color.js';
import { project, validR2 } from './camera.js';

/**
 * After recon: footprints, surface, coverage mask and brightness balance; the result the page keeps
 * ({ result, transfer } for a worker). progress({ log | trace }).
 */
export function finishAlignment({ ds, points: P, trackData, surfaceMode = 'surface', surfaceCell }, progress) {
  // ground height for footprints: low percentile of the cloud
  const zs = Array.from({ length: P.n }, (_, i) => P.xyz[3 * i + 2]).sort((a, b) => a - b);
  const groundZ = zs.length ? zs[Math.floor(zs.length * 0.1)] : ds.groundZ;
  ds.groundZ = groundZ;
  computeFootprints(ds, groundZ);
  const ims = enabledImages(ds);
  const xs = [], ys = [];
  for (const im of ims) for (const p of im.footprint || []) { xs.push(p[0]); ys.push(p[1]); }
  const bounds = { x0: Math.min(...xs) - 10, y0: Math.min(...ys) - 10, x1: Math.max(...xs) + 10, y1: Math.max(...ys) + 10 };
  const trace = (t) => progress({ trace: t });
  trace(`footprints: ${Math.round(bounds.x1 - bounds.x0)} × ${Math.round(bounds.y1 - bounds.y0)} m, ${P.n.toLocaleString()} points`);
  let surface;
  if (surfaceMode === 'plane' || P.n < 50) surface = { plane: (({ a, b, c }) => ({ a, b, c }))(fitPlane(P.xyz, P.n)), zmin: groundZ, zmax: groundZ };
  else {
    // cell from point density: ~3 points per cell, between 0.5 and 5 m
    const area = (bounds.x1 - bounds.x0) * (bounds.y1 - bounds.y0);
    const cell = surfaceCell || Math.max(0.5, Math.min(5, Math.sqrt((3 * area) / Math.max(1, P.n))));
    surface = buildSurface(P.xyz, P.n, bounds, cell, { mode: surfaceMode });
  }
  trace(`surface ${surface.w || 1} × ${surface.h || 1} cells`);
  const coverage = P.n >= 30 ? coverageMask(P.xyz, P.n, bounds, { sees: seenBy(ims.filter((im) => im.aligned), ds.cameras, surface) }) : null;
  if (coverage) trace(`coverage ${coverage.w} × ${coverage.h} cells`);
  progress({ log: 'Balancing brightness between photos…' });
  const radio = solveRadiometry(trackData, ims.filter((im) => im.aligned).map((im) => ({ id: im.id, K: ds.cameras[im.cam].K, R: im.R, prior: exposurePrior(im.meta), group: im.flight || 0 })), { trace });
  trace('brightness solved');
  const images = ds.images.map((im) => ({
    id: im.id, R: im.R, C: im.C, aligned: !!im.aligned, reproj: im.reproj, tieObs: im.tieObs, gpsShift: im.gpsShift, gpsShiftZ: im.gpsShiftZ,
    footprint: im.footprint, gsd: im.gsd, rad: radio.byId.get(im.id) || null,
  }));
  const cameras = Object.fromEntries(Object.entries(ds.cameras).map(([k, c]) => [k, c.K]));
  // a light copy of the cloud for display/export
  const pts = { n: P.n, xyz: Float32Array.from(P.xyz), err: P.err ? Float32Array.from(P.err) : null };
  trace('sending the results');
  return {
    result: { images, cameras, groundZ, bounds, surface, coverage, beta: radio.beta, radioStats: radio.stats, points: pts },
    transfer: [pts.xyz.buffer],
  };
}

function seenBy(ims, cameras, surface) {
  const hf = heightFn(surface);
  const cams = ims.map((im) => {
    const K = cameras[im.cam].K, fp = im.footprint || [];
    const xs = fp.map((p) => p[0]), ys = fp.map((p) => p[1]), pad = 0.5 * Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) || Infinity;
    return { K, R: im.R, C: im.C, r2: validR2(K), inset: 0.005 * K.w, bb: fp.length ? [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) + pad, Math.max(...ys) + pad] : null };
  });
  return (E, N) => {
    const Z = hf(E, N);
    for (const c of cams) {
      if (c.bb && (E < c.bb[0] || N < c.bb[1] || E > c.bb[2] || N > c.bb[3])) continue;
      const p = project(c.K, c.R, c.C, E, N, Z, c.r2);
      if (p && p[0] > c.inset && p[1] > c.inset && p[0] < c.K.w - c.inset && p[1] < c.K.h - c.inset) return true;
    }
    return false;
  };
}
