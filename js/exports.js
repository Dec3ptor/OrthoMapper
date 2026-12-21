// Downloads: GeoTIFF (EPSG:3857, tiled, overviews), PNG + world file, KMZ ground overlay,
// elevation model (UTM GeoTIFF), point cloud (LAS), map tiles (ZIP), camera positions (CSV), quality report (HTML).
import { writeTiff, deflateFloatTile } from './tiff.js';
import { writeZip } from './zip.js';
import { pxToMerc, pxToLonLat, equirectRows, MERC_MAX, worldPx, LocalFrame, toUTM, fromUTM, utmZone, utmEpsg, convexHull, pointInPolygonXY, clipConvex, insideFn, polygonAreaXY } from './geo.js';
import { heightFn } from './surface.js';
import { projectDSM } from './meshdsm.js';
import { enabledImages, timeOrder } from './dataset.js';
import { yprFromRotation } from './camera.js';
import { decodeTile } from './tiles.js';
import { writeLAS } from './las.js';
import { writeGLB, writeOBJ, writeMTL, writePLY, writeSTL, writeXYZ } from './meshio.js';
import { model3D, fullSolid, resolveMethod, splatModel, eachTiledPart } from './model3d.js';
import { SF, writeSplatPLY } from './splat.js';
import { closeSolid } from './mesh.js';

export const WKT_3857 = 'PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Mercator_1SP"],PARAMETER["central_meridian",0],PARAMETER["scale_factor",1],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],AXIS["Easting",EAST],AXIS["Northing",NORTH],EXTENSION["PROJ4","+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=m +nadgrids=@null +wktext +no_defs"]]';

export function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}

export const baseName = (project) => {
  if (project.splatFile) return project.splatFile.name.replace(/\.\w+$/, '').replace(/_gaussian_splats(_utm\d+[NS])?$/, '').replace(/[^\w.-]+/g, '_');
  const d = project.ds?.images?.[0]?.meta?.time;
  const date = d ? new Date(d).toISOString().slice(0, 10) : 'map';
  return `orthomap_${date}`;
};

/** Tiled GeoTIFF straight from the map tiles: level 0 = render zoom, overviews from lower zooms. */
export async function exportGeoTIFF(project, onProgress = () => {}) {
  const { z } = project.map;
  const [bx0, by0, bx1, by1] = project.map.bounds;
  // overview count: until the image is ≤ 512 px; origin aligned so every level maps to whole tiles
  let levels = 0;
  while (levels < z - project.map.minZ && Math.max(bx1 - bx0 + 1, by1 - by0 + 1) * 256 / 2 ** (levels + 1) >= 256) levels++;
  const A = 2 ** levels;
  const tx0 = Math.floor(bx0 / A) * A, ty0 = Math.floor(by0 / A) * A;
  const nx = Math.ceil((bx1 + 1 - tx0) / A) * A, ny = Math.ceil((by1 + 1 - ty0) / A) * A;
  const empty = await (await import('./tiff.js')).deflateTile(new Uint8ClampedArray(256 * 256 * 4), 256, 256, 4);
  const out = [];
  let total = 0, done = 0;
  for (let l = 0; l <= levels; l++) total += (nx >> l) * (ny >> l);
  for (let l = 0; l <= levels; l++) {
    const zl = z - l, ax = tx0 >> l, ay = ty0 >> l, cx = nx >> l, cy = ny >> l;
    const jobs = [];
    for (let j = 0; j < cy; j++) for (let i = 0; i < cx; i++) {
      const blob = project.store.get(zl, ax + i, ay + j);
      jobs.push(blob ? project.pool.run('tiffTile', { blob }).then((r) => { onProgress(++done / total); return r; }) : (onProgress(++done / total), null));
    }
    out.push({ width: cx * 256, height: cy * 256, tiles: await Promise.all(jobs) });
  }
  const [mx, my] = pxToMerc(tx0 * 256, ty0 * 256, z);
  const blob = writeTiff({
    width: nx * 256, height: ny * 256, tile: 256, samples: 4, bits: 8, photometric: 2, extraSamples: [2], predictor: 2,
    levels: out, emptyTile: empty, geo: { epsg: 3857, x0: mx, y0: my, res: (2 * MERC_MAX) / worldPx(z) }, software: 'OrthoMapper',
  });
  download(blob, `${baseName(project)}_3857.tif`);
  return blob.size;
}

/** Compose the map at the largest zoom that fits `maxPx` on each side. Returns { canvas, z, px0, py0 }. */
async function compose(project, maxPx, maxMP = 160) {
  const [bx0, by0, bx1, by1] = project.map.bounds;
  let z = project.map.z, s = 1;
  while (z > project.map.minZ && ((bx1 - bx0 + 1) * 256 / s > maxPx || (by1 - by0 + 1) * 256 / s > maxPx || ((bx1 - bx0 + 1) * (by1 - by0 + 1) * 65536) / (s * s) > maxMP * 1e6)) { z--; s *= 2; }
  const tx0 = Math.floor(bx0 / s), ty0 = Math.floor(by0 / s), tx1 = Math.floor(bx1 / s), ty1 = Math.floor(by1 / s);
  const W = (tx1 - tx0 + 1) * 256, H = (ty1 - ty0 + 1) * 256;
  const canvas = document.createElement('canvas');
  canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext('2d');
  for (let y = ty0; y <= ty1; y++) for (let x = tx0; x <= tx1; x++) {
    const b = project.store.get(z, x, y);
    if (!b) continue;
    const bmp = await createImageBitmap(b);
    ctx.drawImage(bmp, (x - tx0) * 256, (y - ty0) * 256);
    bmp.close();
  }
  // crop to content
  const crop = contentBox(ctx, W, H);
  const out = document.createElement('canvas');
  out.width = crop[2]; out.height = crop[3];
  out.getContext('2d').drawImage(canvas, crop[0], crop[1], crop[2], crop[3], 0, 0, crop[2], crop[3]);
  return { canvas: out, z, px0: tx0 * 256 + crop[0], py0: ty0 * 256 + crop[1] };
}

function contentBox(ctx, W, H) {
  const step = 4, a = ctx.getImageData(0, 0, W, H).data;
  let x0 = W, y0 = H, x1 = 0, y1 = 0;
  for (let y = 0; y < H; y += step) for (let x = 0; x < W; x += step) if (a[(y * W + x) * 4 + 3]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (x1 < x0) return [0, 0, W, H];
  x0 = Math.max(0, x0 - step); y0 = Math.max(0, y0 - step); x1 = Math.min(W - 1, x1 + step); y1 = Math.min(H - 1, y1 + step);
  return [x0, y0, x1 - x0 + 1, y1 - y0 + 1];
}

const toBlob = (canvas, type, q) => new Promise((res) => canvas.toBlob(res, type, q));

export async function exportPNG(project) {
  const { canvas, z, px0, py0 } = await compose(project, 16384);
  const png = await toBlob(canvas, 'image/png');
  const res = (2 * MERC_MAX) / worldPx(z);
  const [mx, my] = pxToMerc(px0, py0, z);
  const world = [res, 0, 0, -res, mx + res / 2, my - res / 2].map((v) => v.toFixed(10)).join('\n') + '\n';
  const name = baseName(project);
  const zip = await writeZip([
    { name: `${name}.png`, data: new Uint8Array(await png.arrayBuffer()) },
    { name: `${name}.pgw`, data: world },
    { name: `${name}.prj`, data: WKT_3857 },
    { name: 'README.txt', data: `Orthomosaic as PNG with a world file in EPSG:3857 (Web Mercator).\nPixel size ${res.toFixed(4)} Mercator units (zoom ${z}).\nOpen the PNG in QGIS/ArcGIS: the .pgw and .prj next to it place it on the map.\n` },
  ], { compress: false });
  download(zip, `${name}_png.zip`);
  return { z, size: zip.size, w: canvas.width, h: canvas.height };
}

export async function exportKMZ(project) {
  const { canvas: merc, z, px0, py0 } = await compose(project, 8192, 48);
  // Google Earth spreads the rows evenly in latitude: redraw each row at its latitude
  const rows = equirectRows(merc.height, py0, z);
  const canvas = document.createElement('canvas');
  canvas.width = merc.width; canvas.height = merc.height;
  const g = canvas.getContext('2d');
  for (let j = 0; j < rows.length; j++) g.drawImage(merc, 0, rows[j] - 0.5, merc.width, 1, 0, j, merc.width, 1);
  const png = await toBlob(canvas, 'image/png');
  const nw = pxToLonLat(px0, py0, z), se = pxToLonLat(px0 + canvas.width, py0 + canvas.height, z);
  const name = baseName(project);
  const kml = `<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>${name}</name>
<GroundOverlay><name>${name}</name><Icon><href>files/map.png</href></Icon>
<LatLonBox><north>${nw[1]}</north><south>${se[1]}</south><east>${se[0]}</east><west>${nw[0]}</west></LatLonBox>
</GroundOverlay></Document></kml>
`;
  const zip = await writeZip([{ name: 'doc.kml', data: kml }, { name: 'files/map.png', data: new Uint8Array(await png.arrayBuffer()) }], { mime: 'application/vnd.google-earth.kmz' });
  download(zip, `${name}.kmz`);
  return { z, size: zip.size };
}

/**
 * Elevation model in UTM metres as Float32 GeoTIFF: heights relative to the take-off point, in the
 * height system of the ground control points when the map is placed on them, or above sea level
 * when lined up with online lidar (Measure and analyse).
 */
export async function exportDSM(project) {
  const r = project.recon, ds = project.ds;
  const S = projectDSM(project) || (r.dense ? denseDSM(r.dense) : r.surface);
  const frame = new LocalFrame(ds.frame.lat0, ds.frame.lon0, ds.frame.h0);
  const zone = utmZone(frame.lat0, frame.lon0), south = frame.lat0 < 0;
  const hf = heightFn(S);
  const abs = !!r.gcp?.transform;
  // heights above sea level from a fit to online lidar, when switched on in Measure and analyse
  const ref = !abs && project.heightRef?.on && project.heightRef.r === r ? project.heightRef : null;
  const ims = enabledImages(ds).filter((im) => im.aligned && im.footprint);
  const hull = convexHull(ims.flatMap((im) => im.footprint));
  // cut to the area to map, when one is drawn
  const area = project.areaENU?.() || null, inArea = area ? insideFn(area) : () => true;
  const box = area ? clipConvex(area, hull) : hull;
  // the dense surface at its own cell size (within ~60 million pixels), else 25 cm at the finest
  const boxArea = polygonAreaXY(box.length >= 3 ? box : hull);
  const res = S.dense ? Math.max(S.cell, Math.sqrt(boxArea / 60e6)) : Math.max(0.25, S.cell || 1);
  const corners = (box.length >= 3 ? box : hull).map((p) => { const g = frame.toGeodetic(p[0], p[1], 0); const u = toUTM(g[0], g[1], zone, south); return [u.e, u.n]; });
  const E0 = Math.floor(Math.min(...corners.map((c) => c[0])) / res) * res, N1 = Math.ceil(Math.max(...corners.map((c) => c[1])) / res) * res;
  const E1 = Math.max(...corners.map((c) => c[0])), N0 = Math.min(...corners.map((c) => c[1]));
  const W = Math.ceil((E1 - E0) / res), H = Math.ceil((N1 - N0) / res);
  const tx = Math.ceil(W / 256), ty = Math.ceil(H / 256);
  const tiles = [];
  for (let j = 0; j < ty; j++) for (let i = 0; i < tx; i++) {
    const t = new Float32Array(256 * 256).fill(-9999);
    for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
      const gx = i * 256 + x, gy = j * 256 + y;
      if (gx >= W || gy >= H) continue;
      const E = E0 + (gx + 0.5) * res, N = N1 - (gy + 0.5) * res;
      const g = fromUTM(E, N, zone, south);
      const e = frame.toENU(g[0], g[1], frame.h0);
      if (!pointInPolygonXY(hull, e[0], e[1]) || !inArea(e[0], e[1])) continue;
      const z = hf(e[0], e[1]);
      // placed on ground control: heights in the GCPs' height system; else relative to take-off
      t[y * 256 + x] = abs ? frame.toGeodetic(e[0], e[1], z)[2] : ref ? z + ref.a + ref.b * e[0] + ref.c * e[1] : z;
    }
    tiles.push(await deflateFloatTile(t, 256, 256));
  }
  const blob = writeTiff({
    width: W, height: H, tile: 256, samples: 1, bits: 32, sampleFormat: 3, photometric: 1, predictor: 3,
    levels: [{ width: W, height: H, tiles }], geo: { epsg: utmEpsg(zone, south), x0: E0, y0: N1, res }, nodata: -9999, software: 'OrthoMapper',
  });
  download(blob, `${baseName(project)}_dsm_utm${zone}${south ? 'S' : 'N'}_${abs ? 'gcp_heights' : ref ? `asl_${(ref.datum || 'lidar').toLowerCase()}_lidar_fit` : 'rel_takeoff'}.tif`);
  return { size: blob.size, res, zone, abs, ref };
}

/** The dense surface as an elevation model: the measured heights, the drawing surface between them. */
function denseDSM(D) {
  if (D.dsm) return D.dsm;
  const S = D.surface, z = new Float32Array(S.w * S.h);
  for (let k = 0; k < z.length; k++) z[k] = D.score[k] ? D.z[k] : S.z[k];
  return (D.dsm = { ...S, z, dense: true });
}

/**
 * ENU (the map's local frame) to UTM metres and heights, fitted over a box: x, y affine and the
 * height of the frame's level plane quadratic (the earth's curve), from a grid of exact points.
 * Over a few km the fit is exact to well under a millimetre. Returns (E, N, z, out) => out = [x, y, h].
 */
function enuToUTM(frame, zone, south, abs, [e0, n0, e1, n1]) {
  const rows = [];
  for (let i = 0; i <= 4; i++) for (let j = 0; j <= 4; j++) {
    const E = e0 + ((e1 - e0) * i) / 4, N = n0 + ((n1 - n0) * j) / 4, g = frame.toGeodetic(E, N, 0), u = toUTM(g[0], g[1], zone, south);
    rows.push([E, N, u.e, u.n, g[2]]);
  }
  const cE = (e0 + e1) / 2, cN = (n0 + n1) / 2;
  const solve = (basis, col) => {
    const m = basis(0, 0).length, A = Array.from({ length: m }, () => new Float64Array(m + 1));
    for (const r of rows) { const b = basis(r[0] - cE, r[1] - cN); for (let a = 0; a < m; a++) { for (let c = 0; c < m; c++) A[a][c] += b[a] * b[c]; A[a][m] += b[a] * r[col]; } }
    for (let c = 0; c < m; c++) {
      let p = c; for (let q = c + 1; q < m; q++) if (Math.abs(A[q][c]) > Math.abs(A[p][c])) p = q;
      [A[c], A[p]] = [A[p], A[c]];
      for (let q = 0; q < m; q++) if (q !== c) { const f = A[q][c] / A[c][c]; for (let k = c; k <= m; k++) A[q][k] -= f * A[c][k]; }
    }
    return A.map((row, c) => row[m] / row[c]);
  };
  const lin = (x, y) => [1, x, y], quad = (x, y) => [1, x, y, x * x, x * y, y * y];
  const X = solve(lin, 2), Y = solve(lin, 3), Hq = solve(quad, 4);
  return (E, N, z, out) => {
    const x = E - cE, y = N - cN;
    out[0] = X[0] + X[1] * x + X[2] * y; out[1] = Y[0] + Y[1] * x + Y[2] * y;
    out[2] = abs ? z + Hq[0] + Hq[1] * x + Hq[2] * y + Hq[3] * x * x + Hq[4] * x * y + Hq[5] * y * y : z;
    return out;
  };
}

/**
 * Point cloud in UTM metres: the dense points, coloured, with how well the photos agreed (0–255)
 * as user data (LAS), when the map has a dense surface; else the tie points. Heights as in the
 * elevation model. Cut to the area to map, when one is drawn. format: 'las' (LAS 1.2), 'ply'
 * (binary, coordinates less a whole-metre offset, given in the file) or 'xyz' (text).
 */
export async function exportLAS(project, format = 'las', cloud = null) {
  const r = project.recon, ds = project.ds;
  const frame = new LocalFrame(ds.frame.lat0, ds.frame.lon0, ds.frame.h0);
  const zone = utmZone(frame.lat0, frame.lon0), south = frame.lat0 < 0, abs = !!r.gcp?.transform;
  const area = project.areaENU?.() || null, inArea = area ? insideFn(area) : () => true;
  const D = cloud ? null : r.dense;
  let n = 0, E, N, Z, rgb = null, user = null;
  if (cloud) {
    // full 3D's points (already cut to the area); user data: how many photos agreed on each
    n = cloud.n;
    E = new Float64Array(n); N = new Float64Array(n); Z = new Float32Array(n); rgb = cloud.rgb; user = new Uint8Array(n);
    for (let i = 0; i < n; i++) { E[i] = cloud.xyz[3 * i]; N[i] = cloud.xyz[3 * i + 1]; Z[i] = cloud.xyz[3 * i + 2]; user[i] = Math.min(255, cloud.views[i]); }
  } else if (D) {
    const S = D.surface, { w, h, cell, x0, y0 } = S;
    for (let k = 0; k < w * h; k++) if (D.score[k] && inArea(x0 + (k % w) * cell, y0 + Math.floor(k / w) * cell)) n++;
    E = new Float64Array(n); N = new Float64Array(n); Z = new Float32Array(n); rgb = new Uint8Array(3 * n); user = new Uint8Array(n);
    let m = 0;
    for (let k = 0; k < w * h; k++) {
      if (!D.score[k]) continue;
      const e = x0 + (k % w) * cell, nn = y0 + Math.floor(k / w) * cell;
      if (!inArea(e, nn)) continue;
      E[m] = e; N[m] = nn; Z[m] = D.z[k]; user[m] = D.score[k];
      rgb[3 * m] = D.rgb[3 * k]; rgb[3 * m + 1] = D.rgb[3 * k + 1]; rgb[3 * m + 2] = D.rgb[3 * k + 2];
      m++;
    }
  } else {
    const P = r.points;
    for (let i = 0; i < P.n; i++) if (inArea(P.xyz[3 * i], P.xyz[3 * i + 1])) n++;
    E = new Float64Array(n); N = new Float64Array(n); Z = new Float32Array(n);
    let m = 0;
    for (let i = 0; i < P.n; i++) if (inArea(P.xyz[3 * i], P.xyz[3 * i + 1])) { E[m] = P.xyz[3 * i]; N[m] = P.xyz[3 * i + 1]; Z[m] = P.xyz[3 * i + 2]; m++; }
  }
  let e0 = Infinity, n0 = Infinity, e1 = -Infinity, n1 = -Infinity;
  for (let i = 0; i < n; i++) { if (E[i] < e0) e0 = E[i]; if (E[i] > e1) e1 = E[i]; if (N[i] < n0) n0 = N[i]; if (N[i] > n1) n1 = N[i]; }
  const f = n ? enuToUTM(frame, zone, south, abs, [e0, n0, e1, n1]) : null, o = new Float64Array(3);
  const x = new Float64Array(n), y = new Float64Array(n), z = new Float64Array(n);
  for (let i = 0; i < n; i++) { f(E[i], N[i], Z[i], o); x[i] = o[0]; y[i] = o[1]; z[i] = o[2]; }
  const epsg = utmEpsg(zone, south);
  let blob, offset = null;
  if (format === 'ply') {
    const E0 = n ? Math.round((x[0] + x[n - 1]) / 2) : 0, N0 = n ? Math.round((y[0] + y[n - 1]) / 2) : 0, pos = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { pos[3 * i] = x[i] - E0; pos[3 * i + 1] = y[i] - N0; pos[3 * i + 2] = z[i]; }
    offset = [E0, N0];
    blob = writePLY({ pos, rgb, comments: coordNotes(zone, south, abs, offset) });
  } else if (format === 'xyz') blob = writeXYZ({ x, y, z, rgb, n });
  else blob = writeLAS({ n, x, y, z, rgb, user }, epsg);
  download(blob, `${baseName(project)}_${cloud ? '3d_points' : D ? 'dense_cloud' : 'tie_points'}_utm${zone}${south ? 'S' : 'N'}_${abs ? 'gcp_heights' : 'rel_takeoff'}.${format === 'ply' ? 'ply' : format === 'xyz' ? 'xyz' : 'las'}`);
  return { size: blob.size, n, dense: !!D, full: !!cloud, zone, south, abs, format, offset };
}

/** What a 3D file's coordinates are, for its comments and notes. */
function coordNotes(zone, south, abs, [E0, N0]) {
  return [
    'made by OrthoMapper',
    `coordinates: UTM zone ${zone}${south ? 'S' : 'N'} (EPSG:${utmEpsg(zone, south)}) in metres, less an offset of ${E0} E, ${N0} N: add it back for map coordinates`,
    `offset ${E0} ${N0} 0`,
    abs ? 'heights: in the height system of the ground control points' : 'heights: relative to the take-off point',
  ];
}

const encodeCanvas = (c, type, quality) => (c.convertToBlob ? c.convertToBlob({ type, quality }) : new Promise((res) => c.toBlob(res, type, quality)));

/**
 * The 3D model (see model3d.js: the height map with the map as its texture, or full 3D textured
 * from the photos; method 'auto', 'height' or 'full'), in UTM metres
 * less a whole-metre offset (kept in the file), so apps that hold coordinates in single precision
 * keep millimetres. format: 'glb' (glTF, Y up), 'obj' (zip of OBJ, material, JPEG texture, offset;
 * Z up), 'ply' (vertex colours, Z up) or 'stl' (no colour, Z up; a closed solid on a flat base, for
 * 3D printing: full 3D's is its own closed surface, model3d.js fullSolid). onProgress(what, fraction).
 */
export async function exportMesh(project, { format = 'glb', detail = 'medium', method = 'auto' } = {}, onProgress = () => {}) {
  const r = project.recon, fr = project.splatFile?.placed ? project.splatFile.frame : project.ds.frame;
  const frame = new LocalFrame(fr.lat0, fr.lon0, fr.h0 || 0);
  const zone = utmZone(frame.lat0, frame.lon0), south = frame.lat0 < 0, abs = !!r?.gcp?.transform, epsg = utmEpsg(zone, south);
  const M = format === 'stl' && resolveMethod(project, method) === 'full'
    ? { kind: 'full', mesh: await fullSolid(project, detail, onProgress), tex: null }
    : await model3D(project, { detail, method, forFile: format !== 'ply', texture: format !== 'stl' }, onProgress);
  const { mesh, tex } = M;
  onProgress('Writing the file', 0);
  const B = mesh.bounds, f = enuToUTM(frame, zone, south, abs, B), o = new Float64Array(3);
  f((B[0] + B[2]) / 2, (B[1] + B[3]) / 2, 0, o);
  const E0 = Math.round(o[0]), N0 = Math.round(o[1]), n = mesh.nv, [ox, oy] = mesh.origin;
  const P = new Float32Array(3 * n), uv = tex ? new Float32Array(2 * n) : null;
  for (let i = 0; i < n; i++) {
    const x = mesh.pos[3 * i] + ox, y = mesh.pos[3 * i + 1] + oy;
    f(x, y, mesh.pos[3 * i + 2], o);
    P[3 * i] = o[0] - E0; P[3 * i + 1] = o[1] - N0; P[3 * i + 2] = o[2];
    if (uv) { uv[2 * i] = mesh.uv[2 * i]; uv[2 * i + 1] = mesh.uv[2 * i + 1]; }
  }
  const notes = coordNotes(zone, south, abs, [E0, N0]);
  const base = `${baseName(project)}_3d_model_utm${zone}${south ? 'S' : 'N'}`;
  const jpeg = tex && format !== 'ply' ? new Uint8Array(await (await encodeCanvas(tex.canvas, 'image/jpeg', 0.9)).arrayBuffer()) : null;
  let blob, ext = format, floor = null;
  if (format === 'glb') {
    // glTF: x east, y up, z south (a turn about x keeps the triangles facing up)
    const G = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { G[3 * i] = P[3 * i]; G[3 * i + 1] = P[3 * i + 2]; G[3 * i + 2] = -P[3 * i + 1]; }
    blob = writeGLB({ pos: G, idx: mesh.idx, uv, image: jpeg, name: baseName(project), extras: { crs: `EPSG:${epsg}`, offset: [E0, N0, 0], axes: 'x east, y up, z south; metres', notes } });
  } else if (format === 'obj') {
    const vt = new Float32Array(uv.length);
    for (let i = 0; i < n; i++) { vt[2 * i] = uv[2 * i]; vt[2 * i + 1] = 1 - uv[2 * i + 1]; }
    const obj = new Uint8Array(await writeOBJ({ pos: P, idx: mesh.idx, uv: vt, mtl: 'model.mtl', comments: [...notes, 'axes: x east, y north, z up'] }).arrayBuffer());
    const readme = [`3D model from OrthoMapper (${M.kind === 'full' ? 'full 3D, textured from the photos' : 'height map, textured with the map'}): ${fmtInt(mesh.nt)} triangles, texture ${tex.w} × ${tex.h} px.`, '', ...notes.map((t) => '- ' + t), '- axes: x east, y north, z up (in Blender choose Z as the up axis when importing)', '', 'Files: model.obj (the mesh), model.mtl (its material), model.jpg (the texture), offset.xyz (the offset to add, as in Pix4D).', ''].join('\n');
    blob = await writeZip([
      { name: 'model.obj', data: obj }, { name: 'model.mtl', data: writeMTL('model.jpg') }, { name: 'model.jpg', data: jpeg },
      { name: 'offset.xyz', data: `${E0} ${N0} 0\n` }, { name: 'readme.txt', data: readme },
    ]);
    ext = 'zip';
  } else if (format === 'ply') {
    // vertex colours, picked from the texture
    const px = tex.canvas.getContext('2d').getImageData(0, 0, tex.w, tex.h).data, rgb = new Uint8Array(3 * n);
    for (let i = 0; i < n; i++) {
      const c = Math.min(tex.w - 1, Math.max(0, Math.floor(uv[2 * i] * tex.w))), rr = Math.min(tex.h - 1, Math.max(0, Math.floor(uv[2 * i + 1] * tex.h))), k = 4 * (rr * tex.w + c);
      rgb[3 * i] = px[k]; rgb[3 * i + 1] = px[k + 1]; rgb[3 * i + 2] = px[k + 2];
    }
    blob = writePLY({ pos: P, idx: mesh.idx, rgb, comments: [...notes, 'axes: x east, y north, z up'] });
  } else {
    // a solid: walls down from the outline to a flat base a little below the lowest point (full 3D:
    // closed already, its base at its lowest point)
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) { const z = P[3 * i + 2]; if (z < lo) lo = z; if (z > hi) hi = z; }
    floor = M.kind === 'full' ? lo : lo - Math.max(1, 0.1 * (hi - lo));
    const C = M.kind === 'full' ? { pos: P, idx: mesh.idx } : closeSolid(P, mesh.idx, floor);
    blob = writeSTL({ pos: C.pos, idx: C.idx, header: `OrthoMapper UTM${zone}${south ? 'S' : 'N'} less ${E0} E ${N0} N, metres, z up, solid` });
  }
  download(blob, `${base}.${ext}`);
  return { format, kind: M.kind, nt: mesh.nt, nv: n, size: blob.size, zone, south, epsg, offset: [E0, N0], abs, tex: tex ? [tex.w, tex.h] : null, step: mesh.step, tolerance: mesh.tolerance, base: floor };
}

/**
 * The Gaussian splats (model3d.js splatModel) as the standard splat .ply (splat.js writeSplatPLY), in
 * UTM metres less a whole-metre offset (as the 3D model), z up: the splats turned and scaled with the
 * grid there. onProgress(what, fraction).
 */
export async function exportSplats(project, { quality = 'standard' } = {}, onProgress = () => {}) {
  const r = project.recon, fr = project.splatFile?.placed ? project.splatFile.frame : project.ds.frame;
  const frame = new LocalFrame(fr.lat0, fr.lon0, fr.h0 || 0);
  const zone = utmZone(frame.lat0, frame.lon0), south = frame.lat0 < 0, abs = !!r?.gcp?.transform, epsg = utmEpsg(zone, south);
  const res = await splatModel(project, quality, onProgress), { S, n, H } = res;
  onProgress('Writing the file', 0);
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < n; i++) { const x = S[i * SF], y = S[i * SF + 1]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  const f = enuToUTM(frame, zone, south, abs, [x0, y0, x1, y1]), o = new Float64Array(3), mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  f(mx, my, 0, o);
  const E0 = Math.round(o[0]), N0 = Math.round(o[1]), e0 = o[0], n0 = o[1];
  // the grid's turn and scale here (a metre east in the frame, in the grid)
  f(mx + 1, my, 0, o);
  const turn = Math.atan2(o[1] - n0, o[0] - e0), k = Math.hypot(o[0] - e0, o[1] - n0);
  const position = (i, body, b) => {
    f(S[i * SF], S[i * SF + 1], S[i * SF + 2], o);
    body[b] = o[0] - E0; body[b + 1] = o[1] - N0; body[b + 2] = o[2];
  };
  const notes = coordNotes(zone, south, abs, [E0, N0]);
  const comments = ['Gaussian splats from OrthoMapper', ...notes, 'axes: x east, y north, z up'];
  let blob, count = n;
  if (res.tiles && !res.tiles.full && res.tiles.stored) {
    // super detail merged for showing: every splat, area by area from storage, one header for all
    const parts = [], total = res.tiles.total, withH = !!H;
    let k0 = 0;
    await eachTiledPart(res, ({ S: A, n: m, H: AH }) => {
      const at = (i, body, b) => { f(A[i * SF], A[i * SF + 1], A[i * SF + 2], o); body[b] = o[0] - E0; body[b + 1] = o[1] - N0; body[b + 2] = o[2]; };
      parts.push(writeSplatPLY(A, m, { position: at, turn, k, H: withH ? AH : null, comments, header: !k0, total }));
      k0 += m; onProgress('Writing the file', k0 / total);
    });
    blob = new Blob(parts, { type: 'application/octet-stream' }); count = total;
  } else blob = writeSplatPLY(S, n, { position, turn, k, H: H || null, comments });
  download(blob, `${baseName(project)}_gaussian_splats_utm${zone}${south ? 'S' : 'N'}.ply`);
  return { n: count, size: blob.size, zone, south, epsg, offset: [E0, N0], abs };
}

const fmtInt = (v) => Math.round(v).toLocaleString('en-GB');

export async function exportTiles(project) {
  const files = [];
  // tiles kept on the device's storage are files with no MIME type: their name ends in the format
  const ext = (b) => { const t = b.type || ({ webp: 'image/webp', jpg: 'image/jpeg' })[String(b.name || '').split('.').pop()]; return t === 'image/webp' ? 'webp' : t === 'image/jpeg' ? 'jpg' : 'png'; };
  for (const [k, b] of project.store.tiles) files.push({ name: `tiles/${k}.${ext(b)}`, data: new Uint8Array(await b.arrayBuffer()) });
  const b = project.mapBounds();
  files.push({ name: 'tiles/metadata.json', data: JSON.stringify({ scheme: 'xyz', minzoom: project.map.minZ, maxzoom: project.map.z, bounds: [b[0][1], b[0][0], b[1][1], b[1][0]], format: ext(project.store.tiles.values().next().value) }, null, 1) });
  const zip = await writeZip(files, { compress: false });
  download(zip, `${baseName(project)}_tiles.zip`);
  return { size: zip.size, count: files.length - 1 };
}

export function exportCameras(project) {
  const ds = project.ds;
  const frame = new LocalFrame(ds.frame.lat0, ds.frame.lon0, ds.frame.h0);
  const rows = [['name', 'lat', 'lon', 'height_rel_takeoff_m', 'yaw_deg', 'pitch_deg', 'roll_deg', 'aligned', 'reprojection_px', 'gps_correction_m', 'gps_lat', 'gps_lon']];
  for (const im of timeOrder(ds)) {
    const g = frame.toGeodetic(im.C[0], im.C[1], frame.h0);
    const ypr = yprFromRotation(im.R);
    rows.push([im.name, g[0].toFixed(8), g[1].toFixed(8), im.C[2].toFixed(3), ypr.yaw.toFixed(2), ypr.pitch.toFixed(2), ypr.roll.toFixed(2), im.aligned ? 1 : 0,
      im.reproj != null ? im.reproj.toFixed(3) : '', im.gpsShift != null ? im.gpsShift.toFixed(3) : '', im.meta.lat?.toFixed(8) ?? '', im.meta.lon?.toFixed(8) ?? '']);
  }
  const csv = rows.map((r) => r.map((v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : v)).join(',')).join('\n') + '\n';
  download(new Blob([csv], { type: 'text/csv' }), `${baseName(project)}_cameras.csv`);
}

/** The area to map, when only part of the flight was mapped. */
function areaRow(project, row) {
  const area = project.area ? project.areaENU() : null;
  if (!area) return '';
  const ticked = project.ds.images.filter((im) => im.enabled && im.C0), used = ticked.filter((im) => !im.outside).length;
  return row('Area mapped', `${(polygonAreaXY(area) / 10000).toFixed(2)} ha drawn; ${used} of ${ticked.length} photos used (the others do not see it)`);
}

export async function exportReport(project) {
  const a = project.analysis, r = project.recon, m = project.map;
  const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]);
  let preview = '';
  if (m) {
    const { canvas } = await compose(project, 1400, 2);
    preview = `<img alt="Map preview" src="${canvas.toDataURL('image/jpeg', 0.85)}">`;
  }
  const s = a?.summary || {};
  const row = (k, v) => `<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`;
  const flagged = a ? [...a.photos.entries()].filter(([, p]) => p.flags.length).map(([id, p]) => `<tr><td>${esc(project.ds.images[id].name)}</td><td>${p.flags.map((f) => esc(f.text)).join('; ')}</td></tr>`).join('') : '';
  const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Orthomosaic quality report</title>
<style>body{font:15px/1.45 system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em;color:#10262b}table{border-collapse:collapse;width:100%;margin:1em 0}th,td{border-bottom:1px solid #ddd;padding:4px 8px;text-align:left;vertical-align:top}th{width:40%}img{max-width:100%;border:1px solid #ccc}li.bad{color:#c62828}li.warn{color:#b86e00}li.ok{color:#1a8f3c}</style></head><body>
<h1>Orthomosaic quality report</h1><p>Generated ${new Date().toLocaleString()} by OrthoMapper.</p>${preview}
<h2>Capture</h2><table>${row('Photos (usable)', `${s.photos} (${s.usable})`)}${row('Cameras', (s.cameras || []).join(', '))}
${row('Height above ground (median)', s.agl ? `${s.agl.toFixed(1)} m` : '–')}${row('Photo ground resolution', s.gsd ? `${(s.gsd * 100).toFixed(2)} cm/px` : '–')}
${row('Area covered', s.area ? `${(s.area / 10000).toFixed(2)} ha` : '–')}${row('Front overlap (median)', a?.overlap.front != null ? `${Math.round(a.overlap.front * 100)}%` : '–')}
${row('Side overlap (median)', a?.overlap.side != null ? `${Math.round(a.overlap.side * 100)}%` : '–')}${row('Photos per ground point (median)', a?.coverage.median ?? '–')}</table>
<h2>Recommendations</h2><ul>${(a?.advice || []).map((x) => `<li class="${x.level}">${esc(x.text)}</li>`).join('')}</ul>
${r ? `<h2>Alignment</h2><table>${row('Aligned photos', `${r.aligned} of ${s.usable}`)}${row('Reprojection error (RMS)', `${r.rms.toFixed(2)} px`)}${row('Tie points', r.tracks?.tracks?.toLocaleString?.() ?? '')}${row('GPS correction (median)', `${r.gpsResidualMedian.toFixed(2)} m`)}${row('Lens model', (r.intrinsics || []).map((k) => `${k.key}: f=${k.K.f.toFixed(1)} px, k1=${k.K.k1.toFixed(4)}, k2=${k.K.k2.toFixed(4)}`).join(' | '))}</table>` : ''}
${r?.gcp ? gcpTable(r.gcp, esc, project.gcpAgreement?.()) : ''}
${project.measureReport ? project.measureReport() : ''}
${m ? `<h2>Map</h2><table>${areaRow(project, row)}${row('Zoom level', m.z)}${row('Map pixel size', `${(m.pixel * 100).toFixed(2)} cm`)}${row('Quality preset', m.preset)}${row('Tiles', project.store.count)}</table>` : ''}
${flagged ? `<h2>Flagged photos</h2><table>${flagged}</table>` : ''}
<h2>Processing log</h2><ol>${(project.logLines || []).map((l) => `<li>${esc(l)}</li>`).join('')}</ol>
</body></html>`;
  download(new Blob([html], { type: 'text/html' }), `${baseName(project)}_report.html`);
}

/** The ground control section of the report. */
function gcpTable(G, esc, A = null) {
  const cm = (v) => (v == null ? '–' : (v * 100).toFixed(1));
  const rows = G.points.map((p) => `<tr><td>${esc(p.name)}</td><td>${p.check ? 'check' : 'control'}</td><td>${p.n}</td>` +
    (p.d ? `<td>${cm(p.d[0])}</td><td>${cm(p.d[1])}</td><td>${cm(p.d[2])}</td><td>${cm(Math.hypot(p.d[0], p.d[1]))}</td><td>${p.rms.toFixed(2)}</td>` : '<td colspan="5">not marked in two aligned photos</td>') + '</tr>').join('');
  const sum = (x, label) => (x.n ? `<p>${label}: ${cm(x.xy)} cm horizontal, ${cm(x.z)} cm vertical (RMS of ${x.n}).</p>` : '');
  const T = G.transform;
  const agree = A ? `<p>Before the control points were used, the photos were placed by ${A.rtk ? 'their RTK positions' : 'their GPS'}. Compared with the survey:</p><ul>${A.notes.map((n) => `<li class="${n.level === 'good' ? 'ok' : n.level}">${esc(n.text)}</li>`).join('')}</ul>` : '';
  return `<h2>Ground control</h2>${sum(G.control, 'Control points')}${sum(G.check, 'Check points (not used to place the map)')}${agree}` +
    (T ? `<p>The photos were moved ${Math.hypot(T.shift[0], T.shift[1]).toFixed(2)} m sideways and ${T.shift[2].toFixed(2)} m up/down onto the control points${T.kind === 'similarity' ? `, turned ${T.angle.toFixed(2)}°, scale ${((T.scale - 1) * 100).toFixed(2)}%` : ''}.</p>` : '') +
    `<table><tr><th>Point</th><th>Use</th><th>Photos</th><th>East (cm)</th><th>North (cm)</th><th>Up (cm)</th><th>Horizontal (cm)</th><th>Marks (px RMS)</th></tr>${rows}</table>` +
    '<p>Errors are where the marks in the aligned photos put each point, minus its surveyed position.</p>';
}

export { decodeTile };
/** For the flight simulator: the map as one Web Mercator canvas, and the surface it was drawn on. */
export { compose as composeOrtho, denseDSM };
export const dsmOf = (r) => (r.dense ? denseDSM(r.dense) : r.surface);
