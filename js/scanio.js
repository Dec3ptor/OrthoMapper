// Phone scans in the browser (see scan.js): the Stray Scanner recording's files (a folder or a
// zip), the frames taken out of its video, and everything the splats need: { views (a JPEG, K, R,
// C each), cloud (the LiDAR points) }.
import { parseOdometry, parseCameraMatrix, poseToCam, chooseFrames, decodePNG, decodeNpy, depthMetres, chooseAxes, lidarCloud, scaleK } from './scan.js';
import { zipEntries } from './zip.js';
import { makeIntrinsics } from './camera.js';

const pathOf = (f) => f.relPath || f.webkitRelativePath || f.name;
const junk = (p) => /(^|\/)(__MACOSX|\._)/.test(p) || /(^|\/)\.DS_Store$/.test(p);

/**
 * What the files are, as a scan: { kind: 'stray', name, file(key) → Promise<Blob|null> } for a
 * scanner recording (its folder's files, or a zip of it), else null. Keys: 'odometry.csv',
 * 'camera_matrix.csv', 'rgb.mp4', 'depth/000012.png', 'confidence/000012.png'.
 */
export async function scanOf(files) {
  const list = files.filter((f) => !junk(pathOf(f)));
  const keyOf = (p) => { const s = p.split('/'); return s.length >= 2 && /^(depth|confidence)$/i.test(s[s.length - 2]) ? `${s[s.length - 2].toLowerCase()}/${s[s.length - 1]}` : s[s.length - 1].toLowerCase(); };
  const map = new Map(list.map((f) => [keyOf(pathOf(f)), f]));
  if (map.has('odometry.csv') && map.has('rgb.mp4')) {
    const top = pathOf(map.get('odometry.csv')).split('/');
    return { kind: 'stray', name: top.length > 1 ? top[top.length - 2] : 'scan', size: list.reduce((a, f) => a + f.size, 0), file: async (k) => map.get(k) || null };
  }
  const zips = list.filter((f) => /\.zip$/i.test(f.name));
  if (zips.length === 1 && list.length <= 3) {
    let ents;
    try { ents = await zipEntries(zips[0]); } catch { return null; }
    const zmap = new Map([...ents].filter(([p]) => !junk(p)).map(([p, e]) => [keyOf(p), e]));
    if (zmap.has('odometry.csv') && zmap.has('rgb.mp4')) {
      return { kind: 'stray', name: zips[0].name.replace(/\.zip$/i, ''), size: zips[0].size, file: async (k) => { const e = zmap.get(k); return e ? e.blob(/\.mp4$/.test(k) ? 'video/mp4' : '') : null; } };
    }
  }
  return null;
}

/** A video file ready to take frames from: { v, w, h, duration, frame(t) → Promise, close() }. */
export async function openVideo(blob) {
  const v = document.createElement('video');
  v.muted = true; v.playsInline = true; v.preload = 'auto';
  const url = URL.createObjectURL(blob);
  try {
    await new Promise((res, rej) => {
      const t = setTimeout(() => rej(new Error('the video did not load in 60 s')), 60000);
      v.onloadeddata = () => { clearTimeout(t); res(); };
      v.onerror = () => { clearTimeout(t); rej(new Error(`this browser could not play the video (${v.error?.message || `code ${v.error?.code}`}); the scanner records HEVC (H.265), which Safari, Edge and Chrome play on most computers with a graphics chip that decodes it`)); };
      v.src = url;
    });
  } catch (e) { URL.revokeObjectURL(url); throw e; }
  const seek = (t) => new Promise((res, rej) => {
    const timer = setTimeout(() => { v.removeEventListener('seeked', done); rej(new Error(`the video would not go to ${t.toFixed(2)} s`)); }, 20000);
    const done = () => { clearTimeout(timer); v.removeEventListener('seeked', done); res(); };
    v.addEventListener('seeked', done);
    v.currentTime = t;
  });
  return { v, w: v.videoWidth, h: v.videoHeight, duration: v.duration, seek, close() { v.removeAttribute('src'); v.load(); URL.revokeObjectURL(url); } };
}

const canvas = (w, h) => { const c = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(w, h) : Object.assign(document.createElement('canvas'), { width: w, height: h }); return [c, c.getContext('2d', { willReadFrequently: true })]; };
const toJPEG = (c, q = 0.92) => (c.convertToBlob ? c.convertToBlob({ type: 'image/jpeg', quality: q }) : new Promise((res) => c.toBlob(res, 'image/jpeg', q)));

/**
 * Read a scanner recording (scanOf's): the frames to use (`frames` of them, the steadiest spread
 * along the way), their poses and the LiDAR points. log(msg, level), progress(what, fraction),
 * check() throws when cancelled. Returns { kind, name, views: [{ file, K, R, C, t }], cloud, info }.
 */
export async function readStrayScan(src, { frames = 150, log = () => {}, progress = () => {}, check = () => {} } = {}) {
  const t0 = performance.now();
  const text = async (k) => { const b = await src.file(k); return b ? b.text() : null; };
  const rows = parseOdometry(await text('odometry.csv'));
  if (rows.length < 2) throw new Error('the recording has fewer than two camera positions (odometry.csv)');
  const cmText = await text('camera_matrix.csv'), K0 = cmText ? parseCameraMatrix(cmText) : null;
  if (!K0 && !Number.isFinite(rows[0].fx)) throw new Error('the recording has no camera intrinsics (camera_matrix.csv)');
  const Kraw = (r) => (Number.isFinite(r.fx) ? { fx: r.fx, fy: r.fy, cx: r.cx, cy: r.cy } : K0);
  const span = rows[rows.length - 1].t - rows[0].t, dt = span / (rows.length - 1);
  progress('Opening the video', 0);
  const vid = await openVideo(await src.file('rgb.mp4'));
  try {
    // the intrinsics are for the camera's picture: the video may be smaller (scaled), never turned
    const k0 = Kraw(rows[0]), s = Math.abs(vid.w / (2 * k0.cx + 1) - 1) < 0.04 ? 1 : vid.w / (2 * k0.cx + 1);
    if ((vid.w > vid.h) !== (k0.cx > k0.cy)) throw new Error(`the video is ${vid.w} × ${vid.h} but the camera's numbers are for a picture the other way round; this recording cannot be read yet`);
    const Kv = (r) => { const k = Kraw(r); return makeIntrinsics(vid.w, vid.h, ((k.fx + k.fy) / 2) * s, { cx: (k.cx + 0.5) * s - 0.5, cy: (k.cy + 0.5) * s - 0.5 }); };
    log(`Phone scan "${src.name}": ${rows.length.toLocaleString('en-GB')} frames over ${span.toFixed(1)} s (${(1 / dt).toFixed(0)} a second), video ${vid.w} × ${vid.h}${s !== 1 ? ` (the camera's numbers scaled by ${s.toFixed(3)})` : ''}, focal length ${Kv(rows[0]).f.toFixed(0)} px${Number.isFinite(rows[0].fx) ? ' (each frame its own)' : ''}.`);

    // the frames: spread along the way, the steadiest of each stretch
    const cams = rows.map((r) => poseToCam(r, 'cv'));
    const sel = chooseFrames(cams, rows.map((r) => r.t), frames, { depth: 1.5 });
    log(`Frames: the ${sel.idx.length} steadiest of ${rows.length.toLocaleString('en-GB')}, spread along the way (the camera moved ${sel.moved.toFixed(1)} m and turned ${((sel.turned * 180) / Math.PI).toFixed(0)}°).`);

    // the depth maps (and their confidence) of those frames
    const pick = sel.idx.map((k) => rows[k]);
    const name = (r) => String(Math.round(r.frame)).padStart(6, '0');
    const readMap = async (dir, r) => {
      for (const ext of ['png', 'npy']) {
        const b = await src.file(`${dir}/${name(r)}.${ext}`);
        if (b) { const u8 = new Uint8Array(await b.arrayBuffer()); return ext === 'png' ? decodePNG(u8) : decodeNpy(u8); }
      }
      return null;
    };
    const maps = [];
    let noDepth = 0;
    for (let i = 0; i < pick.length; i++) {
      check();
      const r = pick[i], dm = await readMap('depth', r), cm = dm ? await readMap('confidence', r) : null;
      if (!dm) { noDepth++; maps.push(null); continue; }
      maps.push({ row: r, w: dm.w, h: dm.h, depth: depthMetres(dm), conf: cm && cm.w === dm.w ? cm.data : null, K: scaleK(Kv(r), dm.w / vid.w) });
      if (i % 8 === 0) progress('Reading the depth maps', (i + 1) / pick.length);
    }
    const withDepth = maps.filter(Boolean);
    if (noDepth) log(`${noDepth} of the frames chosen have no depth map.`, 'warn');

    // which way round the poses' camera axes are: the one under which the depth maps agree
    let axes = 'cv', agree = null;
    if (withDepth.length >= 4) {
      const r = chooseAxes(withDepth);
      axes = r.axes; agree = r.agree;
      const best = r.agree[axes];
      log(`Depth check: frames a little apart agree on ${(best * 100).toFixed(0)}% of their LiDAR depths (camera axes ${axes === 'gl' ? "ARKit's" : 'as the app\'s'}; ${(r.agree[axes === 'gl' ? 'cv' : 'gl'] * 100).toFixed(0)}% the other way round).`, best < 0.6 ? 'warn' : 'info');
      if (best < 0.6) log('The camera positions and depths do not agree well: the phone may have lost its tracking (moving fast, plain walls, low light). The splats may come out blurred.', 'warn');
    }
    const camOf = (r) => poseToCam(r, axes);

    // the frames out of the video (a JPEG each for the splats) and their colours at the depth maps' size
    const [full, fctx] = canvas(vid.w, vid.h);
    const views = [], cloudFrames = [];
    const tStart = rows[0].t;
    for (let i = 0; i < pick.length; i++) {
      check();
      const r = pick[i];
      // (a third of a frame in: the frame's own picture, not its neighbour's)
      await vid.seek(Math.min(vid.duration - 1e-3, Math.max(0, r.t - tStart + 0.3 * dt)));
      fctx.drawImage(vid.v, 0, 0, vid.w, vid.h);
      const file = await toJPEG(full);
      const C = camOf(r);
      views.push({ file, K: Kv(r), R: C.R, C: C.C, t: r.t - tStart });
      const m = maps[i];
      if (m) {
        const [sm, sctx] = canvas(m.w, m.h);
        sctx.drawImage(full, 0, 0, m.w, m.h);
        cloudFrames.push({ ...m, ...C, rgba: sctx.getImageData(0, 0, m.w, m.h).data });
      }
      progress('Taking the frames out of the video', (i + 1) / pick.length);
    }

    // the LiDAR points: 1 cm voxels (coarser for a big space), at most 1.5 million
    let voxel = 0.01;
    if (cloudFrames.length) {
      progress('Joining the LiDAR points', 0);
      let cloud = lidarCloud(cloudFrames, { voxel });
      if (cloud.n > 1.5e6) { voxel *= Math.sqrt(cloud.n / 1.5e6); cloud = lidarCloud(cloudFrames, { voxel, maxN: 1.5e6 }); }
      log(`LiDAR points: ${cloud.n.toLocaleString('en-GB')} at ${(voxel * 100).toFixed(1)} cm from ${cloudFrames.length} depth maps (confident depths within 4.5 m, seen at least twice).`);
      if (cloud.n < 500) throw new Error('the recording\'s depth maps gave too few points to start the splats from');
      log(`Phone scan read in ${((performance.now() - t0) / 1000).toFixed(0)} s.`);
      return { kind: 'stray', name: src.name, views, cloud, info: { frames: rows.length, span, axes, agree, w: vid.w, h: vid.h, moved: sel.moved, turned: sel.turned } };
    }
    throw new Error('the recording has no depth maps (depth/ folder) for the frames chosen');
  } finally { vid.close(); }
}
