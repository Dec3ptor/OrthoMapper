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

/**
 * A video file ready to take frames from: { v, w, h, duration, seek(t) → Promise, close() }.
 * Safari on iPhone and iPad loads nothing of a video that is off the page and has never played: so
 * it goes on the page (out of sight, a few pixels), plays muted for a moment, and failing that is
 * moved to its first frame; each step waits for the pictures, and says how far it got if they do not
 * come.
 */
export async function openVideo(blob) {
  const v = document.createElement('video');
  v.muted = true; v.defaultMuted = true; v.playsInline = true; v.preload = 'auto';
  v.setAttribute('muted', ''); v.setAttribute('playsinline', ''); v.setAttribute('webkit-playsinline', '');
  Object.assign(v.style, { position: 'fixed', left: '0', bottom: '0', width: '4px', height: '4px', opacity: '0.01', pointerEvents: 'none' });
  document.body.appendChild(v);
  // (with a type: Safari will not play a blob without one)
  const url = URL.createObjectURL(blob.type ? blob : blob.slice(0, blob.size, 'video/mp4'));
  const close = () => { try { v.pause(); v.removeAttribute('src'); v.load(); } catch { /* ignore */ } v.remove(); URL.revokeObjectURL(url); };
  const state = () => `ready state ${v.readyState}, network state ${v.networkState}, ${v.videoWidth} × ${v.videoHeight}`;
  const bad = () => new Error(`this browser could not play the video (${v.error?.message || `code ${v.error?.code}`}); the scanner records HEVC (H.265), which Safari plays, and Chrome and Edge on most computers`);
  // (until one of the events, the video's error, or the time is up)
  const when = (events, ms, what) => new Promise((res, rej) => {
    const off = () => { clearTimeout(timer); for (const e of events) v.removeEventListener(e, ok); v.removeEventListener('error', no); };
    const ok = () => { off(); res(); }, no = () => { off(); rej(bad()); };
    const timer = setTimeout(() => { off(); rej(new Error(`${what} (${state()})`)); }, ms);
    for (const e of events) v.addEventListener(e, ok);
    v.addEventListener('error', no);
  });
  const sleep = (ms) => new Promise((res) => setTimeout(res, ms));
  try {
    const meta = when(['loadedmetadata'], 30000, 'the video gave no size or length in 30 s');
    v.src = url;
    v.load();
    if (v.readyState < 1) await meta; else meta.catch(() => {});
    if (v.readyState < 2) {
      // (played muted for a moment: what makes Safari on iPhone load the pictures)
      const data = when(['loadeddata', 'canplay'], 8000, 'no pictures yet');
      try { await Promise.race([v.play(), sleep(3000)]); } catch { /* not allowed (low power mode): the next way */ }
      v.pause();
      if (v.readyState < 2) await data.catch(() => {}); else data.catch(() => {});
    }
    if (v.readyState < 2) {
      // (else moved to its first frame)
      const data = when(['seeked', 'loadeddata', 'canplay'], 30000, "the video's pictures did not load in 30 s");
      v.currentTime = Math.min(0.01, (v.duration || 1) / 2);
      await data;
    }
  } catch (e) { close(); throw e; }
  const seek = async (t) => {
    if (Math.abs(v.currentTime - t) > 1e-6) { const p = when(['seeked'], 20000, `the video would not go to ${t.toFixed(2)} s`); v.currentTime = t; await p; }
    if (v.readyState < 2) await when(['loadeddata', 'canplay'], 10000, `no picture at ${t.toFixed(2)} s`);
  };
  return { v, w: v.videoWidth, h: v.videoHeight, duration: v.duration, seek, close };
}

const canvas = (w, h) => { const c = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(w, h) : Object.assign(document.createElement('canvas'), { width: w, height: h }); return [c, c.getContext('2d', { willReadFrequently: true })]; };
const toJPEG = (c, q = 0.92) => (c.convertToBlob ? c.convertToBlob({ type: 'image/jpeg', quality: q }) : new Promise((res) => c.toBlob(res, 'image/jpeg', q)));

/**
 * Read a scanner recording (scanOf's): the frames to use (`frames` of them, the steadiest spread
 * along the way), their poses and the LiDAR points. log(msg, level), progress(what, fraction),
 * check() throws when cancelled. Returns { kind, name, views: [{ file, K, R, C, t }], cloud, info }.
 */
export async function readStrayScan(src, { frames = 150, small: phone = false, log = () => {}, progress = () => {}, check = () => {} } = {}) {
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
    const dm0 = withDepth[0], [small, sctx] = dm0 ? canvas(dm0.w, dm0.h) : [null, null];
    const views = [], cloudFrames = [];
    const tStart = rows[0].t, tf = performance.now();
    let blank = 0;
    for (let i = 0; i < pick.length; i++) {
      check();
      const r = pick[i];
      // (a third of a frame in: the frame's own picture, not its neighbour's)
      await vid.seek(Math.min(vid.duration - 1e-3, Math.max(0, r.t - tStart + 0.3 * dt)));
      // (a frame not drawn yet comes out black: drawn again a moment later)
      let rgba = null;
      for (let k = 0; k < 6; k++) {
        fctx.drawImage(vid.v, 0, 0, vid.w, vid.h);
        if (!small) break;
        sctx.drawImage(full, 0, 0, small.width, small.height);
        rgba = sctx.getImageData(0, 0, small.width, small.height).data;
        let sum = 0;
        for (let q = 0; q < rgba.length; q += 4 * 97) sum += rgba[q] + rgba[q + 1] + rgba[q + 2];
        if (sum > 0) break;
        if (k === 5) blank++;
        await new Promise((res) => setTimeout(res, 150));
      }
      const file = await toJPEG(full);
      const C = camOf(r);
      views.push({ file, K: Kv(r), R: C.R, C: C.C, t: r.t - tStart });
      const m = maps[i];
      if (m) cloudFrames.push({ ...m, ...C, rgba: m.w === small.width && m.h === small.height ? rgba : null });
      progress('Taking the frames out of the video', (i + 1) / pick.length);
    }
    log(`Frames out of the video: ${views.length} in ${((performance.now() - tf) / 1000).toFixed(0)} s${blank ? `; ${blank} came out black` : ''}.`, blank ? 'warn' : 'info');

    // the LiDAR points: 1 cm voxels (coarser for a big space), at most 1.5 million (on a phone 1.5 cm,
    // 800,000)
    let voxel = phone ? 0.015 : 0.01;
    const most = phone ? 8e5 : 1.5e6;
    if (cloudFrames.length) {
      progress('Joining the LiDAR points', 0);
      let cloud = lidarCloud(cloudFrames, { voxel });
      if (cloud.n > most) { voxel *= Math.sqrt(cloud.n / most); cloud = lidarCloud(cloudFrames, { voxel, maxN: most }); }
      log(`LiDAR points: ${cloud.n.toLocaleString('en-GB')} at ${(voxel * 100).toFixed(1)} cm from ${cloudFrames.length} depth maps (confident depths within 4.5 m, seen at least twice).`);
      if (cloud.n < 500) throw new Error('the recording\'s depth maps gave too few points to start the splats from');
      log(`Phone scan read in ${((performance.now() - t0) / 1000).toFixed(0)} s.`);
      return { kind: 'stray', name: src.name, views, cloud, info: { frames: rows.length, span, axes, agree, w: vid.w, h: vid.h, moved: sel.moved, turned: sel.turned } };
    }
    throw new Error('the recording has no depth maps (depth/ folder) for the frames chosen');
  } finally { vid.close(); }
}
