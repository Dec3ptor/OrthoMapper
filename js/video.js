// Videos of the 3D view: camera moves (an orbit, a flyby, …) or the viewer's own moves recorded,
// drawn frame by frame at a steady rate (so a slow phone still gives a smooth video), encoded as
// H.264 by the browser (WebCodecs) and put in an MP4 file here. Where the browser has no encoder,
// the frames are played into a MediaRecorder instead (as fast as they draw).

const DEG = Math.PI / 180;
const clampPitch = (p) => Math.min(89.5 * DEG, Math.max(3 * DEG, p));
const smooth = (t) => t * t * t * (t * (6 * t - 15) + 10); // (eased in and out, gently)
const lerp = (a, b, t) => a + (b - a) * t;

/** The moves offered: a label and a usual length (seconds). */
export const MOVES = {
  orbit: { label: 'Orbit: a full turn round', secs: 12 },
  arc: { label: 'Arc: a quarter turn', secs: 8 },
  flyby: { label: 'Flyby: a straight pass', secs: 8 },
  rise: { label: 'Rise: up and back from low down', secs: 8 },
  push: { label: 'Push in: closer', secs: 6 },
  top: { label: 'From above: a slow spin', secs: 10 },
  mine: { label: 'Your moves (recorded)', secs: 0 },
};

/**
 * Where the camera is at fraction t (0…1) of a move, from the view v0 it starts at ({ target, dist,
 * yaw, pitch }, as the 3D view keeps them; yaw turns the camera round the target). dir: 1 or −1, the
 * way round. Returns a function t → { target, dist, yaw, pitch }.
 */
export function cameraPath(kind, v0, dir = 1) {
  const T = v0.target.slice(), d0 = v0.dist, y0 = v0.yaw, p0 = clampPitch(v0.pitch);
  const at = (dist, yaw, pitch) => ({ target: T.slice(), dist, yaw, pitch: clampPitch(pitch) });
  switch (kind) {
    case 'orbit': return (t) => at(d0, y0 + dir * 2 * Math.PI * t, p0);
    case 'arc': return (t) => at(d0, y0 + dir * (Math.PI / 2) * smooth(t), p0);
    case 'flyby': {
      // a straight line past the target at the height and distance now, the camera turning to keep it in view
      const h0 = d0 * Math.cos(p0), z0 = d0 * Math.sin(p0), A = Math.tan(55 * DEG);
      return (t) => { const s = lerp(-A, A, t), hd = h0 * Math.hypot(1, s); return at(Math.hypot(hd, z0), y0 + dir * Math.atan(s), Math.atan2(z0, hd)); };
    }
    case 'rise': {
      const pa = Math.min(p0, 12 * DEG), pb = Math.min(75 * DEG, Math.max(35 * DEG, p0 + 10 * DEG));
      return (t) => { const e = smooth(t); return at(d0 * Math.exp(lerp(Math.log(0.6), Math.log(1.1), e)), y0 + dir * lerp(-20, 20, e) * DEG, lerp(pa, pb, e)); };
    }
    case 'push': {
      const pb = Math.max(12 * DEG, p0 - 15 * DEG);
      return (t) => { const e = smooth(t); return at(d0 * Math.exp(lerp(0, Math.log(0.4), e)), y0 + dir * 15 * DEG * e, lerp(p0, pb, e)); };
    }
    case 'top': return (t) => at(d0, y0 + dir * Math.PI * t, 89 * DEG);
    default: throw new Error(`no such move: ${kind}`);
  }
}

/**
 * The viewer's own moves, recorded: samples [{ t (s), target, dist, yaw, pitch }] → { secs, at(s) },
 * smoothed over about `blur` seconds either side (a hand on a screen shakes) and in between samples.
 */
export function recordedPath(samples, { blur = 0.15 } = {}) {
  if (!samples.length) throw new Error('nothing was recorded');
  const t0 = samples[0].t, S = [];
  let lastYaw = samples[0].yaw;
  for (const s of samples) {
    // (the yaw without jumps of a whole turn, the distance as its log: both blend evenly)
    let y = s.yaw;
    while (y - lastYaw > Math.PI) y -= 2 * Math.PI;
    while (y - lastYaw < -Math.PI) y += 2 * Math.PI;
    lastYaw = y;
    S.push([s.t - t0, s.target[0], s.target[1], s.target[2], Math.log(Math.max(1e-6, s.dist)), y, s.pitch]);
  }
  const secs = S[S.length - 1][0];
  const at = (t) => {
    const out = new Float64Array(6);
    let wsum = 0;
    for (const s of S) {
      const d = s[0] - t;
      if (Math.abs(d) > 3 * blur) continue;
      const w = Math.exp((-d * d) / (2 * blur * blur));
      for (let k = 0; k < 6; k++) out[k] += w * s[k + 1];
      wsum += w;
    }
    if (!(wsum > 0)) {
      // (a gap in the samples: the nearest)
      let best = S[0];
      for (const s of S) if (Math.abs(s[0] - t) < Math.abs(best[0] - t)) best = s;
      for (let k = 0; k < 6; k++) out[k] = best[k + 1];
      wsum = 1;
    }
    for (let k = 0; k < 6; k++) out[k] /= wsum;
    return { target: [out[0], out[1], out[2]], dist: Math.exp(out[3]), yaw: out[4], pitch: clampPitch(out[5]) };
  };
  return { secs, at };
}

/** The video's size in pixels: shape '16:9' | '9:16' | '1:1' | 'cinema' (2.39:1) | 'screen' (aspect: the screen's w / h), short side `short`. */
export function videoSize(shape, short, aspect = 16 / 9, max = 4096) {
  const even = (v) => Math.max(2, 2 * Math.round(v / 2));
  // (cinema: as wide as 16:9 at this size, letterboxed to 2.39:1)
  if (shape === 'cinema') { const w = Math.min(max, short * 16 / 9); return [even(w), even(w / 2.39)]; }
  const a = shape === '16:9' ? 16 / 9 : shape === '9:16' ? 9 / 16 : shape === '1:1' ? 1 : Math.max(0.2, Math.min(5, aspect || 1));
  let w = a >= 1 ? short * a : short, h = a >= 1 ? short : short / a;
  const k = Math.min(1, max / Math.max(w, h));
  return [even(w * k), even(h * k)];
}

// ---------------- MP4 ----------------
const enc = new TextEncoder();
function box(type, ...parts) {
  const len = 8 + parts.reduce((a, p) => a + p.length, 0), out = new Uint8Array(len);
  new DataView(out.buffer).setUint32(0, len);
  out.set(enc.encode(type), 4);
  let o = 8;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
const u8 = (...v) => Uint8Array.from(v);
function u16(...v) { const b = new Uint8Array(2 * v.length), d = new DataView(b.buffer); v.forEach((x, i) => d.setUint16(2 * i, x)); return b; }
function u32(...v) { const b = new Uint8Array(4 * v.length), d = new DataView(b.buffer); v.forEach((x, i) => d.setUint32(4 * i, x >>> 0)); return b; }
function i32(...v) { const b = new Uint8Array(4 * v.length), d = new DataView(b.buffer); v.forEach((x, i) => d.setInt32(4 * i, x)); return b; }
const full = (type, version, flags, ...parts) => box(type, u8(version, (flags >> 16) & 255, (flags >> 8) & 255, flags & 255), ...parts);
const MATRIX = u32(0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000);

/**
 * An MP4 file (a Uint8Array) of H.264 samples: { width, height, fps, samples: [{ data (Uint8Array,
 * length-prefixed NAL units, as WebCodecs gives with avc format 'avc'), key, cts (frame number it
 * shows at) }] in decoding order, avcC (the decoder configuration record) }. The index (moov) first,
 * so players can start before the whole file is in.
 */
export function muxMP4({ width, height, fps, samples, avcC }) {
  const n = samples.length, scale = Math.round(fps * 1000), delta = 1000; // (media time: 1/1000 of a frame)
  const movieScale = 1000, durMovie = Math.round((n / fps) * movieScale), durMedia = n * delta;
  // presentation offsets (B-frames shown after frames decoded later): when any, shifted so that none
  // is negative, and an edit list starting the film at the first frame shown
  const off = samples.map((s, i) => (s.cts ?? i) - i), shift = Math.max(0, ...off.map((o) => -o)), reorder = off.some((o) => o !== 0);
  const stts = full('stts', 0, 0, u32(1, n, delta));
  const stss = full('stss', 0, 0, u32(samples.filter((s) => s.key).length), u32(...samples.flatMap((s, i) => (s.key ? [i + 1] : []))));
  const ctts = reorder ? full('ctts', 0, 0, u32(n), u32(...off.flatMap((o) => [1, (o + shift) * delta]))) : null;
  const stsc = full('stsc', 0, 0, u32(1, 1, n, 1));
  const stsz = full('stsz', 0, 0, u32(0, n), u32(...samples.map((s) => s.data.length)));
  const name = new Uint8Array(32);
  name.set(enc.encode('\u000bOrthoMapper'.slice(0, 31)));
  const avc1 = box('avc1', new Uint8Array(6), u16(1, 0, 0), u32(0, 0, 0), u16(width, height), u32(0x00480000, 0x00480000, 0), u16(1), name, u16(0x18, 0xffff), box('avcC', avcC), box('pasp', u32(1, 1)));
  const stsd = full('stsd', 0, 0, u32(1), avc1);
  const build = (chunkAt) => {
    const stbl = box('stbl', stsd, stts, ...(ctts ? [ctts] : []), stss, stsc, stsz, full('stco', 0, 0, u32(1, chunkAt)));
    const minf = box('minf', full('vmhd', 0, 1, u16(0, 0, 0, 0)), box('dinf', full('dref', 0, 0, u32(1), full('url ', 0, 1))), stbl);
    const mdia = box('mdia', full('mdhd', 0, 0, u32(0, 0, scale, durMedia), u16(0x55c4, 0)), full('hdlr', 0, 0, u32(0), enc.encode('vide'), u32(0, 0, 0), enc.encode('VideoHandler\0')), minf);
    const edts = reorder ? box('edts', full('elst', 0, 0, u32(1, durMovie), i32(shift * delta), u16(1, 0))) : null;
    const tkhd = full('tkhd', 0, 3, u32(0, 0, 1, 0, durMovie, 0, 0), u16(0, 0, 0, 0), MATRIX, u32(width * 65536, height * 65536));
    const trak = box('trak', tkhd, ...(edts ? [edts] : []), mdia);
    const mvhd = full('mvhd', 0, 0, u32(0, 0, movieScale, durMovie, 0x10000), u16(0x100, 0), u32(0, 0), MATRIX, u32(0, 0, 0, 0, 0, 0, 2));
    return box('moov', mvhd, trak);
  };
  const ftyp = box('ftyp', enc.encode('isom'), u32(0x200), enc.encode('isomiso2avc1mp41'));
  const size = samples.reduce((a, s) => a + s.data.length, 0);
  // (the index's size does not depend on where the data starts: made once to measure, once for real)
  const moov = build(ftyp.length + build(0).length + 8);
  const out = new Uint8Array(ftyp.length + moov.length + 8 + size);
  out.set(ftyp, 0); out.set(moov, ftyp.length);
  let o = ftyp.length + moov.length;
  new DataView(out.buffer).setUint32(o, 8 + size); out.set(enc.encode('mdat'), o + 4); o += 8;
  for (const s of samples) { out.set(s.data, o); o += s.data.length; }
  return out;
}

/** The boxes of an MP4 (for the tests): [{ type, start, size, kids }] for the containers named. */
export function mp4Boxes(b, start = 0, end = b.length, into = ['moov', 'trak', 'mdia', 'minf', 'stbl', 'edts', 'dinf']) {
  const d = new DataView(b.buffer, b.byteOffset, b.byteLength), out = [];
  for (let o = start; o + 8 <= end;) {
    const size = d.getUint32(o), type = String.fromCharCode(b[o + 4], b[o + 5], b[o + 6], b[o + 7]);
    if (size < 8 || o + size > end) break;
    out.push({ type, start: o, size, kids: into.includes(type) ? mp4Boxes(b, o + 8, o + size, into) : null });
    o += size;
  }
  return out;
}

// ---------------- encoding ----------------
/** An H.264 set-up the browser's encoder takes for this size, or null (none, or no WebCodecs). */
export async function pickEncoder(width, height, fps) {
  if (typeof VideoEncoder === 'undefined' || typeof VideoFrame === 'undefined') return null;
  const px = width * height, bitrate = Math.round(Math.min(40e6, Math.max(4e6, px * fps * 0.2)));
  // (High, Main, then Baseline profile; level 4.0 for up to 1080p, 5.1 beyond)
  const lv = px > 2228224 ? '33' : '28';
  for (const p of ['6400', '4d00', '42e0']) {
    const config = { codec: `avc1.${p}${lv}`, width, height, bitrate, framerate: fps, avc: { format: 'avc' }, latencyMode: 'quality' };
    try { if ((await VideoEncoder.isConfigSupported(config)).supported) return config; } catch { /* the next */ }
  }
  return null;
}

/**
 * Frames to an MP4 Blob. config: from pickEncoder; count frames at fps; frame(i) → a VideoFrame (closed
 * here); onProgress(fraction); isCancelled() → true to stop (throws { cancelled }).
 */
export async function encodeMP4(config, { count, fps, frame, onProgress = () => {}, isCancelled = () => false }) {
  const samples = [];
  let avcC = null, failure = null, seen = 0;
  const frameUs = 1e6 / fps;
  const encoder = new VideoEncoder({
    output: (chunk, meta) => {
      if (meta?.decoderConfig?.description && !avcC) {
        const d = meta.decoderConfig.description;
        avcC = d instanceof ArrayBuffer ? new Uint8Array(d.slice(0)) : new Uint8Array(d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength));
      }
      const data = new Uint8Array(chunk.byteLength);
      chunk.copyTo(data);
      samples.push({ data, key: chunk.type === 'key', cts: Math.round(chunk.timestamp / frameUs) });
      seen++;
    },
    error: (e) => { failure = e; },
  });
  encoder.configure(config);
  try {
    for (let i = 0; i < count; i++) {
      if (failure) throw failure;
      if (isCancelled()) throw Object.assign(new Error('cancelled'), { cancelled: true });
      const f = await frame(i);
      // (a key frame every two seconds: a player can jump about)
      try { encoder.encode(f, { keyFrame: i % Math.round(2 * fps) === 0 }); } finally { f.close(); }
      while (encoder.encodeQueueSize > 3 && !failure) await new Promise((r) => setTimeout(r, 5));
      onProgress((i + 1) / count);
    }
    await encoder.flush();
    if (failure) throw failure;
  } finally { if (encoder.state !== 'closed') encoder.close(); }
  if (!avcC) throw new Error('the encoder gave no set-up for the video');
  if (seen !== count) throw new Error(`the encoder gave ${seen} of ${count} frames`);
  return new Blob([muxMP4({ width: config.width, height: config.height, fps, samples, avcC })], { type: 'video/mp4' });
}

/**
 * Without WebCodecs: the frames drawn on a canvas, recorded as they are played (MP4 where the browser
 * records that, else WebM), each held for its time (a slow frame holds the one before longer).
 * draw(i, ctx2d) draws frame i (async). Returns a Blob.
 */
export async function recordFrames({ width, height, count, fps, draw, onProgress = () => {}, isCancelled = () => false }) {
  if (typeof MediaRecorder === 'undefined') throw new Error('this browser can make no videos (it has neither a video encoder nor a recorder)');
  const c = document.createElement('canvas');
  c.width = width; c.height = height;
  const g = c.getContext('2d'), stream = c.captureStream(0), track = stream.getVideoTracks()[0];
  const mime = ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'].find((m) => MediaRecorder.isTypeSupported?.(m)) || '';
  const rec = new MediaRecorder(stream, { ...(mime ? { mimeType: mime } : {}), videoBitsPerSecond: Math.round(Math.min(20e6, width * height * fps * 0.15)) });
  const parts = [];
  rec.ondataavailable = (e) => { if (e.data.size) parts.push(e.data); };
  const done = new Promise((res) => { rec.onstop = res; });
  rec.start();
  const t0 = performance.now();
  try {
    for (let i = 0; i < count; i++) {
      if (isCancelled()) throw Object.assign(new Error('cancelled'), { cancelled: true });
      await draw(i, g);
      track.requestFrame?.();
      const wait = t0 + ((i + 1) * 1000) / fps - performance.now();
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      onProgress((i + 1) / count);
    }
  } finally { rec.stop(); }
  await done;
  return new Blob(parts, { type: (mime || 'video/webm').split(';')[0] });
}

// ---------------- camera paths (shots made of points) ----------------
/** A lens as its 35 mm focal length (mm) ↔ the vertical field of view (radians) of a 24 mm tall frame. */
export const fovOfMM = (mm) => 2 * Math.atan(12 / mm);
export const mmOfFov = (fov) => 12 / Math.tan(fov / 2);

/** The camera's place for a view { target, dist, yaw, pitch } (as the 3D view keeps it). */
export function viewEye(V) {
  const { target: t, dist: d, yaw, pitch } = V, c = Math.cos(pitch);
  return [t[0] - d * Math.sin(yaw) * c, t[1] - d * Math.cos(yaw) * c, t[2] + d * Math.sin(pitch)];
}
/** The view { target, dist, yaw, pitch, fov } of a camera at eye looking at target (pitch kept off straight down). */
export function viewFrom(eye, target, fov) {
  let dx = target[0] - eye[0], dy = target[1] - eye[1], dz = eye[2] - target[2];
  const h = Math.hypot(dx, dy), lim = Math.tan(89.8 * DEG);
  if (h < 1e-9) { dx = 0; dy = 1e-6; }
  const dist = Math.hypot(dx, dy, dz) || 1e-6;
  // (straight down: the yaw as near as can be, the look a hair off vertical)
  const pitch = Math.atan2(dz, Math.max(h, Math.abs(dz) / lim));
  return { target: target.slice(), dist, yaw: Math.atan2(dx, dy), pitch, fov };
}

/**
 * A camera path through points keys [{ t (s), eye, target, fov }] (sorted by t here): the camera and
 * what it looks at each move on a smooth curve through the points at their times (cubic Hermite,
 * tangents from the neighbours: Catmull–Rom for uneven times), the lens zooming smoothly between
 * them. It starts and stops gently. ease 'stop': it slows to a halt at every point (a pause there).
 * Returns { secs, keys, at(s) → { eye, target, fov } }.
 */
export function shotPath(keys, { ease = 'glide' } = {}) {
  const K = keys.slice().sort((a, b) => a.t - b.t);
  if (!K.length) throw new Error('the path has no points');
  const t0 = K[0].t, secs = K.at(-1).t - t0, n = K.length;
  // (monotone: the lens never zooms past either point's either side of it)
  const tangents = (get, monotone) => K.map((k, i) => {
    if (ease === 'stop' || i === 0 || i === n - 1) return get(k).map(() => 0);
    const a = get(K[i - 1]), b = get(K[i + 1]), c = get(k), dt = K[i + 1].t - K[i - 1].t || 1;
    return a.map((v, j) => {
      const m = (b[j] - v) / dt;
      if (!monotone) return m;
      const d0 = (c[j] - v) / (k.t - K[i - 1].t || 1), d1 = (b[j] - c[j]) / (K[i + 1].t - k.t || 1);
      return d0 * d1 <= 0 ? 0 : Math.sign(m) * Math.min(Math.abs(m), 3 * Math.abs(d0), 3 * Math.abs(d1));
    });
  });
  const parts = [(k) => k.eye, (k) => k.target, (k) => [Math.log(mmOfFov(k.fov))]];
  const T = parts.map((get, p) => tangents(get, p === 2));
  const at = (s) => {
    const t = Math.min(K.at(-1).t, Math.max(t0, t0 + s));
    let i = 0;
    while (i < n - 2 && t > K[i + 1].t) i++;
    if (n === 1) return { eye: K[0].eye.slice(), target: K[0].target.slice(), fov: K[0].fov };
    const a = K[i], b = K[i + 1], h = b.t - a.t || 1e-9, u = Math.min(1, Math.max(0, (t - a.t) / h));
    const h00 = 2 * u ** 3 - 3 * u * u + 1, h10 = u ** 3 - 2 * u * u + u, h01 = -2 * u ** 3 + 3 * u * u, h11 = u ** 3 - u * u;
    const out = parts.map((get, p) => { const A = get(a), B = get(b); return A.map((v, j) => h00 * v + h10 * h * T[p][i][j] + h01 * B[j] + h11 * h * T[p][i + 1][j]); });
    return { eye: out[0], target: out[1], fov: fovOfMM(Math.exp(out[2][0])) };
  };
  return { secs, keys: K, at };
}

/**
 * The points' times spread so that the camera moves at an even pace (by how far the camera and what
 * it looks at move, and how much the lens zooms), the whole length kept (or secs).
 */
export function evenTimes(keys, secs = null) {
  const K = keys.slice().sort((a, b) => a.t - b.t);
  if (K.length < 2) return K.map((k) => ({ ...k, t: 0 }));
  const total = secs ?? K.at(-1).t - K[0].t;
  const span = Math.max(1e-6, ...K.map((k) => Math.hypot(...k.eye.map((v, j) => v - K[0].eye[j]))));
  const d = K.slice(1).map((k, i) => {
    const p = K[i], move = Math.hypot(...k.eye.map((v, j) => v - p.eye[j])) + 0.5 * Math.hypot(...k.target.map((v, j) => v - p.target[j]));
    return Math.max(0.05 * span, move + span * Math.abs(Math.log(mmOfFov(k.fov) / mmOfFov(p.fov))));
  });
  const sum = d.reduce((a, b) => a + b, 0);
  let t = 0;
  return K.map((k, i) => { if (i) t += (d[i - 1] / sum) * total; return { ...k, t: i === K.length - 1 ? total : t }; });
}

/**
 * A move ({ secs, at(s) → a view }) as points of a camera path: about every `every` seconds, and
 * closer where it turns (at most 20° round a point between two: the curve through them stays round).
 */
export function pathFromMove(P, fov, every = 1.5) {
  let turn = 0, prev = P.at(0).yaw;
  for (let i = 1; i <= 60; i++) { const y = P.at((i / 60) * P.secs).yaw; turn += Math.abs(y - prev); prev = y; }
  const n = Math.max(2, Math.round(Math.max(P.secs / every, turn / (20 * DEG))) + 1), keys = [];
  for (let i = 0; i < n; i++) {
    const s = (i / (n - 1)) * P.secs, V = P.at(s);
    keys.push({ t: s, eye: viewEye(V), target: V.target.slice(), fov: V.fov || fov });
  }
  return keys;
}
