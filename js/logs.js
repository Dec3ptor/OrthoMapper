// Flight log parsers: DJI MRK (RTK/PPK timestamps), CSV exports (AirData, Flight Reader,
// dji-log-parser, Litchi), GPX, KML/KMZ tracks and DJI mission KMZ, DJI video SRT,
// plus detection of encrypted DJI .txt flight records.

const FT = 0.3048, MPH = 0.44704;
const GPS_EPOCH = Date.UTC(1980, 0, 6);
/** GPS-UTC leap seconds (valid since 2017-01-01). */
export const GPS_LEAP = 18;

export function gpsToUtcMs(week, tow) { return GPS_EPOCH + week * 604800000 + (tow - GPS_LEAP) * 1000; }

/** DJI .MRK timestamp file (Phantom 4 RTK, M3E/M3T/M3M RTK, M300/M350 with P1, Matrice 4). */
export function parseMRK(text, name = '') {
  const entries = [];
  const re = /^\s*(\d+)\s+([\d.]+)\s+\[(\d+)\]\s+(-?[\d.]+),N\s+(-?[\d.]+),E\s+(-?[\d.]+),V\s+(-?[\d.]+),Lat\s+(-?[\d.]+),Lon\s+(-?[\d.]+),Ellh\s+([\d.]+),\s*([\d.]+),\s*([\d.]+)\s+(\d+),Q/;
  for (const line of text.split(/\r?\n/)) {
    const m = re.exec(line);
    if (!m) continue;
    const e = {
      index: +m[1], tow: +m[2], week: +m[3], offN: +m[4] / 1000, offE: +m[5] / 1000, offV: +m[6] / 1000,
      lat: +m[7], lon: +m[8], ellh: +m[9], std: [+m[10], +m[11], +m[12]], q: +m[13],
    };
    e.time = gpsToUtcMs(e.week, e.tow);
    entries.push(e);
  }
  return { type: 'mrk', name, entries };
}
export const RTK_QUALITY = { 50: 'fixed', 34: 'float', 16: 'single', 0: 'none' };

/** Apply MRK antenna→camera offsets (mm, N/E/V where V is downward) to get the camera centre. */
export function mrkCameraPosition(e) {
  const mPerDegLat = 111132.92 - 559.82 * Math.cos(2 * e.lat * Math.PI / 180);
  const mPerDegLon = 111412.84 * Math.cos(e.lat * Math.PI / 180);
  return { lat: e.lat + e.offN / mPerDegLat, lon: e.lon + e.offE / mPerDegLon, h: e.ellh - e.offV };
}

// ---------- CSV ----------
export function splitCSV(text) {
  const firstLine = text.slice(0, text.indexOf('\n') + 1 || text.length);
  const counts = { ',': 0, ';': 0, '\t': 0 };
  for (const c of firstLine) if (c in counts) counts[c]++;
  const delim = Object.entries(counts).sort((a, b) => b[1] - a[1])[0][0];
  const rows = [];
  let row = [], field = '', q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) {
      if (c === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else q = false; } else field += c;
    } else if (c === '"') q = true;
    else if (c === delim) { row.push(field); field = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(field); field = '';
      if (row.length > 1 || row[0] !== '') rows.push(row);
      row = [];
    } else field += c;
  }
  if (field !== '' || row.length) { row.push(field); rows.push(row); }
  return rows;
}

function unitScale(h, kind) {
  const s = h.toLowerCase();
  if (kind === 'len') return /feet|\[ft\]|\(ft\)|_ft\b/.test(s) ? FT : 1;
  if (kind === 'speed') return /mph/.test(s) ? MPH : /km\/?h|kph/.test(s) ? 1 / 3.6 : /feet|ft\/s/.test(s) ? FT : 1;
  return 1;
}
const COLS = {
  time: [/^datetime\s*\(utc\)$/i, /^custom\.datetime/i, /gps:datetimestamp/i, /^datetime$/i, /^date\s*time$/i, /^timestamp$/i, /^time\s*\(utc\)/i, /^custom\.updatetime/i, /^custom\.date\b/i],
  relTime: [/^time\s*\(millisecond\)$/i, /^osd\.flytime/i, /^offsettime$/i, /^time\(s\)$/i, /^time$/i],
  lat: [/^latitude$/i, /^osd\.latitude/i, /^lat$/i, /gps:lat/i, /latitude/i],
  lon: [/^longitude$/i, /^osd\.longitude/i, /^lon$/i, /^lng$/i, /gps:long/i, /longitude/i],
  hRel: [/^height_above_takeoff/i, /^osd\.height\b/i, /^altitude\s*\(/i, /^altitude$/i, /^height$/i, /relative.?alt/i],
  hAbs: [/^altitude_above_sealevel/i, /^osd\.altitude/i, /gps:heightmsl/i, /^altitude_msl/i],
  yaw: [/^compass_heading/i, /^osd\.yaw/i, /^yaw/i, /heading/i],
  gimbalYaw: [/^gimbal_heading/i, /^gimbal\.yaw\b/i, /gimbal.?yaw/i],
  gimbalPitch: [/^gimbal_pitch/i, /^gimbal\.pitch\b/i, /gimbal.?pitch/i],
  speed: [/^speed\s*\(/i, /^osd\.hspeed/i, /^speed$/i, /ground.?speed/i],
  photo: [/^isphoto$/i, /^camera\.isphoto/i, /istakingphoto/i, /isshootingsinglephoto/i, /^photo$/i],
};
function findCol(headers, kind) {
  for (const re of COLS[kind]) { const i = headers.findIndex((h) => re.test(h.trim())); if (i >= 0) return i; }
  return -1;
}
function parseTime(s) {
  if (!s) return NaN;
  s = s.trim();
  if (/^\d{4}[-/]\d\d[-/]\d\d[ T]\d\d:\d\d/.test(s)) {
    const iso = s.replace(/\//g, '-').replace(' ', 'T');
    const hasZone = /[zZ]|[+-]\d\d:?\d\d$/.test(iso);
    return Date.parse(hasZone ? iso : iso + 'Z');
  }
  const m = /^(\d\d?)\/(\d\d?)\/(\d{4})\s+(\d\d?):(\d\d):(\d\d)(?:[.,](\d+))?\s*(AM|PM)?/i.exec(s);
  if (m) {
    let h = +m[4]; if (m[8]) { if (/pm/i.test(m[8]) && h < 12) h += 12; if (/am/i.test(m[8]) && h === 12) h = 0; }
    return Date.UTC(+m[3], +m[1] - 1, +m[2], h, +m[5], +m[6], m[7] ? parseFloat('0.' + m[7]) * 1000 : 0);
  }
  return NaN;
}

/** Flight log CSV → track. */
export function parseCSVLog(text, name = '') {
  const rows = splitCSV(text.replace(/^\uFEFF/, ''));
  // header may not be the first row (some exporters add a preamble)
  let hi = rows.findIndex((r) => findCol(r, 'lat') >= 0 && findCol(r, 'lon') >= 0);
  if (hi < 0) return null;
  const H = rows[hi].map((h) => h.trim());
  const ci = Object.fromEntries(Object.keys(COLS).map((k) => [k, findCol(H, k)]));
  if (ci.gimbalYaw === ci.yaw) ci.yaw = -1;
  const sc = { hRel: ci.hRel >= 0 ? unitScale(H[ci.hRel], 'len') : 1, hAbs: ci.hAbs >= 0 ? unitScale(H[ci.hAbs], 'len') : 1, speed: ci.speed >= 0 ? unitScale(H[ci.speed], 'speed') : 1 };
  const relScale = ci.relTime >= 0 && /milli|ms/i.test(H[ci.relTime]) ? 1 : 1000;
  const pts = [];
  let lastPhoto = 0, photos = 0;
  for (let r = hi + 1; r < rows.length; r++) {
    const row = rows[r];
    const lat = parseFloat(row[ci.lat]), lon = parseFloat(row[ci.lon]);
    if (!isFinite(lat) || !isFinite(lon) || (lat === 0 && lon === 0) || Math.abs(lat) > 90) continue;
    const p = { lat, lon };
    if (ci.time >= 0) { const t = parseTime(row[ci.time]); if (isFinite(t)) p.t = t; }
    if (ci.relTime >= 0) { const t = parseFloat(row[ci.relTime]); if (isFinite(t)) p.rt = t * relScale; }
    const f = (k) => { if (ci[k] < 0) return; const v = parseFloat(row[ci[k]]); if (isFinite(v)) p[k] = v * (sc[k] || 1); };
    f('hRel'); f('hAbs'); f('yaw'); f('gimbalYaw'); f('gimbalPitch'); f('speed');
    if (ci.photo >= 0) {
      const v = String(row[ci.photo]).trim().toLowerCase();
      const on = v === '1' || v === 'true' || v === 'yes';
      if (on && !lastPhoto) { p.photo = true; photos++; }
      lastPhoto = on;
    }
    pts.push(p);
  }
  if (!pts.length) return null;
  return { type: 'track', name, points: pts, photos, source: 'csv', columns: Object.fromEntries(Object.entries(ci).filter(([, v]) => v >= 0).map(([k, v]) => [k, H[v]])) };
}

// ---------- XML-ish formats ----------
export function parseGPX(text, name = '') {
  const pts = [];
  const re = /<(trkpt|rtept|wpt)\b([^>]*)>([\s\S]*?)<\/\1>|<(trkpt|rtept|wpt)\b([^>]*)\/>/g;
  let m;
  while ((m = re.exec(text))) {
    const attrs = m[2] || m[5] || '', body = m[3] || '';
    const lat = parseFloat((/lat="([^"]+)"/.exec(attrs) || [])[1]), lon = parseFloat((/lon="([^"]+)"/.exec(attrs) || [])[1]);
    if (!isFinite(lat) || !isFinite(lon)) continue;
    const p = { lat, lon };
    const ele = /<ele>([^<]+)<\/ele>/.exec(body); if (ele) p.hAbs = parseFloat(ele[1]);
    const t = /<time>([^<]+)<\/time>/.exec(body); if (t) p.t = Date.parse(t[1]);
    pts.push(p);
  }
  return pts.length ? { type: 'track', name, points: pts, source: 'gpx' } : null;
}

export function parseKML(text, name = '') {
  // DJI WPML mission?
  if (/wpml:/.test(text) && /<Placemark/.test(text)) {
    const pts = [];
    const re = /<Placemark>([\s\S]*?)<\/Placemark>/g;
    let m;
    while ((m = re.exec(text))) {
      const c = /<coordinates>\s*([-\d.]+),([-\d.]+)/.exec(m[1]);
      if (!c) continue;
      const h = /<wpml:(?:executeHeight|height)>([-\d.]+)/.exec(m[1]);
      pts.push({ lon: +c[1], lat: +c[2], hRel: h ? +h[1] : undefined });
    }
    return pts.length ? { type: 'mission', name, points: pts, source: 'wpml' } : null;
  }
  const pts = [];
  // gx:Track
  const whens = [...text.matchAll(/<when>([^<]+)<\/when>/g)].map((x) => Date.parse(x[1]));
  const coords = [...text.matchAll(/<gx:coord>([^<]+)<\/gx:coord>/g)].map((x) => x[1].trim().split(/\s+/).map(Number));
  if (coords.length) {
    coords.forEach((c, i) => pts.push({ lon: c[0], lat: c[1], hAbs: c[2], t: whens[i] }));
  } else {
    for (const m of text.matchAll(/<LineString>[\s\S]*?<coordinates>([\s\S]*?)<\/coordinates>/g)) {
      for (const tok of m[1].trim().split(/\s+/)) {
        const c = tok.split(',').map(Number);
        if (c.length >= 2 && isFinite(c[0]) && isFinite(c[1])) pts.push({ lon: c[0], lat: c[1], hAbs: c[2] });
      }
    }
  }
  if (pts.length) return { type: 'track', name, points: pts, source: 'kml' };
  // polygons (for mission planning import)
  const polys = [];
  for (const m of text.matchAll(/<Polygon>[\s\S]*?<outerBoundaryIs>[\s\S]*?<coordinates>([\s\S]*?)<\/coordinates>/g)) {
    polys.push(m[1].trim().split(/\s+/).map((t) => t.split(',').map(Number)).filter((c) => c.length >= 2 && isFinite(c[0])).map((c) => ({ lon: c[0], lat: c[1] })));
  }
  return polys.length ? { type: 'polygons', name, polygons: polys, source: 'kml' } : null;
}

/** DJI video subtitle telemetry. */
export function parseSRT(text, name = '') {
  const pts = [];
  for (const block of text.split(/\r?\n\r?\n/)) {
    const lat = /\[latitude\s*:\s*(-?[\d.]+)\]/.exec(block) || /latitude:\s*(-?[\d.]+)/i.exec(block);
    const lon = /\[longitude\s*:\s*(-?[\d.]+)\]/.exec(block) || /longitude:\s*(-?[\d.]+)/i.exec(block);
    let la, lo;
    if (lat && lon) { la = +lat[1]; lo = +lon[1]; } else {
      const g = /GPS\s*\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)/.exec(block);
      if (!g) continue;
      lo = +g[1]; la = +g[2];
    }
    if (!la && !lo) continue;
    const p = { lat: la, lon: lo };
    const rel = /rel_alt:\s*(-?[\d.]+)/.exec(block) || /BAROMETER:\s*(-?[\d.]+)/.exec(block); if (rel) p.hRel = +rel[1];
    const abs = /abs_alt:\s*(-?[\d.]+)/.exec(block); if (abs) p.hAbs = +abs[1];
    const t = /(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:[.,]\d+)?)/.exec(block); if (t) p.t = Date.parse(t[1].replace(' ', 'T').replace(',', '.') + 'Z');
    pts.push(p);
  }
  return pts.length ? { type: 'track', name, points: pts, source: 'srt' } : null;
}

/** DJI binary flight record: detect and explain (records v13+ are encrypted by DJI). */
export function inspectDjiTxt(buf, name = '') {
  const u8 = new Uint8Array(buf);
  const version = u8.length > 10 ? u8[10] : 0;
  return {
    type: 'djitxt', name, version,
    message: `DJI flight record (format v${version}). DJI encrypts these files, so a browser cannot read them without DJI's key. ` +
      'Convert it to CSV first (airdata.com, flightreader.com, or the open-source dji-log-parser) and add the CSV here.',
  };
}

/** Dispatch by file name / content. data: string or ArrayBuffer. */
export function parseLog(name, data) {
  const lower = name.toLowerCase();
  const text = typeof data === 'string' ? data : null;
  if (lower.endsWith('.mrk')) return parseMRK(text, name);
  if (lower.endsWith('.csv')) return parseCSVLog(text, name);
  if (lower.endsWith('.gpx')) return parseGPX(text, name);
  if (lower.endsWith('.kml') || lower.endsWith('.wpml')) return parseKML(text, name);
  if (lower.endsWith('.srt')) return parseSRT(text, name);
  if (lower.endsWith('.txt') && data instanceof ArrayBuffer) {
    const head = new Uint8Array(data, 0, Math.min(512, data.byteLength));
    const binary = head.some((b) => b === 0 || (b < 9));
    if (binary) return { ...inspectDjiTxt(data, name), level: 'warn' };
    const t = new TextDecoder().decode(data);
    return /,/.test(t.split('\n')[0]) ? parseCSVLog(t, name) : null;
  }
  return null;
}

// ---------- using logs ----------
function interp(points, t) {
  // points sorted by t
  let lo = 0, hi = points.length - 1;
  if (t < points[0].t || t > points[hi].t) return null;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (points[m].t <= t) lo = m; else hi = m; }
  const a = points[lo], b = points[hi];
  const f = b.t > a.t ? (t - a.t) / (b.t - a.t) : 0;
  const lerp = (k) => a[k] != null && b[k] != null ? a[k] + (b[k] - a[k]) * f : a[k] ?? b[k];
  return { lat: lerp('lat'), lon: lerp('lon'), hRel: lerp('hRel'), hAbs: lerp('hAbs'), speed: lerp('speed'), gimbalYaw: a.gimbalYaw, gimbalPitch: lerp('gimbalPitch'), yaw: a.yaw };
}

/**
 * Find the clock offset between image EXIF times (camera local time, often without zone) and a
 * track's absolute times, using images that have GPS. Returns { offset, medianErr } or null.
 */
export function alignTrack(track, images) {
  const pts = track.points.filter((p) => isFinite(p.t)).sort((a, b) => a.t - b.t);
  const imgs = images.filter((im) => isFinite(im.time) && im.lat != null);
  if (pts.length < 2 || imgs.length < 1) return null;
  const mPerDeg = 111320;
  const cost = (off, set) => {
    const errs = [];
    for (const im of set) {
      const p = interp(pts, im.time - off);
      if (!p) { errs.push(1e6); continue; }
      errs.push(Math.hypot((p.lat - im.lat) * mPerDeg, (p.lon - im.lon) * mPerDeg * Math.cos(im.lat * Math.PI / 180)));
    }
    errs.sort((a, b) => a - b);
    return errs[errs.length >> 1];
  };
  const sample = imgs.filter((_, i) => i % Math.max(1, Math.floor(imgs.length / 25)) === 0);
  // candidates: whole quarter hours (time zones) plus near-matches by position
  const cands = new Set();
  for (let q = -56; q <= 56; q++) cands.add(q * 900000);
  for (const im of sample.slice(0, 8)) {
    let best = null, bd = Infinity;
    for (const p of pts) { const d = Math.hypot(p.lat - im.lat, (p.lon - im.lon) * Math.cos(im.lat * Math.PI / 180)); if (d < bd) { bd = d; best = p; } }
    if (best) cands.add(im.time - best.t);
  }
  let bestOff = 0, bestC = Infinity;
  for (const off of cands) { const c = cost(off, sample); if (c < bestC) { bestC = c; bestOff = off; } }
  // refine by golden-ish local search (±30 s)
  for (let step = 16000; step >= 125; step /= 2) {
    for (const d of [-step, step]) { const c = cost(bestOff + d, sample); if (c < bestC) { bestC = c; bestOff += d; } }
  }
  const med = cost(bestOff, imgs);
  return med < 50 ? { offset: bestOff, medianErr: med } : null;
}

/** Look up track state at an image's time given an offset from alignTrack. */
export function trackAt(track, time, offset) {
  const pts = track._sorted || (track._sorted = track.points.filter((p) => isFinite(p.t)).sort((a, b) => a.t - b.t));
  return pts.length > 1 ? interp(pts, time - offset) : null;
}
