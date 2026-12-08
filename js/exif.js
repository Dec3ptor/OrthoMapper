// JPEG metadata: EXIF (TIFF IFDs incl. GPS) + XMP (DJI drone-dji namespace) + SOF dimensions.
// Pure functions on ArrayBuffer so they run in browser, worker and Node.

const TAGS = {
  0x010f: 'Make', 0x0110: 'Model', 0x0112: 'Orientation', 0x0132: 'DateTime', 0x0131: 'Software',
  0x8769: 'ExifIFD', 0x8825: 'GPSIFD', 0x829a: 'ExposureTime', 0x829d: 'FNumber', 0x8827: 'ISO',
  0x9003: 'DateTimeOriginal', 0x9291: 'SubSecTimeOriginal', 0x9010: 'OffsetTimeOriginal', 0x920a: 'FocalLength',
  0xa405: 'FocalLengthIn35mmFilm', 0xa002: 'PixelXDimension', 0xa003: 'PixelYDimension', 0xa431: 'BodySerialNumber',
  0x9204: 'ExposureBiasValue', 0x9207: 'MeteringMode', 0xa403: 'WhiteBalance', 0x9201: 'ShutterSpeedValue',
  0xa20e: 'FocalPlaneXResolution', 0xa20f: 'FocalPlaneYResolution', 0xa210: 'FocalPlaneResolutionUnit', 0xa434: 'LensModel',
};
const GPSTAGS = { 1: 'GPSLatitudeRef', 2: 'GPSLatitude', 3: 'GPSLongitudeRef', 4: 'GPSLongitude', 5: 'GPSAltitudeRef', 6: 'GPSAltitude', 7: 'GPSTimeStamp', 29: 'GPSDateStamp', 11: 'GPSDOP' };
const TYPE_SIZE = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8, 11: 4, 12: 8 };

function readIFD(dv, tiff, off, le, names, out) {
  if (off + 2 > dv.byteLength) return 0;
  const n = dv.getUint16(off, le);
  for (let i = 0; i < n; i++) {
    const e = off + 2 + i * 12;
    if (e + 12 > dv.byteLength) break;
    const tag = dv.getUint16(e, le), type = dv.getUint16(e + 2, le), count = dv.getUint32(e + 4, le);
    const name = names[tag];
    if (!name) continue;
    const size = (TYPE_SIZE[type] || 1) * count;
    const vo = size <= 4 ? e + 8 : tiff + dv.getUint32(e + 8, le);
    if (vo + size > dv.byteLength) continue;
    let val;
    switch (type) {
      case 2: { let s = ''; for (let k = 0; k < count; k++) { const c = dv.getUint8(vo + k); if (!c) break; s += String.fromCharCode(c); } val = s.trim(); break; }
      case 3: val = count === 1 ? dv.getUint16(vo, le) : Array.from({ length: count }, (_, k) => dv.getUint16(vo + 2 * k, le)); break;
      case 4: val = count === 1 ? dv.getUint32(vo, le) : Array.from({ length: count }, (_, k) => dv.getUint32(vo + 4 * k, le)); break;
      case 9: val = dv.getInt32(vo, le); break;
      case 5: case 10: {
        const arr = [];
        for (let k = 0; k < count; k++) {
          const a = type === 5 ? dv.getUint32(vo + 8 * k, le) : dv.getInt32(vo + 8 * k, le);
          const b = type === 5 ? dv.getUint32(vo + 8 * k + 4, le) : dv.getInt32(vo + 8 * k + 4, le);
          arr.push(b ? a / b : 0);
        }
        val = count === 1 ? arr[0] : arr; break;
      }
      case 1: case 7: val = count === 1 ? dv.getUint8(vo) : Array.from({ length: Math.min(count, 64) }, (_, k) => dv.getUint8(vo + k)); break;
      default: continue;
    }
    out[name] = val;
  }
  return dv.getUint32(off + 2 + n * 12, le);
}

function parseTiff(dv, tiff) {
  const le = dv.getUint16(tiff) === 0x4949;
  if (dv.getUint16(tiff + 2, le) !== 42) return {};
  const out = {};
  readIFD(dv, tiff, tiff + dv.getUint32(tiff + 4, le), le, TAGS, out);
  if (out.ExifIFD) readIFD(dv, tiff, tiff + out.ExifIFD, le, TAGS, out);
  if (out.GPSIFD) readIFD(dv, tiff, tiff + out.GPSIFD, le, GPSTAGS, out);
  delete out.ExifIFD; delete out.GPSIFD;
  return out;
}

/** Parse XMP packet text into flat { 'drone-dji:Name': value, ... } (attributes and elements). */
export function parseXmp(xmp) {
  const out = {};
  const attr = /([A-Za-z][\w-]*):([A-Za-z_][\w]*)\s*=\s*"([^"]*)"/g;
  let m;
  while ((m = attr.exec(xmp))) if (m[1] !== 'xmlns' && m[1] !== 'x' && m[1] !== 'rdf') out[m[1] + ':' + m[2]] = m[3];
  const el = /<([A-Za-z][\w-]*):([A-Za-z_][\w]*)>([^<]*)<\/\1:\2>/g;
  while ((m = el.exec(xmp))) if (m[1] !== 'rdf') out[m[1] + ':' + m[2]] = m[3].trim();
  return out;
}

/**
 * Parse JPEG metadata from the leading bytes of a file.
 * Returns { exif, xmp, width, height, complete } where complete=false means more bytes are needed.
 */
export function parseJpegMeta(buf) {
  const dv = new DataView(buf);
  const res = { exif: {}, xmp: {}, width: 0, height: 0, complete: false, isJpeg: false };
  if (dv.byteLength < 4 || dv.getUint16(0) !== 0xffd8) return res;
  res.isJpeg = true;
  let off = 2;
  const dec = new TextDecoder('utf-8');
  while (off + 4 <= dv.byteLength) {
    if (dv.getUint8(off) !== 0xff) { off++; continue; }
    const marker = dv.getUint8(off + 1);
    if (marker === 0xff) { off++; continue; }
    if (marker === 0xd8 || (marker >= 0xd0 && marker <= 0xd7)) { off += 2; continue; }
    if (marker === 0xd9 || marker === 0xda) { res.complete = true; break; }
    const len = dv.getUint16(off + 2);
    const start = off + 4, end = off + 2 + len;
    if (end > dv.byteLength) return res; // need more data
    if (marker === 0xe1) {
      const hdr = dec.decode(new Uint8Array(buf, start, Math.min(40, len - 2)));
      if (hdr.startsWith('Exif\0')) {
        try { Object.assign(res.exif, parseTiff(new DataView(buf, start + 6, len - 8), 0)); } catch (e) { /* corrupt */ }
      } else if (hdr.startsWith('http://ns.adobe.com/xap/1.0/')) {
        const s = dec.decode(new Uint8Array(buf, start + 29, len - 31));
        Object.assign(res.xmp, parseXmp(s));
      }
    } else if ((marker >= 0xc0 && marker <= 0xc3) || (marker >= 0xc5 && marker <= 0xc7) || (marker >= 0xc9 && marker <= 0xcb) || (marker >= 0xcd && marker <= 0xcf)) {
      res.height = dv.getUint16(start + 1); res.width = dv.getUint16(start + 3);
    }
    off = end;
  }
  return res;
}

/** Read metadata from a File/Blob, fetching more bytes only if needed. */
export async function readMeta(file) {
  let size = 131072, r;
  for (;;) {
    const buf = await file.slice(0, Math.min(size, file.size)).arrayBuffer();
    r = parseJpegMeta(buf);
    if (r.complete || !r.isJpeg || size >= file.size || size >= 16 * 1048576) break;
    size *= 4;
  }
  return r;
}

const num = (v) => { if (v == null || v === '') return undefined; const n = parseFloat(String(v).replace(/^\+/, '')); return isFinite(n) ? n : undefined; };
const dms = (a) => Array.isArray(a) ? a[0] + (a[1] || 0) / 60 + (a[2] || 0) / 3600 : a;

/** Parse EXIF date "YYYY:MM:DD HH:MM:SS" (+subsec, +offset) to ms (treated as UTC if no offset). */
export function exifDate(s, sub, offset) {
  if (!s) return undefined;
  const m = /^(\d{4}):(\d\d):(\d\d)[ T](\d\d):(\d\d):(\d\d)/.exec(s);
  if (!m) return undefined;
  let t = Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]);
  if (sub) t += parseFloat('0.' + String(sub).replace(/\D/g, '')) * 1000;
  let tz = false;
  if (offset) { const o = /([+-])(\d\d):?(\d\d)/.exec(offset); if (o) { t -= (o[1] === '-' ? -1 : 1) * (+o[2] * 60 + +o[3]) * 60000; tz = true; } }
  return { t, tz };
}

/** Normalise raw EXIF/XMP into the fields the pipeline needs. */
export function normalizeMeta(raw) {
  const x = raw.xmp, e = raw.exif;
  const g = (k) => x['drone-dji:' + k];
  const m = {
    make: (e.Make || x['tiff:Make'] || '').replace(/\0/g, '').trim(),
    model: (e.Model || x['tiff:Model'] || '').replace(/\0/g, '').trim(),
    width: raw.width || e.PixelXDimension || 0,
    height: raw.height || e.PixelYDimension || 0,
    focalMm: num(e.FocalLength), focal35: num(e.FocalLengthIn35mmFilm),
    exposure: num(e.ExposureTime), fnumber: num(e.FNumber), iso: Array.isArray(e.ISO) ? e.ISO[0] : num(e.ISO),
    orientation: e.Orientation || 1,
    serial: e.BodySerialNumber || x['drone-dji:SerialNumber'],
  };
  const d = exifDate(e.DateTimeOriginal || e.DateTime, e.SubSecTimeOriginal, e.OffsetTimeOriginal);
  if (d) { m.time = d.t; m.timeHasZone = d.tz; }
  // GPS: XMP first (more decimals on DJI), then EXIF
  let lat = num(g('GpsLatitude')), lon = num(g('GpsLongitude') ?? g('GpsLongtitude'));
  if (lat == null && e.GPSLatitude != null) {
    lat = dms(e.GPSLatitude) * (e.GPSLatitudeRef === 'S' ? -1 : 1);
    lon = dms(e.GPSLongitude) * (e.GPSLongitudeRef === 'W' ? -1 : 1);
  }
  if (lat != null && lon != null && !(lat === 0 && lon === 0)) { m.lat = lat; m.lon = lon; }
  const gpsAlt = e.GPSAltitude != null ? e.GPSAltitude * (e.GPSAltitudeRef === 1 || (Array.isArray(e.GPSAltitudeRef) && e.GPSAltitudeRef[0] === 1) ? -1 : 1) : undefined;
  m.absAlt = num(g('AbsoluteAltitude')) ?? gpsAlt;
  m.relAlt = num(g('RelativeAltitude'));
  m.gimbalYaw = num(g('GimbalYawDegree'));
  m.gimbalPitch = num(g('GimbalPitchDegree'));
  m.gimbalRoll = num(g('GimbalRollDegree'));
  m.flightYaw = num(g('FlightYawDegree'));
  m.flightPitch = num(g('FlightPitchDegree'));
  m.flightRoll = num(g('FlightRollDegree'));
  const vx = num(g('FlightXSpeed')), vy = num(g('FlightYSpeed')), vz = num(g('FlightZSpeed'));
  if (vx != null && vy != null) m.speed = Math.hypot(vx, vy, vz || 0);
  m.rtkFlag = num(g('RtkFlag'));
  m.rtkStd = [num(g('RtkStdLon')), num(g('RtkStdLat')), num(g('RtkStdHgt'))];
  m.calibF = num(g('CalibratedFocalLength'));
  m.calibCx = num(g('CalibratedOpticalCenterX'));
  m.calibCy = num(g('CalibratedOpticalCenterY'));
  m.dewarpFlag = num(g('DewarpFlag'));
  const dw = g('DewarpData');
  if (dw) {
    const parts = dw.split(';').pop().split(',').map(Number);
    if (parts.length >= 9 && parts.every(isFinite)) m.dewarp = { fx: parts[0], fy: parts[1], cx: parts[2], cy: parts[3], k1: parts[4], k2: parts[5], p1: parts[6], p2: parts[7], k3: parts[8] };
  }
  m.imageSource = g('ImageSource');
  m.shutterType = g('ShutterType');
  m.lrfDistance = num(g('LRFTargetDistance'));
  m.droneModel = g('DroneModel') || x['drone-dji:Model'];
  m.hasXmp = Object.keys(x).some((k) => k.startsWith('drone-dji:'));
  return m;
}
