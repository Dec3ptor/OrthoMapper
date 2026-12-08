// Camera database (EXIF Model code -> sensor) and intrinsics from image metadata.
import { makeIntrinsics } from './camera.js';

// sensorW in mm for the full-width 4:3 (or 3:2) readout; shutter type for motion advice; minimum photo interval (s).
export const CAMERAS = {
  'M3E': { name: 'DJI Mavic 3 Enterprise', sensorW: 17.3, sensorH: 13.0, shutter: 'mechanical', interval: 0.7 },
  'M3M': { name: 'DJI Mavic 3 Multispectral (RGB)', sensorW: 17.3, sensorH: 13.0, shutter: 'mechanical', interval: 1 },
  'M3T': { name: 'DJI Mavic 3 Thermal (wide)', sensorW: 6.4, sensorH: 4.8, shutter: 'rolling', interval: 1 },
  'M4E': { name: 'DJI Matrice 4E (wide)', sensorW: 17.3, sensorH: 13.0, shutter: 'mechanical', interval: 0.5 },
  'M4T': { name: 'DJI Matrice 4T (wide)', sensorW: 9.6, sensorH: 7.2, shutter: 'rolling', interval: 1 },
  'L2D-20c': { name: 'DJI Mavic 3 / 3 Classic / 3 Pro (Hasselblad)', sensorW: 17.3, sensorH: 13.0, shutter: 'rolling', interval: 2 },
  'L1D-20c': { name: 'DJI Mavic 2 Pro', sensorW: 13.2, sensorH: 8.8, shutter: 'rolling', interval: 2 },
  'FC2220': { name: 'DJI Mavic 2 Zoom', sensorW: 6.17, sensorH: 4.55, shutter: 'rolling', interval: 2 },
  'FC220': { name: 'DJI Mavic Pro', sensorW: 6.17, sensorH: 4.55, shutter: 'rolling', interval: 2 },
  'FC2103': { name: 'DJI Mavic Air', sensorW: 6.17, sensorH: 4.55, shutter: 'rolling', interval: 2 },
  'FC3170': { name: 'DJI Mavic Air 2', sensorW: 6.4, sensorH: 4.8, shutter: 'rolling', interval: 2 },
  'FC3411': { name: 'DJI Air 2S', sensorW: 13.2, sensorH: 8.8, shutter: 'rolling', interval: 2 },
  'FC8282': { name: 'DJI Air 3 (wide)', sensorW: 9.6, sensorH: 7.2, shutter: 'rolling', interval: 2 },
  'FC7203': { name: 'DJI Mavic Mini', sensorW: 6.17, sensorH: 4.55, shutter: 'rolling', interval: 2 },
  'FC7303': { name: 'DJI Mini 2', sensorW: 6.17, sensorH: 4.55, shutter: 'rolling', interval: 2 },
  'FC3582': { name: 'DJI Mini 3 Pro', sensorW: 9.6, sensorH: 7.2, shutter: 'rolling', interval: 2 },
  'FC3682': { name: 'DJI Mini 3', sensorW: 9.6, sensorH: 7.2, shutter: 'rolling', interval: 2 },
  'FC8482': { name: 'DJI Mini 4 Pro', sensorW: 9.6, sensorH: 7.2, shutter: 'rolling', interval: 2 },
  'FC300S': { name: 'DJI Phantom 3 Advanced', sensorW: 6.17, sensorH: 4.55, shutter: 'rolling', interval: 2 },
  'FC300X': { name: 'DJI Phantom 3 Professional', sensorW: 6.17, sensorH: 4.55, shutter: 'rolling', interval: 2 },
  'FC300C': { name: 'DJI Phantom 3 Standard', sensorW: 6.17, sensorH: 4.55, shutter: 'rolling', interval: 2 },
  'FC330': { name: 'DJI Phantom 4', sensorW: 6.17, sensorH: 4.55, shutter: 'rolling', interval: 2 },
  'FC6310': { name: 'DJI Phantom 4 Pro', sensorW: 13.2, sensorH: 8.8, shutter: 'mechanical', interval: 2 },
  'FC6310S': { name: 'DJI Phantom 4 Pro V2', sensorW: 13.2, sensorH: 8.8, shutter: 'mechanical', interval: 2 },
  'FC6310R': { name: 'DJI Phantom 4 RTK', sensorW: 13.2, sensorH: 8.8, shutter: 'mechanical', interval: 2 },
  'FC6510': { name: 'DJI Zenmuse X4S', sensorW: 13.2, sensorH: 8.8, shutter: 'mechanical', interval: 1 },
  'FC6520': { name: 'DJI Zenmuse X5S', sensorW: 17.3, sensorH: 13.0, shutter: 'rolling', interval: 1 },
  'ZenmuseP1': { name: 'DJI Zenmuse P1', sensorW: 35.9, sensorH: 24.0, shutter: 'mechanical', interval: 0.7 },
};

export function cameraInfo(model) {
  if (!model) return null;
  if (CAMERAS[model]) return CAMERAS[model];
  const m = model.replace(/\s+/g, '');
  for (const k of Object.keys(CAMERAS)) if (m.toUpperCase() === k.toUpperCase()) return CAMERAS[k];
  if (/mini\s*5/i.test(model)) return { name: 'DJI Mini 5 Pro', sensorW: 13.2, sensorH: 9.9, shutter: 'rolling', interval: 2 };
  return null;
}

/**
 * Intrinsics (full resolution, pixels) from normalised metadata.
 * Returns { K, source, known: Set of params considered calibrated }.
 */
export function intrinsicsFromMeta(m) {
  const W = m.width, H = m.height;
  if (!W || !H) return null;
  if (m.dewarp && m.dewarpFlag !== 1) {
    const d = m.dewarp;
    // DJI DewarpData: fx, fy, cx/cy offsets from image centre, k1, k2, p1, p2, k3 (OpenCV model)
    const K = makeIntrinsics(W, H, (d.fx + d.fy) / 2, { cx: W / 2 + d.cx, cy: H / 2 + d.cy, k1: d.k1, k2: d.k2, k3: d.k3, p1: d.p1, p2: d.p2 });
    return { K, source: 'DJI factory calibration (DewarpData)', calibrated: true };
  }
  if (m.calibF) {
    const K = makeIntrinsics(W, H, m.calibF, { cx: m.calibCx ?? undefined, cy: m.calibCy ?? undefined });
    return { K, source: 'DJI calibrated focal length', calibrated: m.dewarpFlag === 1 };
  }
  const info = cameraInfo(m.model);
  if (info && m.focalMm) {
    return { K: makeIntrinsics(W, H, m.focalMm / info.sensorW * W), source: `${info.name} sensor ${info.sensorW} mm`, calibrated: false };
  }
  if (m.focal35) {
    // 35 mm equivalent is defined on the diagonal of the native (4:3/3:2) frame; for 16:9 crops the width is kept.
    const aspect = W / H;
    const h0 = aspect > 1.6 ? W * 0.75 : H;
    const f = m.focal35 / Math.hypot(36, 24) * Math.hypot(W, h0);
    return { K: makeIntrinsics(W, H, f), source: '35 mm equivalent focal length', calibrated: false };
  }
  // Last resort: typical 84° diagonal field of view
  return { K: makeIntrinsics(W, H, Math.hypot(W, H) / 2 / Math.tan(42 * Math.PI / 180)), source: 'assumed 84° field of view', calibrated: false };
}

export function cameraKey(m) { return `${m.make || ''} ${m.model || '?'} ${m.width}x${m.height} ${m.focalMm || m.focal35 || ''}`.trim(); }
