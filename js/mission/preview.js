// The picture DJI Fly shows for a mission in its waypoint list: waypoint/map_preview/<ID>/<ID>.jpg,
// 1920×1080, which DJI Fly takes of its map when a mission is saved. Drawn here in the same colours
// (the route in green on DJI Fly's cream map background) with the mission's name in large letters,
// so each mission is easy to tell apart in the list's small thumbnails.

const BG = '#f5f1e5', LINE = '#14cc78', DOT = '#00e98a', INK = '#1f2a2e', MUTED = '#6b6a63';

/**
 * waypoints: [{ lat, lon }]; title: big text (the placeholder's name); sub: a second line.
 * Returns a JPEG Blob (browser: OffscreenCanvas, else a canvas element).
 */
export async function routePreview(waypoints, title = '', sub = '', { width = 1920, height = 1080 } = {}) {
  const cv = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(width, height) : Object.assign(document.createElement('canvas'), { width, height });
  const g = cv.getContext('2d');
  const side = 250; // (clear of the sides: the list's thumbnails are narrower than 16:9)
  g.fillStyle = BG; g.fillRect(0, 0, width, height);
  const pts = waypoints.filter((w) => Number.isFinite(w.lat) && Number.isFinite(w.lon));
  if (pts.length) {
    // local metres, fitted below the text with a margin
    const lat0 = pts.reduce((s, w) => s + w.lat, 0) / pts.length, kx = 111320 * Math.cos((lat0 * Math.PI) / 180), ky = 110540;
    const xy = pts.map((w) => [w.lon * kx, -w.lat * ky]);
    const xs = xy.map((p) => p[0]), ys = xy.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const top = title ? 380 : 80, pad = 90, W = width - 2 * side, H = height - top - pad;
    const s = Math.min(W / Math.max(x1 - x0, 1), H / Math.max(y1 - y0, 1));
    const ox = side + (W - (x1 - x0) * s) / 2, oy = top + (H - (y1 - y0) * s) / 2;
    const P = xy.map(([x, y]) => [ox + (x - x0) * s, oy + (y - y0) * s]);
    g.lineJoin = 'round'; g.lineCap = 'round';
    g.strokeStyle = LINE; g.lineWidth = pts.length > 80 ? 10 : 16;
    g.beginPath(); P.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke();
    // the waypoints: numbered when few, else just the start and the end
    const few = P.length <= 40;
    const dot = (x, y, rr, label) => {
      g.fillStyle = '#ffffff'; g.beginPath(); g.arc(x, y, rr + 5, 0, Math.PI * 2); g.fill();
      g.fillStyle = DOT; g.beginPath(); g.arc(x, y, rr, 0, Math.PI * 2); g.fill();
      if (label != null) { g.fillStyle = '#ffffff'; g.font = `bold ${Math.round(rr * 1.1)}px sans-serif`; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(String(label), x, y + 1); }
    };
    P.forEach(([x, y], i) => { if (few || i === 0 || i === P.length - 1) dot(x, y, 26, i + 1); });
  }
  // centred, clear of the sides (the list's thumbnails are narrower than 16:9)
  g.textAlign = 'center'; g.textBaseline = 'top';
  if (title) { g.fillStyle = INK; g.font = 'bold 190px sans-serif'; g.fillText(title, width / 2, 50, width - 2 * side); }
  if (sub) { g.fillStyle = MUTED; g.font = '62px sans-serif'; g.fillText(sub, width / 2, title ? 255 : 40, width - 2 * side); }
  return cv.convertToBlob ? cv.convertToBlob({ type: 'image/jpeg', quality: 0.85 }) : new Promise((res) => cv.toBlob(res, 'image/jpeg', 0.85));
}
