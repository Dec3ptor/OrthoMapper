// True ortho: a 10 m block on dark ground, two photos. The nearer photo (west) sees the block's
// side where the map shows the ground just east of it; drawn with the visibility check, that ground
// comes from the other photo, which sees it.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { renderChunk } from '../js/render.js';
import { lonLatToPx, pxToLonLat, LocalFrame } from '../js/geo.js';

const K = { w: 400, h: 300, f: 300, cx: 200, cy: 150, k1: 0, k2: 0, k3: 0, p1: 0, p2: 0 };
const R = [1, 0, 0, 0, -1, 0, 0, 0, -1]; // looking straight down, image x east, y south
const inBlock = (E, N) => E >= 0 && E <= 2 && Math.abs(N) <= 2;
const hgt = (E, N) => (inBlock(E, N) ? 10 : 0);

function photo(C) {
  const data = new Uint8ClampedArray(K.w * K.h * 4);
  for (let v = 0; v < K.h; v++) for (let u = 0; u < K.w; u++) {
    const dx = (u - K.cx) / K.f, dy = -(v - K.cy) / K.f;
    let g = 60;
    for (let z = 12; z > -0.5; z -= 0.02) {
      const E = C[0] + dx * (C[2] - z), N = C[1] + dy * (C[2] - z);
      if (hgt(E, N) >= z) { g = z > 0.1 ? 240 : 60; break; }
    }
    const k = 4 * (v * K.w + u);
    data[k] = data[k + 1] = data[k + 2] = g; data[k + 3] = 255;
  }
  return data;
}

test('true ortho: ground hidden from the nearer photo comes from the photo that sees it', () => {
  const lat0 = 46.84, lon0 = -92, F = new LocalFrame(lat0, lon0, 0);
  const cams = [[-5, 0, 40], [15, 0, 40]];
  const pixels = new Map(cams.map((C, i) => [i, { data: photo(C), w: K.w, h: K.h, s: 1 }]));
  const cell = 0.1, n0 = 201, z = new Float32Array(n0 * n0);
  for (let j = 0; j < n0; j++) for (let i = 0; i < n0; i++) z[j * n0 + i] = hgt(-10 + i * cell, -10 + j * cell);
  const surface = { x0: -10, y0: -10, cell, w: n0, h: n0, z };
  const zm = 21, [cx, cy] = lonLatToPx(lon0, lat0, zm), n = 256;
  const px0 = Math.round(cx) - n / 2, py0 = Math.round(cy) - n / 2;
  const job = {
    z: zm, px0, py0, w: n, h: n, frame: { lat0, lon0, h0: 0 }, surface,
    images: cams.map((C, i) => ({ id: i, K, R, C })), opts: { blend: 'feather', interp: 'bilinear' },
  };
  const at = (x, y) => { const g = pxToLonLat(px0 + x + 0.5, py0 + y + 0.5, zm); return F.toENU(g[1], g[0], 0); };
  const count = (img) => {
    let bright = 0, all = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const [E, N] = at(x, y);
      // ground the west photo can't see (behind the block) but is the nearer one for
      if (E < 2.5 || E > 3.8 || Math.abs(N) > 1.5) continue;
      all++;
      if (img[(y * n + x) * 4] > 150) bright++;
    }
    return { bright, all };
  };
  const plain = count(renderChunk(job, pixels));
  const tru = count(renderChunk({ ...job, occl: surface }, pixels));
  assert.ok(plain.all > 200, `${plain.all} pixels checked`);
  assert.ok(plain.bright > 0.8 * plain.all, `without the check the block's side shows there: ${plain.bright} of ${plain.all}`);
  assert.ok(tru.bright < 0.05 * tru.all, `with it the ground shows: ${tru.bright} of ${tru.all} still bright`);
});
