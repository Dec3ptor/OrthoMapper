import test from 'node:test';
import assert from 'node:assert/strict';
import { inflateSync } from 'node:zlib';
import { writeTiff, deflateTile, deflateFloatTile } from '../js/tiff.js';

// minimal reader for what the writer produces
function readIFDs(buf) {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const big = dv.getUint16(2, true) === 43;
  let off = big ? Number(dv.getBigUint64(8, true)) : dv.getUint32(4, true);
  const ifds = [];
  const size = { 1: 1, 2: 1, 3: 2, 4: 4, 12: 8, 16: 8 };
  while (off) {
    const n = big ? Number(dv.getBigUint64(off, true)) : dv.getUint16(off, true);
    let p = off + (big ? 8 : 2);
    const tags = {};
    for (let i = 0; i < n; i++, p += big ? 20 : 12) {
      const tag = dv.getUint16(p, true), type = dv.getUint16(p + 2, true);
      const cnt = big ? Number(dv.getBigUint64(p + 4, true)) : dv.getUint32(p + 4, true);
      const vp = p + (big ? 12 : 8);
      const at = size[type] * cnt > (big ? 8 : 4) ? (big ? Number(dv.getBigUint64(vp, true)) : dv.getUint32(vp, true)) : vp;
      const vals = [];
      for (let k = 0; k < cnt; k++) {
        const o = at + k * size[type];
        vals.push(type === 3 ? dv.getUint16(o, true) : type === 4 ? dv.getUint32(o, true) : type === 12 ? dv.getFloat64(o, true) : type === 16 ? Number(dv.getBigUint64(o, true)) : dv.getUint8(o));
      }
      tags[tag] = vals;
    }
    ifds.push(tags);
    off = big ? Number(dv.getBigUint64(p, true)) : dv.getUint32(p, true);
  }
  return ifds;
}

function makeRGBA(seed) {
  const a = new Uint8ClampedArray(256 * 256 * 4);
  for (let i = 0; i < 256 * 256; i++) { a[4 * i] = (i * 7 + seed) & 255; a[4 * i + 1] = (i >> 8) & 255; a[4 * i + 2] = seed; a[4 * i + 3] = i % 5 ? 255 : 0; }
  return a;
}

for (const bigtiff of [false, true]) {
  test(`RGBA GeoTIFF round trip (${bigtiff ? 'BigTIFF' : 'classic'})`, async () => {
    const src = [makeRGBA(1), makeRGBA(2), makeRGBA(3), makeRGBA(4)];
    const tiles = await Promise.all(src.map((t) => deflateTile(t, 256, 256, 4)));
    const ov = [await deflateTile(makeRGBA(9), 256, 256, 4)];
    const blob = writeTiff({
      width: 500, height: 400, tile: 256, samples: 4, bits: 8, photometric: 2, extraSamples: [2], predictor: 2, bigtiff,
      levels: [{ width: 500, height: 400, tiles }, { width: 250, height: 200, tiles: ov }],
      geo: { epsg: 3857, x0: -10000, y0: 20000, res: 0.25 }, software: 'test',
    });
    const buf = new Uint8Array(await blob.arrayBuffer());
    const ifds = readIFDs(buf);
    assert.equal(ifds.length, 2);
    assert.deepEqual(ifds[0][256], [500]);
    assert.deepEqual(ifds[0][33922], [0, 0, 0, -10000, 20000, 0]);
    assert.deepEqual(ifds[0][34735].slice(-4), [3072, 0, 1, 3857]);
    assert.deepEqual(ifds[1][254], [1]);
    // decode tile 3 and undo the predictor
    const off = ifds[0][324][3], len = ifds[0][325][3];
    const raw = inflateSync(buf.subarray(off, off + len));
    for (let y = 0; y < 256; y++) for (let x = 4; x < 1024; x++) raw[y * 1024 + x] = (raw[y * 1024 + x] + raw[y * 1024 + x - 4]) & 255;
    assert.deepEqual(Array.from(raw.subarray(0, 4000)), Array.from(src[3].subarray(0, 4000)));
  });
}

test('float32 tile uses the floating-point predictor losslessly', async () => {
  const f = new Float32Array(256 * 256);
  for (let i = 0; i < f.length; i++) f[i] = Math.sin(i / 300) * 40 + 120.25;
  const c = await deflateFloatTile(f, 256, 256);
  const raw = inflateSync(c);
  const out = new Float32Array(256 * 256);
  const ob = new Uint8Array(out.buffer);
  for (let y = 0; y < 256; y++) {
    const o = y * 1024;
    for (let i = 1; i < 1024; i++) raw[o + i] = (raw[o + i] + raw[o + i - 1]) & 255;
    for (let x = 0; x < 256; x++) for (let b = 0; b < 4; b++) ob[(y * 256 + x) * 4 + (3 - b)] = raw[o + b * 256 + x];
  }
  assert.deepEqual(Array.from(out.subarray(0, 1000)), Array.from(f.subarray(0, 1000)));
});
