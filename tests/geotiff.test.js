import { test } from 'node:test';
import assert from 'node:assert/strict';
import { openGeoTiff, lzwDecode } from '../js/geotiff.js';
import { projectionFor, _test } from '../js/proj.js';
import { writeTiff, deflateFloatTile } from '../js/tiff.js';
import { fromUTM } from '../js/geo.js';

// a smooth synthetic terrain in UTM 30N, 2 m pixels, top-left corner (x0, y0)
const x0 = 500000, y0 = 5700000, res = 2, W = 300, H = 200;
const Z = (E, N) => 100 + 0.05 * (E - x0) - 0.02 * (y0 - N) + 5 * Math.sin((E - x0) / 50);
const ll = (E, N) => fromUTM(E, N, 30, false);
const bbox = () => { const a = ll(x0, y0 - H * res), b = ll(x0 + W * res, y0); return [[a[0], a[1]], [b[0], b[1]]]; };

async function check(t, tol) {
  await t.load(bbox());
  let worst = 0;
  for (let k = 0; k < 200; k++) {
    const E = x0 + 3 + ((k * 37) % (W * res - 6)), N = y0 - 3 - ((k * 53) % (H * res - 6));
    const h = t.heightAt(...ll(E, N));
    assert.ok(h !== null, `height at ${E},${N}`);
    worst = Math.max(worst, Math.abs(h - Z(E, N)));
  }
  assert.ok(worst < tol, `worst error ${worst}`);
  assert.equal(t.heightAt(...ll(x0 - 100, y0 + 100)), null, 'outside the DEM');
}

test('projections: Ordnance Survey worked example and UTM', () => {
  const tm = _test.transverseMercator(_test.AIRY, { lat0: 49, lon0: -2, k0: 0.9996012717, FE: 400000, FN: -100000 });
  const [E, N] = tm(52 + 39 / 60 + 27.2531 / 3600, 1 + 43 / 60 + 4.5177 / 3600);
  assert.ok(Math.abs(E - 651409.903) < 0.005 && Math.abs(N - 313177.27) < 0.005);
  const [e, n] = projectionFor(32630).fwd(...ll(512345.6, 5698765.4));
  assert.ok(Math.abs(e - 512345.6) < 0.001 && Math.abs(n - 5698765.4) < 0.001);
  assert.equal(projectionFor(9999), null);
});

test('GeoTIFF: tiled float32, Deflate with the floating-point predictor (as exported by this app)', async () => {
  const tile = 64, tw = Math.ceil(W / tile), th = Math.ceil(H / tile), tiles = [];
  for (let ty = 0; ty < th; ty++) for (let tx = 0; tx < tw; tx++) {
    const f = new Float32Array(tile * tile).fill(-9999);
    for (let y = 0; y < tile; y++) for (let x = 0; x < tile; x++) {
      const i = tx * tile + x, j = ty * tile + y;
      if (i < W && j < H) f[y * tile + x] = Z(x0 + (i + 0.5) * res, y0 - (j + 0.5) * res);
    }
    tiles.push(await deflateFloatTile(f, tile, tile));
  }
  const blob = writeTiff({ width: W, height: H, tile, samples: 1, bits: 32, sampleFormat: 3, photometric: 1, predictor: 3, levels: [{ width: W, height: H, tiles }], geo: { epsg: 32630, x0, y0, res }, nodata: '-9999' });
  const t = await openGeoTiff(new Uint8Array(await blob.arrayBuffer()));
  assert.equal(t.width, W);
  assert.match(t.crs, /UTM 30N/);
  await check(t, 0.02);
});

test('GeoTIFF: big-endian int16 strips, uncompressed, PixelIsPoint', async () => {
  const rows = 7, strips = Math.ceil(H / rows);
  const entries = [];
  const data = new Uint8Array(W * H * 2), dv = new DataView(data.buffer);
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) dv.setInt16((j * W + i) * 2, Math.round(Z(x0 + i * res, y0 - j * res)), false);
  // layout: header, data, then the IFD and its arrays
  let pos = 8 + data.length;
  const arrays = [];
  const put = (bytes) => { const o = pos; arrays.push(bytes); pos += bytes.length; return o; };
  const u32 = (a) => { const b = new Uint8Array(a.length * 4); const d = new DataView(b.buffer); a.forEach((v, k) => d.setUint32(4 * k, v, false)); return b; };
  const f64 = (a) => { const b = new Uint8Array(a.length * 8); const d = new DataView(b.buffer); a.forEach((v, k) => d.setFloat64(8 * k, v, false)); return b; };
  const u16 = (a) => { const b = new Uint8Array(a.length * 2); const d = new DataView(b.buffer); a.forEach((v, k) => d.setUint16(2 * k, v, false)); return b; };
  const so = put(u32(Array.from({ length: strips }, (_, k) => 8 + k * rows * W * 2)));
  const sc = put(u32(Array.from({ length: strips }, (_, k) => Math.min(rows, H - k * rows) * W * 2)));
  const scale = put(f64([res, res, 0])), tie = put(f64([0, 0, 0, x0, y0, 0]));
  const keys = put(u16([1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 2, 3072, 0, 1, 32630]));
  entries.push([256, 3, 1, W], [257, 3, 1, H], [258, 3, 1, 16], [259, 3, 1, 1], [262, 3, 1, 1], [273, 4, strips, so], [277, 3, 1, 1],
    [278, 3, 1, rows], [279, 4, strips, sc], [339, 3, 1, 2], [33550, 12, 3, scale], [33922, 12, 6, tie], [34735, 3, 16, keys]);
  const ifdAt = pos, ifd = new Uint8Array(2 + entries.length * 12 + 4), d = new DataView(ifd.buffer);
  d.setUint16(0, entries.length, false);
  entries.forEach(([tag, type, count, value], k) => {
    const o = 2 + k * 12;
    d.setUint16(o, tag, false); d.setUint16(o + 2, type, false); d.setUint32(o + 4, count, false);
    if (type === 3 && count === 1) d.setUint16(o + 8, value, false); else d.setUint32(o + 8, value, false);
  });
  const file = new Uint8Array(ifdAt + ifd.length), fd = new DataView(file.buffer);
  file.set([0x4d, 0x4d]); fd.setUint16(2, 42, false); fd.setUint32(4, ifdAt, false);
  file.set(data, 8);
  let p = 8 + data.length; for (const a of arrays) { file.set(a, p); p += a.length; }
  file.set(ifd, ifdAt);
  const t = await openGeoTiff(file);
  await check(t, 0.6); // heights were rounded to whole metres
});

test('LZW decoder (TIFF flavour; reference stream from imagecodecs, code widths 9–12)', () => {
  const src = Uint8Array.from({ length: 6000 }, (_, i) => (((i * 7 + Math.floor(i / 300)) % 23) + (i % 5) * Math.floor(i / 900)) % 256);
  const enc = Uint8Array.from(Buffer.from(LZW_REF, 'base64'));
  assert.deepEqual(lzwDecode(enc, src.length), src);
});

const LZW_REF = 'gAAA4OCoFBgTAYKCIBBAPCwGBoUAgLCQCBIQgUEg0IhUMh0QiUUi0YgcFg8JhcNh8RicVi8Zk0clMflkil8ljcoj0rkMukkak8dlUglsjmE5oU0ntGnFBmc8os3oEyndEm0/mM6oc1n1Hp1VrlMqdapVRrFIp9WrtbpdSrNJqFXr1UtlmudkuNdpt0styvd4tVit9psNutFgttnr91v1juGBw2Lvt6x2ExN3x+FxV0zeAzWYy12v+Zy+j0ONweI0WV1Wow+Mymp2GC1+T2mSvO3vm5yO7yGd0lmAIJCIZBQNCoGBwWAQKCQDBfLA4PC/QCYEBnUBAQDHYCgFBoQ4fF8HJBwR5oSDXKC3T54L6/TC/b64M7/bDHE7/IA3E9LzPa5zrPa7T4O8AD8AS+zyvG4z+OW9LoOk6jrOw7TuO88DxOIDLyuU9DnPXCb3vjC76vu7j9Q8/znQAA8BPhAj5wM+0ERTBbkQa48AQi6MZQq7L5wxHENvJB8QPU9j3Qq+T6QzFgJRdGAJxkBEaApGz8xwCsdQe5kYQm6saQu7siQbDzzvTEUCRIAkmghE4CwSCL9uTKEpRJKsryzBU6y7HkwR/MchTK/ciw7I81SUB82zfOM5zq/skTxAcmz3BMtz+9kezDIEyQyBskTXJcDUdDNIRXSclSnPUTz5TMOR3TdAvlT1CVBQ80VFRdGxNU8UzpVL/1XPNLVdTE/VjL1OUE+tPzNDldUVEcmV9BdUP5O9iUrAtjxvOoBAWCgDAeBwLgSCQNgGBgKgOCAHgwBQJg4AgGgsBAIghcIKA6AtzXQCN1gqD1yXiCYJXre93AzcQJ39c98A1dlx3gBV0YTdoIYZeWH3uCOJXFgoAXQDYG3ZhYA3kDgHXtiN93Jf904Fd2K3nhN8X1cV+5jgN2YJmuEZbheG4eBOI4nguLaCC2M43h1zY9kGKAxkd05NpuU3nlmo5fctz5lk934NemW3zfed6/nuB6Tg+b6GCmn4hj+kYrjmoaPkN4arkuwgzrOV7KDWu5jdWw5rsmPZzfmigltWf4NpYEbfuOjbmCup6VjGh7sC+ogZvOqZJq+UZVreXbzwmZ7FlWb7NnXGcdtnI8nouj8vpOL3tpoF85z3Qb30eNb/02P8Hr/C4zw/W8VtF0dnjWiX/23MdzpnN7j32p+Bvvh8D42SdV5Wy+Z2GBcfeXn4ZuHa8t6ml933u8e10XudL73UeP8Ox+Xs/y587Jtz0H1vSfa7h9712OvyZE/RrD9mogDAaBcBQFAHgZAYBYEABAHAYAWBUCEEALghALBWC4EYNAYBEAYCAGoIgShHBYA4EQNwbAnCqFgCAJAcgqBSGMMwEw1hWBWHEOoJw9AtD8DoEIOxDABBMDwEYLxIADB0D4EoIxOAFFECcG4qQggnCSDEJ4OwfgjCKMEJoNwphXC2F4DIew0hsA2IcO43w/htEKHID4iwyiOBOJMS4cxNApE+LQHYpgVirFeQcWY+xckRF6CkFowyOjJCGNoFo0QojiBeF0JI3gYiBDePIGYeQyAdHaIMc5AAckFISPshoqRWglIuLUjgPyQjBBmSkIIzSSkzGqFknI2yflDHKUcpYfShjxESZEr4lTLlbFCV8h5EyzA9IyH8tpcSSl1ByD0vJLy/k3J2GEppQRxjnKSOsyo5x7A3M6Vc0ZCzUllFiWs3pbyKlzGKb8ZZwwnmBBGYs6ZkSnnZHmd08JoROmlFKWMiprz3i7Pqbk/JKy9hLQCccw5zUDmPOuO87ZmxImfEyhk86HzWmxFufE24LzdjHOCM9Go1zCk9R2dFH5TSoA1MuPVI4/UlkDSeadKZ7SNnwAQB4GgHAZAhUoDQJQCgQA3UsCNUwNgmAMBEDlVAJVbq6AcCQHauATrFWQBAEwPVjApWmtYCa21qArXAD4EwFVzAoB8C1dwQAUAXXsCoIAAV/BCBUBgF7CABsOCICwDQMWLAFY6w9TbHAjAHZQDFS6mgkqhU2p9S6pVUqtVirVXKvVgAhWestqq3VstbXCt1eK613rpYCvtf6+WDAtYWw9ibF2NseBcEVkbg2YstZizQGbOXJs/VGrFo6qWlq6Bur9prVAcrNWMCNrQO1xrfd62VdrZW2Apb23dirhXAshZIC9xrLgZsdcm5dTKnVQtDVUDVV7o2oupai692a0VqtdgK2Fcq6XitrXyv1trdW8sRee397Lh3svdci+l87PX2uffm0l/Lq1hu1di1mAru2vvBge2lebyW4sDg2w2DwQ3osZhK4lk74AYuPje+Vnb62gw3fqrOHr/Yhu8BLAoHrw4pr1grFlgrCYvt9enGmFMb45vjhfHlzb73QyDaa/t1sQ4Au3iTIuR8k3jyZgzJ95sY4RuDhO4uVb35Xs3lnDVosOX7y9h+1OYcR1rxLgTE9ecEYqzTbnNeMMZXquFjW9ucsLWbAKBEDoEongG0sCrTAHgJxVAPp2HmoAQATAQBQEEQtTAVBCBQBOqojgVAUBYEWsNZQSAsAsC4I9b65g4BcBgGASAA1+CSCwGAGgZBKAHY4JYWAZAcBoEwAtngPhmBragJwB7UAhDoDe2wUAE23pQCGkwOgp3JpYCOm9NaW06BLT4H9Q7w1HqXU+9NVas1dq3WOs99621xrrf+vdh7C2BsXZeytkbN2ftHae1dr7Z27tzb24AObi3JubSm6N1ab3bu/eOptSap3tqvVoIdX771oCLf2uddgj4FsDgmxNj8L2ltbhwG9sba4kBzb+4Yk8X3PpfTPHNPag49vPkWqeSb55TynlfANea44HsPg2yOEbM5ntDmu1OG854jzrnvFef6U4xpXoQHt16c6LvDo/Id69K3xybfWsunax3/y3l+weqa/4PsvhXWuG9d4htvsHFOLdk6Dunoe7O18f6R2/U9hd+925ZwHqXMO97G6t37rPDObeC514Xn24/EcZ7P2njvRtRdu1R5HuPJ+6eT5b3jy/euC9883wnzvW+b9e8JxHsPh9y+J434zd3qt5es5H6/ue/Na+U6hy72vMeq7J85s7wHn+be+538Hse5QDATBABYEYEgEAVBEBgA4FAQgXBIBMBP5AM/n/SCUCgCv3Aa/iAwDIJgKgFgMASgNv8AGgNATgLP+ATAOQAAHANgUAAQCgTgOv+AHgOAUgAwGgUAPQCgIAOgVABQKgJAPwGgIgPAVgBwOvxQQgPgWACQSv2AIPwgQAWgCwRP0AIv1gQgXQZPyPzP0P1P2P3P4P5P6QAv7v8v9v+v/wAwBgLwIwEP+wFgMQMwIQDQJgMwKwLwMwNgNQOwPwVwSQTQUAOwVAOQRQWwXgQwYvxQaQbARQcP2QdvxQewiwcwhP4gRv5wfv7P8ASP9QoP/QAQBQCQDRAQpQqQIwrwswMQHAPQwwTwUgQQVw0APQYQZQ2gPwbwcw5Pxvyw6wgv3w8Q9P6wjw/QkxAwmRCQDwExDwHQqwJQKQLRGQNQOQPQQQzQRgNwSxIQyRJRcRKRLQ2QaxMw3xNweRPQfw7RQwiQ9xSw/wEwlxBwnRCxWQGRXRExYwtRGxawvxcRHwxwywzwXRKw1RLxhxNQ4xjwfP0xlQhw8wiw+QkRACAg';
