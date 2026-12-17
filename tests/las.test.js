// LAS writer: header, coordinate system key and points read back to the millimetre.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { writeLAS, readLAS } from '../js/las.js';

test('LAS 1.2 point format 2 round trip', async () => {
  const n = 1000, x = new Float64Array(n), y = new Float64Array(n), z = new Float64Array(n), rgb = new Uint8Array(3 * n), user = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = 699000.1234 + i * 0.05; y[i] = 5710000.5678 - i * 0.03; z[i] = 12.3456 + Math.sin(i) * 4;
    rgb[3 * i] = i & 255; rgb[3 * i + 1] = (i * 7) & 255; rgb[3 * i + 2] = 255 - (i & 255); user[i] = (i * 3) & 255;
  }
  const blob = writeLAS({ n, x, y, z, rgb, user }, 32630);
  const buf = await blob.arrayBuffer();
  assert.equal(new TextDecoder().decode(new Uint8Array(buf, 0, 4)), 'LASF');
  assert.equal(buf.byteLength, 227 + 54 + 48 + n * 26);
  const L = readLAS(buf);
  assert.equal(L.version, '1.2');
  assert.equal(L.format, 2);
  assert.equal(L.n, n);
  assert.equal(L.epsg, 32630);
  for (let i = 0; i < n; i += 37) {
    const p = L.pts[i];
    assert.ok(Math.abs(p.x - x[i]) <= 0.0005 && Math.abs(p.y - y[i]) <= 0.0005 && Math.abs(p.z - z[i]) <= 0.0005, `point ${i}`);
    assert.deepEqual([p.r, p.g, p.b, p.user], [rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2], user[i]]);
  }
  // the bounds in the header
  const dv = new DataView(buf);
  assert.ok(Math.abs(dv.getFloat64(187, true) - x[0]) < 1e-9 && Math.abs(dv.getFloat64(179, true) - x[n - 1]) < 1e-9);
});
