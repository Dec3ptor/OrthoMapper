import test from 'node:test';
import assert from 'node:assert/strict';
import { writeZip, readZip, crc32 } from '../js/zip.js';

test('crc32 matches the reference value', () => {
  assert.equal(crc32(new TextEncoder().encode('123456789')), 0xcbf43926);
});

test('zip round trip with stored and deflated entries', async () => {
  const big = 'x'.repeat(5000) + 'end';
  const blob = await writeZip([{ name: 'wpmz/template.kml', data: big }, { name: 'a.bin', data: new Uint8Array([1, 2, 3]) }]);
  const files = await readZip(await blob.arrayBuffer());
  assert.equal(new TextDecoder().decode(files.get('wpmz/template.kml')), big);
  assert.deepEqual(Array.from(files.get('a.bin')), [1, 2, 3]);
});
