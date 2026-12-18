import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { encodeGraph, decodeGraph, crc32Update, writeZipParts, openZipFile, saveProject, loadProject } from '../js/projectfile.js';
import { crc32 } from '../js/zip.js';
import { TileStore } from '../js/tiles.js';
import { LocalFrame } from '../js/geo.js';

/** encode then decode, with the bins kept in memory (copied, as reading a file would). */
function roundTrip(root, opts = {}) {
  const bins = [], blobs = [];
  const { json, classes } = encodeGraph(root, { addBin: (u8) => bins.push(u8.slice()) - 1, addBlob: (b) => blobs.push(b) - 1, ...opts });
  const back = decodeGraph(JSON.parse(JSON.stringify(json)), { bin: (i, T) => (T ? new T(bins[i].buffer) : bins[i].buffer), blob: (i) => blobs[i] });
  return { back, json, classes, bins };
}

test('graph: shared objects stay shared, cycles, Maps, Sets, typed arrays, odd numbers', () => {
  const S = { cell: 0.5, z: new Float32Array(1000).map((_, i) => Math.sin(i)), plane: null };
  const R = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  class Thing { constructor() { this.a = 1; } go() {} }
  const root = {
    recon: { dense: { surface: S }, images: [{ R }, { R }] },
    cache: { mesh: { S, key: 'medium|' } },
    m: new Map([[0, { name: 'a', marks: new Map([[3, [1.5, 2]]]) }], [7, null]]),
    s: new Set(['x', 2]),
    odd: [NaN, Infinity, -Infinity, undefined, -0, 1e-310],
    small: new Int16Array([-1, 2, 3]),
    nanF: new Float32Array([NaN, 1, Infinity]),
    when: new Date(1700000000000),
    dollar: { $r: 5, $id: 'no' },
    thing: new Thing(),
    fn: () => 1,
    pr: Promise.resolve(1),
    blob: new Blob(['hello'], { type: 'text/plain' }),
  };
  root.self = root; // a cycle
  const { back, classes, bins } = roundTrip(root);
  assert.equal(back.recon.dense.surface, back.cache.mesh.S, 'the cache finds its surface by identity');
  assert.equal(back.recon.images[0].R, back.recon.images[1].R);
  assert.equal(back.self, back);
  assert.ok(back.recon.dense.surface.z instanceof Float32Array);
  assert.deepEqual([...back.recon.dense.surface.z], [...S.z]);
  assert.equal(bins.length, 1, 'only the big array is a bin');
  assert.ok(back.small instanceof Int16Array);
  assert.deepEqual([...back.small], [-1, 2, 3]);
  assert.ok(Number.isNaN(back.nanF[0]) && back.nanF[2] === Infinity);
  assert.ok(Number.isNaN(back.odd[0]));
  assert.equal(back.odd[1], Infinity); assert.equal(back.odd[2], -Infinity);
  assert.equal(back.odd[3], undefined); assert.equal(back.odd.length, 6);
  assert.equal(back.odd[5], 1e-310);
  assert.ok(back.m instanceof Map && back.m.get(0).marks instanceof Map);
  assert.deepEqual(back.m.get(0).marks.get(3), [1.5, 2]);
  assert.equal(back.m.get(7), null);
  assert.ok(back.s instanceof Set && back.s.has('x') && back.s.has(2));
  assert.equal(back.when.getTime(), 1700000000000);
  assert.deepEqual(back.dollar, { $r: 5, $id: 'no' });
  assert.deepEqual(classes, ['Thing']);
  assert.equal(back.thing.a, 1);
  assert.ok(!('fn' in back) && !('pr' in back));
  assert.equal(back.blob.type, 'text/plain');
});

test('graph: known classes come back as themselves (the local frame keeps its methods)', () => {
  const F = new LocalFrame(51.5, -0.1, 12);
  F.groundGuess = 3;
  const { back, classes } = roundTrip({ ds: { frame: F }, also: F });
  assert.deepEqual(classes, []);
  assert.ok(back.ds.frame instanceof LocalFrame);
  assert.equal(back.ds.frame, back.also);
  assert.equal(back.ds.frame.groundGuess, 3);
  const a = F.toGeodetic(120, -40, 5), b = back.ds.frame.toGeodetic(120, -40, 5);
  assert.deepEqual(b, a);
});

test('graph: a typed array shared by two objects, and a subarray, come back right', () => {
  const big = new Uint8Array(300).map((_, i) => i % 251);
  const part = big.subarray(100, 250);
  const { back } = roundTrip({ a: big, b: big, part });
  assert.equal(back.a, back.b);
  assert.equal(back.part.length, 150);
  assert.equal(back.part[0], 100);
});

test('crc32Update matches the plain CRC, in one go and in pieces', () => {
  for (const n of [0, 1, 7, 8, 9, 63, 1000, 100003]) {
    const b = new Uint8Array(n).map((_, i) => (i * 2654435761) >>> 24);
    assert.equal(crc32Update(0, b), crc32(b), `n=${n}`);
    const k = Math.floor(n / 3);
    assert.equal(crc32Update(crc32Update(0, b.subarray(0, k)), b.subarray(k)), crc32(b));
  }
});

async function zipCheck(force64) {
  const entries = [
    { name: 'project.json', data: new TextEncoder().encode('{"a":1}') },
    { name: 'bin/0', data: new Float32Array([1, 2, 3]).map((x) => x * 1.5) && new Uint8Array(new Float32Array([1.5, 3, 4.5]).buffer) },
    { name: 'tiles/18/1/2.webp', data: new Blob([new Uint8Array([9, 8, 7, 6])], { type: 'image/webp' }) },
    { name: 'empty', data: new Uint8Array(0) },
  ];
  const blob = await writeZipParts(entries, { force64 });
  const z = await openZipFile(blob);
  assert.deepEqual(z.names, entries.map((e) => e.name));
  assert.equal(await z.text('project.json'), '{"a":1}');
  assert.deepEqual([...new Float32Array((await z.bytes('bin/0')).buffer)], [1.5, 3, 4.5]);
  const t = z.blobSync('tiles/18/1/2.webp', 'image/webp');
  assert.equal(t.type, 'image/webp');
  assert.deepEqual([...new Uint8Array(await t.arrayBuffer())], [9, 8, 7, 6]);
  assert.equal(z.size('empty'), 0);
  assert.equal(z.trusted, true);
  // another zip reader agrees (names, contents, CRCs)
  const dir = mkdtempSync(join(tmpdir(), 'omz-')), file = join(dir, 'p.zip');
  writeFileSync(file, new Uint8Array(await blob.arrayBuffer()));
  const out = execFileSync('python3', ['-I', '-c', 'import sys,zipfile\nz=zipfile.ZipFile(sys.argv[1])\nprint(z.testzip())\nprint(",".join(z.namelist()))\nprint(z.read("tiles/18/1/2.webp").hex())', file]).toString().trim().split('\n');
  assert.deepEqual(out, ['None', entries.map((e) => e.name).join(','), '09080706']);
}

test('zip from parts: read back here and by another zip reader', () => zipCheck(false));
test('zip64 records: read back here and by another zip reader', () => zipCheck(true));

test('zip: more than 65 535 entries (zip64 count)', async () => {
  const entries = Array.from({ length: 66000 }, (_, i) => ({ name: `t/${i}`, data: new Uint8Array([i & 255]) }));
  const z = await openZipFile(await writeZipParts(entries));
  assert.equal(z.names.length, 66000);
  assert.deepEqual([...(await z.bytes('t/65999'))], [65999 & 255]);
  assert.deepEqual([...new Uint8Array(await z.blobSync('t/300').arrayBuffer())], [300 & 255]);
});

test('project: saved and opened again, with its 3D caches still matching', async () => {
  const S = { x0: 0, y0: 0, cell: 1, w: 40, h: 30, z: new Float32Array(1200).fill(2.5) };
  const recon = { ok: true, rms: 0.8, aligned: 2, dense: { surface: S, score: new Uint8Array(1200).fill(1) }, surface: S, points: { xyz: new Float32Array(300), n: 100 } };
  const images = [{ id: 0, name: 'a.JPG', size: 10, R: new Float64Array(9), C: [1, 2, 3], enabled: true, aligned: true, meta: { width: 4000, height: 3000, lat: 51, lon: -1 } },
    { id: 1, name: 'b.JPG', size: 11, R: new Float64Array(9), C: [2, 2, 3], enabled: true, aligned: true, meta: { width: 4000, height: 3000, lat: 51, lon: -1 } }];
  const ds = { ok: true, images, cameras: { c: { K: { f: 3000, cx: 2000, cy: 1500, w: 4000, h: 3000 } } }, frame: new LocalFrame(51, -1, 0) };
  const map = { z: 20, minZ: 14, pixel: 0.02 };
  const mesh = { pos: new Float32Array(3000), idx: new Uint32Array(3000), nv: 1000, nt: 1000, origin: [5, 6], bounds: [0, 0, 40, 30], step: 0.5, tolerance: 0.02 };
  const splat = { S: new Float32Array(14 * 500).fill(0.25), n: 500, loss: 0.04 };
  const store = new TileStore();
  store.set(20, 1, 2, new Blob([new Uint8Array([1, 2, 3])], { type: 'image/webp' }));
  store.set(19, 0, 1, new Blob([new Uint8Array([4, 5])], { type: 'image/png' }));
  const prep = new Map([[0, { w: 1400, h: 1050, s: 0.35, sharp: 0.9, expo: { mean: 120 }, kp: new Float32Array(500), grey: new Uint8Array(1400 * 1050), thumb: new Blob(['jpg'], { type: 'image/jpeg' }), matchSize: 1400, thumbURL: 'blob:old' }]]);
  const project = {
    ds, recon, map, store, prep, analysis: { summary: { area: 1200 } }, area: [[51, -1], [51.001, -1], [51.001, -1.001]], gcps: [{ id: 'g', marks: new Map([[0, [10, 20]]]) }],
    seamEdits: [], alignKey: 'high:0,1|', renderOpts: { edges: 'trim' }, stage: 'rendered',
    cache3d: { mesh: { S, key: 'medium|x', mesh }, splats: { standard: { r: recon, res: splat } }, splatRun: { p: Promise.resolve() } },
  };
  const { blob, classes } = await saveProject(project, { preset: 'high', view3d: { open: true, show: 'splats' } });
  assert.deepEqual(classes, []);
  const fresh = { store: new TileStore(), prep: new Map() };
  const { ui, head } = await loadProject(fresh, new File([blob], 'site.omproj'));
  assert.equal(head.photos, 2);
  assert.deepEqual(ui, { preset: 'high', view3d: { open: true, show: 'splats' } });
  assert.equal(fresh.cache3d.mesh.S, fresh.recon.dense.surface, 'the mesh cache still belongs to the surface');
  assert.equal(fresh.recon.surface, fresh.recon.dense.surface);
  assert.equal(fresh.cache3d.splats.standard.r, fresh.recon, 'the splats still belong to the alignment');
  assert.ok(!fresh.cache3d.splatRun, 'a training run is not saved');
  assert.deepEqual([...fresh.cache3d.splats.standard.res.S.subarray(0, 3)], [0.25, 0.25, 0.25]);
  assert.equal(fresh.cache3d.mesh.mesh.idx.constructor, Uint32Array);
  assert.equal(fresh.ds.images[1].C[0], 2);
  assert.ok(fresh.ds.frame instanceof LocalFrame);
  assert.ok(fresh.gcps[0].marks instanceof Map);
  assert.equal(fresh.stage, 'rendered');
  const p0 = fresh.prep.get(0);
  assert.ok(p0.lite && !p0.grey && !p0.kp && p0.matchSize == null && p0.size === 1400 && p0.sharp === 0.9);
  assert.equal(await p0.thumb.text(), 'jpg');
  assert.equal(fresh.store.count, 2);
  const t = fresh.store.get(20, 1, 2);
  assert.equal(t.type, 'image/webp');
  assert.deepEqual([...new Uint8Array(await t.arrayBuffer())], [1, 2, 3]);
  assert.equal(fresh.store.get(19, 0, 1).type, 'image/png');
  assert.equal(fresh.store.maxZ, 20);
  assert.equal(fresh.opened.name, 'site.omproj');
});

test('project: a file that is not a project is refused clearly', async () => {
  const blob = await writeZipParts([{ name: 'doc.kml', data: new Uint8Array([1]) }]);
  await assert.rejects(loadProject({ store: new TileStore() }, blob), /not a project file/);
  await assert.rejects(loadProject({ store: new TileStore() }, new Blob(['hello world, not a zip at all'])), /not a zip/);
});

test('mobile ZIP writer bounds writes and matches the regular archive exactly', async () => {
  const bytes = new Uint8Array(3 * 1024 * 1024 + 73);
  for (let i=0;i<bytes.length;i++) bytes[i]=i%251;
  const entries = [{name:'bin/0',data:bytes.subarray(5)}, {name:'blob/0',data:new Blob([bytes])}, {name:'empty',data:new Uint8Array()}];
  const opts = { date:new Date(2026,1,1), force64:true };
  const normal = await writeZipParts(entries,opts);
  const chunks = [];
  const size = await writeZipParts(entries, { ...opts, lowMemory:true, writable:{
    async write(part) {
      assert.ok((part.size ?? part.byteLength)<=1024*1024);
      chunks.push(part);
    }
  }});
  assert.equal(size, normal.size);
  assert.deepEqual(new Uint8Array(await new Blob(chunks).arrayBuffer()),new Uint8Array(await normal.arrayBuffer()));
});

test('mobile ZIP writer hands the file writer whole buffers only, never views into bigger arrays', async () => {
  // (Safari's file writer has written a view as the whole array under it: the file came out the wrong size)
  const big = new Float32Array(700000).map((_, i) => i * 0.5), bytes = new Uint8Array(big.buffer, 4000, 2500000);
  const entries = [{ name: 'bin/0', data: bytes }, { name: 'tile', data: new Blob([new Uint8Array(300).fill(7)]) }, { name: 'bin/1', data: bytes.subarray(10, 500) }];
  const opts = { date: new Date(2026, 1, 1) };
  const normal = await writeZipParts(entries, opts);
  const chunks = [];
  const size = await writeZipParts(entries, { ...opts, lowMemory: true, writable: {
    async write(part) {
      assert.ok(part instanceof ArrayBuffer, 'a whole ArrayBuffer');
      chunks.push(new Uint8Array(part).slice()); // (as a buggy writer would: the whole buffer)
    },
  } });
  assert.equal(size, normal.size);
  assert.deepEqual(new Uint8Array(await new Blob(chunks).arrayBuffer()), new Uint8Array(await normal.arrayBuffer()));
});
