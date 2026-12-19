// The splat viewer page's sources (js/splatsources.js: what is typed or pasted, folder listings from
// GitHub, Hugging Face and a .json list) and the compact .splat it saves (writeDotSplat).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseSource, sourceText, intoFolder, pagesSource, listSource, lfsPointer, sizeText } from '../js/splatsources.js';
import { writeDotSplat, readDotSplat, readSplatFile, transformSplats, upRotation, guessUp, uprightSplats } from '../js/splatfile.js';
import { SF, sigmoid } from '../js/splat.js';

test('sources: GitHub short form, page addresses and files', () => {
  assert.deepEqual(parseSource('dec3ptor/splats'), { kind: 'github', owner: 'dec3ptor', repo: 'splats', path: '', ref: '' });
  assert.deepEqual(parseSource(' someone/my-site/models/park @gh-pages '.replace(' @', '@')), { kind: 'github', owner: 'someone', repo: 'my-site', path: 'models/park', ref: 'gh-pages' });
  assert.deepEqual(parseSource('https://github.com/someone/my-site'), { kind: 'github', owner: 'someone', repo: 'my-site', path: '', ref: '' });
  assert.deepEqual(parseSource('https://github.com/someone/my-site/tree/main/splats/2026'), { kind: 'github', owner: 'someone', repo: 'my-site', path: 'splats/2026', ref: 'main' });
  const f = parseSource('https://github.com/someone/my-site/blob/main/splats/park%20one.ply');
  assert.equal(f.kind, 'file');
  assert.equal(f.name, 'park one.ply');
  assert.equal(f.url, 'https://raw.githubusercontent.com/someone/my-site/main/splats/park%20one.ply');
  assert.equal(parseSource('https://raw.githubusercontent.com/a/b/main/x.splat').kind, 'file');
  assert.equal(parseSource(''), null);
  assert.equal(parseSource('just words'), null);
  assert.equal(parseSource('ftp://example.com/x.ply'), null);
});

test('sources: Hugging Face, .json lists and direct links', () => {
  assert.deepEqual(parseSource('https://huggingface.co/datasets/someone/scans/tree/main/park'), { kind: 'hf', type: 'dataset', owner: 'someone', repo: 'scans', ref: 'main', path: 'park' });
  assert.deepEqual(parseSource('hf:someone/scans/park@v2'), { kind: 'hf', type: 'dataset', owner: 'someone', repo: 'scans', path: 'park', ref: 'v2' });
  assert.deepEqual(parseSource('https://huggingface.co/someone/model-repo'), { kind: 'hf', type: 'model', owner: 'someone', repo: 'model-repo', ref: 'main', path: '' });
  const f = parseSource('https://huggingface.co/datasets/someone/scans/resolve/main/park/site.ply');
  assert.equal(f.kind, 'file');
  assert.equal(f.url, 'https://huggingface.co/datasets/someone/scans/resolve/main/park/site.ply');
  assert.deepEqual(parseSource('https://bucket.example.com/splats/list.json'), { kind: 'json', url: 'https://bucket.example.com/splats/list.json' });
  assert.deepEqual(parseSource('https://bucket.example.com/a/site.splat?x=1'), { kind: 'file', name: 'site.splat', url: 'https://bucket.example.com/a/site.splat?x=1' });
  // (written back short, and read again the same)
  for (const t of ['dec3ptor/splats/park@main', 'hf:someone/scans/park', 'https://bucket.example.com/splats/list.json']) assert.equal(sourceText(parseSource(t)), t);
  assert.deepEqual(parseSource(sourceText(parseSource('https://huggingface.co/someone/model-repo/tree/main/a'))), parseSource('https://huggingface.co/someone/model-repo/tree/main/a'));
});

test('sources: folders in and out, and the Pages site\'s own repository', () => {
  const s = parseSource('o/r/a/b');
  assert.equal(intoFolder(s, 'c').path, 'a/b/c');
  assert.equal(intoFolder(s, '..').path, 'a');
  assert.deepEqual(pagesSource({ hostname: 'dec3ptor.github.io', pathname: '/OrthoMapper/viewer.html' }), { kind: 'github', owner: 'dec3ptor', repo: 'OrthoMapper', path: 'splats', ref: '' });
  assert.deepEqual(pagesSource({ hostname: 'someone.github.io', pathname: '/viewer.html' }), { kind: 'github', owner: 'someone', repo: 'someone.github.io', path: 'splats', ref: '' });
  assert.equal(pagesSource({ hostname: 'localhost', pathname: '/viewer.html' }), null);
});

const res = (status, body, headers = {}) => ({ ok: status >= 200 && status < 300, status, headers: { get: (k) => headers[k.toLowerCase()] ?? null }, json: async () => body });

test('GitHub listing: splat files and folders, remembered with its ETag', async () => {
  const calls = [], mem = new Map();
  const store = { get: (k) => mem.get(k), set: (k, v) => mem.set(k, v) };
  const body = [
    { name: 'b-site.ply', path: 'splats/b-site.ply', size: 5e6, type: 'file', sha: 'sha1', download_url: 'https://raw.githubusercontent.com/o/r/main/splats/b-site.ply' },
    { name: 'README.md', path: 'splats/README.md', size: 10, type: 'file', sha: 'x', download_url: 'https://raw.githubusercontent.com/o/r/main/splats/README.md' },
    { name: 'a.splat', path: 'splats/a.splat', size: 32e4, type: 'file', sha: 'sha2', download_url: 'https://raw.githubusercontent.com/o/r/main/splats/a.splat' },
    { name: 'old', path: 'splats/old', type: 'dir', sha: 'd' },
  ];
  let n = 0;
  const fetchFn = async (url, o) => { calls.push({ url, headers: o.headers }); return n++ ? res(304, null) : res(200, body, { etag: 'W/"1"' }); };
  const src = parseSource('o/r/splats');
  const a = await listSource(src, { fetchFn, store });
  assert.equal(calls[0].url, 'https://api.github.com/repos/o/r/contents/splats');
  assert.deepEqual(a.items.map((i) => [i.kind, i.name]), [['dir', 'old'], ['file', 'a.splat'], ['file', 'b-site.ply']]);
  assert.equal(a.items[1].url, 'https://raw.githubusercontent.com/o/r/main/splats/a.splat');
  assert.equal(a.items[1].key, 'sha2');
  // (asked again: If-None-Match, and the 304 gives the same list)
  const b = await listSource(src, { fetchFn, store });
  assert.equal(calls[1].headers['If-None-Match'], 'W/"1"');
  assert.deepEqual(b.items, a.items);
  // (with a token: sent, and the files come through the API)
  const c = await listSource({ ...src, ref: 'dev' }, { fetchFn: async (url, o) => { calls.push({ url, headers: o.headers }); return res(200, body, {}); }, token: 'tok' });
  assert.equal(calls[2].headers.Authorization, 'Bearer tok');
  assert.equal(c.items[1].url, 'https://api.github.com/repos/o/r/contents/splats/a.splat?ref=dev');
  assert.ok(c.items[1].api);
});

test('GitHub listing: clear words when it cannot list', async () => {
  const src = parseSource('o/r/splats');
  await assert.rejects(listSource(src, { fetchFn: async () => res(404, {}) }), /Nothing at o\/r\/splats/);
  await assert.rejects(listSource(src, { fetchFn: async () => res(403, {}, { 'x-ratelimit-remaining': '0' }) }), /60 listings an hour/);
  await assert.rejects(listSource(src, { fetchFn: async () => res(200, { type: 'file' }) }), /is a file, not a folder/);
  // (the limit used up with a list from before: that list, and a note)
  const mem = new Map([['https://api.github.com/repos/o/r/contents/splats', { etag: 'e', list: [{ name: 'a.ply', path: 'splats/a.ply', size: 1, type: 'file', sha: 's', download_url: 'https://x/a.ply' }] }]]);
  const r = await listSource(src, { fetchFn: async () => res(403, {}, { 'x-ratelimit-remaining': '0' }), store: { get: (k) => mem.get(k), set() {} } });
  assert.equal(r.items.length, 1);
  assert.match(r.note, /hourly limit/);
});

test('Hugging Face and .json listings', async () => {
  let asked = '';
  const hf = await listSource(parseSource('hf:someone/scans/park'), { fetchFn: async (url) => { asked = url; return res(200, [
    { type: 'file', path: 'park/site.ply', size: 134, oid: 'p', lfs: { oid: 'big', size: 9e7 } },
    { type: 'directory', path: 'park/old', oid: 'd' },
    { type: 'file', path: 'park/notes.txt', size: 4, oid: 'n' },
  ]); } });
  assert.equal(asked, 'https://huggingface.co/api/datasets/someone/scans/tree/main/park');
  assert.deepEqual(hf.items.map((i) => i.name), ['old', 'site.ply']);
  assert.equal(hf.items[1].size, 9e7);
  assert.equal(hf.items[1].url, 'https://huggingface.co/datasets/someone/scans/resolve/main/park/site.ply');
  const js = await listSource(parseSource('https://b.example.com/s/list.json'), { fetchFn: async () => res(200, { files: [{ name: 'Park', url: 'park.splat', size: 320 }, 'https://c.example.com/x.ply', { nope: 1 }] }) });
  assert.deepEqual(js.items.map((i) => [i.name, i.url]), [['Park', 'https://b.example.com/s/park.splat'], ['x.ply', 'https://c.example.com/x.ply']]);
  await assert.rejects(listSource(parseSource('https://b.example.com/s/list.json'), { fetchFn: async () => res(200, { a: 1 }) }), /not a list of files/);
});

test('Git LFS pointers and sizes', () => {
  const p = new TextEncoder().encode('version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 52428800\n');
  assert.equal(lfsPointer(p), 52428800);
  assert.equal(lfsPointer(new TextEncoder().encode('ply\nformat binary_little_endian 1.0\n')), 0);
  assert.equal(sizeText(32e6), '30.5 MB');
  assert.equal(sizeText(2000), '2 KB');
});

test('compact .splat: written and read back (32 bytes a splat, most visible first)', async () => {
  const n = 300, S = new Float32Array(SF * n);
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < n; i++) {
    const o = SF * i;
    S[o] = rnd() * 40 - 20; S[o + 1] = rnd() * 40 - 20; S[o + 2] = rnd() * 3;
    S[o + 3] = rnd() * 8 - 4;
    for (let a = 0; a < 3; a++) S[o + 4 + a] = Math.log(0.02 + rnd() * 0.3);
    const q = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5, rnd() - 0.5], L = Math.hypot(...q);
    for (let a = 0; a < 4; a++) S[o + 8 + a] = q[a] / L;
    for (let c = 0; c < 3; c++) S[o + 12 + c] = rnd();
  }
  const blob = writeDotSplat(S, n), buf = await blob.arrayBuffer();
  assert.equal(buf.byteLength, 32 * n);
  const raw = readDotSplat(buf);
  assert.equal(raw.n, n);
  // (written y down, as 3D Gaussian splatting's frame; turned back here: z up)
  const r = { n, S: transformSplats(raw.S, n, null, upRotation(1, -1)).S };
  // (each splat found again, by its middle, with its size, colour, opacity and turn)
  const byPos = new Map();
  for (let i = 0; i < n; i++) byPos.set([0, 1, 2].map((a) => S[SF * i + a].toFixed(4)).join(), i);
  let prev = Infinity;
  for (let k = 0; k < n; k++) {
    const o = SF * k, i = byPos.get([0, 1, 2].map((a) => r.S[o + a].toFixed(4)).join());
    assert.ok(i !== undefined, 'a splat moved');
    const s = SF * i;
    for (let a = 0; a < 3; a++) { assert.ok(Math.abs(r.S[o + 4 + a] - S[s + 4 + a]) < 1e-5); assert.ok(Math.abs(r.S[o + 12 + a] - S[s + 12 + a]) <= 0.5 / 255 + 1e-6); }
    assert.ok(Math.abs(sigmoid(r.S[o + 3]) - sigmoid(S[s + 3])) <= 0.5 / 255 + 1e-6);
    const dot = Math.abs([0, 1, 2, 3].reduce((d, a) => d + r.S[o + 8 + a] * S[s + 8 + a], 0));
    assert.ok(dot > 0.999, `turn ${dot}`);
    const w = sigmoid(S[s + 3]) * Math.exp(S[s + 4] + S[s + 5] + S[s + 6]);
    assert.ok(w <= prev + 1e-12, 'most visible first');
    prev = w;
  }
  // (and as a file: by its name)
  assert.equal(readSplatFile(buf, 'site.splat').n, n);
});

test('a compact copy of a sloping site opens the right way up', async () => {
  // a site on a slope, z up: ground rising 12 m across it, roofs and trees 3 to 8 m above it, so
  // the heights are spread evenly (the ground does not show as the low end)
  let seed = 3;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const n = 6000, S = new Float32Array(SF * n);
  for (let i = 0; i < n; i++) {
    const o = SF * i, x = rnd() * 60 - 30, y = rnd() * 60 - 30, ground = (y / 30) * 6;
    S[o] = x; S[o + 1] = y; S[o + 2] = ground + (i % 2 ? 3 + rnd() * 5 : 0);
    S[o + 3] = 3; S[o + 4] = S[o + 5] = S[o + 6] = Math.log(0.2); S[o + 8] = 1; S[o + 12] = 0.5;
  }
  const raw = readSplatFile(await writeDotSplat(S, n).arrayBuffer(), 'site.splat');
  assert.deepEqual(guessUp(raw.S, raw.n), upRotation(1, -1), 'y down: the way it was written');
  const u = uprightSplats(raw);
  // (the roofs above the ground again: off the slope's line, the ground is the low end, all at one height)
  let sy = 0, sz = 0, syy = 0, syz = 0;
  for (let i = 0; i < n; i++) { const y = u.S[SF * i + 1], z = u.S[SF * i + 2]; sy += y; sz += z; syy += y * y; syz += y * z; }
  const a = (n * syz - sy * sz) / (n * syy - sy * sy), b = (sz - a * sy) / n;
  const res = [...Array(n).keys()].map((i) => u.S[SF * i + 2] - (a * u.S[SF * i + 1] + b)).sort((p, q) => p - q);
  assert.ok(res[Math.floor(0.45 * n)] - res[Math.floor(0.05 * n)] < 0.5, 'the ground lowest');
  assert.ok(res[Math.floor(0.95 * n)] - res[Math.floor(0.55 * n)] > 2, 'the roofs above it');
  // the same site written by an older version (z up) is taken as z up, not upside down
  const zUp = new Float32Array(S);
  assert.deepEqual(guessUp(zUp, n), [1, 0, 0, 0, 1, 0, 0, 0, 1]);
});
