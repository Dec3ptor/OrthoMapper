// The shared splat gallery's Worker (cloud/gallery-worker.js), run against an R2 bucket kept in
// memory: listing, uploads and their checks (size, kind, daily and total limits, allowed sites),
// downloads (whole and ranges) and deleting (the uploader's key, the keeper's key).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import worker from '../cloud/gallery-worker.js';
import { listGallery } from '../js/gallery.js';

/** Just enough of R2's bucket for the Worker. */
class FakeR2 {
  constructor() { this.m = new Map(); }
  async put(key, body, o = {}) {
    const bytes = new Uint8Array(await new Response(body).arrayBuffer());
    this.m.set(key, { bytes, httpMetadata: o.httpMetadata || {}, customMetadata: o.customMetadata || {}, uploaded: new Date() });
    return { key, size: bytes.length };
  }
  obj(key, e, range) {
    let off = 0, len = e.bytes.length;
    if (range instanceof Headers) { const m = /bytes=(\d+)-(\d*)/.exec(range.get('range') || ''); if (m) { off = +m[1]; len = (m[2] ? +m[2] + 1 : e.bytes.length) - off; } }
    else if (range) { off = range.offset || 0; len = range.length ?? e.bytes.length - off; }
    return { key, size: e.bytes.length, etag: 'e' + e.bytes.length, httpEtag: '"e"', httpMetadata: e.httpMetadata, customMetadata: e.customMetadata, range: range ? { offset: off, length: len } : undefined, body: new Response(e.bytes.slice(off, off + len)).body };
  }
  async get(key, o = {}) { const e = this.m.get(key); return e ? this.obj(key, e, o.range) : null; }
  async head(key) { const e = this.m.get(key); return e ? { key, size: e.bytes.length, httpMetadata: e.httpMetadata, customMetadata: e.customMetadata } : null; }
  async delete(key) { this.m.delete(key); }
  async list({ prefix = '', limit = 1000, cursor } = {}) {
    const keys = [...this.m.keys()].filter((k) => k.startsWith(prefix)).sort(), from = cursor ? +cursor : 0, page = keys.slice(from, from + Math.min(limit, 2));
    return { objects: page.map((k) => ({ key: k, size: this.m.get(k).bytes.length, uploaded: this.m.get(k).uploaded, customMetadata: this.m.get(k).customMetadata })), truncated: from + page.length < keys.length, cursor: String(from + page.length) };
  }
}

const SITE = 'https://dec3ptor.github.io';
const mkEnv = (o = {}) => ({ BUCKET: new FakeR2(), ADMIN_KEY: 'keeper-secret', ALLOWED_ORIGINS: SITE, MAX_FILE_MB: '1', UPLOADS_PER_DAY: '3', ...o });
const ply = (n = 100) => { const b = new Uint8Array(n); b.set(new TextEncoder().encode('ply\nformat binary_little_endian 1.0\n')); return b; };
const call = (env, method, path, { body, headers = {}, ip = '203.0.113.7' } = {}) => worker.fetch(new Request('https://gallery.example.workers.dev' + path, {
  method, body, headers: { origin: SITE, 'cf-connecting-ip': ip, ...(body ? { 'content-length': String(body.byteLength) } : {}), ...headers },
}), env, { waitUntil() {} });
const up = (env, bytes, name, o = {}) => call(env, 'POST', '/upload', { body: bytes, headers: { 'x-file-name': encodeURIComponent(name), 'x-title': encodeURIComponent(o.title || ''), ...(o.headers || {}) }, ip: o.ip });

test('gallery: share, list, download (whole and a range), CORS', async () => {
  const env = mkEnv();
  const pre = await call(env, 'OPTIONS', '/upload');
  assert.equal(pre.status, 204);
  assert.equal(pre.headers.get('access-control-allow-origin'), SITE);
  assert.match(pre.headers.get('access-control-allow-headers'), /x-file-name/);
  const r = await up(env, ply(4000), '../../Park <b>scan.ply', { title: 'Park <script>x</script>' });
  assert.equal(r.status, 201);
  const j = await r.json();
  assert.equal(j.name, 'Park _b_scan.ply');
  assert.match(j.deleteKey, /^[0-9a-f]{32}$/);
  // a .splat (32 bytes a splat) and a .glb
  const glb = new Uint8Array(64); glb.set([0x67, 0x6c, 0x54, 0x46, 2,0,0,0,64]);
  assert.equal((await up(env, new Uint8Array(32 * 10), 'a.splat')).status, 201);
  assert.equal((await up(env, glb, 'b.glb')).status, 201);
  const L = await (await call(env, 'GET', '/list')).json();
  assert.equal(L.items.length, 3);
  assert.equal(L.used, 4000 + 320 + 64);
  const park = L.items.find((i) => i.id === j.id);
  assert.equal(park.title, 'Park script x /script');
  assert.ok(!('ip' in park) && !('del' in park), 'no addresses or keys in the list');
  const d = await call(env, 'GET', park.url);
  assert.equal(d.status, 200);
  assert.equal(d.headers.get('x-content-type-options'), 'nosniff');
  assert.deepEqual(new Uint8Array(await d.arrayBuffer()), ply(4000));
  const part = await call(env, 'GET', park.url, { headers: { range: 'bytes=0-2' } });
  assert.equal(part.status, 206);
  assert.equal(part.headers.get('content-range'), 'bytes 0-2/4000');
  assert.equal(new TextDecoder().decode(await part.arrayBuffer()), 'ply');
  // (the client's list: absolute links)
  const g = await listGallery('https://gallery.example.workers.dev', (u) => call(env, 'GET', new URL(u).pathname));
  assert.equal(g.items.length, 3);
  assert.ok(g.items.every((i) => i.url.startsWith('https://gallery.example.workers.dev/f/')));
});

test('gallery: refuses what it should', async () => {
  const env = mkEnv();
  assert.equal((await up(env, ply(), 'notes.txt')).status, 400);
  assert.equal((await up(env, new TextEncoder().encode('<html>hello</html>'.padEnd(64)), 'fake.ply')).status, 400);
  assert.equal((await up(env, new Uint8Array(33), 'odd.splat')).status, 400);
  const big = await up(env, ply(1048576 + 1), 'big.ply');
  assert.equal(big.status, 413);
  assert.match((await big.json()).error, /compact/);
  assert.equal((await up(env, ply(), 'x.ply', { headers: { origin: 'https://elsewhere.example' } })).status, 403);
  assert.equal(env.BUCKET.m.size, 0, 'nothing kept from refused uploads');
  // (a day's uploads from one address; another address still may)
  for (let k = 0; k < 3; k++) assert.equal((await up(env, ply(), `d${k}.ply`)).status, 201);
  const many = await up(env, ply(), 'd3.ply');
  assert.equal(many.status, 429);
  assert.equal((await up(env, ply(), 'other.ply', { ip: '198.51.100.9' })).status, 201);
  // (full)
  const full = mkEnv({ MAX_TOTAL_GB: String(250 / 1073741824) });
  assert.equal((await up(full, ply(200), 'a.ply')).status, 201);
  assert.equal((await up(full, ply(200), 'b.ply')).status, 507);
});

test('gallery: deleting (the uploader, the keeper, nobody else)', async () => {
  const env = mkEnv();
  const a = await (await up(env, ply(), 'a.ply')).json(), b = await (await up(env, ply(), 'b.ply')).json();
  assert.equal((await call(env, 'DELETE', `/f/${a.id}`, { headers: { 'x-delete-key': 'guess' } })).status, 403);
  assert.equal((await call(env, 'DELETE', `/f/${a.id}`)).status, 403);
  assert.equal((await call(env, 'DELETE', `/f/${a.id}`, { headers: { 'x-delete-key': b.deleteKey } })).status, 403, 'one upload\'s key does not delete another');
  assert.equal((await call(env, 'DELETE', `/f/${a.id}`, { headers: { 'x-delete-key': a.deleteKey } })).status, 200);
  assert.equal((await call(env, 'DELETE', `/f/${b.id}`, { headers: { 'x-delete-key': 'keeper-secret' } })).status, 200);
  assert.equal((await (await call(env, 'GET', '/list')).json()).items.length, 0);
  assert.equal((await call(env, 'GET', `/f/${a.id}/a.ply`)).status, 404);
  // (no keeper's key set: an empty key deletes nothing)
  const env2 = mkEnv({ ADMIN_KEY: '' }), c = await (await up(env2, ply(), 'c.ply')).json();
  assert.equal((await call(env2, 'DELETE', `/f/${c.id}`, { headers: { 'x-delete-key': '' } })).status, 403);
});

test('gallery: preview pictures (the uploader or the keeper sets one; listed; gone with the upload)', async () => {
  const env = mkEnv();
  const j = await (await up(env, ply(500), 'site.ply')).json();
  const jpeg = new Uint8Array(2000); jpeg.set([0xff, 0xd8, 0xff, 0xe0]);
  const pic = (bytes, key) => call(env, 'POST', `/t/${j.id}`, { body: bytes, headers: { 'x-delete-key': key, 'content-type': 'image/jpeg' } });
  assert.equal((await pic(jpeg, 'not-the-key')).status, 403);
  assert.equal((await pic(new TextEncoder().encode('<svg onload=alert(1)>'.padEnd(64)), j.deleteKey)).status, 400, 'pictures only');
  assert.equal((await pic(new Uint8Array(401 * 1024).fill(0xff), j.deleteKey)).status, 413);
  assert.equal((await call(env, 'POST', `/t/${j.id}`, { body: jpeg, headers: { 'x-delete-key': j.deleteKey, origin: 'https://elsewhere.example' } })).status, 403, 'from the allowed site only');
  assert.equal((await call(env, 'POST', '/t/nosuchid1', { body: jpeg, headers: { 'x-delete-key': j.deleteKey } })).status, 404);
  assert.equal((await pic(jpeg, j.deleteKey)).status, 201);
  let L = await (await call(env, 'GET', '/list')).json();
  assert.match(L.items[0].thumb, new RegExp(`^/t/${j.id}\\?v=\\d+$`));
  assert.equal(L.used, 500, 'pictures are not counted as uploads');
  const t = await call(env, 'GET', `/t/${j.id}`);
  assert.equal(t.status, 200);
  assert.equal(t.headers.get('content-type'), 'image/jpeg');
  assert.equal(t.headers.get('x-content-type-options'), 'nosniff');
  assert.deepEqual(new Uint8Array(await t.arrayBuffer()), jpeg);
  // the keeper can change it too; a PNG this time
  const png = new Uint8Array(100); png.set([0x89, 0x50, 0x4e, 0x47]);
  assert.equal((await pic(png, 'keeper-secret')).status, 201);
  assert.equal((await call(env, 'GET', `/t/${j.id}`)).headers.get('content-type'), 'image/png');
  // (the client's list: an absolute link to the picture)
  const g = await listGallery('https://gallery.example.workers.dev', (u) => call(env, 'GET', new URL(u).pathname));
  assert.match(g.items[0].thumb, /^https:\/\/gallery\.example\.workers\.dev\/t\//);
  // deleted with its upload
  assert.equal((await call(env, 'DELETE', `/f/${j.id}`, { headers: { 'x-delete-key': j.deleteKey } })).status, 200);
  assert.equal((await call(env, 'GET', `/t/${j.id}`)).status, 404);
  L = await (await call(env, 'GET', '/list')).json();
  assert.equal(L.items.length, 0);
});


import { GalleryGate } from '../cloud/gallery-worker.js';
test('unlisted uploads only resolve by link and never appear in the list', async () => {
  const env=mkEnv();
  const site={access:'unlisted',origin:[-37,176,8],captured:'2026-12-19'};
  const headers={'x-file-name':'test.splat','x-site':encodeURIComponent(JSON.stringify(site))};
  const r=await call(env,'POST','/publish/',{headers,body:new Uint8Array(320)});
  assert.equal(r.status,201);
  const {id}=await r.json();
  assert.match(id,/^[a-f0-9]{32}$/);
  assert.deepEqual((await (await call(env,'GET','/list')).json()).items,[]);
  const found=await (await call(env,'GET','/item/'+id)).json();
  assert.deepEqual(found.origin,site.origin);
  assert.equal(found.access,'unlisted');
  assert.equal(found.del,undefined);
  assert.equal((await call(env,'POST','/publish',{headers:{'x-file-name':'test.splat'},body:new Uint8Array(320)})).status,400);
});

test('serialise concurrent uploads against the same daily limit',async()=>{
  const env=mkEnv({UPLOADS_PER_DAY:'1'});
  const gate=new GalleryGate({},env);
  env.GATE={idFromName:x=>x,get:()=>gate};
  const results=await Promise.all([up(env,ply(),'a.ply'),up(env,ply(),'b.ply')]);
  assert.deepEqual(results.map(r=>r.status).sort(),[201,429]);
});
