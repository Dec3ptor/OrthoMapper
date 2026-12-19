// OrthoMapper shared splat gallery: a Cloudflare Worker in front of an R2 bucket. Anyone can list,
// download and upload splats (.ply, .splat, .glb); an upload shows at once. It is one file with no
// imports, so it can be pasted into the Cloudflare dashboard's code editor (see the README).
//
// Settings (Worker → Settings → Variables and secrets, and Bindings):
//   BUCKET           R2 bucket binding (required)
//   ADMIN_KEY        secret: deletes any upload (type it in the viewer's Settings)
//   ALLOWED_ORIGINS  sites whose pages may upload, comma separated (default: any)
//   MAX_FILE_MB      largest upload (default 95; a free-plan Worker takes at most 100 MB a request)
//   MAX_TOTAL_GB     uploads stop past this (default 9.5, inside R2's free 10 GB)
//   UPLOADS_PER_DAY  uploads a day from one address (default 10)
//
// Routes: GET /list · POST /upload (the file as the body; x-file-name, x-title) · GET /f/<id>/<name>
// (the file) · DELETE /f/<id> (x-delete-key: the uploader's key, or ADMIN_KEY) · POST /t/<id> (its
// preview picture, a JPEG, PNG or WebP of at most 400 KB, as the body; x-delete-key as for deleting)
// · GET /t/<id> (the picture).

const VIEWABLE = /\.(ply|splat|glb)$/i;
const DAY = 86400000;
const MAX_THUMB = 400 * 1024;

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url), cors = corsHeaders(request, env);
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: cors });
    try {
      if (request.method === 'POST' && ['/upload','/publish'].includes(url.pathname.replace(/\/+$/, '')) && env.GATE)
        { const result = await env.GATE.get(env.GATE.idFromName('gallery')).fetch(request); if (result.ok) await forgetList(request, ctx); return result; }
      const path = url.pathname.replace(/\/+$/, '') || '/';
      if (request.method === 'GET' && (path === '/' || path === '/list')) return await list(request, env, ctx, cors);
      const lookup = /^\/item\/([a-z0-9]{6,40})$/.exec(path);
      if (lookup && request.method==='GET') {
        const obj=await find(env,lookup[1]);
        if (!obj) return json({error:'Missing model'},404,cors);
        const m=obj.customMetadata, id=lookup[1];
        return json({id,name:m.name,title:m.title,size:obj.size,url:'/f/'+id+'/'+encodeURIComponent(m.name),...JSON.parse(m.site||'{}')},200,cors);
      }
      if (request.method === 'POST' && ['/upload','/publish'].includes(path)) return await upload(request, env, ctx, cors);
      const m = /^\/f\/([a-z0-9]{6,40})(?:\/([^/]+))?$/.exec(path);
      if (m && (request.method === 'GET' || request.method === 'HEAD')) return await download(request, env, m[1], cors);
      if (m && request.method === 'DELETE') return await remove(request, env, ctx, m[1], cors);
      const t = /^\/t\/([a-z0-9]{6,40})$/.exec(path);
      if (t && (request.method === 'GET' || request.method === 'HEAD')) return await thumb(request, env, t[1], cors);
      if (t && request.method === 'POST') return await setThumb(request, env, ctx, t[1], cors);
      return json({ error: 'Not found' }, 404, cors);
    } catch (e) {
      return json({ error: `The gallery failed: ${e?.message || e}` }, 500, cors);
    }
  },
};

const num = (v, d) => (Number.isFinite(+v) && +v > 0 ? +v : d);
const limits = (env) => ({ maxFile: num(env.MAX_FILE_MB, 95) * 1048576, maxTotal: num(env.MAX_TOTAL_GB, 9.5) * 1073741824, perDay: Math.floor(num(env.UPLOADS_PER_DAY, 10)) });

function origins(env) { return String(env.ALLOWED_ORIGINS || '*').split(',').map((s) => s.trim().replace(/\/$/, '')).filter(Boolean); }
function corsHeaders(request, env) {
  const o = request.headers.get('origin') || '', list = origins(env);
  const allow = list.includes('*') ? '*' : list.includes(o) ? o : list[0] || '*';
  return {
    'access-control-allow-origin': allow, vary: 'origin',
    'access-control-allow-methods': 'GET, HEAD, POST, DELETE, OPTIONS',
    'access-control-allow-headers': 'content-type, x-file-name, x-title, x-delete-key, range, x-site',
    'access-control-expose-headers': 'content-length, content-range, etag',
    'access-control-max-age': '86400',
  };
}
function json(body, status = 200, headers = {}) {
  return new Response(JSON.stringify(body), { status, headers: { ...headers, 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' } });
}

async function sha(text) {
  const d = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, '0')).join('');
}
function randomKey(bytes = 16) { const a = crypto.getRandomValues(new Uint8Array(bytes)); return [...a].map((b) => b.toString(16).padStart(2, '0')).join(''); }
function newId() { return Date.now().toString(36) + [...crypto.getRandomValues(new Uint8Array(5))].map((b) => (b % 36).toString(36)).join(''); }

/** Every upload: { key, id, name, title, size, t, ip, del } (from the bucket's listing, with the notes kept on each). */
async function all(env) {
  const out = [];
  let cursor;
  do {
    const page = await env.BUCKET.list({ prefix: 'f/', include: ['customMetadata'], cursor, limit: 1000 });
    for (const o of page.objects) {
      const m = o.customMetadata || {}, id = o.key.split('/')[1];
      out.push({ key: o.key, id, name: m.name || o.key.split('/').pop(), title: m.title || '', size: o.size, t: +m.t || +new Date(o.uploaded) || 0, site:JSON.parse(m.site || '{}'), ip: m.ip || '', del: m.del || '' });
    }
    cursor = page.truncated ? page.cursor : undefined;
  } while (cursor);
  return out;
}

/** The preview pictures: id → when each was set (to tell a new one from the old). */
async function allThumbs(env) {
  const out = new Map();
  let cursor;
  do {
    const page = await env.BUCKET.list({ prefix: 't/', cursor, limit: 1000 });
    for (const o of page.objects) out.set(o.key.slice(2), +new Date(o.uploaded) || 1);
    cursor = page.truncated ? page.cursor : undefined;
  } while (cursor);
  return out;
}

const listCacheKey = (request) => new Request(new URL('/list', request.url).href);
const edgeCache = () => (typeof caches !== 'undefined' && caches.default ? caches.default : null);

async function list(request, env, ctx, cors) {
  const cache = edgeCache(), ck = listCacheKey(request);
  const hit = cache && (await cache.match(ck));
  if (hit) { const r = new Response(hit.body, hit); for (const [k, v] of Object.entries(cors)) r.headers.set(k, v); return r; }
  const L = limits(env), items = (await all(env)).sort((a, b) => b.t - a.t), thumbs = await allThumbs(env);
  const used = items.reduce((s, i) => s + i.size, 0);
  const body = {
    items: items.filter(i=>i.site.access!=='unlisted').map((i) => ({ ...i.site,
      id: i.id, name: i.name, title: i.title, size: i.size, t: i.t, url: `/f/${i.id}/${encodeURIComponent(i.name)}`,
      ...(thumbs.has(i.id) ? { thumb: `/t/${i.id}?v=${thumbs.get(i.id)}` } : {}),
    })),
    used, maxTotal: L.maxTotal, maxFile: L.maxFile, perDay: L.perDay,
  };
  const res = new Response(JSON.stringify(body), { headers: { ...cors, 'content-type': 'application/json; charset=utf-8', 'cache-control': 'public, max-age=20' } });
  if (cache) ctx?.waitUntil?.(cache.put(ck, res.clone()));
  return res;
}
async function forgetList(request, ctx) { const cache = edgeCache(); if (cache) ctx?.waitUntil?.(cache.delete(listCacheKey(request))); }

function cleanName(raw) {
  let n = decodeURIComponent(String(raw || '')).split(/[\\/]/).pop().replace(/[^\w.\- ()]+/g, '_').replace(/\s+/g, ' ').trim();
  const ext = (/\.(ply|splat|glb)$/i.exec(n)?.[0] || '').toLowerCase();
  n = n.slice(0, 80 - ext.length).replace(/\.(ply|splat|glb)$/i, '');
  return ext ? (n || 'splats') + ext : '';
}
const cleanTitle = (raw) => decodeURIComponent(String(raw || '')).replace(/[\u0000-\u001f\u007f<>]/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 80);

/** The first bytes look like the file its name says (a .splat: 32 bytes a splat). */
function looksRight(name, head, size) {
  const t = String.fromCharCode(...head.slice(0, 4));
  if (/\.ply$/i.test(name)) return /^ply\r?\nformat (ascii|binary_little_endian|binary_big_endian) 1\.0\r?\n/.test(new TextDecoder().decode(head));
  if (/\.glb$/i.test(name)) return t === 'glTF' && size>=20 && new DataView(head.buffer,head.byteOffset).getUint32(8,true)===size && head[4]===2;
  if (/\.splat$/i.test(name)) {
    if (!size || size%32 || head.length<32) return false;
    const v=new DataView(head.buffer,head.byteOffset,head.length);
    for(let i=0;i+32<=head.length;i+=32) for(let j=0;j<6;j++) {
      const f=v.getFloat32(i+j*4,true);
      if(!Number.isFinite(f) || (j>=3 && f<0)) return false;
    }
    return true;
  }
  return false;
}

async function upload(request, env, ctx, cors) {
  const L = limits(env), list = origins(env), origin = request.headers.get('origin') || '';
  if (!list.includes('*') && !list.includes(origin)) return json({ error: 'Uploads are taken only from the OrthoMapper pages.' }, 403, cors);
  const name = cleanName(request.headers.get('x-file-name'));
  if (!name || !VIEWABLE.test(name)) return json({ error: 'Upload a .ply, .splat or .glb file.' }, 400, cors);
  const size = +request.headers.get('content-length');
  if (!Number.isFinite(size) || size <= 0) return json({ error: 'The upload has no length (send the file as the request body).' }, 411, cors);
  if (size > L.maxFile) return json({ error: `The file is ${mb(size)}: the gallery takes up to ${mb(L.maxFile)} a file. Save a compact (.splat) copy, about a third of the size.` }, 413, cors);
  const items = await all(env), used = items.reduce((s, i) => s + i.size, 0);
  if (used + size > L.maxTotal) return json({ error: `The gallery is full (${mb(used)} of ${mb(L.maxTotal)}).` }, 507, cors);
  const ip = (await sha((request.headers.get('cf-connecting-ip') || 'unknown') + '|' + (env.ADMIN_KEY || 'om'))).slice(0, 16), now = Date.now();
  const today = items.filter((i) => i.ip === ip && now - i.t < DAY).length;
  if (today >= L.perDay) return json({ error: `That is ${L.perDay} uploads today from here: try again tomorrow.` }, 429, cors);
  const modern = new URL(request.url).pathname.startsWith('/publish');
  const site={};
  if (modern) {
    let input;
    try { input=JSON.parse(decodeURIComponent(request.headers.get('x-site'))); } catch {}
    if (!['public','unlisted'].includes(input?.access)) return json({error:'Choose access'},400,cors);
    site.access=input.access;
    site.description=cleanTitle(encodeURIComponent(String(input.description||'')));
    site.captured=/^\d{4}-\d{2}-\d{2}$/.test(input.captured)?input.captured:'';
    const a=input.origin;
    if (/\.splat$/i.test(name) && Array.isArray(a) && a.length===3 && a.every(Number.isFinite) && Math.abs(a[0])<=90 && Math.abs(a[1])<=180 && Math.abs(a[2])<1e5) site.origin=a;
  }
  const id = randomKey(16), key = `f/${id}/${name}`, deleteKey = randomKey();
  await env.BUCKET.put(key, request.body, {
    httpMetadata: { contentType: 'application/octet-stream' },
    customMetadata: { site:JSON.stringify(site), name, title: cleanTitle(request.headers.get('x-title')), t: String(now), ip, del: await sha(deleteKey) },
  });
  const head = await env.BUCKET.get(key, { range: { offset: 0, length: Math.min(4096,size) } });
  const bytes = head ? new Uint8Array(await new Response(head.body).arrayBuffer()) : new Uint8Array(0);
  const stored = (await env.BUCKET.head(key))?.size ?? 0;
  if (!looksRight(name, bytes, stored) || stored !== size) {
    await env.BUCKET.delete(key);
    return json({ error: stored !== size ? 'The upload was cut short: try again.' : `This is not a ${name.split('.').pop()} file.` }, 400, cors);
  }
  await forgetList(request, ctx);
  return json({ id, name, size, t: now, url: `/f/${id}/${encodeURIComponent(name)}`, deleteKey }, 201, cors);
}

async function find(env, id) {
  const page = await env.BUCKET.list({ prefix: `f/${id}/`, include: ['customMetadata'], limit: 5 });
  return page.objects[0] || null;
}

async function download(request, env, id, cors) {
  const o = await find(env, id);
  if (!o) return json({ error: 'Not in the gallery (deleted?)' }, 404, cors);
  const range = request.headers.get('range');
  const obj = request.method === 'HEAD' ? await env.BUCKET.head(o.key) : await env.BUCKET.get(o.key, range ? { range: request.headers } : undefined);
  if (!obj) return json({ error: 'Not in the gallery (deleted?)' }, 404, cors);
  const name = (o.customMetadata?.name || o.key.split('/').pop()).replace(/"/g, '');
  const headers = { ...cors, 'content-type': 'application/octet-stream', 'x-content-type-options': 'nosniff', 'content-disposition': `attachment; filename="${name}"`, 'cache-control': 'private, no-store', etag: obj.httpEtag || obj.etag || '', 'accept-ranges': 'bytes' };
  if (obj.range && range) {
    const off = obj.range.offset ?? 0, len = obj.range.length ?? obj.size - off;
    headers['content-range'] = `bytes ${off}-${off + len - 1}/${obj.size}`; headers['content-length'] = String(len);
    return new Response(obj.body, { status: 206, headers });
  }
  headers['content-length'] = String(obj.size);
  return new Response(request.method === 'HEAD' ? null : obj.body, { status: 200, headers });
}

async function remove(request, env, ctx, id, cors) {
  const key = request.headers.get('x-delete-key') || '';
  const o = await find(env, id);
  if (!o) return json({ error: 'Not in the gallery (deleted already?)' }, 404, cors);
  if (!(await mayChange(env, o, key))) return json({ error: 'Only the uploader (on the device they uploaded from) or the gallery\'s keeper can delete this.' }, 403, cors);
  await env.BUCKET.delete(o.key);
  await env.BUCKET.delete(`t/${id}`);
  await forgetList(request, ctx);
  return json({ deleted: id }, 200, cors);
}

/** The key is the uploader's (its hash kept with the upload) or the keeper's. */
async function mayChange(env, o, key) {
  if (env.ADMIN_KEY && key && key === env.ADMIN_KEY) return true;
  return !!key && (await sha(key)) === o.customMetadata?.del;
}

/** What a picture's first bytes say it is: a JPEG, PNG or WebP, else ''. */
function pictureType(b) {
  if (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return 'image/jpeg';
  if (b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) return 'image/png';
  if (String.fromCharCode(...b.slice(0, 4)) === 'RIFF' && String.fromCharCode(...b.slice(8, 12)) === 'WEBP') return 'image/webp';
  return '';
}

async function setThumb(request, env, ctx, id, cors) {
  const list = origins(env), origin = request.headers.get('origin') || '';
  if (!list.includes('*') && !list.includes(origin)) return json({ error: 'Pictures are taken only from the OrthoMapper pages.' }, 403, cors);
  const o = await find(env, id);
  if (!o) return json({ error: 'Not in the gallery (deleted?)' }, 404, cors);
  if (JSON.parse(o.customMetadata?.site || '{}').access === 'unlisted') return json({error:'Unlisted models have no public thumbnail'},403,cors);
  if (!(await mayChange(env, o, request.headers.get('x-delete-key') || ''))) return json({ error: 'Only the uploader (on the device they uploaded from) or the gallery\'s keeper can change its picture.' }, 403, cors);
  const size = +request.headers.get('content-length');
  if (Number.isFinite(size) && size > MAX_THUMB) return json({ error: 'The picture is too big (400 KB at most).' }, 413, cors);
  const bytes = new Uint8Array(await request.arrayBuffer());
  if (!bytes.length || bytes.length > MAX_THUMB) return json({ error: 'The picture is empty or too big (400 KB at most).' }, 413, cors);
  const type = pictureType(bytes);
  if (!type) return json({ error: 'Send a JPEG, PNG or WebP picture.' }, 400, cors);
  await env.BUCKET.put(`t/${id}`, bytes, { httpMetadata: { contentType: type } });
  await forgetList(request, ctx);
  return json({ id, thumb: `/t/${id}?v=${Date.now()}` }, 201, cors);
}

async function thumb(request, env, id, cors) {
  const obj = request.method === 'HEAD' ? await env.BUCKET.head(`t/${id}`) : await env.BUCKET.get(`t/${id}`);
  if (!obj) return json({ error: 'No picture' }, 404, cors);
  const headers = { ...cors, 'content-type': obj.httpMetadata?.contentType || 'image/jpeg', 'x-content-type-options': 'nosniff', 'cache-control': 'public, max-age=86400', 'content-length': String(obj.size) };
  return new Response(request.method === 'HEAD' ? null : obj.body, { status: 200, headers });
}

const mb = (b) => `${(b / 1048576).toFixed(b >= 104857600 ? 0 : 1)} MB`;


// Serialize quota checks and writes for this bucket on one Durable Object.
export class GalleryGate {
  constructor(state, env) { this.env=env; this.tail=Promise.resolve(); }
  fetch(request) {
    const job=this.tail.then(()=>upload(request,this.env,null,corsHeaders(request,this.env)));
    this.tail=job.catch(()=>{});
    return job;
  }
}
