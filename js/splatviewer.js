// The splat viewer page (viewer.html): lists the shared gallery and files kept on this device, and
// opens one in the app's own 3D view (viewer3d.js: the same splat drawing, sorting, tidy edges,
// video maker and camera paths), as the app shows a splat file it opened. Nothing is placed on a
// map here: a file is shown upright, as it is.
import { streamCompact, located } from './compact.js';
import { pointPreview } from './pointPreview.js';
let fallback, ticket=0;
import { initViewer3d } from './viewer3d.js';
import { readDotSplat, read3DFile, uprightSplats, uprightMesh, splatCloud, meshTopView, surfaceOfTop, writeDotSplat } from './splatfile.js';
import { parseSource, sizeText, VIEWABLE } from './splatsources.js';
import { galleryURL, setGalleryURL, adminKey, setAdminKey, listGallery, deleteGallery, shareDialog, setPicture, canChange } from './gallery.js';

const $ = (id) => document.getElementById(id);
const KEY = { flip: 'om.sv.flip:' };
const KEPT = 'om-splat-files'; // (the Cache Storage holding files kept on this device)
const ua = navigator.userAgent || '';
const iOS = /iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);
const fmt = (n, d = 0) => (n == null || !isFinite(n) ? '–' : Number(n).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const ls = { get(k) { try { return localStorage.getItem(k); } catch { return null; } }, set(k, v) { try { if (v == null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch { /* full or blocked */ } } };

let toastTimer = 0;
function toast(msg, ms = 4500) {
  const t = $('toast');
  t.textContent = msg; t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, ms);
}
function report(e) { console.error(e); toast(e?.message || String(e), 7000); }

// what the 3D view is shown: a project holding one opened file (as the app's splat-file project)
const project = { mobile: iOS || /Android|Mobile/.test(ua), lowMem: (navigator.deviceMemory || 8) <= 4, splatFile: null };
const small = () => project.mobile || project.lowMem;
let viewer = null, root = null;
let current = null; // the file shown: { name, blob, item, link }
let loadCtl = null;

// ---------------- the 3D view ----------------
/** The app's 3D view markup, taken from its page (one copy of it, kept in step with the app). */
let mounting = null;
/** The 3D view, set up once (again after a failure, e.g. offline the first time). */
function mount() {
  mounting ||= mountViewer().catch((e) => { mounting = null; viewer = root = null; throw new Error(`The 3D view could not be set up (${e?.message || e}). Check the connection and try again.`); });
  return mounting;
}
async function mountViewer() {
  const res = await fetch('index.html');
  if (!res.ok) throw new Error(`the app page answered ${res.status}`);
  const node = new DOMParser().parseFromString(await res.text(), 'text/html').getElementById('view3d');
  if (!node) throw new Error('the app page has no 3D view');
  const el = document.importNode(node, true);
  // (here: the file's name, its link and a turn-over; the view's ✕ goes back to the list)
  const top = el.querySelector('.v3-top');
  top.querySelector('strong').id = 'svTitle';
  const btn = (id, ic, tx, title) => { const b = document.createElement('button'); b.id = id; b.className = 'sv-v3btn'; b.title = title; b.innerHTML = `<span aria-hidden="true">${ic}</span> <span class="tx">${tx}</span>`; return b; };
  const close = el.querySelector('#v3Close');
  close.setAttribute('aria-label', 'Back to the list');
  const remove=btn('svRemove','×','Delete','Delete this unlisted upload');
  remove.hidden=true;
  remove.onclick=async()=>{
    const item=current?.item;
    if(item?.access!=='unlisted'||!confirm('Delete the unlisted model for everyone with the link?'))return;
    try { await deleteGallery(item.id); viewer.close(); } catch(e){report(e)}
  };
  close.before(remove);
  close.before(btn('svShare', '⇪', 'Share', 'Share it to the gallery, for anyone to open'), btn('svPicture', '📷', 'Picture', 'Use this view as its picture in the gallery'), btn('svFlip', '⇅', 'Flip', 'Upside down? Turn it over (remembered for this file)'), btn('svLink', '🔗', 'Link', 'Copy a link that opens this file'));
  el.querySelector('#v3Share')?.remove(); // (here: Share at the top)
  const savePly = el.querySelector('#v3SavePly');
  savePly.textContent = 'Save compact (.splat)';
  savePly.title = 'A copy about a third of the size (32 bytes a splat; without the angle-dependent colour), in the .splat form other splat viewers open';
  viewer = initViewer3d({
    els: { root: el }, getProject: () => project, fmt, report,
    detail: { get: () => 'medium', set() {} }, method: { get: () => 'auto', set() {} },
    onDownload: (say) => downloadCurrent(say),
  });
  // the compact copy in place of the app's .ply (which this page has no project for)
  el.addEventListener('click', (e) => { if (e.target.closest('#v3SavePly')) { e.stopPropagation(); saveCompact(); } }, true);
  el.querySelector('#svFlip').addEventListener('click', flipCurrent);
  el.querySelector('#svLink').addEventListener('click', copyLink);
  el.querySelector('#svShare').addEventListener('click', shareCurrent);
  el.querySelector('#svPicture').addEventListener('click', () => pictureCurrent());
  // (closed: back to the list, the GPU's copies freed)
  new MutationObserver(() => { if (el.hidden && current) shut(); }).observe(el, { attributes: true, attributeFilter: ['hidden'] });
  // (in the page only once all is set up, so a failure can be tried again from the start)
  $('view3dSlot').replaceWith(el);
  root = el;
}

function shut() {
  fallback?.close(); fallback=null; root.classList.remove('point-only');
  current = null; project.splatFile = null;
  viewer.forget();
  document.title = 'Splat viewer · OrthoMapper';
}

/** A model's texture: { canvas, data, w, h (at most 2048 a side, for the picture from above) }, or null. */
async function textureOf(raw) {
  if (!raw.texBlob) return null;
  const bm = await createImageBitmap(raw.texBlob);
  const canvas = document.createElement('canvas');
  canvas.width = bm.width; canvas.height = bm.height;
  canvas.getContext('2d').drawImage(bm, 0, 0);
  const k = Math.min(1, 2048 / Math.max(bm.width, bm.height)), w = Math.max(1, Math.round(bm.width * k)), h = Math.max(1, Math.round(bm.height * k));
  const c2 = document.createElement('canvas');
  c2.width = w; c2.height = h;
  const g = c2.getContext('2d', { willReadFrequently: true });
  g.drawImage(bm, 0, 0, w, h);
  const tex = { canvas, data: g.getImageData(0, 0, w, h).data, w, h };
  c2.width = c2.height = 0; bm.close?.();
  return tex;
}

const flipKey = (name, size) => KEY.flip + name + '|' + size;

/** Show a file (its bytes in blob) in the 3D view. info: { item, link } for one from the gallery. */
async function showFile(blob, name, info = {}) {
  const mine=++ticket;
  setLoad(name, 'Reading the file…', 1);
  await new Promise((r) => setTimeout(r, 30));
  if(mine!==ticket)return;
  const progress = (S,n,total) => {
    if(mine!==ticket)throw new DOMException('Cancelled','AbortError');
    setLoad(name,'Decoding '+fmt(n)+' splats',n/total);
  };
  let raw;
  if (!/[.]splat$/i.test(name)) raw = read3DFile(await blob.arrayBuffer(), name);
  else if (info.item?.origin) raw = await located(blob,info.item.origin,progress,loadCtl?.signal);
  else raw = await streamCompact(blob,progress,loadCtl?.signal);
  if(mine!==ticket)return;
  const mesh = raw.kind === 'mesh';
  if (mesh ? !raw.mesh.nt : !raw.n) throw new Error(`There are no ${mesh ? 'triangles' : 'splats'} in ${name}`);
  const flip = ls.get(flipKey(name, blob.size)) === '1';
  setLoad(name, mesh ? 'Setting the model upright…' : `Setting ${fmt(raw.n)} splats upright…`, 1);
  await new Promise((r) => setTimeout(r, 30));
  let sf;
  if (mesh) {
    const tex = await textureOf(raw), m = raw.frame ? raw.mesh : uprightMesh(raw, { flip }).mesh;
    const top = meshTopView(m, tex, { maxCells: small() ? 1.5e6 : 4e6 });
    sf = { name, kind: 'mesh', n: m.nt, sh: false, placed: { mesh: m, tex: tex?.canvas || null, n: m.nt, top, canvas: null, surface: surfaceOfTop(top) }, scan: null };
  } else {
    const u = uprightSplats(raw, { flip });
    sf = { name, kind: 'splats', n: u.n, sh: !!u.H, placed: { S: u.S, H: u.H, n: u.n, top: null, canvas: null }, scan: { name, file: true, views: [], cloud: splatCloud(u.S, u.n, small() ? 1e6 : 3e6), info: {} } };
  }
  sf.frame = raw.frame || null; sf.own = !!raw.frame; sf.file = blob;
  await mount();
  if(mine!==ticket)return;
  fallback?.close();fallback=null;root.classList.remove('point-only');
  viewer.close(); viewer.forget();
  project.splatFile = sf;
  current = { name, blob, ...info };
  setLoad(null);
  await viewer.open();
  if(!mesh && !root.querySelector('#v3Msg').hidden){
    const cv=document.createElement('canvas');
    cv.style.cssText='position:absolute;inset:0;width:100%;height:100%;touch-action:none';
    root.querySelector('.v3-top').before(cv);
    fallback=pointPreview(cv);
    if(fallback){
      fallback.update(sf.placed.S,sf.n);
      viewer.attachPointView(fallback);
      root.classList.add('point-only');
      root.querySelector('#v3Msg').hidden=true;
    } else cv.remove();
  }
  root.querySelector('#v3Download').title='Download original file';
  root.querySelector('#v3DownloadText').textContent='Download original';
  root.querySelector('#svTitle').textContent = name;
  root.querySelector('#svFlip').hidden = sf.own; // (placed by the app: the right way up already)
  root.querySelector('#svShare').hidden = !galleryURL() || !!info.item?.gallery;
  root.querySelector('#svRemove').hidden = info.item?.access !== 'unlisted' || !canChange(info.item.id);
  root.querySelector('#svPicture').hidden = info.item?.access === 'unlisted' || !(info.item?.gallery && canChange(info.item.id));
  afterShown(current);
  document.title = `${name} · Splat viewer`;
}

async function flipCurrent() {
  if (!current) return;
  const { blob, name } = current, k = flipKey(name, blob.size);
  ls.set(k, ls.get(k) === '1' ? null : '1');
  try { await showFile(blob, name, current); } catch (e) { setLoad(null); report(e); }
}

function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}
function downloadCurrent(say) {
  if (!current) return;
  download(current.blob, current.name);
  say?.(`Downloaded ${current.name} (${sizeText(current.blob.size)}).`);
}
function saveCompact() {
  const P = project.splatFile?.placed;
  if (!P?.S) return;
  const blob = writeDotSplat(P.S, P.n), name = current.name.replace(/\.\w+$/, '') + '.splat';
  download(blob, name);
  toast(`Saved ${name}: ${fmt(P.n)} splats, ${sizeText(blob.size)} (the file was ${sizeText(current.blob.size)}).`, 7000);
}

async function copyLink() {
  if (!current?.link) { toast('A file from this device has no link: share it to the gallery (⇪ Share) to get one.', 6000); return; }
  try { await navigator.clipboard.writeText(current.link); toast('Link copied: it opens this file.'); }
  catch { prompt('The link to this file:', current.link); }
}

// ---------------- loading ----------------
let preview;
function setLoad(name, text = '', f = 0) {
  $('svLoad').hidden = !name;
  if (!name) {preview?.close(); preview=null;return;}
  $('svLoadName').textContent = name;
  $('svLoadText').textContent = text;
  $('svLoadFill').style.width = `${Math.round(Math.min(1, f) * 100)}%`;
}
$('svLoadCancel').addEventListener('click', () => { ticket++; loadCtl?.abort(); setLoad(null); });

// Files opened from the gallery (or a link) are kept on this device by themselves, and open from
// there the next time (no download, offline too). The ones used longest ago go once they pass
// KEEP_MAX in all (or half the room the browser gives the page) or KEEP_FILES files.
/** Where a listed file is kept on this device (the Cache Storage key: changes with the file). */
const keptKey = (item) => item.url + (item.url.includes('?') ? '&' : '?') + 'omkept=' + encodeURIComponent(item.key || '');
const KEEP_MAX = 2 * 1024 ** 3, KEEP_FILES = 30, USED = 'om.sv.used';
const usedTimes = () => { try { return JSON.parse(ls.get(USED) || '{}') || {}; } catch { return {}; } };
function markUsed(key, gone = false) { const u = usedTimes(); if (gone) delete u[key]; else u[key] = Date.now(); ls.set(USED, JSON.stringify(u)); }

async function keep(key, blob) {
  if (typeof caches === 'undefined') return;
  try {
    const c = await caches.open(KEPT);
    await c.put(key, new Response(blob, { headers: { 'content-type': 'application/octet-stream', 'x-size': String(blob.size) } }));
    markUsed(key);
    navigator.storage?.persist?.().catch(() => {});
    await tidyKept(key);
  } catch (e) { console.warn('Could not keep the file on this device', e); }
}
/** Room kept: the files used longest ago go (never the one just kept). */
async function tidyKept(now) {
  const c = await caches.open(KEPT), used = usedTimes();
  const est = await navigator.storage?.estimate?.().catch(() => null);
  const max = Math.min(KEEP_MAX, est?.quota ? est.quota / 2 : KEEP_MAX);
  const all = [];
  for (const req of await c.keys()) {
    if (req.url.includes('/kept/')) { await c.delete(req); continue; } // (files from this device, kept by an older version)
    const r = await c.match(req);
    all.push({ req, size: +(r?.headers.get('x-size') || 0) || (await r.blob()).size, t: used[req.url] || 0 });
  }
  all.sort((a, b) => b.t - a.t);
  let total = 0, k = 0;
  for (const e of all) {
    total += e.size; k++;
    if (e.req.url !== now && (total > max || k > KEEP_FILES)) { await c.delete(e.req); markUsed(e.req.url, true); }
  }
}

/** A listed file's bytes: kept on this device, else downloaded (with progress), then kept. */
async function fetchItem(item) {
  if (item.access!=='unlisted' && typeof caches !== 'undefined') {
    const hit = await caches.open(KEPT).then((c) => c.match(keptKey(item))).catch(() => null); // (this cache only: the pictures are kept under the same keys)
    if (hit) { markUsed(keptKey(item)); return hit.blob(); }
  }
  loadCtl = new AbortController();
  const get = async (url, headers = {}) => {
    const r = await fetch(url, { headers, signal: loadCtl.signal });
    if (!r.ok) throw new Error(r.status === 404 ? `${item.name} is not there any more (it may have been deleted)` : `Downloading ${item.name} failed (${r.status})`);
    const total = +r.headers.get('content-length') || item.size || 0, parts = [];
    let got = 0;
    if (!r.body) return r.blob();
    const rd = r.body.getReader();
    for (;;) {
      const { done, value } = await rd.read();
      if (done) break;
      parts.push(value); got += value.byteLength;
      if (!preview && /[.]splat$/i.test(item.name) && got >= 262144 && got < total) {
        const canvas=document.createElement('canvas');
        canvas.style.cssText='width:100%;height:20vh;touch-action:none';
        $('svLoadCancel').before(canvas);
        preview=pointPreview(canvas);
        if (preview) {
          const first=readDotSplat(await new Blob(parts).slice(0,262144).arrayBuffer());
          preview?.update(first.S,first.n);
        } else canvas.remove();
      }
      setLoad(item.name, total ? `${sizeText(got)} of ${sizeText(total)}` : sizeText(got), total ? got / total : 0.5);
    }
    return new Blob(parts);
  };
  setLoad(item.name, 'Downloading…', 0);
  const blob = await get(item.url);
  loadCtl = null;
  if(item.access!=='unlisted') await keep(keptKey(item), blob);
  return blob;
}

const pageURL = () => { const u = new URL(location.href); u.search = ''; u.hash = ''; return u; };
function shareLink(item) {
  const u = pageURL();
  if (item.gallery) u.searchParams.set('g', item.id); else u.searchParams.set('url', item.url);
  return u.href;
}

async function openItem(item) {
  try {
    const blob = await fetchItem(item);
    await showFile(blob, item.name, { item, link: shareLink(item) });
  } catch (e) { setLoad(null); if (e.name !== 'AbortError') report(e); } finally { loadCtl = null; }
}

async function openLocal(f) {
  if (!VIEWABLE.test(f.name)) { toast('Open a .ply, .splat or .glb file.'); return; }
  try {
    await showFile(f, f.name, {});
    if (shareNext) { shareNext = false; shareCurrent(); }
  } catch (e) { setLoad(null); report(e); }
}

// ---------------- cards (the gallery's and this device's) ----------------
const ago = (t) => {
  const s = (Date.now() - t) / 1000;
  if (!(t > 0)) return '';
  if (s < 90) return 'just now';
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  if (s < 86400 * 7) { const d = Math.round(s / 86400); return d === 1 ? 'yesterday' : `${d} days ago`; }
  const d = new Date(t);
  return d.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: d.getFullYear() === new Date().getFullYear() ? undefined : 'numeric' });
};
const kindOf = (name) => (/\.(\w+)$/.exec(name)?.[1] || '').toUpperCase();
/** A colour of its own for a card with no picture yet (from its name). */
const hueOf = (s) => { let h = 7; for (const c of String(s)) h = (h * 31 + c.charCodeAt(0)) % 360; return h; };

/**
 * A card: its picture (or a coloured stand-in), the kind and size on it, the title and a line under
 * it. acts: [{ ic, title, fn, cls }] small buttons on the picture.
 */
function card({ title, name, size, pic = '', line = '', badges = [], acts = [], onOpen }) {
  const li = document.createElement('li');
  li.className = 'sv-tile';
  li.style.setProperty('--h', hueOf(name));
  li.innerHTML = `<button class="sv-tile-open" aria-label="Open ${esc(title)}">
      <span class="sv-pic"><span class="sv-ph" aria-hidden="true"><span>${/\.glb$/i.test(name) ? '◆' : '✦'}</span></span></span>
      <span class="sv-chips"><span class="sv-chip">${esc(kindOf(name))} · ${esc(sizeText(size))}</span>${badges.map((b) => `<span class="sv-chip ${b.cls || ''}">${esc(b.text)}</span>`).join('')}</span>
      <span class="sv-cap"><b>${esc(title)}</b><span>${esc(line)}</span></span>
    </button>
    <span class="sv-acts"></span>`;
  if (pic) {
    const img = new Image();
    img.alt = ''; img.loading = 'lazy'; img.decoding = 'async';
    img.addEventListener('load', () => li.classList.add('has-pic'));
    img.addEventListener('error', () => img.remove());
    img.src = pic;
    li.querySelector('.sv-pic').prepend(img);
  }
  li.querySelector('.sv-tile-open').addEventListener('click', onOpen);
  const box = li.querySelector('.sv-acts');
  for (const a of acts) {
    const b = document.createElement('button');
    b.className = 'sv-act ' + (a.cls || ''); b.textContent = a.ic; b.title = a.title;
    b.setAttribute('aria-label', `${a.title}: ${title}`);
    b.addEventListener('click', (e) => { e.stopPropagation(); a.fn(); });
    box.append(b);
  }
  return li;
}

// ---------------- the shared gallery ----------------
let gal = null, galListing = 0, shareNext = false; // (the gallery's last list: { items, maxFile, ... })
/** Opens in OrthoMapper itself: placed on the map, planned round, flown in the simulator. */
const inApp = (i) => { const u = new URL('./', location.href); if(i.origin) u.searchParams.set('origin',JSON.stringify(i.origin)); u.searchParams.set('splat', i.url); u.searchParams.set('name', i.name); location.href = u.href; };

function drawGallery() {
  if (!gal) return;
  const q = $('svGalFind').value.trim().toLowerCase(), admin = !!adminKey();
  const items = gal.items.filter((i) => !q || `${i.title} ${i.name} ${i.description||''} ${i.captured||''}`.toLowerCase().includes(q));
  $('svGalList').replaceChildren(...items.map((i) => {
    const it = { ...i, gallery: true };
    const acts = [{ ic: '↗', cls: 'sv-use', title: 'Open in OrthoMapper (place it on the map, plan flights round it, fly the simulator)', fn: () => inApp(i) }];
    if (i.mine || admin) acts.push({ ic: '✕', title: 'Delete from the gallery', fn: async () => {
      if (!confirm(`Delete ${i.title || i.name} from the gallery, for everyone?`)) return;
      try { await deleteGallery(i.id); toast('Deleted from the gallery.'); renderGallery(); } catch (e) { report(e); }
    } });
    const badges = [];
    if (i.mine) badges.push({ text: 'Yours', cls: 'mine' });
    return card({ title: i.title || i.name.replace(/\.\w+$/, '').replace(/[_-]+/g, ' '), name: i.name, size: i.size, pic: i.thumb, line: [i.captured || ago(i.t),i.description].filter(Boolean).join(' · '), badges, acts, onOpen: () => openItem(it) });
  }));
  const gn = $('svGalNote');
  gn.classList.remove('bad');
  gn.textContent = !gal.items.length ? 'Nothing shared yet: be the first (Share a splat…).'
    : !items.length ? `Nothing called “${$('svGalFind').value.trim()}”.`
      : `${gal.items.length} shared · ${sizeText(gal.used)} of ${sizeText(gal.maxTotal)} used`;
  $('svGalFind').hidden = gal.items.length < 7 && !q;
}

async function renderGallery() {
  const base = galleryURL(), sec = $('svGallery'), gn = $('svGalNote');
  sec.hidden = !base;
  if (!base) return null;
  const my = ++galListing;
  if (!gal) { gn.textContent = 'Listing…'; $('svGalList').replaceChildren(...Array.from({ length: 4 }, () => Object.assign(document.createElement('li'), { className: 'sv-tile sv-ghost' }))); }
  gn.classList.remove('bad');
  try {
    const g = await listGallery(base);
    ls.set('om.gallery.index',JSON.stringify(g.items.map(({mine,...item})=>item)));
    if (my !== galListing) return gal;
    gal = g;
    drawGallery();
    return gal;
  } catch (e) {
    if (my !== galListing) return gal;
    if (!gal && typeof caches!=='undefined') {
      const cache=await caches.open(KEPT);
      const items=[];
      for(const i of JSON.parse(ls.get('om.gallery.index')||'[]')) if(await cache.match(keptKey(i))) items.push({...i,thumb:''});
      if(items.length){gal={items};drawGallery();gn.textContent='Offline · '+items.length+' cached models';return gal;}
    }
    if (!gal) $('svGalList').replaceChildren();
    gn.textContent = e.message; gn.classList.add('bad');
    return null;
  }
}
$('svGalFind').addEventListener('input', drawGallery);

/** The view as it is now, for the gallery's picture (null when it cannot be had). */
const viewPicture = (w = 640, h = 480) => (viewer?.snapshot ? viewer.snapshot(w, h) : Promise.resolve(null));

async function shareCurrent() {
  if (!current || !galleryURL()) return;
  const P = project.splatFile?.placed, splats = !!P?.S && !/\.splat$/i.test(current.name);
  const r = await shareDialog({
    name: current.name, blob: current.blob,
    compact: splats ? () => writeDotSplat(P.S, P.n) : null, compactSize: splats ? 32 * P.n : 0,
    maxFile: gal?.maxFile || 0, picture: () => viewPicture(),
  });
  if (!r) return;
  current.link = shareLink({ gallery: true, id: r.id });
  current.item = { ...r, gallery: true, mine: true };
  root.querySelector('#svShare').hidden = true;
  root.querySelector('#svRemove').hidden = r.access !== 'unlisted';
  root.querySelector('#svPicture').hidden = r.access === 'unlisted';
  if(r.access==='unlisted'){toast('Unlisted link created.');return;}
  toast(`Shared to the gallery: ${r.name}. You can delete it from this device.`, 6000);
  renderGallery();
}
/** Make the view as it is now the gallery's picture of the file shown (its uploader or the keeper). */
async function pictureCurrent(quiet = false) {
  const it = current?.item;
  if (!it?.gallery || !canChange(it.id)) return;
  const b = await viewPicture();
  if (!b) { if (!quiet) toast('The picture could not be taken (wait until it is drawn).'); return; }
  try {
    const u = await setPicture(it.id, b);
    if (!quiet) toast(u ? 'The gallery shows this view as its picture now.' : 'This gallery takes no pictures yet (its Worker needs updating: see the README).', 6000);
    if (u) { it.thumb = u; renderGallery(); }
  } catch (e) { if (!quiet) report(e); }
}
$('svShareNew').addEventListener('click', () => {
  if (current) { shareCurrent(); return; }
  shareNext = true; $('svPick').click();
});
$('svGalRefresh').addEventListener('click', () => renderGallery());

/**
 * Once the file is drawn: for a gallery upload of this device (or any, for the keeper) with no
 * picture yet, the view as its gallery picture.
 */
async function afterShown(shown) {
  // (drawn, and nothing more being drawn: the splats in and sorted)
  const settled = () => !!root && +(root.dataset.drawn || 0) > 0 && !root.dataset.drawing;
  await new Promise((r) => setTimeout(r, 500));
  for (let k = 0; k < 40 && current === shown && !settled(); k++) await new Promise((r) => setTimeout(r, 250));
  if (current !== shown || root?.hidden) return;
  if (current === shown && shown.item?.access !== 'unlisted' && shown.item?.gallery && !shown.item.thumb && canChange(shown.item.id)) pictureCurrent(true);
}

// ---------------- files from this device ----------------
$('svPick').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) openLocal(f); });
for (const el of [$('svDrop'), document.body]) {
  el.addEventListener('dragover', (e) => { if (root && !root.hidden) return; e.preventDefault(); $('svDrop').classList.add('over'); });
  el.addEventListener('dragleave', (e) => { if (e.target === el) $('svDrop').classList.remove('over'); });
  el.addEventListener('drop', (e) => { e.preventDefault(); $('svDrop').classList.remove('over'); const f = e.dataTransfer?.files?.[0]; if (f) openLocal(f); e.stopPropagation(); });
}

// ---------------- the gallery's keeper ----------------
// (no settings on the page: the keeper opens viewer.html?keeper once on their device and types the
// gallery's ADMIN_KEY; another gallery can be tried with ?gallery=<its address>)
const showKeeper = () => { $('svKeeper').hidden = !adminKey(); };
$('svKeeperOff').addEventListener('click', () => { setAdminKey(null); showKeeper(); drawGallery(); toast('Keeper mode is off on this device.'); });
showKeeper();

// ---------------- start ----------------
(async () => {
  try { await mount(); } catch (e) { report(e); }
  // (pictures of kept files, from an older version: no longer used)
  if (typeof caches !== 'undefined') caches.delete('om-splat-pics').catch(() => {});
  tidyKept('').catch(() => {});
  const q = new URLSearchParams(location.search);
  // (a shared link opens its file once; the address goes back to the list, so a reload does not
  // download and open it again; 🔗 Link copies a link to the file shown)
  const once = ['g', 'url', 'open', 'keeper', 'gallery'];
  if (once.some((k) => q.has(k))) { const u = new URL(location.href); for (const k of once) u.searchParams.delete(k); history.replaceState(null, '', u); }

  if (q.has('keeper')) {
    const k = prompt('The gallery keeper\'s key (the Worker\'s ADMIN_KEY), to delete any upload and set its picture on this device:', adminKey());
    if (k !== null) { setAdminKey(k); showKeeper(); if (k.trim()) toast('Keeper mode is on for this device.'); }
  }
  const galNow = renderGallery();
  if (q.get('g')) {
    const g = await galNow; let it = g?.items.find((i) => i.id === q.get('g'));
    if(!it && /^[a-f0-9]{32}$/.test(q.get('g'))) {
      try {
        const r=await fetch(galleryURL()+'/item/'+q.get('g'));
        if(r.ok){it=await r.json();it.url=new URL(it.url,galleryURL()).href;it.key=it.id;}
      }catch{}
    }
    if (it) openItem({ ...it, gallery: true }); else toast(g ? 'That splat is no longer in the gallery.' : 'The gallery could not be reached.', 6000);
  }
  // (a link to one file: viewer.html?url=…)
  const direct = q.get('url') && parseSource(q.get('url'));
  if (direct?.kind === 'file') openItem({ name: direct.name, url: direct.url, key: '' });
})();

if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost')) navigator.serviceWorker.register('sw.js').catch(() => {});

async function privateModels(){
  const c=await caches.open('om-private-sites'), list=$('privateModels');
  list.replaceChildren();
  for(const key of (await c.keys()).reverse()){
    const r=await c.match(key), item=JSON.parse(decodeURIComponent(r.headers.get('x-info')));
    list.append(card({...item,title:item.title||item.name,line:'Private · '+(item.captured||ago(item.t)),onOpen:async()=>showFile(await (await c.match(key)).blob(),item.name,{item}).catch(report),
      acts:[{ic:'↗',title:'Open privately in OrthoMapper',fn:()=>{location.href='./?private='+item.id}},
        {ic:'×',title:'Remove private copy',fn:async()=>{if(confirm('Delete this private copy?')){await c.delete(key);privateModels()}}}]}));
  }
}
addEventListener('privatechange',privateModels);
privateModels().catch(()=>{});
