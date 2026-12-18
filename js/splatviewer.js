// The splat viewer page (viewer.html): lists stored splats (a GitHub or Hugging Face folder, a .json
// list of links, files kept on this device) and opens one in the app's own 3D view (viewer3d.js:
// the same splat drawing, sorting, tidy edges, video maker and camera paths), as the app shows a
// splat file it opened. Nothing is placed on a map here: a file is shown upright, as it is.
import { initViewer3d } from './viewer3d.js';
import { read3DFile, uprightSplats, uprightMesh, splatCloud, meshTopView, surfaceOfTop, writeDotSplat } from './splatfile.js';
import { parseSource, sourceText, intoFolder, listSource, lfsPointer, sizeText, VIEWABLE } from './splatsources.js';
import { galleryURL, setGalleryURL, adminKey, setAdminKey, listGallery, deleteGallery, shareDialog } from './gallery.js';

const $ = (id) => document.getElementById(id);
const KEY = { src: 'om.sv.src', recent: 'om.sv.recent', token: 'om.sv.token', keep: 'om.sv.keep', flip: 'om.sv.flip:', list: 'om.sv.list:' };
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
let current = null; // the file shown: { name, blob, item, src, link }
let src = null, listing = 0, loadCtl = null;

// ---------------- the 3D view ----------------
/** The app's 3D view markup, taken from its page (one copy of it, kept in step with the app). */
async function mountViewer() {
  const html = await (await fetch('index.html')).text();
  const node = new DOMParser().parseFromString(html, 'text/html').getElementById('view3d');
  if (!node) throw new Error('The 3D view could not be set up (the app page has no 3D view)');
  root = document.importNode(node, true);
  $('view3dSlot').replaceWith(root);
  // (here: the file's name, its link and a turn-over; the view's ✕ goes back to the list)
  const top = root.querySelector('.v3-top');
  top.querySelector('strong').id = 'svTitle';
  const btn = (id, ic, tx, title) => { const b = document.createElement('button'); b.id = id; b.className = 'sv-v3btn'; b.title = title; b.innerHTML = `<span aria-hidden="true">${ic}</span> <span class="tx">${tx}</span>`; return b; };
  const close = root.querySelector('#v3Close');
  close.setAttribute('aria-label', 'Back to the list');
  close.before(btn('svShare', '⇪', 'Share', 'Share it to the gallery, for anyone to open'), btn('svFlip', '⇅', 'Flip', 'Upside down? Turn it over (remembered for this file)'), btn('svLink', '🔗', 'Link', 'Copy a link that opens this file'));
  root.querySelector('#v3Share')?.remove(); // (here: Share at the top)
  const savePly = root.querySelector('#v3SavePly');
  savePly.textContent = 'Save compact (.splat)';
  savePly.title = 'A copy about a third of the size (32 bytes a splat; without the angle-dependent colour): small enough to upload to GitHub in the browser';
  viewer = initViewer3d({
    els: { root }, getProject: () => project, fmt, report,
    detail: { get: () => 'medium', set() {} }, method: { get: () => 'auto', set() {} },
    onDownload: (say) => downloadCurrent(say),
  });
  // the compact copy in place of the app's .ply (which this page has no project for)
  root.addEventListener('click', (e) => { if (e.target.closest('#v3SavePly')) { e.stopPropagation(); saveCompact(); } }, true);
  root.querySelector('#svFlip').addEventListener('click', flipCurrent);
  root.querySelector('#svLink').addEventListener('click', copyLink);
  root.querySelector('#svShare').addEventListener('click', shareCurrent);
  // (closed: back to the list, the GPU's copies freed)
  new MutationObserver(() => { if (root.hidden && current) shut(); }).observe(root, { attributes: true, attributeFilter: ['hidden'] });
}

function shut() {
  current = null; project.splatFile = null;
  viewer.forget();
  document.title = 'Splat viewer · OrthoMapper';
  const u = new URL(location.href);
  if (u.searchParams.has('open') || u.searchParams.has('url')) { u.searchParams.delete('open'); u.searchParams.delete('url'); history.replaceState(null, '', u); }
  renderKept();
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

/** Show a file (its bytes in blob) in the 3D view. info: { item, src, link } for one from a list. */
async function showFile(blob, name, info = {}) {
  setLoad(name, 'Reading the file…', 1);
  await new Promise((r) => setTimeout(r, 30));
  const raw = read3DFile(await blob.arrayBuffer(), name), mesh = raw.kind === 'mesh';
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
  viewer.close(); viewer.forget();
  project.splatFile = sf;
  current = { name, blob, ...info };
  setLoad(null);
  await viewer.open();
  root.querySelector('#svTitle').textContent = name;
  root.querySelector('#svFlip').hidden = sf.own; // (placed by the app: the right way up already)
  root.querySelector('#svShare').hidden = !galleryURL() || !!info.item?.gallery;
  document.title = `${name} · Splat viewer`;
  if (info.link) { const u = new URL(info.link); history.replaceState(null, '', u.pathname.replace(/^.*\//, '') + u.search); }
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
  if (!current?.link) { toast('A file from this device has no link: put it in your online folder to share it.', 6000); return; }
  try { await navigator.clipboard.writeText(current.link); toast('Link copied: it opens this file.'); }
  catch { prompt('The link to this file:', current.link); }
}

// ---------------- loading ----------------
function setLoad(name, text = '', f = 0) {
  $('svLoad').hidden = !name;
  if (!name) return;
  $('svLoadName').textContent = name;
  $('svLoadText').textContent = text;
  $('svLoadFill').style.width = `${Math.round(Math.min(1, f) * 100)}%`;
}
$('svLoadCancel').addEventListener('click', () => { loadCtl?.abort(); setLoad(null); });

/** Where a listed file is kept on this device (the Cache Storage key: changes with the file). */
const keptKey = (item) => item.url + (item.url.includes('?') ? '&' : '?') + 'omkept=' + encodeURIComponent(item.key || '');
const keptLocal = (f) => new URL(`kept/${encodeURIComponent(f.name)}?size=${f.size}&t=${f.lastModified || 0}`, location.href).href;
const canKeep = () => typeof caches !== 'undefined' && $('svKeep').checked;

async function keep(key, blob, meta) {
  if (!canKeep()) return;
  try {
    const c = await caches.open(KEPT);
    await c.put(key, new Response(blob, { headers: { 'content-type': 'application/octet-stream', 'x-meta': encodeURIComponent(JSON.stringify({ ...meta, size: blob.size, t: Date.now() })) } }));
    navigator.storage?.persist?.().catch(() => {});
  } catch (e) { console.warn('Could not keep the file on this device', e); toast('Not kept on this device (no room): it is shown all the same.'); }
}

/** A listed file's bytes: kept on this device, else downloaded (with progress), then kept. */
async function fetchItem(item, srcNow) {
  if (typeof caches !== 'undefined') {
    const hit = await caches.match(keptKey(item)).catch(() => null);
    if (hit) return hit.blob();
  }
  loadCtl = new AbortController();
  const get = async (url, headers = {}) => {
    const r = await fetch(url, { headers, signal: loadCtl.signal });
    if (!r.ok) throw new Error(r.status === 404 ? `${item.name} is not there any more (list the folder again)` : `Downloading ${item.name} failed (${r.status})`);
    const total = +r.headers.get('content-length') || item.size || 0, parts = [];
    let got = 0;
    if (!r.body) return r.blob();
    const rd = r.body.getReader();
    for (;;) {
      const { done, value } = await rd.read();
      if (done) break;
      parts.push(value); got += value.byteLength;
      setLoad(item.name, total ? `${sizeText(got)} of ${sizeText(total)}` : sizeText(got), total ? got / total : 0.5);
    }
    return new Blob(parts);
  };
  setLoad(item.name, 'Downloading…', 0);
  const token = ls.get(KEY.token) || '';
  let blob = await get(item.url, item.api ? { Accept: 'application/vnd.github.raw', Authorization: `Bearer ${token}` } : {});
  // (kept in Git LFS: the repository holds a pointer, the bytes are on GitHub's media server)
  if (lfsPointer(new Uint8Array(await blob.slice(0, 400).arrayBuffer()))) {
    if (!item.media) throw new Error(`${item.name} is a Git LFS pointer, not the file`);
    try { blob = await get(item.media); } catch (e) { throw new Error(`${item.name} is stored with Git LFS, and GitHub's LFS server did not give it to this page (${e.message}). Upload it without LFS (up to 100 MB), or use a Hugging Face folder for big files.`); }
  }
  loadCtl = null;
  await keep(keptKey(item), blob, { name: item.name, from: srcNow ? sourceText(srcNow) : new URL(item.url).hostname, link: shareLink(srcNow, item) });
  return blob;
}

const pageURL = () => { const u = new URL(location.href); u.search = ''; u.hash = ''; return u; };
function shareLink(s, item) {
  const u = pageURL();
  if (item.gallery) u.searchParams.set('g', item.id);
  else if (s && s.kind !== 'file') { u.searchParams.set('src', sourceText(s)); u.searchParams.set('open', item.name); } else u.searchParams.set('url', item.url);
  return u.href;
}

async function openItem(item, s = src) {
  try {
    const blob = await fetchItem(item, s);
    await showFile(blob, item.name, { item, src: s, link: shareLink(s, item) });
  } catch (e) { setLoad(null); if (e.name !== 'AbortError') report(e); } finally { loadCtl = null; }
}

async function openLocal(f) {
  if (!VIEWABLE.test(f.name)) { toast('Open a .ply, .splat or .glb file.'); return; }
  try {
    await keep(keptLocal(f), f, { name: f.name, from: 'this device' });
    await showFile(f, f.name, {});
    if (shareNext) { shareNext = false; shareCurrent(); }
  } catch (e) { setLoad(null); report(e); }
}

// ---------------- the list ----------------
const store = { get: (k) => { try { return JSON.parse(ls.get(KEY.list + k) || 'null'); } catch { return null; } }, set: (k, v) => ls.set(KEY.list + k, JSON.stringify(v)) };

function note(t, bad = false) { const n = $('svNote'); n.textContent = t; n.classList.toggle('bad', bad); }

function fileRow(item, onOpen, onX = null, sub = '', extra = []) {
  const li = document.createElement('li');
  li.className = 'sv-file' + (item.kind === 'dir' ? ' dir' : '');
  const ic = item.kind === 'dir' ? '📁' : /\.glb$/i.test(item.name) ? '◆' : '✦';
  li.innerHTML = `<button class="sv-open"><span class="sv-ic" aria-hidden="true">${ic}</span><span class="sv-name"><b>${esc(item.name)}</b><span>${esc(sub)}</span></span></button>`;
  li.querySelector('.sv-open').addEventListener('click', onOpen);
  for (const e of extra) { const b = document.createElement('button'); b.className = 'sv-x ' + (e.cls || ''); b.textContent = e.ic; b.title = e.title; b.setAttribute('aria-label', `${e.title}: ${item.name}`); b.addEventListener('click', e.fn); li.append(b); }
  if (onX) { const x = document.createElement('button'); x.className = 'sv-x'; x.textContent = '✕'; x.title = onX.title || 'Remove from this device'; x.setAttribute('aria-label', `${x.title}: ${item.name}`); x.addEventListener('click', onX); li.append(x); }
  return li;
}

function crumbs(s) {
  const c = $('svCrumbs');
  c.replaceChildren();
  if (!s || s.kind === 'json') return;
  const top = document.createElement('button');
  top.textContent = `${s.owner}/${s.repo}`;
  top.addEventListener('click', () => list({ ...s, path: '' }));
  c.append(top);
  const parts = s.path ? s.path.split('/') : [];
  parts.forEach((p, k) => {
    const sep = document.createElement('span'); sep.textContent = '/';
    const b = document.createElement('button'); b.textContent = p;
    b.addEventListener('click', () => list({ ...s, path: parts.slice(0, k + 1).join('/') }));
    c.append(sep, b);
  });
}

function recent() { try { const r = JSON.parse(ls.get(KEY.recent) || '[]'); return Array.isArray(r) ? r.filter((x) => typeof x === 'string') : []; } catch { return []; } }
function fillRecent() { $('svSrcList').replaceChildren(...recent().map((x) => Object.assign(document.createElement('option'), { value: x }))); }
function remember(s) {
  const t = sourceText(s);
  ls.set(KEY.src, t);
  ls.set(KEY.recent, JSON.stringify([t, ...recent().filter((x) => x !== t)].slice(0, 8)));
  fillRecent();
}

/** List a source's folder (or open a source that is one file). Returns the items. */
async function list(s, { quiet = false } = {}) {
  if (!s) return [];
  if (s.kind === 'file') { $('svFiles').replaceChildren(); note(''); await openItem({ name: s.name, url: s.url, key: '' }, null); return []; }
  const my = ++listing;
  src = s;
  $('svSrc').value = sourceText(s);
  crumbs(s);
  note('Listing…');
  try {
    const { items, note: why } = await listSource(s, { token: s.kind === 'github' ? ls.get(KEY.token) || '' : '', store });
    if (my !== listing) return [];
    remember(s);
    const files = items.filter((i) => i.kind === 'file');
    const ul = $('svFiles');
    ul.replaceChildren(...items.map((i) => i.kind === 'dir'
      ? fileRow(i, () => list(intoFolder(s, i.name)), null, 'folder')
      : fileRow(i, () => openItem(i, s), null, [sizeText(i.size), /\.glb$/i.test(i.name) ? 'splats or a model' : /\.splat$/i.test(i.name) ? 'splats (compact)' : 'splats or a model'].filter(Boolean).join(' · '))));
    note(why || (files.length ? '' : items.length ? 'No splat files here (.ply, .splat or .glb): open a folder.' : emptyHelp(s)));
    return items;
  } catch (e) {
    if (my !== listing) return [];
    $('svFiles').replaceChildren();
    note(e.message + (quiet && s.kind === 'github' ? ' ' + emptyHelp(s) : ''), !quiet);
    return [];
  }
}
const emptyHelp = (s) => s.kind === 'github'
  ? `Add splat files to ${s.path ? `the ${s.path} folder of ` : ''}${s.owner}/${s.repo} on GitHub (Add file → Upload files: the browser takes smaller files than git, which takes up to 100 MB a file; Save compact (.splat) in the 3D view makes big ones about a third of the size).`
  : 'This folder has no splat files yet.';

$('svSrcForm').addEventListener('submit', (e) => {
  e.preventDefault();
  const s = parseSource($('svSrc').value);
  if (!s) { note('Type a GitHub folder (owner/repo/folder), or paste a GitHub or Hugging Face folder\'s address, or a link to a .json list or a file.', true); return; }
  list(s);
});

// ---------------- the shared gallery ----------------
let gal = null, galListing = 0, shareNext = false; // (the gallery's last list: { items, maxFile, ... })
const when = (t) => { const d = new Date(t); return isNaN(d) ? '' : d.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: d.getFullYear() === new Date().getFullYear() ? undefined : 'numeric' }); };
/** Opens in OrthoMapper itself: placed on the map, planned round, flown in the simulator. */
const inApp = (i) => { const u = new URL('./', location.href); u.searchParams.set('splat', i.url); u.searchParams.set('name', i.name); location.href = u.href; };

async function renderGallery() {
  const base = galleryURL(), card = $('svGallery'), gn = $('svGalNote');
  card.hidden = !base;
  if (!base) return null;
  const my = ++galListing;
  gn.textContent = 'Listing…'; gn.classList.remove('bad');
  try {
    const g = await listGallery(base);
    if (my !== galListing) return gal;
    gal = g;
    const admin = !!adminKey();
    $('svGalList').replaceChildren(...g.items.map((i) => {
      const it = { ...i, gallery: true };
      const del = async () => {
        if (!confirm(`Delete ${i.title || i.name} from the gallery, for everyone?`)) return;
        try { await deleteGallery(i.id); toast('Deleted from the gallery.'); renderGallery(); } catch (e) { report(e); }
      };
      del.title = 'Delete from the gallery';
      const li = fileRow(it, () => openItem(it, null), i.mine || admin ? del : null,
        [sizeText(i.size), when(i.t), i.mine ? 'shared from this device' : ''].filter(Boolean).join(' · '),
        [{ ic: '↗', cls: 'sv-use', title: 'Open in OrthoMapper (place it on the map, plan flights round it, fly the simulator)', fn: () => inApp(i) }]);
      if (i.title) { li.querySelector('.sv-name b').textContent = i.title; li.querySelector('.sv-name span').textContent = `${i.name} · ${li.querySelector('.sv-name span').textContent}`; }
      return li;
    }));
    gn.textContent = g.items.length ? `${g.items.length} shared · ${sizeText(g.used)} of ${sizeText(g.maxTotal)} used` : 'Nothing shared yet: be the first (Share a splat…).';
    return g;
  } catch (e) {
    if (my !== galListing) return gal;
    gn.textContent = e.message; gn.classList.add('bad');
    return null;
  }
}

async function shareCurrent() {
  if (!current || !galleryURL()) return;
  const P = project.splatFile?.placed, splats = !!P?.S && !/\.splat$/i.test(current.name);
  const r = await shareDialog({
    name: current.name, blob: current.blob,
    compact: splats ? () => writeDotSplat(P.S, P.n) : null, compactSize: splats ? 32 * P.n : 0,
    maxFile: gal?.maxFile || 0,
  });
  if (!r) return;
  current.link = shareLink(null, { gallery: true, id: r.id });
  toast(`Shared to the gallery: ${r.name}. You can delete it from this device.`, 6000);
  renderGallery();
}
$('svShareNew').addEventListener('click', () => {
  if (current) { shareCurrent(); return; }
  shareNext = true; $('svPick').click();
});
$('svGalRefresh').addEventListener('click', () => renderGallery());

// ---------------- kept on this device ----------------
async function renderKept() {
  const ul = $('svSaved'), info = $('svSavedNote');
  if (typeof caches === 'undefined') { info.textContent = ''; return; }
  let entries = [];
  try {
    const c = await caches.open(KEPT);
    for (const req of await c.keys()) {
      const r = await c.match(req);
      let m = {};
      try { m = JSON.parse(decodeURIComponent(r?.headers.get('x-meta') || '')); } catch { /* ignore */ }
      entries.push({ req, m });
    }
  } catch { return; }
  entries.sort((a, b) => (b.m.t || 0) - (a.m.t || 0));
  ul.replaceChildren(...entries.map(({ req, m }) => fileRow({ name: m.name || 'splats', kind: 'file' }, async () => {
    try {
      const r = await caches.match(req);
      if (!r) { renderKept(); return; }
      const blob = await r.blob();
      await showFile(blob, m.name || 'splats', { link: m.link || null });
    } catch (e) { setLoad(null); report(e); }
  }, async () => { const c = await caches.open(KEPT); await c.delete(req); renderKept(); }, [sizeText(m.size), m.from ? `from ${m.from}` : ''].filter(Boolean).join(' · '))));
  const total = entries.reduce((a, e) => a + (e.m.size || 0), 0);
  info.textContent = entries.length ? `${entries.length} kept, ${sizeText(total)}.` : '';
}
$('svForget').addEventListener('click', async () => { if (typeof caches === 'undefined') return; await caches.delete(KEPT); renderKept(); toast('Kept files forgotten.'); });

// ---------------- files from this device ----------------
$('svPick').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) openLocal(f); });
for (const el of [$('svDrop'), document.body]) {
  el.addEventListener('dragover', (e) => { if (root && !root.hidden) return; e.preventDefault(); $('svDrop').classList.add('over'); });
  el.addEventListener('dragleave', (e) => { if (e.target === el) $('svDrop').classList.remove('over'); });
  el.addEventListener('drop', (e) => { e.preventDefault(); $('svDrop').classList.remove('over'); const f = e.dataTransfer?.files?.[0]; if (f) openLocal(f); });
}

// ---------------- settings ----------------
$('svKeep').checked = ls.get(KEY.keep) !== '0';
$('svKeep').addEventListener('change', (e) => ls.set(KEY.keep, e.target.checked ? null : '0'));
$('svGalURL').value = galleryURL();
$('svGalURL').addEventListener('change', (e) => { setGalleryURL(e.target.value); renderGallery(); });
$('svGalAdmin').value = adminKey();
$('svGalAdmin').addEventListener('change', (e) => { setAdminKey(e.target.value); renderGallery(); });
$('svToken').value = ls.get(KEY.token) || '';
$('svToken').addEventListener('change', (e) => { ls.set(KEY.token, e.target.value.trim() || null); if (src?.kind === 'github') list(src); });

// ---------------- start ----------------
(async () => {
  try { await mountViewer(); } catch (e) { report(e); }
  fillRecent();
  renderKept();
  const q = new URLSearchParams(location.search);
  const galNow = renderGallery();
  if (q.get('g')) {
    const g = await galNow, it = g?.items.find((i) => i.id === q.get('g'));
    if (it) openItem({ ...it, gallery: true }, null); else toast(g ? 'That splat is no longer in the gallery.' : 'The gallery could not be reached.', 6000);
  }
  const direct = q.get('url') && parseSource(q.get('url'));
  if (direct?.kind === 'file') { await list(direct); return; }
  // (your own folder: only one asked for, in the link or used here before; else folded away)
  const s = parseSource(q.get('src') || '') || parseSource(ls.get(KEY.src) || '');
  if (s) $('svOwn').open = true;
  if (!s) { note('Type where your splats are, or open a file from this device.'); return; }
  const items = await list(s, { quiet: !q.get('src') && !ls.get(KEY.src) });
  const want = q.get('open');
  if (want) {
    const it = items.find((i) => i.kind === 'file' && i.name === want);
    if (it) openItem(it, s); else toast(`${want} is not in ${sourceText(s)}.`);
  }
})();

if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost')) navigator.serviceWorker.register('sw.js').catch(() => {});
