// The shared splat gallery (cloud/gallery-worker.js, a Cloudflare Worker with an R2 bucket): anyone
// lists, opens and shares splats. Used by the splat viewer (viewer.html) and the app's 3D view.
// An upload's delete key is kept on the device it was shared from (the uploader can delete it there).

/** The gallery's address, once the Worker is deployed (README: Shared splat gallery). Settings can set another. */
export const GALLERY_URL = 'https://splat-gallery.nq69n9zdjp.workers.dev';

const KEY = { url: 'om.gallery.url', keys: 'om.gallery.keys', admin: 'om.gallery.admin' };
const ls = { get(k) { try { return localStorage.getItem(k); } catch { return null; } }, set(k, v) { try { if (v == null || v === '') localStorage.removeItem(k); else localStorage.setItem(k, v); } catch { /* ignore */ } } };

/** The gallery in use ('' when there is none). */
export function galleryURL() { return GALLERY_URL; }
export function setGalleryURL(u) { const v = String(u || '').trim().replace(/\/+$/, ''); ls.set(KEY.url, v && v !== GALLERY_URL ? v : null); }
export const adminKey = () => ls.get(KEY.admin + GALLERY_URL) || '';
export const setAdminKey = (k) => ls.set(KEY.admin + GALLERY_URL, String(k || '').trim() || null);
function keys() { try { return JSON.parse(ls.get(KEY.keys + GALLERY_URL) || ls.get(KEY.keys) || '{}') || {}; } catch { return {}; } }
/** The delete key for an upload shared from this device, or ''. */
export const myKey = (id) => keys()[id] || '';
/** This device may change (or delete) the upload: it shared it, or holds the keeper's key. */
export const canChange = (id) => !!(myKey(id) || adminKey());
const keepKey = (id, k) => { const all = keys(); if (k) all[id] = k; else delete all[id]; ls.set(KEY.keys + GALLERY_URL, JSON.stringify(all)); };

const abs = (base, u) => new URL(u, base + '/').href;

/** The gallery's list: { items: [{ id, name, title, size, t, url, thumb (a picture's link, or none), key, mine }], used, maxTotal, maxFile, perDay }. */
export async function listGallery(base = galleryURL(), fetchFn = fetch) {
  if (!base) throw new Error('No gallery is set up');
  let r;
  try { r = await fetchFn(base + '/list', { cache: 'no-cache' }); } catch { throw new Error('The gallery could not be reached (offline?)'); }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `The gallery answered ${r.status}`);
  const items = (j.items || []).map((i) => ({ ...i, kind: 'file', url: abs(base, i.url), thumb: i.thumb ? abs(base, i.thumb) : '', key: i.id, mine: !!myKey(i.id) }));
  return { items, used: j.used || 0, maxTotal: j.maxTotal || 0, maxFile: j.maxFile || 0, perDay: j.perDay || 0 };
}

/**
 * Share a file to the gallery (blob: its bytes; name: with .ply, .splat or .glb). onProgress(f) as
 * it uploads. Resolves to { id, name, url, ... }; the delete key is kept on this device.
 */
export function uploadGallery(blob, { name, title = '', meta = null }, onProgress = () => {}, base = galleryURL(), signal = null) {
  return new Promise((resolve, reject) => {
    if (!base) { reject(new Error('No gallery is set up')); return; }
    const x = new XMLHttpRequest();
    x.open('POST', base + (meta ? '/publish' : '/upload'));
    if (meta) x.setRequestHeader('x-site', encodeURIComponent(JSON.stringify(meta)));
    x.setRequestHeader('x-file-name', encodeURIComponent(name));
    x.setRequestHeader('x-title', encodeURIComponent(title));
    x.setRequestHeader('content-type', 'application/octet-stream');
    x.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    x.onerror = () => reject(new Error('The upload failed (the connection dropped, or the gallery could not be reached)'));
    x.onabort = () => reject(Object.assign(new Error('Cancelled'), { name: 'AbortError' }));
    x.onload = () => {
      let j = {};
      try { j = JSON.parse(x.responseText || '{}'); } catch { /* ignore */ }
      if (x.status < 200 || x.status >= 300) { reject(new Error(j.error || `The gallery answered ${x.status}`)); return; }
      if (j.deleteKey) keepKey(j.id, j.deleteKey);
      resolve({ ...j, url: abs(base, j.url) });
    };
    signal?.addEventListener('abort', () => x.abort());
    x.send(blob);
  });
}

/** Delete an upload: with this device's key for it, else the keeper's (admin) key. */
export async function deleteGallery(id, base = galleryURL(), fetchFn = fetch) {
  if (base !== GALLERY_URL) throw Error('Unknown gallery');
  const key = myKey(id) || adminKey();
  if (!key) throw new Error('Only the device it was shared from (or the gallery\'s keeper) can delete it');
  const r = await fetchFn(`${base}/f/${encodeURIComponent(id)}`, { method: 'DELETE', headers: { 'x-delete-key': key } });
  const j = await r.json().catch(() => ({}));
  if (!r.ok && r.status !== 404) throw new Error(j.error || `The gallery answered ${r.status}`);
  keepKey(id, null);
  return true;
}

/**
 * Set an upload's preview picture (a JPEG, PNG or WebP blob of at most 400 KB), with this device's
 * key for it or the keeper's. Resolves to its link, or '' when the gallery takes no pictures (an
 * older Worker).
 */
export async function setPicture(id, picture, base = galleryURL(), fetchFn = fetch) {
  if (base !== GALLERY_URL) throw Error('Unknown gallery');
  const key = myKey(id) || adminKey();
  if (!key || !picture) return '';
  const r = await fetchFn(`${base}/t/${encodeURIComponent(id)}`, { method: 'POST', headers: { 'x-delete-key': key, 'content-type': picture.type || 'image/jpeg' }, body: picture });
  if (r.status === 404 || r.status === 405) return ''; // (the Worker from before pictures, or the upload is gone)
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `The gallery answered ${r.status}`);
  return abs(base, j.thumb);
}

const mb = (b) => (b >= 1048576 ? `${(b / 1048576).toFixed(b >= 104857600 ? 0 : 1)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`);

/**
 * Ask what to share and share it: { name, blob (the file as it is), compact: () => Blob (a .splat
 * copy) | null, compactSize, maxFile, picture: () => Promise<Blob | null> (the gallery's preview: the
 * 3D view as it is) }. Resolves to the upload, or null when not shared.
 */
export function shareDialog({ frame = null, name, blob = null, make = null, compact = null, compactSize = 0, maxFile = 0, picture = null }) {
  return new Promise((resolve) => {
    const d = document.createElement('dialog');
    d.className = 'gal-dialog';
    const size = blob?.size || 0, big = (maxFile && size > maxFile) || size > 30 * 1048576 || !blob;
    const base = name.replace(/\.\w+$/, '');
    d.innerHTML = `<form method="dialog" class="gal-form">
      <h2>Share to the gallery</h2>
      <p class="small">Original files can contain coordinates. Anyone with an unlisted link can download the file.</p>
      <label>Access <select name="access"><option value="private">Private · this browser only</option><option value="unlisted">Unlisted · anyone with link</option><option value="public">Public gallery</option></select></label>
      <label>Capture date <input type="date" name="captured"></label>
      <label>Description <input name="description" maxlength="120"></label>
      ${frame ? '<label><input type="checkbox" name="location"> Include map coordinates in compact copy</label>' : ''}
      <p class="small">Keep a separate backup of private files. Clearing browser storage removes them.</p>
      <figure class="gal-pic" hidden><img alt="The gallery's picture of it"><figcaption class="small">The gallery's picture: the view as you see it now (turn it first to change it)</figcaption></figure>
      <label class="field">Title <input name="title" maxlength="80" autocomplete="off"></label>
      ${compact ? `<label class="gal-row"><input type="checkbox" name="compact"> <span>Share a compact copy (.splat, ${mb(compactSize)}${blob ? ` instead of ${mb(size)}` : ''}): quicker to open; without the angle-dependent colour</span></label>` : ''}
      <p class="small gal-warn" hidden></p>
      <div class="gal-prog" hidden><div class="progbar"><div class="gal-fill"></div></div><span class="small gal-pct"></span></div>
      <div class="row gal-btns"><button type="button" class="btn" value="cancel">Cancel</button><button type="submit" class="btn primary" value="share">Share</button></div>
    </form>`;
    const f = d.querySelector('form'), warn = d.querySelector('.gal-warn'), cb = f.elements.compact;
    f.elements.title.value = base.replace(/[_-]+/g, ' ').slice(0, 80);
    if (cb) { cb.checked = !blob || big; cb.disabled = !blob; }
    const check = () => {
      const local = f.elements.access.value === 'private';
      f.querySelector('[value=share]').textContent = local ? 'Save privately' : 'Share';
      const s = local ? 0 : cb?.checked ? compactSize : size;
      warn.hidden = !(maxFile && s > maxFile);
      warn.textContent = `This is ${mb(s)}: the gallery takes up to ${mb(maxFile)} a file.${cb && !cb.checked ? ' Share the compact copy.' : ''}`;
    };
    f.elements.access.addEventListener('change', check);
    cb?.addEventListener('change', check); check();
    let ctl = null, done = false, pic = null, picURL = '';
    const finish = (v) => { if (done) return; done = true; ctl?.abort(); d.close(); d.remove(); if (picURL) URL.revokeObjectURL(picURL); resolve(v); };
    // (the picture, taken as the dialog opens: shown here, sent once the file is in)
    Promise.resolve(picture?.()).then((b) => {
      if (!b || done) return;
      pic = b; picURL = URL.createObjectURL(b);
      d.querySelector('.gal-pic img').src = picURL; d.querySelector('.gal-pic').hidden = false;
    }).catch(() => {});
    d.querySelector('[value=cancel]').addEventListener('click', () => finish(null));
    d.addEventListener('cancel', (e) => { e.preventDefault(); finish(null); });
    f.addEventListener('submit', async (e) => {
      e.preventDefault();
      const useCompact = !!cb?.checked || !blob;
      const share = f.querySelector('[value=share]'), prog = d.querySelector('.gal-prog'), fill = d.querySelector('.gal-fill'), pct = d.querySelector('.gal-pct');
      share.disabled = true; if (cb) cb.disabled = true; prog.hidden = false; pct.textContent = useCompact ? 'Making the compact copy…' : 'Starting…';
      try {
        await new Promise((r) => setTimeout(r, 30));
        const body = useCompact ? (compact ? compact() : await make()) : blob;
        const fname = useCompact ? base + '.splat' : name;
        ctl = new AbortController();
        if (done) return;
        const meta = { access:f.elements.access.value, captured:f.elements.captured.value, description:f.elements.description.value };
        if (frame && useCompact && f.elements.location.checked) {
          const {lat0,lon0,h0=0}=frame;
          meta.origin = [lat0,lon0,h0];
        }
        const title = f.elements.title.value.trim();
        if (meta.access === 'private') {
          const id=crypto.randomUUID();
          await (await caches.open('om-private-sites')).put('./private/'+id,new Response(body,{headers:{'x-info':encodeURIComponent(JSON.stringify({id,name:fname,title,...meta,size:body.size,t:Date.now()}))}}));
          finish(null);
          alert('Saved privately in this browser. Open Splat viewer to see it.');
          dispatchEvent(new Event('privatechange'));
          return;
        }
        const r = await uploadGallery(body, { name: fname, title, meta },  (p) => { fill.style.width = `${Math.round(p * 100)}%`; pct.textContent = `${mb(p * body.size)} of ${mb(body.size)}`; }, galleryURL(), ctl.signal);
        ctl = null;
        if (meta.access === 'unlisted') { prompt('Save this unlisted link. Anyone with it can download the model.', new URL('viewer.html?g='+r.id, location.href).href); }
        if (pic && meta.access === 'public') {
          pct.textContent = 'Adding its picture…';
          try { r.thumb = await setPicture(r.id, pic); } catch { /* the file is in all the same */ }
        }
        finish({...r,...meta});
      } catch (err) {
        if (err.name === 'AbortError') return;
        warn.hidden = false; warn.textContent = err.message; prog.hidden = true;
        share.disabled = false; if (cb) cb.disabled = !blob;
      }
    });
    document.body.append(d);
    d.showModal();
  });
}
