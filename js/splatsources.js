// Where the splat viewer (viewer.html) finds stored splats: a folder in a GitHub repository (listed
// with GitHub's contents API, the files read from raw.githubusercontent.com), a folder in a Hugging
// Face repository (its tree API and resolve links: for big files), or a list of links in a .json file
// anywhere that lets other sites read it (a bucket: Cloudflare R2, S3 and the like). All of these
// answer a page on another site (CORS), so the page needs no server of its own.

/** The files the viewer opens: splats (.ply .splat .glb) and 3D models (.glb .ply). */
export const VIEWABLE = /\.(ply|splat|glb)$/i;
const SIZE_CAP = 2 ** 31; // (a file the page could not hold)

/**
 * A source from what was typed or pasted: { kind: 'github' | 'hf' | 'json' | 'file', ... } or null.
 *   owner/repo[/folder][@branch]                      a GitHub folder
 *   https://github.com/owner/repo[/tree/branch/folder] a GitHub folder (as its page's address)
 *   https://github.com/owner/repo/blob/branch/f.ply  one GitHub file
 *   https://huggingface.co/datasets/owner/name[/tree/branch/folder]   a Hugging Face folder
 *   hf:owner/name[/folder][@branch]                    the same, short (a dataset)
 *   https://…/list.json                                a list of links
 *   https://…/name.ply (.splat, .glb)                  one file
 */
export function parseSource(text) {
  const s = String(text || '').trim();
  if (!s) return null;
  let m;
  // GitHub, short: owner/repo[/folder][@ref]
  if ((m = /^([\w.-]+)\/([\w.-]+)((?:\/[^@\s]*)?)(?:@([^\s]+))?$/.exec(s)) && !/^https?:/i.test(s) && !/^hf:/i.test(s)) {
    return { kind: 'github', owner: m[1], repo: m[2].replace(/\.git$/, ''), path: clean(m[3]), ref: m[4] || '' };
  }
  if ((m = /^hf:([\w.-]+)\/([\w.-]+)((?:\/[^@\s]*)?)(?:@([^\s]+))?$/i.exec(s))) return { kind: 'hf', type: 'dataset', owner: m[1], repo: m[2], path: clean(m[3]), ref: m[4] || 'main' };
  let u;
  try { u = new URL(s); } catch { return null; }
  if (!/^https?:$/.test(u.protocol)) return null;
  const parts = u.pathname.split('/').filter(Boolean).map(decodeURIComponent);
  if (/^(www\.)?github\.com$/i.test(u.hostname) && parts.length >= 2) {
    const [owner, repo, how, ref, ...rest] = parts;
    const base = { kind: 'github', owner, repo: repo.replace(/\.git$/, ''), ref: ref || '', path: rest.join('/') };
    if (how === 'blob' && rest.length) return { ...base, kind: 'file', name: rest[rest.length - 1], url: `https://raw.githubusercontent.com/${owner}/${base.repo}/${ref}/${rest.map(encodeURIComponent).join('/')}` };
    return how === 'tree' ? base : { ...base, ref: '', path: '' };
  }
  if (/^raw\.githubusercontent\.com$/i.test(u.hostname) && parts.length >= 4) return { kind: 'file', name: parts[parts.length - 1], url: u.href };
  if (/^(www\.)?huggingface\.co$/i.test(u.hostname)) {
    const type = parts[0] === 'datasets' ? 'dataset' : parts[0] === 'spaces' ? 'space' : 'model', q = type === 'model' ? parts : parts.slice(1);
    if (q.length >= 2) {
      const [owner, repo, how, ref, ...rest] = q;
      const base = { kind: 'hf', type, owner, repo, ref: (how === 'tree' || how === 'resolve' || how === 'blob') && ref ? ref : 'main', path: how === 'tree' ? rest.join('/') : '' };
      if ((how === 'resolve' || how === 'blob') && rest.length) return { kind: 'file', name: rest[rest.length - 1], url: hfFileURL({ ...base }, rest.join('/')) };
      return base;
    }
  }
  if (/\.json$/i.test(u.pathname)) return { kind: 'json', url: u.href };
  if (VIEWABLE.test(u.pathname)) return { kind: 'file', name: parts[parts.length - 1] || 'splats.ply', url: u.href };
  return null;
}
const clean = (p) => String(p || '').split('/').filter(Boolean).join('/');

/** The source written short (for the box, the link and the list's title). */
export function sourceText(src) {
  if (!src) return '';
  if (src.kind === 'github') return `${src.owner}/${src.repo}${src.path ? '/' + src.path : ''}${src.ref ? '@' + src.ref : ''}`;
  if (src.kind === 'hf') return src.type === 'dataset' ? `hf:${src.owner}/${src.repo}${src.path ? '/' + src.path : ''}${src.ref && src.ref !== 'main' ? '@' + src.ref : ''}` : `https://huggingface.co/${src.type === 'space' ? 'spaces/' : ''}${src.owner}/${src.repo}/tree/${src.ref}/${src.path}`.replace(/\/$/, '');
  return src.url || '';
}

/** The same source, one folder in (or out, with '..'). */
export function intoFolder(src, name) {
  const p = name === '..' ? src.path.split('/').slice(0, -1).join('/') : clean(`${src.path}/${name}`);
  return { ...src, path: p };
}

/** Where this site's own repository is, when it is served by GitHub Pages (owner.github.io/repo/): its splats folder. */
export function pagesSource(loc) {
  const m = /^([\w-]+)\.github\.io$/i.exec(loc.hostname || '');
  if (!m) return null;
  const repo = (loc.pathname || '').split('/').filter(Boolean)[0];
  return repo && !/\.html?$/i.test(repo) ? { kind: 'github', owner: m[1], repo, path: 'splats', ref: '' } : { kind: 'github', owner: m[1], repo: `${m[1]}.github.io`, path: 'splats', ref: '' };
}

const hfFileURL = (src, path) => `https://huggingface.co/${src.type === 'dataset' ? 'datasets/' : src.type === 'space' ? 'spaces/' : ''}${src.owner}/${src.repo}/resolve/${encodeURIComponent(src.ref || 'main')}/${path.split('/').map(encodeURIComponent).join('/')}`;
const enc = (p) => p.split('/').map(encodeURIComponent).join('/');

/**
 * The folder's entries: { items: [{ name, path, size, kind: 'dir' | 'file', url, key (changes when
 * the file does) }], note }. fetchFn is fetch (a test's stand-in); token: a GitHub token (a private
 * repository), kept on the device. A GitHub listing is remembered with its ETag and asked for again
 * only if it changed (an unchanged answer is free of GitHub's limit with a token, and without one
 * 60 listings an hour are allowed); when the limit is used up, the list from before is shown.
 */
export async function listSource(src, { fetchFn = fetch, token = '', store = null } = {}) {
  if (src.kind === 'github') {
    const api = `https://api.github.com/repos/${encodeURIComponent(src.owner)}/${encodeURIComponent(src.repo)}/contents/${enc(src.path)}${src.ref ? '?ref=' + encodeURIComponent(src.ref) : ''}`;
    const headers = { Accept: 'application/vnd.github+json' };
    if (token) headers.Authorization = `Bearer ${token}`;
    const memo = store?.get(api);
    if (memo?.etag) headers['If-None-Match'] = memo.etag;
    const r = await fetchFn(api, { headers });
    let list;
    if (r.status === 304 && memo) list = memo.list;
    else if (!r.ok) {
      const left = r.headers.get('x-ratelimit-remaining');
      if ((r.status === 403 || r.status === 429) && left === '0') {
        if (memo) return { items: ghItems(src, memo.list, token), note: 'GitHub\'s hourly limit for listing without a token is used up: this is the list from before.' };
        throw new Error('GitHub\'s limit of 60 listings an hour without a token is used up. Try again later, or add a token (Settings).');
      }
      if (r.status === 404) throw new Error(`Nothing at ${sourceText(src)} on GitHub (a private repository needs a token: Settings).`);
      if (r.status === 401) throw new Error('GitHub did not accept the token (Settings).');
      throw new Error(`GitHub answered ${r.status} for ${sourceText(src)}.`);
    } else {
      list = await r.json();
      if (!Array.isArray(list)) throw new Error(`${sourceText(src)} is a file, not a folder: paste the folder's address.`);
      list = list.map(({ name, path, size, type, sha, download_url }) => ({ name, path, size, type, sha, download_url }));
      store?.set(api, { etag: r.headers.get('etag') || '', list });
    }
    return { items: ghItems(src, list, token), note: '' };
  }
  if (src.kind === 'hf') {
    const api = `https://huggingface.co/api/${src.type}s/${src.owner}/${src.repo}/tree/${encodeURIComponent(src.ref || 'main')}${src.path ? '/' + enc(src.path) : ''}`;
    const r = await fetchFn(api, { headers: { Accept: 'application/json' } });
    if (r.status === 404 || r.status === 401) throw new Error(`Nothing at ${sourceText(src)} on Hugging Face (only public repositories are listed).`);
    if (!r.ok) throw new Error(`Hugging Face answered ${r.status} for ${sourceText(src)}.`);
    const list = await r.json();
    const items = list.map((e) => {
      const name = e.path.split('/').pop();
      if (e.type === 'directory') return { name, path: e.path, kind: 'dir' };
      const size = e.lfs?.size ?? e.size;
      return VIEWABLE.test(name) ? { name, path: e.path, size, kind: 'file', url: hfFileURL(src, e.path), key: e.lfs?.oid || e.oid || String(size) } : null;
    }).filter(Boolean);
    return { items: sortItems(items), note: '' };
  }
  if (src.kind === 'json') {
    const r = await fetchFn(src.url, { cache: 'no-cache' });
    if (!r.ok) throw new Error(`The list at ${src.url} answered ${r.status}.`);
    const j = await r.json(), arr = Array.isArray(j) ? j : Array.isArray(j?.files) ? j.files : null;
    if (!arr) throw new Error('The .json is not a list of files ([{ "name", "url", "size" }], or { "files": [...] }).');
    const items = arr.map((e) => {
      const f = typeof e === 'string' ? { url: e } : e;
      if (!f?.url) return null;
      const url = new URL(f.url, src.url).href, name = f.name || decodeURIComponent(new URL(url).pathname.split('/').pop() || 'splats');
      return { name, path: name, size: Number.isFinite(+f.size) ? +f.size : null, kind: 'file', url, key: String(f.version || f.etag || f.size || url), note: f.note || '' };
    }).filter(Boolean);
    return { items, note: '' };
  }
  throw new Error('Not a source that lists files.');
}

function ghItems(src, list, token) {
  const items = list.map((e) => {
    if (e.type === 'dir') return { name: e.name, path: e.path, kind: 'dir' };
    if (e.type !== 'file' || !VIEWABLE.test(e.name) || e.size > SIZE_CAP) return null;
    // (a private repository's files come through the API, with the token; a public one's from raw)
    const api = `https://api.github.com/repos/${encodeURIComponent(src.owner)}/${encodeURIComponent(src.repo)}/contents/${enc(e.path)}${src.ref ? '?ref=' + encodeURIComponent(src.ref) : ''}`;
    return { name: e.name, path: e.path, size: e.size, kind: 'file', url: token ? api : e.download_url, raw: e.download_url, key: e.sha, api: !!token,
      media: `https://media.githubusercontent.com/media/${encodeURIComponent(src.owner)}/${encodeURIComponent(src.repo)}/${encodeURIComponent(src.ref || 'HEAD')}/${enc(e.path)}` };
  }).filter(Boolean);
  return sortItems(items);
}
const sortItems = (a) => a.sort((x, y) => (x.kind === y.kind ? x.name.localeCompare(y.name, undefined, { numeric: true }) : x.kind === 'dir' ? -1 : 1));

/** A Git LFS pointer (the file's stand-in, the bytes being kept elsewhere): its size, or 0. */
export function lfsPointer(u8) {
  if (u8.byteLength > 400 || u8.byteLength < 40) return 0;
  const t = new TextDecoder().decode(u8);
  if (!t.startsWith('version https://git-lfs')) return 0;
  return +(/\bsize (\d+)/.exec(t)?.[1] || 1);
}

/** Bytes, as people read them. */
export function sizeText(b) {
  if (!Number.isFinite(b)) return '';
  if (b >= 1073741824) return `${(b / 1073741824).toFixed(1)} GB`;
  return b >= 1048576 ? `${(b / 1048576).toFixed(b >= 1048576 * 100 ? 0 : 1)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`;
}
