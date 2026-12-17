// Recent project files: where the browser lets a page keep a file's handle (Chrome and Edge on a
// computer: the File System Access API), the project files saved or opened here are remembered (the
// handle, not a copy of the file) in IndexedDB, to open again with one click. Elsewhere: nothing.
const DB = 'orthomapper-recent', STORE = 'projects', MAX = 6;

export const canRemember = () => typeof window !== 'undefined' && 'showOpenFilePicker' in window && typeof indexedDB !== 'undefined';

function open() {
  return new Promise((res, rej) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(STORE);
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
}
async function run(mode, fn) {
  const db = await open();
  try {
    return await new Promise((res, rej) => {
      const tx = db.transaction(STORE, mode), st = tx.objectStore(STORE);
      const r = fn(st);
      tx.oncomplete = () => res(r?.result);
      tx.onerror = () => rej(tx.error);
    });
  } finally { db.close(); }
}

/** The remembered projects, newest first: [{ name, when, handle, info }]. */
export async function recentProjects() {
  if (!canRemember()) return [];
  try { return (await run('readonly', (st) => st.get('list'))) || []; } catch { return []; }
}

/** Remember a project file's handle (saved or opened just now), with a little about it. */
export async function rememberProject(handle, info = {}) {
  if (!canRemember() || !handle) return;
  try {
    const list = await recentProjects(), keep = [];
    for (const r of list) { let same = false; try { same = await r.handle.isSameEntry(handle); } catch { /* (gone) */ } if (!same) keep.push(r); }
    await run('readwrite', (st) => st.put([{ name: handle.name, when: Date.now(), handle, info }, ...keep].slice(0, MAX), 'list'));
  } catch { /* (not kept: no matter) */ }
}

/** Forget one (moved or deleted). */
export async function forgetProject(handle) {
  try {
    const list = await recentProjects(), keep = [];
    for (const r of list) { let same = false; try { same = await r.handle.isSameEntry(handle); } catch { /* */ } if (!same) keep.push(r); }
    await run('readwrite', (st) => st.put(keep, 'list'));
  } catch { /* */ }
}

/** The file behind a remembered handle (asks to read it again when the browser needs to: a click is needed). */
export async function fileOf(handle) {
  let p = await handle.queryPermission?.({ mode: 'read' });
  if (p !== 'granted' && handle.requestPermission) p = await handle.requestPermission({ mode: 'read' });
  if (p && p !== 'granted') throw Object.assign(new Error('the browser was not allowed to read the file'), { cancelled: true });
  return handle.getFile();
}
