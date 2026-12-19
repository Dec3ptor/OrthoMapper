// Scratch files on the device's own storage (the browser's private file system for this site).
// The match-size grey copy of every photo is needed again and again while photos are matched,
// aligned and seams placed; a few hundred of them at Max are well over a gigabyte, more than a
// phone lets one browser tab hold. They are written here once, read back by the job that needs
// them, and deleted when the project is cleared or the next time the app starts.
//
// Works in the page and in workers. Every call fails soft: a write returns false and the caller
// keeps the data in memory instead (private browsing, an old browser, a full disk).

const ROOT = 'orthomapper-scratch';
const LOCK = 'orthomapper-scratch:';

async function rootDir(create = true) {
  if (!globalThis.navigator?.storage?.getDirectory) return null;
  const top = await navigator.storage.getDirectory();
  return top.getDirectoryHandle(ROOT, { create });
}

async function sessionDir(session, create = true) {
  const root = await rootDir(create);
  return root && root.getDirectoryHandle(session, { create });
}

/** Write bytes to session/name. Returns true when they are safely on disk. */
export async function writeScratch(session, name, bytes) {
  try {
    const dir = await sessionDir(session);
    if (!dir) return false;
    const fh = await dir.getFileHandle(name, { create: true });
    if (fh.createSyncAccessHandle) {
      // workers: synchronous handle (Safari and Chrome)
      const h = await fh.createSyncAccessHandle();
      try {
        h.truncate(0);
        let at = 0;
        while (at < bytes.byteLength) {
          const count = h.write(new Uint8Array(bytes.buffer, bytes.byteOffset + at, bytes.byteLength - at), { at });
          if (!count) return false;
          at += count;
        }
        h.flush();
      } finally { h.close(); }
    } else if (fh.createWritable) {
      const w = await fh.createWritable();
      await w.write(bytes);
      await w.close();
    } else return false;
    const f = await fh.getFile();
    return f.size === bytes.byteLength;
  } catch { return false; }
}

/** Read session/name back as a Uint8Array (throws when it is gone). */
export async function readScratch(session, name) {
  const dir = await sessionDir(session, false);
  const f = await (await dir.getFileHandle(name)).getFile();
  return new Uint8Array(await f.arrayBuffer());
}

/** session/name as a File: on disk, usable like the Blob it was written from (no MIME type). */
export async function fileScratch(session, name) {
  const dir = await sessionDir(session, false);
  return (await dir.getFileHandle(name)).getFile();
}

/** Delete one file, or the whole session when name is omitted. */
export async function removeScratch(session, name) {
  try {
    if (name) { const dir = await sessionDir(session, false); await dir.removeEntry(name); }
    else { const root = await rootDir(false); await root.removeEntry(session, { recursive: true }); }
  } catch { /* already gone */ }
}

/**
 * A new scratch session for this page: { name, release() }. It is held with a Web Lock for as long
 * as the page is open (or until release), so that sweepScratch in another page leaves it alone.
 */
export function newScratchSession() {
  const name = 's' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 8);
  let release = () => {};
  try { navigator.locks?.request(LOCK + name, () => new Promise((r) => { release = r; })); } catch { /* no locks */ }
  return { name, release: () => release() };
}

/**
 * Delete sessions no open page holds: those left by a page that was closed, or that the browser
 * ended for lack of memory. Without Web Locks, sessions older than a day are deleted.
 */
export async function sweepScratch(keep = []) {
  try {
    const root = await rootDir(false).catch(() => null);
    if (!root) return;
    const held = navigator.locks ? new Set((await navigator.locks.query()).held.map((l) => l.name)) : null;
    const stale = [];
    for await (const [name] of root.entries()) {
      if (keep.includes(name)) continue;
      if (held ? !held.has(LOCK + name) : !(Date.now() - parseInt(name.slice(1).split('-')[0], 36) < 86400e3)) stale.push(name);
    }
    for (const name of stale) await root.removeEntry(name, { recursive: true }).catch(() => {});
  } catch { /* nothing to sweep */ }
}
