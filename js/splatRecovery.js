// Keep the last completed mobile Adaptive run, independently of the project ZIP.
// A single IndexedDB transaction preserves the previous copy if the write fails.
import { SF, HF } from './splat.js';

export async function projectKey(p) {
  if (!p.ds || !p.recon || p.scan) return null;
  const { frame, images } = p.ds;
  const key = JSON.stringify([frame.lat0, frame.lon0, frame.h0, p.area, images.map(im =>
    [im.name, im.size, im.enabled, im.outside, im.aligned, im.C, im.R])]);
  const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(key));
  return Array.from(new Uint8Array(bytes), b => b.toString(16).padStart(2,'0')).join('');
}

async function access(mode, start) {
  const db = await new Promise((resolve, reject) => {
    const req = indexedDB.open('orthomapper-splat-recovery', 1);
    req.onupgradeneeded = () => req.result.createObjectStore('latest');
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction('latest', mode);
      let result;
      tx.oncomplete = () => resolve(result?.result);
      tx.onabort = () => reject(tx.error || new Error('Local backup interrupted'));
      try { result = start(tx.objectStore('latest')); }
      catch (err) { tx.abort(); reject(err); }
    });
  } finally { db.close(); }
}

export const recoveryInfo = () => access('readonly', store => store.get('info'));
export const clearRecovery = () => access('readwrite', store => store.clear());

export async function backupSplats(p, res) {
  const { S, H, n, loss } = res;
  const info = { key: await projectKey(p), frame: p.ds?.frame, n, loss, saved: Date.now(), sh: !!H };
  // IndexedDB copies the entire underlying buffer of a subarray. Keep only
  // the active records, without the GPU trainer's unused capacity.
  const active = (v, length) => v.buffer.byteLength === length*4 ? v : v.slice(0,length);
  await access('readwrite', store => {
    store.clear();
    store.put(info, 'info');
    store.put(active(S, n*SF), 'S');
    if (H) store.put(active(H, n*HF), 'H');
  });
  return info;
}

export async function readRecovery() {
  const { info, S, H } = await access('readonly', store => {
    const info = store.get('info'), S = store.get('S'), H = store.get('H');
    return { get result() { return { info: info.result, S: S.result, H: H.result }; } };
  });
  if (!info || S?.length !== info.n*SF || (info.sh && H?.length !== info.n*HF))
    throw Error('No complete splat backup is available on this device.');
  return { info, res: { S, H: H || null, n: info.n, loss: info.loss, recoveredAt: info.saved } };
}
