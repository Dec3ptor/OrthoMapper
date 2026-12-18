// Read or remove backups made by the earlier automatic backup release.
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

export async function readRecovery() {
  const { info, S, H } = await access('readonly', store => {
    const info = store.get('info'), S = store.get('S'), H = store.get('H');
    return { get result() { return { info: info.result, S: S.result, H: H.result }; } };
  });
  if (!info || S?.length !== info.n*SF || (info.sh && H?.length !== info.n*HF))
    throw Error('No complete splat backup is available on this device.');
  return { info, res: { S, H: H || null, n: info.n, loss: info.loss, recoveredAt: info.saved } };
}
