// The splats' mesh made off the page (splatMesh.js): { S, n, maxTris } in, progress and the mesh out.
import { meshSplats } from './splatMesh.js';

self.onmessage = ({ data }) => {
  try {
    let last = 0;
    const M = meshSplats(data.S, data.n, { maxTris: data.maxTris, onProgress: (p) => { if (p - last >= 0.02 || p === 1) { last = p; self.postMessage({ progress: p }); } } });
    self.postMessage({ mesh: M }, [M.pos.buffer, M.idx.buffer, M.rgba.buffer]);
  } catch (e) { self.postMessage({ error: e.message }); }
};
