// The 3D view's splat sort, off the page's thread (viewer3d.js): the splats' centres once ({ xyz,
// n }), then each eye and direction ({ eye, fwd, buf }) → their order, furthest first (splat.js
// depthOrder), sent back in the buffer the page gave (or a new one), so that turning a view of
// millions of splats never waits for their sort: the page draws with the last order meanwhile.
import { depthOrder } from './splat.js';

let xyz = null, n = 0;
const scratch = {};
self.onmessage = (e) => {
  const m = e.data;
  if (m.xyz) { xyz = m.xyz; n = m.n; return; }
  const ord = m.buf && m.buf.length >= n ? m.buf : new Uint32Array(Math.max(4, n));
  depthOrder(xyz, n, m.eye, m.fwd, ord, 3, scratch);
  self.postMessage({ ord, key: m.key }, [ord.buffer]);
};
