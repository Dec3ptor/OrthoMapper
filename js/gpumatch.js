// Template matching on the GPU (WebGPU): the scoring of a batch of band searches (see
// nccSearchBand in imgproc.js and matchSteps in match.js). The CPU lists the positions each search
// visits (bandPlan) and picks the peak from their scores (bandFinish); the GPU scores every position
// of every search at once, which is nearly all of the work. Scores match the CPU's to about 1e-6.

import { gpuDevice, pipeline, BufferCache, readBack, guarded } from './gpu.js';
import { bandPlan, bandFinish } from './imgproc.js';

// One thread per position: NCC of the search's template against the photo around (X, Y).
// The sums of the pixels and their squares are whole numbers, kept exact in u32; the variance
// s2 − s²/N is taken apart as (s2 − q²N − 2qr) − r²/N with s = qN + r, so f32 loses nothing there.
const NCC = /* wgsl */ `
@group(0) @binding(0) var img: texture_2d<u32>;
@group(0) @binding(1) var<storage, read> tm: array<f32>;
@group(0) @binding(2) var<storage, read> jobs: array<u32>;
@group(0) @binding(3) var<storage, read_write> outS: array<f32>;
@group(0) @binding(4) var<uniform> P: vec4<u32>; // positions, half, threads per row of the dispatch

@compute @workgroup_size(64)
fn ncc(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x + g.y * P.z;
  if (i >= P.x) { return; }
  let xy = jobs[2u * i + 1u];
  let X = i32(xy & 0xffffu);
  let Y = i32(xy >> 16u);
  let half = i32(P.y);
  let n = 2 * half + 1;
  let N = u32(n * n);
  var off = jobs[2u * i] * N;
  var s = 0u;
  var s2 = 0u;
  var st = 0.0;
  for (var b = -half; b <= half; b++) {
    for (var a = -half; a <= half; a++) {
      let v = textureLoad(img, vec2<i32>(X + a, Y + b), 0).r;
      s += v;
      s2 += v * v;
      st += f32(v) * tm[off];
      off++;
    }
  }
  let q = s / N;
  let r = s % N;
  let vi = s2 - q * q * N - 2u * q * r;
  let varr = f32(vi) - f32(r * r) / f32(N);
  outS[i] = select(0.0, st / sqrt(varr), varr > 1e-6);
}
`;

const caches = new WeakMap();
const plan = { pos: new Int32Array(1 << 16), n: 0 };
let queue = Promise.resolve();

/**
 * searchBatch (match.js) on the GPU: { img, half, excl, reqs } → [result or null], the same as
 * the CPU's but for rounding. Throws when the GPU can't (the caller searches on the CPU then).
 */
export function searchBatchGPU(batch) {
  const run = queue.then(async () => { const device = await gpuDevice(); return guarded(device, () => scoreBatch(device, batch)); });
  queue = run.catch(() => {});
  return run;
}

async function scoreBatch(device, { img, half, excl, reqs }) {
  const { w, h, data } = img;
  plan.n = 0;
  const bands = reqs.map((q) => bandPlan(w, h, half, q.qx, q.qy, q.ex, q.ey, q.tmin, q.tmax, q.rp, plan));
  const n = plan.n;
  if (!n) return bands.map(() => null);
  if (w > 65535 || h > 65535) throw new Error('image too large for the GPU matcher');
  if (!(data instanceof Uint8Array || data instanceof Uint8ClampedArray)) throw new Error('the GPU matcher takes 8-bit images');
  const N = (2 * half + 1) ** 2;
  // jobs: per position the search it belongs to and X | Y << 16; templates one after another
  const jobs = new Uint32Array(2 * n), pos = plan.pos;
  const tm = new Float32Array(reqs.length * N);
  bands.forEach((B, i) => {
    if (!B) return;
    tm.set(reqs[i].t, i * N);
    for (let j = B.start; j < B.start + B.n; j++) { jobs[2 * j] = i; jobs[2 * j + 1] = pos[2 * j] | (pos[2 * j + 1] << 16); }
  });

  let cache = caches.get(device);
  if (!cache) { cache = new BufferCache(device); caches.set(device, cache); }
  const STOR = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const tex = device.createTexture({ size: [w, h], format: 'r8uint', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  try {
    device.queue.writeTexture({ texture: tex }, data, { bytesPerRow: w }, [w, h]);
    const tb = cache.get('tm', tm.byteLength, STOR), jb = cache.get('jobs', jobs.byteLength, STOR);
    const ob = cache.get('scores', n * 4, STOR), pb = cache.get('prm', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(tb, 0, tm);
    device.queue.writeBuffer(jb, 0, jobs);
    const groups = Math.ceil(n / 64), gx = Math.min(groups, 32768), gy = Math.ceil(groups / gx);
    device.queue.writeBuffer(pb, 0, new Uint32Array([n, half, gx * 64, 0]));
    const p = pipeline(device, NCC, 'ncc');
    const bind = device.createBindGroup({
      layout: p.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: tex.createView() },
        { binding: 1, resource: { buffer: tb } },
        { binding: 2, resource: { buffer: jb } },
        { binding: 3, resource: { buffer: ob } },
        { binding: 4, resource: { buffer: pb } },
      ],
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(p); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(gx, gy);
    pass.end();
    device.queue.submit([enc.finish()]);
    const scores = new Float32Array(await readBack(device, ob, n * 4, cache));
    return bands.map((B, i) => B && bandFinish(B, pos, scores, data, reqs[i].t, excl));
  } finally {
    tex.destroy();
  }
}
