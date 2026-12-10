// The graphics processor through WebGPU, where the browser has it (Chrome and Edge, Safari 26 on
// iPhone, iPad and Mac). One device per worker, made when first needed. Everything that uses it has
// a CPU version: when the GPU is missing, fails or is lost, the work goes on there.

let devP = null, lostWith = null, losses = 0;

/** Whether this browser offers WebGPU at all (an adapter can still be refused). */
export function hasWebGPU() { return !!globalThis.navigator?.gpu; }

/**
 * The GPU device, made once (throws when there is none). A lost device (on a phone: the screen
 * locked or the app went to the background mid-job) is made again when next asked for; after
 * three losses with nothing read back between them the GPU is left alone.
 */
export function gpuDevice() {
  if (lostWith && losses >= 3) return Promise.reject(lostWith);
  devP ||= (async () => {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('no GPU adapter');
    const A = adapter.limits;
    // (optional features, asked for where the GPU has them: timestamp-query times the splats' steps,
    // subgroups make their gradients quicker)
    const requiredFeatures = ['timestamp-query', 'subgroups'].filter((f) => adapter.features?.has(f));
    const device = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits: {
        maxStorageBufferBindingSize: Math.min(A.maxStorageBufferBindingSize, 1 << 30),
        maxBufferSize: Math.min(A.maxBufferSize, 1 << 30),
      },
    });
    device.lost.then((info) => {
      device.isLost = true;
      lostWith = new Error(`the GPU stopped (${info.message || info.reason || 'lost'})`); losses++; devP = null;
    });
    device.info = adapter.info || {};
    return device;
  })();
  devP.catch(() => { devP = null; });
  return devP;
}

/** Why the GPU last stopped (an Error), or null. */
export function gpuLoss() { return lostWith; }

/** What GPU there is, for the options: { ok, name } or { ok: false, why }. */
export async function gpuStatus() {
  if (!hasWebGPU()) return { ok: false, why: 'this browser has no WebGPU' };
  try {
    const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!a) return { ok: false, why: 'the browser offers no GPU' };
    const i = a.info || {};
    const name = [i.vendor, i.architecture || i.device, i.description].filter(Boolean).join(' ').trim() || 'GPU';
    return { ok: true, name, software: /swiftshader|llvmpipe|software/i.test(name), ...builtIn(i) };
  } catch (e) { return { ok: false, why: String(e.message || e) }; }
}

/**
 * Whether the GPU the browser gave is the graphics built into the processor (Intel UHD / Iris Xe,
 * AMD Radeon Graphics in a Ryzen), and what to change when the computer also has a graphics card:
 * Chrome and Edge on Windows ignore the page's request for the high-performance GPU and use the one
 * Windows gives the browser (https://developer.chrome.com/docs/web-platform/webgpu/troubleshooting-tips).
 * Returns { integrated, fix } (fix: '' when there is nothing the app can suggest).
 */
export function builtIn(info = {}, ua = (typeof navigator !== 'undefined' && navigator.userAgent) || '') {
  const t = [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' ');
  // (Intel's graphics cards: Arc A- and B-series, the xe-hpg family; Core Ultra's built-in "Arc Graphics" is xe-lpg)
  const intel = /intel/i.test(t) && !/hpg|hpc|arc(\(tm\))? [ab]\d{3}/i.test(t);
  const amdApu = /\bamd\b|ati|radeon/i.test(t) && /radeon\(tm\) graphics|radeon graphics|vega \d+ graphics|rdna-?[23].*apu|\b(680m|760m|780m|880m|890m)\b/i.test(t);
  const integrated = intel || amdApu || /uhd graphics|iris|hd graphics/i.test(t);
  const windows = /Windows/i.test(ua), edge = /Edg\//.test(ua), chrome = /Chrome\//.test(ua);
  let fix = '';
  if (integrated && windows && (edge || chrome)) {
    const flags = edge ? 'edge://flags/#force-high-performance-gpu' : 'chrome://flags/#force-high-performance-gpu';
    fix = `If this computer also has a graphics card (NVIDIA or AMD), ${edge ? 'Edge' : 'Chrome'} on Windows won't pick it by itself: open ${flags}, set it to Enabled and restart the browser. Or in Windows Settings › System › Display › Graphics, give ${edge ? 'Microsoft Edge' : 'Google Chrome'} the "High performance" GPU, then restart it.`;
  }
  return { integrated, fix };
}

// ---------------- small helpers for the GPU code ----------------

/** A compute pipeline from WGSL (cached per device and source). */
const pipes = new WeakMap();
export function pipeline(device, code, entry) {
  let m = pipes.get(device);
  if (!m) { m = new Map(); pipes.set(device, m); }
  const k = entry + '\n' + code;
  let p = m.get(k);
  if (!p) {
    const module = device.createShaderModule({ code });
    module.getCompilationInfo?.().then((info) => { for (const m of info.messages) if (m.type === 'error') console.error(`WGSL ${entry}:${m.lineNum}:${m.linePos} ${m.message}`); });
    p = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: entry } });
    m.set(k, p);
  }
  return p;
}

/**
 * The same, built asynchronously and checked: a program the GPU's compiler refuses throws an
 * error naming the entry point and the compiler's own words (some browsers, Safari among them,
 * otherwise only say later that the pipeline "is invalid"). Kept for pipeline() to hand out.
 */
export async function pipelineChecked(device, code, entry) {
  let m = pipes.get(device);
  if (!m) { m = new Map(); pipes.set(device, m); }
  const k = entry + '\n' + code;
  if (m.has(k)) return m.get(k);
  device.pushErrorScope('validation');
  const module = device.createShaderModule({ code });
  let p = null, why = '';
  try {
    p = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: entry } });
  } catch (e) { why = String(e?.message || e); }
  const v = await device.popErrorScope();
  if (!p || v) {
    let said = '';
    try {
      const info = await module.getCompilationInfo?.();
      said = (info?.messages || []).filter((x) => x.type === 'error').map((x) => `line ${x.lineNum}: ${x.message}`).join('; ');
    } catch { /* (no compiler messages) */ }
    const msg = [said, why, v?.message].filter(Boolean).join(' — ').split('\n')[0].slice(0, 300) || 'no reason given';
    throw new Error(`the GPU would not build the program "${entry}" (${msg})`);
  }
  m.set(k, p);
  return p;
}

/**
 * Buffers kept between jobs of the same size (a worker draws block after block of the same
 * size): get(name, bytes, usage) gives a buffer at least that big, made again only when it grows.
 */
const allCaches = new Set();
/** Give back the GPU memory every BufferCache holds (between jobs: they make buffers again as needed). */
export function freeGPUCaches() { for (const c of allCaches) { c.clear(); if (c.d.isLost) allCaches.delete(c); } }

export class BufferCache {
  constructor(device) { this.d = device; this.m = new Map(); allCaches.add(this); }
  get(name, bytes, usage) {
    bytes = Math.max(16, Math.ceil(bytes / 16) * 16);
    let b = this.m.get(name);
    if (b && b.size >= bytes && b.usage === usage) return b;
    b?.destroy();
    b = this.d.createBuffer({ size: bytes, usage });
    this.m.set(name, b);
    return b;
  }
  clear() { for (const b of this.m.values()) b.destroy(); this.m.clear(); }
}

/** Read a GPU buffer back (copy into a mappable one first). */
export async function readBack(device, src, bytes, cache, name = 'read') {
  const rb = cache.get(name, bytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(src, 0, rb, 0, Math.ceil(bytes / 4) * 4);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ, 0, Math.ceil(bytes / 4) * 4);
  losses = 0; // the GPU works: a later loss starts the count again
  const out = rb.getMappedRange(0, Math.ceil(bytes / 4) * 4).slice(0);
  rb.unmap();
  return out;
}

/** Run fn with the GPU's validation and out-of-memory errors turned into a thrown error. */
export async function guarded(device, fn) {
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  let res, err = null;
  try { res = await fn(); } catch (e) { err = e; }
  const v = await device.popErrorScope().catch(() => null), m = await device.popErrorScope().catch(() => null);
  // (a failed read-back says little: what the GPU said first is the cause)
  if (err && (v || m)) err.message += ` — ${(v || m).message.split('\n')[0]}`;
  if (err) throw err;
  if (v || m) throw new Error((v || m).message.split('\n')[0] || 'GPU error');
  return res;
}
