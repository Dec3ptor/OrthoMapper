import {liveEnvironment} from './liveEnvironment.js';
import {regionPanel} from './regionPanel.js';
// The 3D view: the 3D model (model3d.js: the height-map mesh with the map as its texture, or the
// full 3D mesh textured from the photos) or the point cloud, drawn with WebGPU. One finger or the left mouse button turns it, two fingers or the right button
// (or shift) move it, pinching or the wheel zooms, and a double tap centres on that spot. It draws
// only when the view changes, to spare the battery. If the browser loses the GPU while showing the
// picture (some set-ups can draw with WebGPU but not show it on the page), the view starts again
// drawing off-screen and copying each picture to an ordinary canvas: slower, but it works. A
// software GPU (Chrome with graphics acceleration off, or a headless browser) starts that way.
import { hasWebGPU } from './gpu.js';
import { model3D, modelPoints, modelSurface, resolveMethod, splatModel, splatMade, splatTraining, fullMade, splatKey, splatKeyName, SPLATS, DETAIL, superPlan, superDetailOf, showMost, readTiledArea } from './model3d.js';
import { joinParts } from './areas.js';
import { SF, SH1, HF, splatData, depthOrder, tidySplats } from './splat.js';
import { MOVES, cameraPath, recordedPath, videoSize, pickEncoder, encodeMP4, recordFrames, viewEye, viewFrom, shotPath, evenTimes, pathFromMove, fovOfMM, mmOfFov } from './video.js';
import { heightFn, quantile } from './surface.js';
import { projectDSM } from './meshdsm.js';
import { objectPanel } from './objectPanel.js';
import { measurePanel } from './measurePanel.js';
import { sitePanel } from './sitePanel.js';
import { cameraProjection } from './splatMeasure.js';
import { RAMPS } from './measure.js';

const FOV = (45 * Math.PI) / 180, SAMPLES = 4;
const SUN = (() => { const v = [-0.5, 0.5, 0.707], l = Math.hypot(...v); return v.map((x) => x / l); })(); // from the north-west, 45° up
const TIDY = 'om.splatTidy'; // the Edges setting (applyTidy)

const rampWGSL = () => {
  const c = RAMPS.height.map((s) => [1, 3, 5].map((k) => (parseInt(s.slice(k, k + 2), 16) / 255).toFixed(4)));
  return `fn ramp(t: f32) -> vec3f {
  var R = array<vec3f, ${c.length}>(${c.map((v) => `vec3f(${v.join(', ')})`).join(', ')});
  let x = clamp(t, 0.0, 1.0) * f32(${c.length - 1});
  let k = min(u32(x), ${c.length - 2}u);
  return mix(R[k], R[k + 1u], x - f32(k));
}`;
};

const SHADER = () => `
struct U {
  vp: mat4x4f,
  eye: vec4f,   // xyz: camera, w: height exaggeration
  light: vec4f, // xyz: towards the sun, w: how much shading
  tex: vec4f,   // (unused)
  hz: vec4f,    // base height (exaggeration), colour ramp low, 1 / ramp span, colour (0 photo, 1 plain, 2 height)
  pt: vec4f,    // point size (metres × focal pixels), smallest point (px), viewport w, h
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tx: texture_2d<f32>;
@group(0) @binding(2) var sm: sampler;
${rampWGSL()}

fn lift(p: vec3f) -> vec3f { return vec3f(p.xy, u.hz.x + (p.z - u.hz.x) * u.eye.w); }

struct VO { @builtin(position) p: vec4f, @location(0) w: vec3f, @location(1) z: f32, @location(2) t: vec2f };
@vertex fn vsMesh(@location(0) pos: vec3f, @location(1) uv: vec2f) -> VO {
  var o: VO;
  o.w = lift(pos);
  o.p = u.vp * vec4f(o.w, 1.0);
  o.z = pos.z;
  o.t = uv;
  return o;
}
@fragment fn fsMesh(i: VO) -> @location(0) vec4f {
  var n = normalize(cross(dpdx(i.w), dpdy(i.w)));
  if (n.z < 0.0) { n = -n; }
  let photo = textureSample(tx, sm, i.t).rgb;
  var c = photo;
  if (u.hz.w > 1.5) { c = ramp((i.z - u.hz.y) * u.hz.z); } else if (u.hz.w > 0.5) { c = vec3f(0.80, 0.79, 0.75); }
  let lam = max(dot(n, u.light.xyz), 0.0);
  let shade = mix(1.0, 0.30 + 0.85 * lam, u.light.w);
  return vec4f(c * shade, 1.0);
}

// points: six corners each (two triangles), read from storage (plain draws are faster than
// instanced ones on software GPUs, and the same on real ones)
@group(1) @binding(0) var<storage, read> ppos: array<f32>;
@group(1) @binding(1) var<storage, read> pcol: array<u32>;
struct PO { @builtin(position) p: vec4f, @location(0) c: vec3f, @location(1) q: vec2f };
@vertex fn vsPoint(@builtin(vertex_index) vi: u32) -> PO {
  var corner = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let i = vi / 6u;
  let q = corner[vi % 6u];
  let pos = vec3f(ppos[3u * i], ppos[3u * i + 1u], ppos[3u * i + 2u]);
  let col = unpack4x8unorm(pcol[i]);
  var c = u.vp * vec4f(lift(pos), 1.0);
  let px = max(u.pt.y, u.pt.x / max(c.w, 1e-3));
  c = vec4f(c.xy + q * px / u.pt.zw * c.w, c.zw);
  var o: PO;
  o.p = c; o.q = q;
  o.c = col.rgb;
  if (u.hz.w > 1.5) { o.c = ramp((pos.z - u.hz.y) * u.hz.z); } else if (u.hz.w > 0.5) { o.c = vec3f(0.80, 0.79, 0.75); }
  return o;
}
@fragment fn fsPoint(i: PO) -> @location(0) vec4f {
  if (dot(i.q, i.q) > 1.0) { discard; }
  return vec4f(i.c, 1.0);
}
`;

// Gaussian splats (splat.js): each a quad over its 2D Gaussian (along the axes of its covariance as
// seen from here, the same projection and blur as in training, faded from further than the photos
// saw it; the 3D filter is baked into the splats), furthest first, blended over what is behind.
// The quad reaches only as far as the splat still shows (its opacity × the Gaussian ≥ 1/255: 3σ
// for an opaque one, less for a faint one), so faint splats cost fewer pixels; 4 corners each.
const SPLAT_SHADER = /* wgsl */ `
struct U { vp: mat4x4f, view: mat4x4f, px: vec4f, env: vec4f, scene: vec4f }; // px: focal (px), viewport w, h, 1 with the angle term
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> sp: array<vec4f>; // centre + opacity, Σ (xx xy xz yy), (yz zz ν), colour
@group(0) @binding(2) var<storage, read> ord: array<u32>;
@group(0) @binding(3) var<storage, read> sh: array<vec4f>; // the angle term (splat.js): 3 (r, g, b, 0) a splat
struct SO { @builtin(position) p: vec4f, @location(0) c: vec4f, @location(1) q: vec2f };
@vertex fn vsSplat(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SO {
  var corner = array<vec2f, 4>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0));
  let i = ord[ii];
  let q = corner[vi];
  var o: SO;
  o.p = vec4f(0.0, 0.0, 2.0, 1.0); o.c = vec4f(0.0); o.q = q;
  let a = sp[4u * i]; let s0 = sp[4u * i + 1u]; let s1 = sp[4u * i + 2u]; let col = sp[4u * i + 3u];
  if (a.w * 255.0 <= 1.0) { return o; }
  var pos = a.xyz;
  if(u.env.z>0.){
    let leaf=smoothstep(.025,.14,col.g-max(col.r,col.b));
    let height=clamp((a.z-u.env.w)/u.scene.x,0.,.35);
    pos.x+=leaf*height*height*u.scene.x*.024*sin(u.env.y*2.3+a.x*1.2+a.y*.8);
  }
  let t = (u.view * vec4f(pos, 1.0)).xyz;
  let d = -t.z;
  if (d < 0.05) { return o; }
  let clip = u.vp * vec4f(pos, 1.0);
  let f = u.px.x;
  let J0 = vec3f(f / d, 0.0, f * t.x / (d * d));
  let J1 = vec3f(0.0, f / d, f * t.y / (d * d));
  let W0 = vec3f(u.view[0].x, u.view[1].x, u.view[2].x);
  let W1 = vec3f(u.view[0].y, u.view[1].y, u.view[2].y);
  let W2 = vec3f(u.view[0].z, u.view[1].z, u.view[2].z);
  let T0 = J0.x * W0 + J0.y * W1 + J0.z * W2;
  let T1 = J1.x * W0 + J1.y * W1 + J1.z * W2;
  let S0 = vec3f(s0.x, s0.y, s0.z); let S1 = vec3f(s0.y, s0.w, s1.x); let S2 = vec3f(s0.z, s1.x, s1.y);
  let ST0 = vec3f(dot(S0, T0), dot(S1, T0), dot(S2, T0));
  let ST1 = vec3f(dot(S0, T1), dot(S1, T1), dot(S2, T1));
  let A0 = dot(T0, ST0); let B = dot(T0, ST1); let C0 = dot(T1, ST1);
  // (the 2D blur, as in training: + 0.3 px². From over twice as far as the photos saw it, m times (s1.z:
  // ν, the photos' pixels a metre there), the opacity × √(det with the blur (2 / m)² as big / det), as
  // Mip-Splatting's 2D filter: splats finer than a pixel do not add up too bright from far off. From
  // nearer, as trained: the photos see a splat from up to twice as far as the nearest does)
  let A = A0 + 0.3; let C = C0 + 0.3;
  var op = a.w;
  let m = s1.z * d / f;
  if (m > 2.0) { let e = 1.2 / (m * m); op *= sqrt(max(0.0, (A0 + e) * (C0 + e) - B * B) / max(1e-12, A * C - B * B)); }
  // (how many σ it shows to: never past 3, as in training; not at all when fainter than 1/255)
  if (op * 255.0 <= 1.0) { return o; }
  let k = min(3.0, sqrt(2.0 * log(op * 255.0)));
  let mid = 0.5 * (A + C); let disc = sqrt(max(0.0, mid * mid - (A * C - B * B)));
  let l1 = mid + disc; let l2 = max(0.1, mid - disc);
  // too big to be useful here (close up): left out
  if (l1 > 4.0e5) { return o; }
  var v1 = vec2f(B, l1 - A);
  if (dot(v1, v1) < 1e-12) { v1 = vec2f(1.0, 0.0); }
  v1 = normalize(v1);
  let v2 = vec2f(-v1.y, v1.x);
  let off = q.x * k * sqrt(l1) * v1 + q.y * k * sqrt(l2) * v2;
  o.q = q * (k / 3.0);
  let ndc = clip.xy / clip.w;
  let reach = k * sqrt(l1) / (0.5 * min(u.px.y, u.px.z));
  if (abs(ndc.x) > 1.0 + reach || abs(ndc.y) > 1.0 + reach) { return o; }
  o.p = vec4f(clip.xy + off / (0.5 * u.px.yz) * clip.w, clip.zw);
  // (its colour as seen from here: with the angle term, along the direction from the eye)
  var rgb = col.rgb;
  if (u.px.w > 0.5) {
    let R = mat3x3f(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
    let dd = normalize(a.xyz + transpose(R) * u.view[3].xyz);
    let y = ${SH1} * vec3f(-dd.y, dd.z, -dd.x);
    rgb += sh[3u * i].xyz * y.x + sh[3u * i + 1u].xyz * y.y + sh[3u * i + 2u].xyz * y.z;
  }
  if(u.env.x>0.){
    let warmth=1.-smoothstep(.0,.28,abs(u.scene.y));
    rgb*=u.env.x*mix(vec3f(1.),vec3f(1.2,.88,.68),warmth);
    rgb=mix(rgb,vec3f(.72,.81,.88)*u.env.x,.35*smoothstep(1.6,4.,d/u.scene.x));
  }
  o.c = vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)), op);
  return o;
}
@fragment fn fsSplat(i: SO) -> @location(0) vec4f {
  let al = min(0.99, i.c.a * exp(-4.5 * dot(i.q, i.q)));
  if (al < 0.00392) { discard; }
  return vec4f(i.c.rgb * al, al);
}
`;

// ---------------- matrices (column-major, as WGSL wants) ----------------
function perspective(fov, aspect, near, far) {
  const f = 1 / Math.tan(fov / 2), m = new Float32Array(16);
  m[0] = f / aspect; m[5] = f; m[10] = far / (near - far); m[11] = -1; m[14] = (near * far) / (near - far);
  return m;
}
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
function lookAt(eye, target, up) {
  const z = norm(sub(eye, target)), x = norm(cross(up, z)), y = cross(z, x);
  return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
}
function mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; }
  return o;
}

/**
 * The 3D view's window. els: the page's elements (see index.html, #view3d). getProject() → the
 * project; detail: { get(), set(v) } the shared mesh detail setting; onDownload(): the 3D model
 * download (the panel's format and detail).
 */
export function initViewer3d({ els, getProject, detail, method, splatQuality = { get: () => 'adaptive', set() {} }, splatShorten = { get: () => false, set() {} }, onDownload, onSave, report, fmt }) {
  const $ = (id) => els.root.querySelector('#' + id);
  const canvas = $('v3Canvas'), status = $('v3Status'), msg = $('v3Msg');
  // the copy-mode canvas, under the WebGPU one (which still takes the touches)
  const flat = document.createElement('canvas');
  flat.className = 'v3-flat'; flat.hidden = true;
  canvas.before(flat);
  let dev = null, ctx = null, format = null, pipes = null, ubuf = null, sbuf = null, sampler = null;
  let msaa = null, depth = null, size = [0, 0];
  let copyMode = false, out = null, rb = null, bpr = 0, copying = false, again = false, drawn = 0;
  let G = null; // what is on the GPU: { mesh: { vb, ib, count }, tex, bind, points: { pb, cb, n } }
  let model = null; // { kind, mesh, tex, cloud, points, hf, zBase, zLo, zHi, span, origin }
  const view = { target: [0, 0, 0], dist: 100, yaw: 0, pitch: 0.9, fov: FOV, exag: 1, show: 'mesh', colour: 'photo' }; // (fov: the lens, zoomed by a camera path)
  let open = false, pending = false, loading = 0;
  let restore = null; // a saved view to take up when the model is in (see state())
  // Photoreal's edges: 0 every splat, 1 tidy, 2 tidy more (splat.js tidySplats), kept between visits
  let tidy = 1;
  try { const t = localStorage.getItem(TIDY); if (t !== null && ['0', '1', '2'].includes(t)) tidy = +t; } catch { /* ignore */ }
  let videoBusy = false; // a video being made: the view draws nothing else meanwhile

  const setStatus = (t) => { status.textContent = t; };
  const showMsg = (t) => { msg.hidden = !t; msg.textContent = t || ''; };

  async function setupGPU() {
    if (dev) return true;
    if (!hasWebGPU()) { showMsg('The 3D view needs WebGPU, which this browser does not have (it is in Chrome and Edge, and Safari 26 on iPhone, iPad and Mac). You can still download the 3D model and open it in another app.'); return false; }
    try {
      let adapter = null;
      // (after a lost device the browser can take a moment to offer the GPU again)
      for (let k = 0; k < 4 && !adapter; k++) {
        if (k) await new Promise((res) => setTimeout(res, 500 * k));
        adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      }
      if (!adapter) throw new Error('the browser offers no GPU');
      const i = adapter.info || {};
      if (i.isFallbackAdapter || /swiftshader|llvmpipe|lavapipe|software|basic render/i.test([i.vendor, i.architecture, i.device, i.description].join(' '))) copyMode = true;
      const A = adapter.limits;
      dev = await adapter.requestDevice({ requiredLimits: { maxBufferSize: Math.min(A.maxBufferSize, 1 << 30), maxStorageBufferBindingSize: Math.min(A.maxStorageBufferBindingSize, 1 << 30) } });
    } catch (e) { dev = null; showMsg(`The 3D view could not use the graphics processor (${e.message || e}). You can still download the 3D model and open it in another app.`); return false; }
    const me = dev;
    dev.lost.then((info) => {
      if (dev !== me) return;
      console.warn('3D view: the GPU device was lost:', info?.reason, info?.message);
      G?.splats?.sorter?.terminate();
      dev = null; G = null; pipes = null; msaa = depth = out = rb = null; size = [0, 0]; copying = false;
      if (!open) return;
      if (!copyMode) { copyMode = true; setStatus('Starting the 3D view again…'); setupGPU().then((ok) => ok && load()); }
      else showMsg('The graphics processor stopped. Close the 3D view and open it again.');
    });
    if (copyMode) {
      format = 'rgba8unorm';
      flat.hidden = false; canvas.style.opacity = '0';
    } else {
      ctx = canvas.getContext('webgpu');
      format = navigator.gpu.getPreferredCanvasFormat();
      ctx.configure({ device: dev, format, alphaMode: 'opaque' });
    }
    const module = dev.createShaderModule({ code: SHADER() });
    module.getCompilationInfo?.().then((info) => { for (const m of info.messages) if (m.type === 'error') console.error(`WGSL 3D:${m.lineNum}:${m.linePos} ${m.message}`); });
    const layout = dev.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ] });
    const pLayout = dev.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
    ] });
    const pl = dev.createPipelineLayout({ bindGroupLayouts: [layout] });
    const common = { depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' }, multisample: { count: SAMPLES } };
    pipes = {
      layout, pLayout,
      mesh: dev.createRenderPipeline({
        ...common, layout: pl,
        vertex: { module, entryPoint: 'vsMesh', buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }, { arrayStride: 8, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x2' }] }] },
        fragment: { module, entryPoint: 'fsMesh', targets: [{ format }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      }),
      points: dev.createRenderPipeline({
        ...common, layout: dev.createPipelineLayout({ bindGroupLayouts: [layout, pLayout] }),
        vertex: { module, entryPoint: 'vsPoint' },
        fragment: { module, entryPoint: 'fsPoint', targets: [{ format }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      }),
    };
    const smod = dev.createShaderModule({ code: SPLAT_SHADER });
    smod.getCompilationInfo?.().then((info) => { for (const m of info.messages) if (m.type === 'error') console.error(`WGSL splats:${m.lineNum}:${m.linePos} ${m.message}`); });
    pipes.sLayout = dev.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
    ] });
    const over = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' };
    pipes.splats = dev.createRenderPipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [pipes.sLayout] }),
      vertex: { module: smod, entryPoint: 'vsSplat' },
      fragment: { module: smod, entryPoint: 'fsSplat', targets: [{ format, blend: { color: over, alpha: over } }] },
      // (drawn on its own, one sample a pixel: soft splats gain nothing from multisampling, which
      // would blend each of their many layers four times over)
      primitive: { topology: 'triangle-strip', cullMode: 'none' },
    });
    sbuf = dev.createBuffer({ size: 176, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    ubuf = dev.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    sampler = dev.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', maxAnisotropy: 8 });
    return true;
  }

  // (the arrays here are all whole 4-byte words, as writeBuffer wants)
  const buffer = (data, usage) => {
    const b = dev.createBuffer({ size: Math.max(16, data.byteLength), usage: usage | GPUBufferUsage.COPY_DST });
    if (data.byteLength) dev.queue.writeBuffer(b, 0, data);
    return b;
  };

  /** The texture with its smaller copies (made by the browser's own image scaling). */
  function uploadTexture(src) {
    const max = dev.limits.maxTextureDimension2D;
    let w = src.width, h = src.height;
    if (w > max || h > max) { const s = max / Math.max(w, h); w = Math.max(1, Math.floor(w * s)); h = Math.max(1, Math.floor(h * s)); }
    const levels = Math.floor(Math.log2(Math.max(w, h))) + 1;
    const t = dev.createTexture({ size: [w, h], format: 'rgba8unorm', mipLevelCount: levels, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    let cur = src;
    for (let l = 0; l < levels; l++) {
      const lw = Math.max(1, w >> l), lh = Math.max(1, h >> l);
      if (cur.width !== lw || cur.height !== lh) {
        const c = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(lw, lh) : Object.assign(document.createElement('canvas'), { width: lw, height: lh });
        const g = c.getContext('2d');
        g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
        g.drawImage(cur, 0, 0, lw, lh);
        if (cur !== src) cur.width = cur.height = 0;
        cur = c;
      }
      dev.queue.copyExternalImageToTexture({ source: cur }, { texture: t, mipLevel: l }, [lw, lh]);
    }
    if (cur !== src) cur.width = cur.height = 0;
    return t;
  }

  /** A plain light grey picture, for a model without a texture. */
  function plainTex() { const c = document.createElement('canvas'); c.width = c.height = 4; const g = c.getContext('2d'); g.fillStyle = '#c8c8c4'; g.fillRect(0, 0, 4, 4); return c; }

  function freeGPU() {
    if (!G) return;
    G.mesh?.vb.destroy(); G.mesh?.ub.destroy(); G.mesh?.ib.destroy(); G.tex?.destroy(); G.points?.pb.destroy(); G.points?.cb.destroy(); dropSplats(G.splats);
    clearLive(G);
    G = null;
  }

  /** Make (or take from the project) the model, and put it on the GPU. */
  async function load() {
    const project = getProject(), r = project.recon, my = ++loading;
    const mf = project.splatFile?.placed?.mesh ? project.splatFile : null; // (a 3D model file: shown as it is)
    if (project.scan || (project.splatFile?.placed && !mf)) { loadScan(project.scan || project.splatFile.scan); return; }
    const tick = (what) => (p) => { if (my === loading) setStatus(`${what}… ${Math.round(p * 100)}%`); };
    try {
      // (full 3D takes minutes the first time: made only when asked, the quick height map meanwhile)
      const slow = !mf && resolveMethod(project, method.get()) === 'full' && !fullMade(project, detail.get());
      quickInstead = slow && !fullWanted;
      if (slow && fullWanted) { making = { what: 'full', key: 'full', label: 'full 3D model', text: 'Starting', f: 0, t0: performance.now() }; progressHidden = false; }
      updateCard();
      setStatus('Making the 3D model…');
      const M = mf ? { kind: 'file', mesh: mf.placed.mesh, tex: { canvas: mf.placed.tex || plainTex() }, cloud: null } : await model3D(project, { detail: detail.get(), method: quickInstead ? 'height' : method.get() }, (what, p) => {
        if (making?.what === 'full') { making.text = what; making.f = p; updateCard(); } else tick(what)(p);
      });
      if (making?.what === 'full') making = null;
      if (my !== loading || !open) return;
      const { mesh, tex } = M;
      if (G && model?.mesh === mesh && model?.tex?.canvas === tex.canvas) { if (view.show === 'splats' && !G.splats) loadSplats(); describe(); draw(); return; }
      freeGPU();
      // heights: the ground (2%) for exaggeration, and the colour ramp's span
      const zs = new Float32Array(Math.min(mesh.nv, 20000));
      for (let i = 0; i < zs.length; i++) zs[i] = mesh.pos[3 * Math.floor((i * mesh.nv) / zs.length) + 2];
      const zLo = quantile(zs, 0.02), zHi = Math.max(zLo + 0.5, quantile(zs, 0.98));
      const [bx0, by0, bx1, by1] = mesh.bounds, span = Math.max(bx1 - bx0, by1 - by0);
      const S = mf ? mf.placed.surface : projectDSM(project) || modelSurface(r), hf = heightFn(S);
      const first = !model; // (a new map clears the model: switching method or detail keeps the view)
      // the view is relative to the model's origin: keep it on the same spot
      if (model && (model.origin[0] !== mesh.origin[0] || model.origin[1] !== mesh.origin[1])) {
        view.target[0] += model.origin[0] - mesh.origin[0]; view.target[1] += model.origin[1] - mesh.origin[1];
      }
      model = { kind: M.kind, mesh, tex, cloud: M.cloud, points: model?.mesh === mesh ? model.points : null, hf, zBase: zLo, zLo, zHi, span, origin: mesh.origin, cell: S.cell || mesh.step, fromModel: M.kind !== 'full' && !!S.fromModel };
      G = {
        mesh: { vb: buffer(mesh.pos, GPUBufferUsage.VERTEX), ub: buffer(mesh.uv, GPUBufferUsage.VERTEX), ib: buffer(mesh.idx, GPUBufferUsage.INDEX), count: mesh.idx.length },
        tex: uploadTexture(tex.canvas),
      };
      G.bind = dev.createBindGroup({ layout: pipes.layout, entries: [{ binding: 0, resource: { buffer: ubuf } }, { binding: 1, resource: G.tex.createView() }, { binding: 2, resource: sampler }] });
      if (view.show === 'points') loadPoints();
      if (view.show === 'splats') loadSplats();
      if (first && restore?.target) {
        // the view saved with the project: its centre was kept in the map's frame
        view.target = [restore.target[0] - mesh.origin[0], restore.target[1] - mesh.origin[1], restore.target[2]];
        view.dist = restore.dist; view.yaw = restore.yaw; view.pitch = restore.pitch; view.fov = restore.fov > 0.05 && restore.fov < 2.5 ? restore.fov : FOV;
        clampView();
      } else if (first) reset();
      restore = null;
      updateCard();
      describe();
      draw();
    } catch (e) {
      // (making full 3D stopped: cancelled, or failed; the quick surface again)
      if (making?.what === 'full') { making = null; fullWanted = false; if (my === loading && open) { if (!e?.cancelled) report(e); load(); } return; }
      if (my === loading) { setStatus(''); if (!e?.cancelled) report(e); }
    }
  }

  /**
   * A phone scan (scanio.js): no mesh, its LiDAR points (shown while the splats train) and its
   * splats; the view starts where the phone first looked from.
   */
  function loadScan(sc) {
    if (model?.scan === sc && G) { if (view.show === 'splats') loadSplats(); updateCard(); describe(); draw(); return; }
    freeGPU();
    const cl = sc.cloud, step = Math.max(1, Math.floor(cl.n / 20000)), xs = [], ys = [], zs = [];
    for (let i = 0; i < cl.n; i += step) { xs.push(cl.xyz[3 * i]); ys.push(cl.xyz[3 * i + 1]); zs.push(cl.xyz[3 * i + 2]); }
    const q = (a, t) => quantile(Float32Array.from(a), t);
    const x0 = q(xs, 0.02), x1 = q(xs, 0.98), y0 = q(ys, 0.02), y1 = q(ys, 0.98), zLo = q(zs, 0.02), zHi = Math.max(zLo + 0.1, q(zs, 0.98));
    const origin = [(x0 + x1) / 2, (y0 + y1) / 2], span = Math.max(x1 - x0, y1 - y0, zHi - zLo, 0.5);
    model = { kind: 'scan', scan: sc, mesh: null, tex: null, cloud: cl, points: null, hf: () => zLo, zBase: zLo, zLo, zHi, span, origin, cell: cl.spacing || 0.01 };
    // (the points' bind group wants a texture: a pixel)
    const tex = dev.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    G = { tex, bind: dev.createBindGroup({ layout: pipes.layout, entries: [{ binding: 0, resource: { buffer: ubuf } }, { binding: 1, resource: tex.createView() }, { binding: 2, resource: sampler }] }) };
    loadPoints();
    if (view.show === 'splats') loadSplats();
    if (restore?.target) {
      view.target = [restore.target[0] - origin[0], restore.target[1] - origin[1], restore.target[2]];
      view.dist = restore.dist; view.yaw = restore.yaw; view.pitch = restore.pitch; view.fov = restore.fov > 0.05 && restore.fov < 2.5 ? restore.fov : FOV;
      clampView();
    } else reset();
    restore = null;
    updateCard();
    describe();
    draw();
  }

  function loadPoints() {
    if (!model || G?.points) return;
    const project = getProject();
    model.points ||= modelPoints(project, model.origin, project.mobile || project.lowMem ? 2e6 : 6e6, model.cloud);
    const P = model.points;
    const pb = buffer(P.pos, GPUBufferUsage.STORAGE), cb = buffer(P.col, GPUBufferUsage.STORAGE);
    G.points = { pb, cb, n: P.n, bind: dev.createBindGroup({ layout: pipes.pLayout, entries: [{ binding: 0, resource: { buffer: pb } }, { binding: 1, resource: { buffer: cb } }] }) };
  }

  // ---------------- photoreal splats: shown when made, made only when asked ----------------
  let splatting = null; // { key, p }: the splats on their way to the GPU (made, or training)
  let making = null; // { what: 'splats' | 'full', key, label, text, f }: being made now (the card shows how far)
  let fullWanted = false; // full 3D asked for (Make full 3D)
  let quickInstead = false; // full 3D chosen but not made: the height map shown meanwhile
  let fullDismissed = false, splatDismissed = false; // their offers closed
  function splatBind(sb, ob, hb) {
    return dev.createBindGroup({ layout: pipes.sLayout, entries: [{ binding: 0, resource: { buffer: sbuf } }, { binding: 1, resource: { buffer: sb } }, { binding: 2, resource: { buffer: ob } }, { binding: 3, resource: { buffer: hb } }] });
  }

  // Separate from the finished model so cancelling restores it instantly.
  function clearLive(g) {
    if (!g?.live) return;
    dropSplats(g.live);
    g.live = null;
  }
  function showLive(g, origin, frame) {
    const { D, step, total } = frame, n = D.length / SF;
    if (!n || !open || videoBusy || view.show !== 'splats' || document.hidden) return;
    for (let i = 0; i < D.length; i += SF) {
      D[i] -= origin[0]; D[i + 1] -= origin[1];
    }
    if (!g.live || g.live.ord.length < n) {
      clearLive(g);
      const ord = new Uint32Array(n);
      const sb = buffer(D, GPUBufferUsage.STORAGE), ob = buffer(ord, GPUBufferUsage.STORAGE);
      const hb = buffer(new Float32Array(4), GPUBufferUsage.STORAGE);
      g.live = { sb, ob, hb, ord, scratch: {}, bind: splatBind(sb, ob, hb) };
    } else dev.queue.writeBuffer(g.live.sb, 0, D);
    // Force a fresh sort even when the camera hasn't moved.
    Object.assign(g.live, { D, n, total, step, key: '' });
    draw();
  }
  const wantKey = () => splatKey(splatQuality.get(), splatShorten.get() ? 1 : 0);
  const base = () => (model?.kind === 'scan' ? 'points' : 'mesh');

  /**
   * The splats chosen (quality, needles shortened or not) onto the GPU: at once where they are made;
   * with make, trained first (minutes: the card shows how far); else not at all (the card offers to
   * make them). The previous result stays cached until the new one succeeds.
   */
  function uploadSplats(sp,origin,key){
    // Optional interpolated samples live only in viewer buffers. The
    // trained array, PLY export and planning geometry keep their own count.
    const fill = sp.surface?.fill;
    const n = sp.n + (fill ? fill.length / SF : 0);
    const D = splatData(sp.S, sp.n, origin, n), ord = new Uint32Array(Math.max(4, n)), scratch = {}, v = viewKey();
    if (n > sp.n) D.set(splatData(fill, n - sp.n, origin), sp.n * SF);
    // (the first order made here, so the first picture is right; the worker's after)
    depthOrder(D, n, v.e, v.fwd, ord, SF, scratch);
    const sb = buffer(D, GPUBufferUsage.STORAGE), ob = buffer(ord, GPUBufferUsage.STORAGE);
    // (the angle term, where the splats have one: else a stand-in, unread)
    let angles = sp.H ? sp.H.subarray(0, HF * sp.n) : new Float32Array(4);
    if (sp.H && n > sp.n) { angles = new Float32Array(HF * n); angles.set(sp.H); }
    const hb = buffer(angles, GPUBufferUsage.STORAGE);
    if (G.splats) dropSplats(G.splats);
    G.splats = { skey: key, sb, ob, hb, sh: !!sp.H, n, trained: sp.n, surface: sp.surface, D, ord, scratch, key: v.key, loss: sp.loss, sorter: null, busy: false, next: null, spare: null, bind: splatBind(sb, ob, hb) };
    G.splats.S = sp.S; G.splats.masks = {};
    G.splats.alpha = new Float32Array(n);
    $('surfaceMode').value = 'accurate';
    for (let i = 0; i < n; i++) G.splats.alpha[i] = D[i * SF + 3];
    applyTidy(G.splats);
    startSorter(G.splats);
    updateCard(); describe(); draw();
  }
  function loadSplats({ make = false, rebuild = false } = {}) {
    if (!model || !G) return;
    const project = getProject(), quality = splatQuality.get(), short = splatShorten.get(), key = wantKey();
    if ((!rebuild && G.splats?.skey === key) || (splatting?.key === key && splatting.g === G)) { updateCard(); return; }
    const run = splatTraining(project), made = !rebuild && splatMade(project, quality, short);
    const running = run && run.quality === quality && run.short === (short ? 1 : 0);
    if (!make && !made && !running) { updateCard(); describe(); return; }
    const g = G, origin = model.origin, job = { key, g };
    if (!made || running) {
      progressHidden = false;
      const other = run && !running ? splatKeyName(splatKey(run.quality, run.short)) : null;
      making = { what: 'splats', key, label: splatKeyName(key).toLowerCase(), text: other ? `Waiting for the ${other.toLowerCase()} to finish` : 'Starting', f: 0, t0: performance.now() };
    }
    splatting = job;
    if (!made || running) {
      clearLive(g);
      if (!running) project.liveSplatPreview = liveToggle.checked;
      // Keep the previous trained arrays for cancellation, but release the
      // renderer's duplicate arrays, sorting worker and GPU buffers.
      if (rebuild && g.splats) { dropSplats(g.splats); g.splats = null; }
      draw();
    }
    job.p = splatModel(project, quality, (what, p, preview) => {
      if (splatting !== job || making?.key !== key || !dev || G !== g) return;
      making.text = what.replace(/ \(.*\)$/, '');
      making.f = Math.max(making.f, p);
      if (preview && wantKey() === key) {
        try { showLive(g, origin, preview); }
        catch (err) {
          clearLive(g);
          making.previewError = true;
          console.warn('Could not draw live splats', err);
        }
      }
      updateCard();
    }, rebuild || running)
      .then((sp) => {
        if (splatting !== job) return;
        clearLive(g);
        if (making?.key === key) making = null;
        // (another kind chosen meanwhile, or a new model: these are kept, shown when chosen)
        if (!dev || G !== g || model?.origin !== origin || wantKey() !== key) { updateCard(); describe(); return; }
        nearby.key = ''; nearby.parts.clear();
        uploadSplats(sp,origin,key);
      })
      .catch((e) => {
        if (splatting !== job) return;
        clearLive(g);
        if (making?.key === key) making = null;
        updateCard(); describe(); draw();
        if ((rebuild || running) && G === g && open && view.show === 'splats' && splatMade(project, quality, short)) {
          splatting = null;
          loadSplats();
        }
        if (!e?.cancelled) report(e);
      })
      .finally(() => { if (splatting === job) splatting = null; });
    updateCard(); describe();
  }
  /**
   * The Edges setting on splats Z: the ones tidySplats leaves out drawn with no opacity (the view
   * skips them), the rest as they were.
   */
  function applyTidy(Z) {
    if (!Z?.S) return;
    const mode = Z.surface ? $('surfaceMode').value : 'accurate';
    if (Z.tidied === tidy && Z.mode === mode) return;
    Z.mode = mode;
    const hide = tidy ? (Z.masks[tidy] ||= tidySplats(Z.S, Z.trained, tidy)) : null;
    let k = 0;
    for (let i = 0; i < Z.trained; i++) {
      const o = i * SF, h = hide ? hide[i] : 0;
      Z.D[o+3] = h ? 0 : Z.alpha[i]; k += h;
      const tint=Z.style?.(i);
      if (tint===false) Z.D[o+3]=0;
      if (tint) { Z.D.set(tint,o+12); continue; }
      if (!Z.surface) {
        for(let j=12;j<15;j++) Z.D[o+j]=Z.S[o+j];
        continue;
      }
      if (mode === 'confidence') {
        const f = Z.surface.confidence[i] / 255;
        Z.D[o+12] = 1-f; Z.D[o+13] = 0.17+0.72*f; Z.D[o+14] = 0.08+0.88*f;
      } else {
        for (let j=12; j<=14; j++) Z.D[o+j] = Z.S[o+j];
      }
    }
    for (let i=Z.trained; i<Z.n; i++) Z.D[i*SF+3] = !Z.style && mode === 'completion' ? Z.alpha[i] : 0;
    if (Z.surface) {
      const inferred = Z.n - Z.trained;
      $('surfaceNote').textContent = mode === 'confidence' ? 'Orange = weak or unknown support. Cyan = stronger agreement across views. This is an estimate.'
        : mode === 'completion' ? (inferred ? fmt(inferred) + ' inferred gap fills for viewing only. Excluded from PLY and flight planning.' : 'No small gaps met the fill checks.')
        : 'Trained splats only. Choose Confidence to check coverage.';
      $('surfaceMode').querySelector('[value="completion"]').disabled = !inferred;
    }
    Z.hidden = k; Z.tidied = tidy;
    dev.queue.writeBuffer(Z.sb, 0, Z.D.buffer, Z.D.byteOffset, Z.n * SF * 4);
  }
  setInterval(() => { if (open && making && !$('v3Make').hidden && $('v3Make').dataset.mode === 'progress') updateCard(); }, 1000);
  let progressHidden = false; // (the card's ✕ while something is made: the status line says how far)
  function updateCard() {
    const card = $('v3Make');
    if (!open || !model) { card.hidden = true; return; }
    const project = getProject(), shown = G?.splats, isS = view.show === 'splats', scan = model.kind === 'scan';
    let mode = null;
    if (making && (making.what === 'full' ? !isS : isS)) mode = progressHidden ? null : 'progress';
    else if (isS && shown?.skey !== wantKey() && !splatDismissed) mode = 'splats';
    else if (!isS && quickInstead && !fullDismissed && !scan) mode = 'full';
    card.hidden = !mode;
    describe();
    if (!mode) return;
    for (const [id, on] of [['v3MakeProg', mode === 'progress'], ['v3MakeCancel', mode === 'progress'], ['v3MakeGo', mode !== 'progress'], ['v3MakeAlt', mode !== 'progress']]) $(id).hidden = !on;
    card.dataset.mode = mode;
    $('qualityOffer').hidden = mode !== 'splats' || !!project.splatFile;
    const live = mode === 'progress' && isS && !!G?.live;
    card.classList.toggle('live-preview', live);
    $('v3MakeClose').setAttribute('aria-label', mode === 'progress' ? 'Hide progress' : 'Not now');
    $('v3MakeClose').title = mode === 'progress' ? 'Hide progress' : 'Not now';
    if (mode === 'progress') {
      $('v3MakeTitle').textContent = `Making the ${making.label}`;
      // (how long so far: a slow step still shows it is going)
      const sec = Math.round((performance.now() - (making.t0 || performance.now())) / 1000), took = sec < 60 ? `${sec} s` : `${Math.floor(sec / 60)} min ${sec % 60} s`;
      if (live) $('v3MakeTitle').textContent = G.live.step ? `Training · ${took}` : `Preparing photos · ${took}`;
      $('v3MakeText').textContent = `${making.text}… (${took} so far) Look around meanwhile; it goes on if you close this.`;
      $('v3MakeFill').style.width = `${Math.round(making.f * 100)}%`;
      $('v3MakePct').textContent = `${Math.round(making.f * 100)}%`;
      return;
    }
    if (mode === 'splats') {
      const other = shown ? splatKeyName(shown.skey) : null;
      $('v3MakeTitle').textContent = 'Photoreal';
      const q = splatQuality.get(), plus = q === 'adaptivePlus';
      const text = q === 'superDetail' ? superText(project) : q === 'meshReady' ? 'Surface (for meshes) trains flat, solid splats that lie on the surfaces, for a clean mesh (Options → Save mesh). Light on memory like Adaptive+: photos wait in temporary storage, and big sites can train in quarters.'
        : plus ? 'Adaptive+ checks neighbouring surfaces and keeps training pixels lossless after decoding. Large jobs use temporary storage and may take longer.'
        : 'Make splats from your ' + (scan ? 'scan' : 'photos') + ' using Adaptive.';
      $('v3MakeText').textContent = text + (project.mobile ? ' Keep the app open while it runs.' : '');
      $('v3MakeGo').textContent = 'Make splats';
      $('v3MakeAlt').textContent = other ? `Keep ${other.replace(/ splats/, '').toLowerCase()}` : 'Not now';
      return;
    }
    $('v3MakeTitle').textContent = 'Full 3D model';
    $('v3MakeText').textContent = `Walls and the sides of things, from the photos. Not made yet (${(DETAIL[detail.get()]?.label || detail.get()).toLowerCase()} detail): it takes a few minutes${project.mobile ? ', more on a phone' : ''}. Showing the quick height-map surface until then.`;
    $('v3MakeGo').textContent = 'Make full 3D';
    $('v3MakeAlt').textContent = 'Not now';
  }

  /** Super detail's plan in words: how many areas, how much detail, roughly how long. */
  function superText(project) {
    let P = null;
    try { P = superPlan(project); } catch { /* (not aligned yet) */ }
    const base = 'Super detail splits the site into areas and trains each from the photos cropped to it, so each gets the photos\' detail and its own splats. Finished areas are kept, so if the page closes it carries on from the next one.';
    if (!P) return base;
    const m = P.secs / 60, time = m >= 90 ? `${Math.round(m / 6) / 10} hours` : `${Math.max(1, Math.round(m))} minutes`;
    return `Super detail: ${P.areas.length} area${P.areas.length > 1 ? 's' : ''} (${P.nx} × ${P.ny}), each trained from the photos cropped to it: about ${P.gain.toFixed(1)} times the detail of one generation, ${(P.t * 100).toFixed(1)} cm a pixel${P.capped ? ` (lowered to keep within ${P.maxAreas} areas)` : ''}. Roughly ${time}${P.small ? ' on this phone' : ''}. Finished areas are kept, so if the page closes it carries on from the next one.`;
  }

  /** The status line: what is shown, in a few words (and what is being made, when the card is not up). */
  function describe() {
    if (!model) return;
    const m = model.mesh, P = model.points, Z = view.show === 'splats' ? G?.splats : null;
    liveToggle.disabled = making?.what === 'splats';
    $('v3SavePly').hidden = !Z || !!making;
    const mb = $('v3SaveMesh'); if (mb) mb.hidden = !Z || !!making;
    const q = splatQuality.get();
    for (const id of ['makeQuality','trainingQuality']) {
      const select = $(id);
      select.disabled = !!making || !!splatTraining(getProject());
      if (select.value !== q) select.value = q;
    }
    $('v3Rebuild').hidden = !Z || Z.skey !== wantKey() || !['adaptive','adaptivePlus','meshReady','superDetail'].includes(q) || !!getProject().splatFile || !!making;
    $('surfaceViews').hidden = !Z?.surface;
    const sdo = $('superDetailOption');
    if (sdo) { sdo.hidden = q !== 'superDetail'; const sel = $('superDetail'); sel.disabled = !!making || !!splatTraining(getProject()); sel.value = superDetailOf(getProject()); }
    let what;
    if (Z && model.scan?.file) what = `${model.scan.name}: ${fmt(Z.n)} splats`;
    else if (Z) what = Z.mode === 'confidence' ? 'Confidence · orange low / cyan high'
      : Z.mode === 'completion' ? `Visual completion · ${fmt(Z.n-Z.trained)} inferred`
      : `${splatKeyName(Z.skey)}: ${fmt(Z.trained)}${tiledShown() ? ` shown of ${fmt(tiledShown().res.tiles.total)}${Z.nearby ? ` (full detail in the ${Z.nearby} area${Z.nearby > 1 ? 's' : ''} nearest the centre)` : ''}` : ''}`;
    else if (view.show === 'points' || !m) what = P ? `${fmt(P.n)} ${model.scan?.file ? 'splat middles' : model.kind === 'scan' ? 'LiDAR points' : P.full ? '3D points' : P.dense ? 'dense points' : 'tie points'}` : '';
    else if (model.kind === 'file') what = `${getProject().splatFile?.name || '3D model'}: ${fmt(m.nt)} triangles`;
    else what = model.kind === 'full' ? `Full 3D: ${fmt(m.nt)} triangles` : `Height map${quickInstead ? ' (quick)' : model.fromModel ? ' from the full 3D model' : ''}: ${fmt(m.nt)} triangles, ${fmt(m.step * 100)} cm grid`;
    if (view.show === 'splats' && G?.live) {
      what = !G.live.step ? `Initial splats · ${fmt(G.live.total)}` : `Live preview · step ${fmt(G.live.step)} · ${fmt(G.live.total)} splats`;
    } else if (view.show === 'splats' && making?.what === 'splats') {
      what = making.previewError ? 'Preview unavailable · training continues'
        : getProject().liveSplatPreview ? 'Starting new splats…' : 'Training splats · preview off';
    } else if (Z?.hidden) what += ` · ${fmt(Z.hidden)} tidied away`;
    if (making && $('v3Make').hidden && view.show === 'splats' && G?.live) what += ` · ${Math.round(making.f * 100)}%`;
    else if (making && $('v3Make').hidden) what += ` · making the ${making.label}: ${Math.round(making.f * 100)}%`;
    setStatus(what);
  }
  let hintTimer = 0;
  function hint() {
    const el = $('v3Hint'), touch = window.matchMedia?.('(pointer: coarse)').matches;
    el.textContent = touch ? 'Drag to turn · two fingers to move · pinch to zoom' : 'Drag to turn · right-drag to move · scroll to zoom · double-click to centre';
    el.hidden = false; el.classList.remove('gone');
    clearTimeout(hintTimer);
    hintTimer = setTimeout(() => el.classList.add('gone'), 5000);
  }

  function reset() {
    if (!model) return;
    if (model.kind === 'scan' && model.scan.views?.length) {
      // where the phone first looked from: its camera a little back, looking the same way (level-ish)
      const v0 = model.scan.views[0], f = v0.R.slice(6), o = model.origin, d = Math.max(0.8, Math.min(3, model.span * 0.35));
      const h = Math.hypot(f[0], f[1]) || 1;
      view.yaw = Math.atan2(f[0] / h, f[1] / h); view.pitch = Math.max((8 * Math.PI) / 180, Math.asin(Math.max(-1, Math.min(1, -f[2]))));
      view.dist = d; view.fov = FOV;
      view.target = [v0.C[0] - o[0] + f[0] * d, v0.C[1] - o[1] + f[1] * d, v0.C[2] + f[2] * d];
      clampView(); draw();
      return;
    }
    view.target = [0, 0, (model.zLo + model.zHi) / 2];
    // the whole model in view, by the narrower side of the screen (a phone held upright)
    const aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight) || 1;
    view.dist = (model.span * 0.6) / (Math.tan(FOV / 2) * Math.min(1, aspect));
    view.yaw = 0; view.pitch = (50 * Math.PI) / 180; view.fov = FOV;
    draw();
  }

  // ---------------- drawing ----------------
  function resize() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (w === size[0] && h === size[1] && msaa) return;
    if (!copyMode) { canvas.width = w; canvas.height = h; }
    size = [w, h];
    msaa?.destroy(); depth?.destroy(); out?.destroy(); rb?.destroy();
    msaa = dev.createTexture({ size: [w, h], format, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    depth = dev.createTexture({ size: [w, h], format: 'depth24plus', sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    if (copyMode) {
      flat.width = w; flat.height = h; bpr = Math.ceil((w * 4) / 256) * 256;
      out = dev.createTexture({ size: [w, h], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      rb = dev.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    }
  }

  /** Where the camera is for a view V ({ target, dist, yaw, pitch }; the view now by default). */
  function eye(V = view) {
    const { target: t, dist: d, yaw, pitch } = V, c = Math.cos(pitch);
    return [t[0] - d * Math.sin(yaw) * c, t[1] - d * Math.cos(yaw) * c, t[2] + d * Math.sin(pitch)];
  }

  // ---------------- the splats' order ----------------
  /** The eye, the direction looked in and a key for both (the splats sorted again when it changes). */
  function viewKey() {
    const e = eye(), fwd = norm(sub(view.target, e));
    return { e, fwd, key: [...e, ...fwd].map((v) => v.toFixed(3)).join(',') };
  }
  /** Sort the splats Z for view v: in their worker (one sort at a time, the latest view next), else here. */
  function sortSplats(Z, v) {
    if (!Z.sorter) { Z.key = v.key; depthOrder(Z.D, Z.n, v.e, v.fwd, Z.ord, SF, Z.scratch); dev.queue.writeBuffer(Z.ob, 0, Z.ord.buffer, 0, Z.n * 4); return; }
    if (Z.busy) { Z.next = v; return; }
    Z.busy = true; Z.key = v.key; Z.next = null;
    const buf = Z.spare;
    Z.spare = null;
    Z.sorter.postMessage({ eye: v.e, fwd: v.fwd, key: v.key, buf }, buf ? [buf.buffer] : []);
  }
  /** The sort's worker for splats Z (their centres sent once); none where workers fail. */
  function startSorter(Z) {
    let w;
    try { w = new Worker(new URL('./splatsort.js', import.meta.url), { type: 'module' }); } catch { return; }
    const xyz = new Float32Array(3 * Z.n);
    for (let i = 0; i < Z.n; i++) { xyz[3 * i] = Z.D[i * SF]; xyz[3 * i + 1] = Z.D[i * SF + 1]; xyz[3 * i + 2] = Z.D[i * SF + 2]; }
    w.postMessage({ xyz, n: Z.n }, [xyz.buffer]);
    w.onmessage = ({ data }) => {
      if (G?.splats !== Z || !dev) return;
      // (a video being made sorts its own frames: this order is for a view no longer shown)
      if (videoBusy) { Z.spare = data.ord; Z.busy = false; Z.next = null; Z.key = ''; return; }
      dev.queue.writeBuffer(Z.ob, 0, data.ord.buffer, 0, Z.n * 4);
      Z.spare = data.ord; Z.busy = false;
      if (Z.next && Z.next.key !== Z.key) sortSplats(Z, Z.next);
      Z.next = null;
      draw();
    };
    // (the worker failed: sorted here from now on)
    w.onerror = (ev) => { ev.preventDefault?.(); w.terminate(); if (Z.sorter === w) { Z.sorter = null; Z.busy = false; Z.key = ''; draw(); } };
    Z.sorter = w;
  }
  function dropSplats(Z) {
    if (!Z) return;
    Z.sb.destroy(); Z.ob.destroy(); Z.hb?.destroy(); Z.sorter?.terminate(); Z.sorter = null;
  }

  let pointView = null;
  function measurementScene() {
    if (!open || pe.open || videoBusy || vid.preview || vid.timer) return null;
    const p = getProject(), file = p.splatFile;
    const metric = file ? !!file.own : !!(p.ds?.frame || p.scan);
    if (pointView) return pointView.scene(metric);
    const z = G?.splats;
    if (!model || view.show !== 'splats' || !z?.S || making?.what === 'splats') return null;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const { vp } = viewMatrix(view, size[0] || w, size[1] || h);
    return { canvas, S:z.S, n:z.trained, metric,
      visible:i=>z.D[i*SF+3]>0, project:cameraProjection(vp, model.origin, w, h),
      paint(style) {
        z.style=style;
        z.tidied=null;
        applyTidy(z);
        draw();
      }
    };
  }
  // Switched off for now: measuring splats, surfaces & objects, and the live environment (sky, weather, backdrop).
  // Set to true to bring them back.
  const FEATURES={measure:false,objects:false,liveEnvironment:false};
  const measures=measurePanel(els.root,FEATURES.measure?measurementScene:()=>null);
  const objects=objectPanel(els.root,FEATURES.objects?measurementScene:()=>null);
  const site=sitePanel(els.root,measurementScene,{name:()=>getProject()?.splatFile?.name||getProject()?.name||'model'});
  function regionContext(){
    const p=getProject(),g=G,z=g?.splats;
    if(!open||!model||view.show!=='splats'||p.splatFile||!z?.S||making||pointView||videoBusy||pe.open||vid.preview||vid.timer)return null;
    const base=p.cache3d?.splats?.[wantKey()]?.res;
    if(!base||(!p.scan?.views?.length&&!p.recon))return null;
    const origin=model.origin,key=wantKey();
    const release=()=>{if(G===g){dropSplats(g.splats);g.splats=null;draw();}};
    function show(sp){
      if(G!==g||model?.origin!==origin||!open)return;
      if(sp.n*64>dev.limits.maxStorageBufferBindingSize)throw Error('Tile preview exceeds this GPU’s buffer size. Save the combined file instead.');
      release();uploadSplats(sp,origin,key);
    }
    return {S:base.S,n:base.n,project:p,target:[view.target[0]+origin[0],view.target[1]+origin[1]],
      release,show,restore(){if(g.splats?.S!==base.S)show(base);}};
  }
  const regions=regionPanel(els.root,regionContext);
  const environment=liveEnvironment(els.root,()=>{
    const p=getProject();
    return {model,frame:p.splatFile?p.splatFile.frame:p.scan?null:p.ds?.frame,
      editing:objects.active()||measures.active()||regions.active()||!!making||pe.open||vid.preview||vid.timer||videoBusy};
  },draw,uploadTexture);
  const editing=()=>measures.active()||objects.active()||regions.active()||environment.active();
  els.root.querySelector('.v3-bar').addEventListener('click',e=>{if(e.target.closest('.sm-start')){showOpts(false);draw();}});
  els.root.addEventListener('click',e=>{if(e.target.closest('.sm-panel'))draw();});
  function drawPanels(){site.draw();measures.draw();objects.draw();regions.draw();environment.visibility(FEATURES.liveEnvironment&&!pointView&&!!model&&!making);}
  function attachPointView(v) {
    pointView = v;
    v.onDraw = drawPanels;
    drawPanels();
  }
  // ---- super detail: full detail near the view, the rest merged (model3d.js trainTiled) ----
  const nearby = { timer: 0, key: '', parts: new Map(), busy: false };
  function tiledShown() {
    const z = G?.splats, res = z && getProject().cache3d?.splats?.[z.skey]?.res;
    return res?.tiles && !res.tiles.full && res.tiles.stored ? { z, res } : null;
  }
  function nearbyDetail() {
    if (!tiledShown() || making) return;
    clearTimeout(nearby.timer);
    nearby.timer = setTimeout(() => { refreshNearby().catch((e) => console.warn('Super detail near the view:', e)); }, 700);
  }
  /**
   * The areas nearest the view's centre in full (as many as fit what the device shows: showMost),
   * the others as merged at training; swapped in when the view stops moving somewhere new.
   */
  async function refreshNearby() {
    const t = tiledShown();
    if (!t || nearby.busy || making || !open || view.show !== 'splats' || videoBusy || pe.open || vid.timer || editing()) return;
    const { z, res } = t, T = res.tiles, origin = model.origin, key = z.skey, g = G;
    const x = view.target[0] + origin[0], y = view.target[1] + origin[1];
    const away = (id) => { const [x0, y0, x1, y1] = T.own[id]; return Math.hypot(Math.max(x0 - x, 0, x - x1), Math.max(y0 - y, 0, y - y1)); };
    const ids = T.counts.map((c, id) => id).filter((id) => T.counts[id] > T.shown[id]).sort((a, b) => away(a) - away(b));
    let total = res.n; const near = new Set();
    for (const id of ids) { const extra = T.counts[id] - T.shown[id]; if (total + extra > showMost(getProject())) break; total += extra; near.add(id); }
    const k = [...near].sort((a, b) => a - b).join(',') + '|' + res.n;
    if (k === nearby.key) return;
    if (!near.size && !nearby.key) { nearby.key = k; return; } // (the merged splats are already up)
    nearby.busy = true;
    try {
      for (const id of [...nearby.parts.keys()]) if (!near.has(id)) nearby.parts.delete(id);
      for (const id of near) if (!nearby.parts.has(id)) { const a = await readTiledArea(res, id); if (!a) throw Error('a stored area is missing'); nearby.parts.set(id, a); }
      if (G !== g || tiledShown()?.res !== res) return;
      const parts = [];
      let at = 0;
      for (let id = 0; id < T.counts.length; id++) {
        const m = T.shown[id];
        parts.push(near.has(id) ? nearby.parts.get(id) : { S: res.S.subarray(at * SF, (at + m) * SF), n: m, H: res.H ? res.H.subarray(at * HF, (at + m) * HF) : null });
        at += m;
      }
      const sp = joinParts(parts);
      if (sp.n * SF * 4 > dev.limits.maxStorageBufferBindingSize) return;
      uploadSplats({ ...sp, loss: res.loss }, origin, key);
      G.splats.nearby = near.size;
      nearby.key = k;
    } finally { nearby.busy = false; }
  }
  function draw() {
    if (!open || videoBusy) return;
    nearbyDetail();
    els.root.dataset.drawing = 1; // until the picture is on screen (for tests)
    if (pending) return;
    pending = true;
    requestAnimationFrame(frame);
  }

  /** The view V's matrix for a w × h picture (and its lens and near plane). */
  function viewMatrix(V, w, h) {
    const e = eye(V), fov = V.fov || FOV;
    // (a long lens far off: the far plane past the model from there)
    const near = Math.max(0.05, V.dist * 0.02), far = V.dist * 4 + model.span * 3 * view.exag;
    return { vp: mul(perspective(fov, w / h, near, far), lookAt(e, V.target, [0, 0, 1])), fov, near, e };
  }
  /**
   * The picture of view V ({ target, dist, yaw, pitch }; what shows and its colours are the view's
   * own) into texture view tgt (w × h; ms, dp: its multisampled and depth textures), in encoder enc.
   * px: how many pixels a point of the screen is (the points' size). sync: the splats sorted here
   * for this picture (a video's frames), else in their worker as the eye moves.
   */
  function paint(enc, tgt, ms, dp, w, h, V, px, sync) {
    const e = eye(V), { vp, fov } = viewMatrix(V, w, h);
    const focal = h / 2 / Math.tan(fov / 2);
    const colour = view.colour === 'photo' ? 0 : view.colour === 'plain' ? 1 : 2;
    const u = new Float32Array(36);
    u.set(vp, 0);
    u.set([e[0], e[1], e[2], view.exag], 16);
    u.set([SUN[0], SUN[1], SUN[2], colour === 0 ? 0.35 : 1], 20);
    u.set([model.zBase, model.zLo, 1 / (model.zHi - model.zLo), colour], 28);
    // points: as wide as their spacing (and at least a pixel or two) for the dense cloud; tie points 3 px
    const P = model.points, dense = P?.dense;
    u.set([dense ? P.cell * 1.4 * focal : 0, (dense ? 1.5 : 3) * px, w, h], 32);

    const bgc = { r: 0.09, g: 0.11, b: 0.12, a: 1 }, Z = view.show === 'splats' ? (!sync && making?.what === 'splats' ? G.live : G.splats) : null;
    // (a scan's splats still training: its points meanwhile, below)
    // (splats: one sample a pixel and no depth; the rest multisampled)
    const pass = Z ? enc.beginRenderPass({ colorAttachments: [{ view: tgt, clearValue: bgc, loadOp: 'clear', storeOp: 'store' }] }) : enc.beginRenderPass({
      colorAttachments: [{ view: ms, resolveTarget: tgt, clearValue: bgc, loadOp: 'clear', storeOp: 'discard' }],
      depthStencilAttachment: { view: dp, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
    });
    const live=sync?null:environment.paint(pass,dev,format,Z?1:SAMPLES,V,e,w,h,focal);
    if(live)u.set([...live.sun,colour===0 ? .65 : 1],20);
    dev.queue.writeBuffer(ubuf,0,u);
    if (Z) {
      // furthest first, sorted again when the eye has moved (in the sort's worker: drawn meanwhile
      // in the last order)
      const fwd = norm(sub(V.target, e));
      if (sync) {
        Z.vord ||= new Uint32Array(Math.max(4, Z.n));
        depthOrder(Z.D, Z.n, e, fwd, Z.vord, SF, Z.scratch);
        dev.queue.writeBuffer(Z.ob, 0, Z.vord.buffer, 0, Z.n * 4);
        Z.key = '';
      } else {
        const v = viewKey();
        if (v.key !== Z.key) sortSplats(Z, v);
      }
      const su = new Float32Array(44);
      su.set(vp, 0); su.set(lookAt(e, V.target, [0, 0, 1]), 16); su.set([focal, w, h, Z.sh && Z.mode !== 'confidence' ? 1 : 0], 32);
      if(live)su.set([live.light,live.time,live.wind,model.zBase,model.span,live.sun[2],0,0],36);
      dev.queue.writeBuffer(sbuf, 0, su);
      pass.setPipeline(pipes.splats);
      pass.setBindGroup(0, Z.bind);
      pass.draw(4, Z.n);
    } else {
      pass.setBindGroup(0, G.bind);
      if ((view.show === 'points' || !G.mesh) && G.points) {
        pass.setPipeline(pipes.points);
        pass.setBindGroup(1, G.points.bind);
        pass.draw(6 * G.points.n);
      } else if (G.mesh) {
        pass.setPipeline(pipes.mesh);
        pass.setVertexBuffer(0, G.mesh.vb); pass.setVertexBuffer(1, G.mesh.ub); pass.setIndexBuffer(G.mesh.ib, 'uint32');
        pass.drawIndexed(G.mesh.count);
      }
    }
    pass.end();
  }

  function frame() {
    pending = false;
    if (!dev || !G || !open || videoBusy) return;
    if (copying) { again = true; return; } // the last picture is still being copied
    resize();
    const [w, h] = size;
    const enc = dev.createCommandEncoder();
    const target = copyMode ? out.createView() : ctx.getCurrentTexture().createView();
    paint(enc, target, msaa.createView(), depth.createView(), w, h, view, Math.min(2, window.devicePixelRatio || 1), false);
    if (copyMode) enc.copyTextureToBuffer({ texture: out }, { buffer: rb, bytesPerRow: bpr }, [w, h]);
    dev.queue.submit([enc.finish()]);
    $('v3Compass').style.transform = `rotate(${-view.yaw}rad)`;
    drawPathOverlay();
    drawPanels();
    if (copyMode) {
      copying = true;
      const buf = rb, d = dev;
      buf.mapAsync(GPUMapMode.READ).then(() => {
        if (d !== dev || buf !== rb) return;
        const src = new Uint8Array(buf.getMappedRange()), img = new ImageData(w, h);
        for (let y = 0; y < h; y++) img.data.set(src.subarray(y * bpr, y * bpr + w * 4), y * w * 4);
        buf.unmap();
        flat.getContext('2d').putImageData(img, 0, 0);
        els.root.dataset.drawn = ++drawn; // pictures shown (for tests)
      }).catch(() => {}).finally(() => { if (buf === rb) copying = false; if (again) { again = false; draw(); } else if (!pending) delete els.root.dataset.drawing; });
    } else dev.queue.onSubmittedWorkDone().then(() => { els.root.dataset.drawn = ++drawn; if (!pending) delete els.root.dataset.drawing; });
  }

  // ---------------- moving around ----------------
  const ptrs = new Map();
  let lastTap = 0;
  const clampView = () => {
    const s = model?.span || 100;
    view.pitch = Math.min((89.5 * Math.PI) / 180, Math.max((3 * Math.PI) / 180, view.pitch));
    view.dist = Math.min(s * 6, Math.max(Math.max(0.5, s * 0.002), view.dist));
    const lim = s;
    view.target[0] = Math.min(lim, Math.max(-lim, view.target[0])); view.target[1] = Math.min(lim, Math.max(-lim, view.target[1]));
  };
  function pan(dx, dy) {
    const s = (view.dist * 2 * Math.tan(view.fov / 2)) / Math.max(1, canvas.clientHeight), sy = s / Math.max(0.3, Math.sin(view.pitch));
    const c = Math.cos(view.yaw), si = Math.sin(view.yaw);
    view.target[0] += -c * dx * s + si * dy * sy;
    view.target[1] += si * dx * s + c * dy * sy;
  }
  function orbit(dx, dy) { view.yaw += dx * 0.006; view.pitch += dy * 0.005; }
  function zoom(f) { view.dist *= f; }

  /** The surface point under a canvas position (css px), by stepping along the ray. */
  function pick(px, py) {
    if (!model) return null;
    const w = canvas.clientWidth, h = canvas.clientHeight, e = eye();
    const f = norm(sub(view.target, e)), r = norm(cross(f, [0, 0, 1])), up = cross(r, f), t = Math.tan(view.fov / 2);
    const nx = ((2 * px) / w - 1) * t * (w / h), ny = (1 - (2 * py) / h) * t;
    const d = norm([f[0] + r[0] * nx + up[0] * ny, f[1] + r[1] * nx + up[1] * ny, f[2] + r[2] * nx + up[2] * ny]);
    if (model.kind === 'scan') return pickPoint(e, d);
    const [ox, oy] = model.origin, ground = (x, y) => model.zBase + (model.hf(x + ox, y + oy) - model.zBase) * view.exag;
    const step = Math.max(model.cell, view.dist / 300), maxL = view.dist * 4 + model.span * 2;
    let prev = 0;
    for (let L = step; L < maxL; L += step) {
      const p = [e[0] + d[0] * L, e[1] + d[1] * L, e[2] + d[2] * L];
      if (Math.abs(p[0]) > model.span || Math.abs(p[1]) > model.span) { prev = L; continue; }
      if (p[2] <= ground(p[0], p[1])) {
        let a = prev, b = L;
        for (let k = 0; k < 20; k++) { const m = (a + b) / 2, q = [e[0] + d[0] * m, e[1] + d[1] * m, e[2] + d[2] * m]; if (q[2] <= ground(q[0], q[1])) b = m; else a = m; }
        return [e[0] + d[0] * b, e[1] + d[1] * b, e[2] + d[2] * b];
      }
      prev = L;
    }
    return null;
  }
  /** The nearest of a scan's points along the ray from e in direction d (within 1 % of the way). */
  function pickPoint(e, d) {
    const P = model.points;
    if (!P) return null;
    let best = Infinity;
    for (let i = 0, step = Math.max(1, Math.floor(P.n / 300000)); i < P.n; i += step) {
      const x = P.pos[3 * i] - e[0], y = P.pos[3 * i + 1] - e[1], z = P.pos[3 * i + 2] - e[2], t = x * d[0] + y * d[1] + z * d[2];
      if (!(t > 0.05) || t >= best) continue;
      const off2 = x * x + y * y + z * z - t * t, tol = Math.max(0.01, 0.01 * t);
      if (off2 < tol * tol) best = t;
    }
    return best < Infinity ? [e[0] + d[0] * best, e[1] + d[1] * best, e[2] + d[2] * best] : null;
  }
  function centreOn(px, py) {
    const p = pick(px, py);
    if (!p) return;
    if (pe.open) pathMoved();
    const e = eye();
    view.target = p;
    view.dist = Math.max(model.span * 0.01, Math.hypot(...sub(e, p)) * 0.6);
    clampView(); draw();
  }

  canvas.addEventListener('pointerdown', (ev) => {
    // the first finger of a new touch: any finger still remembered was lifted without the phone saying so
    if (ev.isPrimary) ptrs.clear();
    canvas.setPointerCapture(ev.pointerId);
    ptrs.set(ev.pointerId, { x: ev.offsetX, y: ev.offsetY, touch: ev.pointerType === 'touch' });
    if (!editing() && ev.pointerType !== 'mouse' && ptrs.size === 1) {
      const now = performance.now();
      if (now - lastTap < 320) { centreOn(ev.offsetX, ev.offsetY); lastTap = 0; } else lastTap = now;
    }
  });
  canvas.addEventListener('pointermove', (ev) => {
    const p = ptrs.get(ev.pointerId);
    if (!p) return;
    if (!ev.buttons) { ptrs.delete(ev.pointerId); return; } // no longer pressed (its pointerup was missed)
    if (videoBusy) return;
    if (pe.open) pathMoved();
    const dx = ev.offsetX - p.x, dy = ev.offsetY - p.y;
    if (ptrs.size === 1) {
      const panning = ev.pointerType === 'mouse' && (ev.buttons & 6 || ev.shiftKey || ev.ctrlKey);
      if (panning) pan(dx, dy); else orbit(dx, dy);
      p.x = ev.offsetX; p.y = ev.offsetY;
    } else if (ptrs.size === 2) {
      const [a, b] = [...ptrs.values()];
      const before = { mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2, d: Math.hypot(a.x - b.x, a.y - b.y), ang: Math.atan2(b.y - a.y, b.x - a.x) };
      p.x = ev.offsetX; p.y = ev.offsetY;
      const after = { mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2, d: Math.hypot(a.x - b.x, a.y - b.y), ang: Math.atan2(b.y - a.y, b.x - a.x) };
      pan(after.mx - before.mx, after.my - before.my);
      if (before.d > 10 && after.d > 10) zoom(before.d / after.d);
      let da = after.ang - before.ang;
      if (da > Math.PI) da -= 2 * Math.PI; if (da < -Math.PI) da += 2 * Math.PI;
      view.yaw -= da;
    } else return;
    clampView(); draw();
  });
  const up = (ev) => { ptrs.delete(ev.pointerId); };
  canvas.addEventListener('pointerup', up);
  canvas.addEventListener('pointercancel', up);
  canvas.addEventListener('lostpointercapture', up);
  // backstops for a lifted finger the browser never reported: no fingers left on the screen, or the page put away
  const dropLifted = (ev) => { if (!ev.touches?.length) for (const [id, q] of ptrs) if (q.touch) ptrs.delete(id); };
  canvas.addEventListener('touchend', dropLifted);
  canvas.addEventListener('touchcancel', dropLifted);
  window.addEventListener('blur', () => ptrs.clear());
  document.addEventListener('visibilitychange', () => { if (document.hidden) ptrs.clear(); });
  canvas.addEventListener('contextmenu', (ev) => ev.preventDefault());
  canvas.addEventListener('dblclick', (ev) => { if (!editing()) centreOn(ev.offsetX, ev.offsetY); });
  canvas.addEventListener('wheel', (ev) => { ev.preventDefault(); if (videoBusy) return; if (pe.open) pathMoved(); zoom(Math.exp(ev.deltaY * (ev.deltaMode === 1 ? 0.05 : 0.0015))); clampView(); draw(); }, { passive: false });
  window.addEventListener('keydown', (ev) => {
    if (!open || ev.key !== 'Escape') return;
    if(site.active())site.close();
    else if(environment.active())environment.close();
    else if(regions.active())regions.close();
    else if (objects.active()) objects.close();
    else if (measures.active()) measures.close();
    else if (videoBusy) vid.cancel = true;
    else if (vid.timer) stopRec();
    else if (vid.preview) stopPreview();
    else if (pe.play) { stopPathPlay(); pathUI(); }
    else if (pe.open) showPathEditor(false);
    else if (!$('v3Video').hidden) showVideo(false);
    else if (!$('v3Opts').hidden) showOpts(false);
    else close();
  });
  new ResizeObserver(() => draw()).observe(canvas);

  // ---------------- the controls ----------------
  const showBtns = els.root.querySelectorAll('[data-v3show]');
  /** What is shown: the buttons, and which settings apply (the options panel shows only those). */
  function setShow(v) {
    view.show = v;
    // (the download: what is shown, splats in Photoreal)
    const pr = getProject(), sp = v === 'splats' || !!pr?.scan;
    $('v3DownloadText').textContent = sp ? 'Download splats' : pr?.splatFile ? 'Download file' : 'Download 3D model';
    $('v3Download').title = sp ? 'Download the splats (.ply)' : pr?.splatFile ? 'The model file as it was opened' : 'Download the 3D model (the format chosen with the downloads)';
    showBtns.forEach((x) => x.classList.toggle('on', x.dataset.v3show === v));
    for (const k of ['mesh', 'points', 'splats']) els.root.classList.toggle(`v3-mode-${k}`, k === v);
  }
  showBtns.forEach((b) => b.addEventListener('click', () => {
    setShow(b.dataset.v3show);
    if (view.show === 'points' && model && G) loadPoints();
    if (view.show === 'splats') { splatDismissed = false; if (model && G) loadSplats(); }
    updateCard(); describe(); draw();
  }));
  // the options panel (closed by a touch on the model, or Escape)
  const liveToggle = $('liveSplatPreview');
  try { liveToggle.checked = localStorage.getItem('om.liveSplatPreview') === '1'; }
  catch { liveToggle.checked = false; }
  liveToggle.addEventListener('change', () => {
    try { localStorage.setItem('om.liveSplatPreview', liveToggle.checked ? '1' : '0'); }
    catch { /* This tab still honours the checkbox. */ }
  });
  const opts = $('v3Opts'), optsBtn = $('v3OptsBtn');
  const showOpts = (on) => { opts.hidden = !on; optsBtn.setAttribute('aria-expanded', String(on)); optsBtn.classList.toggle('on', on); els.root.classList.toggle('v3-opts-open', on); };
  optsBtn.addEventListener('click', () => showOpts(opts.hidden));
  canvas.addEventListener('pointerdown', () => showOpts(false));
  for (const id of ['makeQuality','trainingQuality']) $(id).addEventListener('change', e => {
    if (making || getProject().splatFile) return;
    splatQuality.set(e.target.value);
    showOpts(false);
    splatDismissed = false;
    // Drop rendering duplicates only. Both trained presets stay in the project.
    if (G?.splats && G.splats.skey !== wantKey()) {
      dropSplats(G.splats); G.splats = null;
    }
    if (open && dev) { loadSplats(); updateCard(); draw(); }
  });
  // the card's buttons
  $('superDetail')?.addEventListener('change', (e) => {
    if (making) return;
    try { localStorage.setItem('orthomapper.superDetail', e.target.value); } catch { /* (private mode) */ }
    getProject().superDetail = e.target.value;
    if (G?.splats && G.splats.skey === 'superDetail') { dropSplats(G.splats); G.splats = null; }
    splatDismissed = false;
    if (open && dev) { loadSplats(); updateCard(); draw(); }
  });
  $('v3Rebuild').addEventListener('click', () => {
    showOpts(false);
    loadSplats({ make: true, rebuild: true });
  });
  $('v3MakeGo').addEventListener('click', () => {
    const mode = $('v3Make').dataset.mode;
    if (mode === 'splats') loadSplats({ make: true });
    else if (mode === 'full') { fullWanted = true; load(); }
  });
  const notNow = () => {
    const mode = $('v3Make').dataset.mode, shown = G?.splats;
    if (mode === 'progress') progressHidden = true;
    else if (mode === 'full') fullDismissed = true;
    else if (mode === 'splats' && shown) { splatDismissed = true;
    } else if (mode === 'splats') { splatDismissed = true; setShow(base()); if (view.show === 'points') loadPoints(); }
    updateCard(); describe(); draw();
  };
  $('v3MakeAlt').addEventListener('click', notNow);
  $('v3MakeClose').addEventListener('click', notNow);
  $('v3MakeCancel').addEventListener('click', () => {
    // (the workers stopped: what they were making is dropped; for full 3D, the quick surface again)
    const what = making?.what;
    making = null;
    if (what === 'splats') { clearLive(G); draw(); }
    getProject().pool.cancel();
    if (what === 'full') { fullWanted = false; fullDismissed = true; if (open && dev) load(); }
    updateCard(); describe();
  });
  $('v3Colour').addEventListener('change', (e) => { view.colour = e.target.value; draw(); });
  $('v3Exag').addEventListener('input', (e) => { view.exag = +e.target.value; $('v3ExagVal').textContent = `×${view.exag}`; draw(); });
  $('v3Detail').addEventListener('change', (e) => { detail.set(e.target.value); fullWanted = false; fullDismissed = false; if (open && dev) load(); });
  $('v3Method').addEventListener('change', (e) => {
    method.set(e.target.value); fullWanted = false; fullDismissed = false;
    const p = getProject(), many = !!p?.recon?.dense || resolveMethod(p, e.target.value) === 'full';
    showBtns.forEach((b) => { if (b.dataset.v3show === 'points') b.textContent = many ? 'Points' : 'Tie points'; });
    if (open && dev) load();
  });
  $('v3Top').addEventListener('click', () => { view.pitch = Math.PI / 2; clampView(); draw(); });
  $('v3Reset').addEventListener('click', reset);
  $('v3Compass').addEventListener('click', () => { view.yaw = 0; draw(); });
  $('v3Download').addEventListener('click', () => onDownload((t) => setStatus(t), view.show));
  $('v3SavePly').addEventListener('click', () => {
    if (!G?.splats || making || view.show !== 'splats') return;
    showOpts(false);
    onDownload(setStatus, 'splats');
  });
  $('v3Save')?.addEventListener('click', () => onSave?.((t) => setStatus(t)));
  // ---------------- the splats as a mesh ----------------
  // A surface through the solid splats, coloured from them (splatMesh.js, off the page), saved as a
  // .glb for other 3D apps: cleanest from the Surface (for meshes) generation, whose splats are flat.
  const meshBtn = document.createElement('button');
  meshBtn.id = 'v3SaveMesh'; meshBtn.className = 'btn small'; meshBtn.hidden = true; meshBtn.textContent = 'Save mesh (.glb)';
  meshBtn.title = 'A coloured mesh through the splats, for Blender, games and other 3D apps. Cleanest from Generation: Surface (for meshes)';
  $('v3SavePly').after(meshBtn);
  let meshing = null;
  meshBtn.addEventListener('click', () => {
    const z = G?.splats;
    if (!z?.S || making || meshing || view.show !== 'splats') return;
    showOpts(false);
    const n = z.trained, S = z.S.slice(0, n * SF);
    const base = String(getProject()?.splatFile?.name || getProject()?.name || 'model').replace(/\.[a-z0-9]+$/i, '').replace(/[^\w.-]+/g, '_') || 'model';
    const w = meshing = new Worker(new URL('./splatMeshWorker.js', import.meta.url), { type: 'module' });
    meshBtn.disabled = true;
    const done = () => { w.terminate(); meshing = null; meshBtn.disabled = false; };
    setStatus('Making the mesh…');
    w.onmessage = async ({ data }) => {
      if (data.progress != null) { setStatus(`Making the mesh… ${Math.round(data.progress * 100)}%`); return; }
      done();
      if (data.error) { setStatus(`The mesh could not be made: ${data.error}`); return; }
      const M = data.mesh;
      if (!M.nt) { setStatus('No surface found in these splats.'); return; }
      const { gltfAxes } = await import('./splatMesh.js');
      const { writeGLB } = await import('./meshio.js');
      const A = gltfAxes(M.pos);
      const blob = writeGLB({ pos: A.pos, idx: M.idx, rgba: M.rgba, name: base, extras: { offset: A.offset, from: 'splats', triangles: M.nt } });
      const url = URL.createObjectURL(blob), a = document.createElement('a');
      a.href = url; a.download = `${base}_mesh.glb`; document.body.append(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 60000);
      setStatus(`Saved the mesh: ${M.nt.toLocaleString()} triangles (${(blob.size / 1048576).toFixed(1)} MB).`);
    };
    w.onerror = (e) => { done(); setStatus(`The mesh could not be made: ${e.message || 'the worker failed'}`); };
    w.postMessage({ S, n, maxTris: getProject()?.mobile ? 3e5 : 6e5 }, [S.buffer]);
  });
  $('v3Close').addEventListener('click', () => close());

  // ---------------- the Edges setting ----------------
  $('surfaceMode').addEventListener('change', () => {
    if (G?.splats?.surface) { applyTidy(G.splats); describe(); draw(); }
  });
  $('v3Tidy').value = String(tidy);
  $('v3Tidy').addEventListener('change', (e) => {
    tidy = +e.target.value;
    try { localStorage.setItem(TIDY, String(tidy)); } catch { /* ignore */ }
    if (G?.splats) { applyTidy(G.splats); describe(); draw(); }
  });

  // ---------------- videos ----------------
  // A move (an orbit, a flyby, …, or the viewer's own moves recorded) drawn frame by frame off the
  // screen at 30 a second, made into an MP4 (video.js), then shared or saved.
  const FPS = 30, REC_MAX = 120;
  const vid = { panel: $('v3Video'), btn: $('v3VideoBtn'), timer: 0, samples: null, path: null, preview: 0, back: null, cancel: false, blob: null, name: '', url: '' };
  const snap = (V = view) => ({ target: V.target.slice(), dist: V.dist, yaw: V.yaw, pitch: V.pitch, fov: V.fov || FOV });
  const setView = (V) => { view.target = V.target.slice(); view.dist = V.dist; view.yaw = V.yaw; view.pitch = V.pitch; view.fov = V.fov || FOV; };
  function showVideo(on) {
    vid.panel.hidden = !on;
    vid.btn.setAttribute('aria-expanded', String(on)); vid.btn.classList.toggle('on', on);
    els.root.classList.toggle('v3-video-open', on);
    if (on) { showOpts(false); videoNote(); }
  }
  vid.btn.addEventListener('click', () => showVideo(vid.panel.hidden));
  optsBtn.addEventListener('click', () => { if (!opts.hidden) showVideo(false); });
  $('vidClose').addEventListener('click', () => showVideo(false));
  /** The panel's note: what the move chosen does, and from where. */
  function videoNote() {
    const k = $('vidMove').value, mine = k === 'mine' || k === 'path';
    $('vidDirRow').hidden = mine; $('vidSecsRow').hidden = mine;
    $('vidPathEdit').textContent = k === 'path' ? '✎ Edit the camera path' : '✎ Edit as a camera path';
    $('vidNote').textContent = k === 'path'
      ? (pe.keys.length >= 2 ? `Your camera path: ${pe.keys.length} points, ${pathSecs().toFixed(1)} s.` : 'Make a camera path: Edit the camera path, then add points along it.')
      : k === 'mine'
      ? (vid.path ? `Your moves, ${vid.path.secs.toFixed(1)} s, smoothed. Record again to replace them.` : 'Press Record, move round the model as you like, then Stop.')
      : 'It starts from the view now: move the model to where it should start first. Edit as a camera path to change it point by point.';
  }
  $('vidMove').addEventListener('change', () => {
    const k = $('vidMove').value;
    if (MOVES[k]?.secs) $('vidSecs').value = String(MOVES[k].secs);
    videoNote();
    if (k === 'path' && pe.keys.length < 2) showPathEditor(true);
  });
  /** The move chosen: { secs, at(s) → a view, loop (an orbit: the last frame not the first again) }. */
  function videoPath() {
    const k = $('vidMove').value, fov = view.fov || FOV;
    if (k === 'path') {
      if (pe.keys.length < 2) throw new Error('The camera path needs two points or more: Edit the camera path.');
      const P = pathOf();
      return { secs: P.secs, at: (s) => { const c = P.at(s); return viewFrom(c.eye, c.target, c.fov); }, loop: false };
    }
    if (k === 'mine') {
      if (!vid.path) throw new Error('Record your moves first (the Record button).');
      return { secs: vid.path.secs, at: (s) => ({ ...vid.path.at(s), fov }), loop: false };
    }
    const secs = +$('vidSecs').value, f = cameraPath(k, snap(), +$('vidDir').value);
    return { secs, at: (s) => ({ ...f(Math.min(1, s / secs)), fov }), loop: k === 'orbit' };
  }

  // a preview: the move played on the screen (a touch stops it), then back to where it started
  function stopPreview() {
    if (!vid.preview) return;
    vid.preview = 0; setView(vid.back); $('vidPreview').textContent = 'Preview'; draw();
  }
  $('vidPreview').addEventListener('click', () => {
    if (vid.preview) { stopPreview(); return; }
    let P;
    try { P = videoPath(); } catch (e) { setStatus(e.message); return; }
    vid.back = snap();
    const id = (vid.seq = (vid.seq || 0) + 1), t0 = performance.now();
    vid.preview = id;
    $('vidPreview').textContent = 'Stop preview';
    const step = () => {
      if (vid.preview !== id || !open) return;
      const s = (performance.now() - t0) / 1000;
      if (s >= P.secs) { stopPreview(); return; }
      setView(P.at(s)); draw();
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
  canvas.addEventListener('pointerdown', () => stopPreview());

  // recording the viewer's own moves (sampled 30 times a second, up to two minutes)
  function stopRec(keep = true) {
    if (!vid.timer) return;
    clearInterval(vid.timer); vid.timer = 0;
    $('vidRecBar').hidden = true;
    els.root.classList.remove('v3-recording');
    const S = vid.samples;
    vid.samples = null;
    if (!keep) return;
    if (S.length < 2 || S.at(-1).t < 1) { setStatus('Nothing recorded: move round the model while it records'); showVideo(true); return; }
    vid.path = recordedPath(S);
    $('vidMine').disabled = false;
    $('vidMove').value = 'mine';
    showVideo(true);
  }
  $('vidRec').addEventListener('click', () => {
    stopPreview();
    const t0 = performance.now();
    vid.samples = [];
    const take = () => {
      const t = (performance.now() - t0) / 1000;
      vid.samples.push({ t, ...snap() });
      $('vidRecT').textContent = `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;
      if (t >= REC_MAX) stopRec();
    };
    take();
    vid.timer = setInterval(take, 1000 / FPS);
    showVideo(false);
    $('vidRecBar').hidden = false;
    els.root.classList.add('v3-recording');
  });
  $('vidRecStop').addEventListener('click', () => stopRec());

  /** Off-screen textures for w × h frames (and a buffer to read them back). */
  function videoTargets(w, h) {
    const bpr = Math.ceil((w * 4) / 256) * 256;
    const T = {
      w, h, bpr,
      tex: dev.createTexture({ size: [w, h], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC }),
      ms: dev.createTexture({ size: [w, h], format, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT }),
      dp: dev.createTexture({ size: [w, h], format: 'depth24plus', sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT }),
      rb: dev.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }),
      px: new Uint8Array(w * h * 4),
    };
    T.destroy = () => { T.tex.destroy(); T.ms.destroy(); T.dp.destroy(); T.rb.destroy(); };
    return T;
  }
  /** The picture of view V, w × h, as packed pixels (in the order of `format`: BGRA or RGBA). */
  async function renderFrame(T, V) {
    const { w, h, bpr } = T, enc = dev.createCommandEncoder();
    const px = Math.min(4, Math.max(1, h / Math.max(1, canvas.clientHeight)));
    paint(enc, T.tex.createView(), T.ms.createView(), T.dp.createView(), w, h, V, px, true);
    enc.copyTextureToBuffer({ texture: T.tex }, { buffer: T.rb, bytesPerRow: bpr }, [w, h]);
    dev.queue.submit([enc.finish()]);
    await T.rb.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(T.rb.getMappedRange());
    if (bpr === w * 4) T.px.set(src.subarray(0, w * h * 4));
    else for (let y = 0; y < h; y++) T.px.set(src.subarray(y * bpr, y * bpr + w * 4), y * w * 4);
    T.rb.unmap();
    return T.px;
  }
  const bgra = () => format.startsWith('bgra');
  /** Pixels in RGBA order (for a 2D canvas), in place. */
  function toRGBA(px) {
    if (!bgra()) return px;
    for (let i = 0; i < px.length; i += 4) { const b = px[i]; px[i] = px[i + 2]; px[i + 2] = b; }
    return px;
  }
  let frameCanvas = null;
  /** A VideoFrame of the pixels (from the bytes where the browser takes them, else through a canvas). */
  function toVideoFrame(px, w, h, timestamp) {
    try { return new VideoFrame(px, { format: bgra() ? 'BGRA' : 'RGBA', codedWidth: w, codedHeight: h, timestamp }); } catch { /* below */ }
    if (!frameCanvas || frameCanvas.width !== w || frameCanvas.height !== h) frameCanvas = new OffscreenCanvas(w, h);
    frameCanvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(toRGBA(px).buffer, 0, w * h * 4), w, h), 0, 0);
    return new VideoFrame(frameCanvas, { timestamp });
  }

  function videoUI(stage) {
    $('vidSetup').hidden = stage !== 'setup';
    $('vidProg').hidden = stage !== 'making';
    $('vidDone').hidden = stage !== 'done';
  }
  function setVideoProgress(f) {
    $('vidFill').style.width = `${Math.round(f * 100)}%`;
    $('vidPct').textContent = `${Math.round(f * 100)}%`;
  }
  $('vidCancel').addEventListener('click', () => { vid.cancel = true; });
  $('vidMake').addEventListener('click', async () => {
    if (videoBusy || !dev || !G || !model) return;
    stopPreview();
    let P;
    try { P = videoPath(); } catch (e) { setStatus(e.message); return; }
    const count = Math.max(2, Math.round(P.secs * FPS));
    const aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight);
    const [w, h] = videoSize($('vidShape').value, +$('vidSize').value, aspect, Math.min(4096, dev.limits.maxTextureDimension2D));
    const timeAt = (i) => (P.loop ? i / FPS : (i / (count - 1)) * P.secs);
    const kind = $('vidMove').value;
    videoBusy = true; vid.cancel = false;
    videoUI('making'); setVideoProgress(0);
    $('vidStage').textContent = `Making ${w}×${h}, ${P.secs.toFixed(0)} s…`;
    els.root.classList.add('v3-video-making');
    const T = videoTargets(w, h);
    const t0 = performance.now();
    try {
      const cfg = await pickEncoder(w, h, FPS);
      const common = { count, fps: FPS, onProgress: setVideoProgress, isCancelled: () => vid.cancel || !open };
      let blob;
      if (cfg) {
        blob = await encodeMP4(cfg, { ...common, frame: async (i) => toVideoFrame(await renderFrame(T, P.at(timeAt(i))), w, h, Math.round((i * 1e6) / FPS)) });
      } else {
        $('vidStage').textContent = `Recording ${w}×${h} (this browser has no video encoder: it plays the move as it records)…`;
        blob = await recordFrames({ ...common, width: w, height: h, draw: async (i, g) => {
          const px = toRGBA(await renderFrame(T, P.at(timeAt(i))));
          g.putImageData(new ImageData(new Uint8ClampedArray(px.buffer, 0, w * h * 4), w, h), 0, 0);
        } });
      }
      const ext = blob.type.includes('mp4') ? 'mp4' : 'webm', d = new Date();
      const stamp = `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, '0')}${String(d.getDate()).padStart(2, '0')}_${String(d.getHours()).padStart(2, '0')}${String(d.getMinutes()).padStart(2, '0')}`;
      vid.blob = blob; vid.name = `orthomap_${stamp}_${kind === 'mine' ? 'moves' : kind}.${ext}`;
      if (vid.url) URL.revokeObjectURL(vid.url);
      vid.url = URL.createObjectURL(blob);
      $('vidInfo').textContent = `${w}×${h}, ${P.secs.toFixed(1)} s, ${(blob.size / 1e6).toFixed(1)} MB ${ext.toUpperCase()} (made in ${Math.round((performance.now() - t0) / 1000)} s)`;
      $('vidPlay').src = vid.url;
      const f = new File([blob], vid.name, { type: blob.type });
      $('vidShare').hidden = !(navigator.canShare?.({ files: [f] }));
      els.root.dataset.video = `${w}x${h}:${blob.size}:${ext}`; // (for tests)
      videoUI('done');
    } catch (e) {
      videoUI('setup');
      if (!e?.cancelled) setStatus(`The video could not be made: ${e?.message || e}`);
    } finally {
      T.destroy();
      videoBusy = false;
      els.root.classList.remove('v3-video-making');
      if (G?.splats) G.splats.key = ''; // (sorted for the video's frames: for the view again)
      draw();
    }
  });
  $('vidShare').addEventListener('click', async () => {
    if (!vid.blob) return;
    try { await navigator.share({ files: [new File([vid.blob], vid.name, { type: vid.blob.type })], title: 'OrthoMapper video' }); }
    catch (e) { if (e?.name !== 'AbortError') setStatus(`Could not share: ${e?.message || e}`); }
  });
  $('vidSave').addEventListener('click', () => {
    if (!vid.url) return;
    const a = document.createElement('a');
    a.href = vid.url; a.download = vid.name; document.body.append(a); a.click(); a.remove();
  });
  $('vidAgain').addEventListener('click', () => { videoUI('setup'); $('vidPlay').removeAttribute('src'); });

  // ---------------- camera paths ----------------
  // A shot made of points: at each, where the camera is, what it looks at and its lens, at a time.
  // The camera glides through them on a smooth curve (video.js shotPath). The bar's timeline looks
  // through the camera at any moment; move the view there (or zoom) and ＋ keeps it as a point.
  // Overview steps back to show the path drawn over the model. Points are kept in the map's own
  // coordinates (with the project), the view's at use.
  const pe = { open: false, keys: [], t: 0, look: true, moved: false, ease: 'glide', play: 0, back: null, vfov: FOV }; // (vfov: the video's lens now)
  const NEAR_KEY = 0.08; // (s: a point this close to the time shown is the point shown)
  const org = () => model?.origin || [0, 0];
  const toLocal = (p) => [p[0] - org()[0], p[1] - org()[1], p[2]];
  const toMap = (p) => [p[0] + org()[0], p[1] + org()[1], p[2]];
  const localKeys = () => pe.keys.map((k) => ({ t: k.t, eye: toLocal(k.eye), target: toLocal(k.target), fov: k.fov }));
  const pathOf = () => (pe.keys.length ? shotPath(localKeys(), { ease: pe.ease }) : null);
  const pathSecs = () => (pe.keys.length ? pe.keys.at(-1).t : 0);
  const keyAt = (t) => pe.keys.findIndex((k) => Math.abs(k.t - t) <= NEAR_KEY);
  // The viewfinder: while the path is edited the screen shows a little more than the video, the
  // video's frame marked on it; the points keep the video's lens (k: the screen's height over the frame's).
  const VID_ASPECT = { '16:9': 16 / 9, '9:16': 9 / 16, '1:1': 1, cinema: 2.39 };
  function guide() {
    const w = canvas.clientWidth || 1, h = canvas.clientHeight || 1, a = VID_ASPECT[$('vidShape').value] || w / h;
    const rw = a >= w / h ? w : h * a, rh = a >= w / h ? w / a : h;
    return { x: (w - rw) / 2, y: (h - rh) / 2, w: rw, h: rh, k: h / rh };
  }
  const screenFov = (f, k = guide().k) => Math.min(2.6, 2 * Math.atan(k * Math.tan(f / 2)));
  /** The view through the path's camera at time t (as the screen shows it, the video's frame inside). */
  function pathView(t) { const c = pathOf().at(t); pe.vfov = c.fov; return viewFrom(c.eye, c.target, screenFov(c.fov)); }
  function pathMoved() { if (pe.look && !pe.moved) { pe.moved = true; pathUI(); } }
  function sortKeys() { pe.keys.sort((a, b) => a.t - b.t); const t0 = pe.keys[0]?.t || 0; if (t0) pe.keys.forEach((k) => { k.t -= t0; }); }

  function pathUI() {
    const secs = pathSecs(), n = pe.keys.length, ki = keyAt(pe.t), atEnd = n > 0 && pe.t >= secs - NEAR_KEY;
    $('pathTime').value = String(secs ? Math.round((pe.t / secs) * 1000) : 0);
    $('pathTime').disabled = n < 2;
    $('pathT').textContent = `${pe.t.toFixed(1)} / ${secs.toFixed(1)} s`;
    $('pathTicks').innerHTML = secs ? pe.keys.map((k, i) => `<i style="left:${(k.t / secs) * 100}%" class="${i === ki ? 'on' : ''}"></i>`).join('') : '';
    // ＋ adds a point (at the end: carries the shot on to the view now); Update moves the one shown
    $('pathAdd').hidden = !pe.look;
    $('pathAdd').textContent = n === 0 ? '＋ First point' : '＋ Point here';
    $('pathAdd').disabled = !(n === 0 || (pe.moved && (ki < 0 || atEnd)));
    $('pathSet').hidden = !(pe.look && ki >= 0 && pe.moved);
    $('pathSet').textContent = `✓ Update point ${ki + 1}`;
    $('pathDel').disabled = ki < 0;
    $('pathPlay').disabled = n < 2;
    $('pathPlay').textContent = pe.play ? '❚❚' : '▶';
    $('pathOverview').textContent = pe.look ? 'Overview' : 'Camera view';
    $('pathOverview').disabled = n < 1;
    $('pathZoomRow').hidden = !pe.look;
    const mm = mmOfFov(pe.vfov);
    $('pathZoom').value = String(Math.round((Math.log(mm / 14) / Math.log(200 / 14)) * 1000));
    $('pathMM').textContent = `${Math.round(mm)} mm`;
    $('pathEase').value = pe.ease;
    const sel = $('pathSecs'), opts = [5, 8, 10, 15, 20, 30, 45, 60];
    if (!opts.some((v) => Math.abs(v - secs) < 0.05) && secs > 0) opts.push(+secs.toFixed(1));
    sel.innerHTML = opts.sort((a, b) => a - b).map((v) => `<option value="${v}"${Math.abs(v - secs) < 0.05 ? ' selected' : ''}>${v} s</option>`).join('');
    sel.disabled = n < 2; $('pathEven').disabled = n < 3; $('pathClear').disabled = !n;
    $('pathHint').textContent = !n ? 'Move the view to where the shot starts (zoom with the lens), then ＋ First point.'
      : !pe.look ? 'The path seen from outside: the numbers are its points. Tap one to look through the camera there.'
      : n === 1 ? 'Now move the view to where the camera goes next, then ＋ Point here.'
      : pe.moved ? (atEnd ? `＋ carries the shot on to here; Update moves point ${ki + 1} here instead.` : ki >= 0 ? `Update moves point ${ki + 1} here.` : `＋ puts a point here, at ${pe.t.toFixed(1)} s.`)
      : 'Drag the timeline to look along the shot; move the view or zoom anywhere on it, then ＋. ▶ plays it.';
    drawPathOverlay();
  }
  function showPathEditor(on) {
    stopPathPlay();
    pe.open = on;
    $('v3Path').hidden = !on;
    els.root.classList.toggle('v3-pathing', on);
    barSize();
    if (on) {
      showVideo(false); showOpts(false);
      pe.back = snap(); pe.look = true; pe.moved = false;
      $('pathShape').value = $('vidShape').value;
      if (pe.keys.length) { pe.t = Math.min(pe.t, pathSecs()); setView(pathView(pe.t)); }
      else { pe.t = 0; pe.vfov = FOV; view.fov = screenFov(FOV); } // (a new path: the video's lens the view's usual one)
      pathUI(); draw();
    } else {
      // (back to the view from before, with the usual lens)
      if (pe.back) setView(pe.back);
      draw(); drawPathOverlay();
      $('vidPathOpt').disabled = pe.keys.length < 2;
      if (pe.keys.length >= 2) $('vidMove').value = 'path';
      showVideo(true);
    }
  }
  /** Look along the path at time t (or, in the overview, put its camera mark there). */
  function pathSeek(t) {
    pe.t = Math.min(pathSecs(), Math.max(0, t));
    if (pe.look && pe.keys.length) { setView(pathView(pe.t)); pe.moved = false; }
    pathUI(); draw();
  }
  $('pathTime').addEventListener('input', (e) => {
    stopPathPlay();
    const secs = pathSecs();
    let t = (+e.target.value / 1000) * secs;
    // (near a point: onto it)
    const k = pe.keys.find((q) => Math.abs(q.t - t) < secs * 0.02);
    if (k) t = k.t;
    pathSeek(t);
  });
  $('pathAdd').addEventListener('click', () => {
    const V = snap(), key = { t: 0, eye: toMap(viewEye(V)), target: toMap(V.target), fov: pe.vfov };
    if (pe.keys.length && !pe.moved) return;
    const secs = pathSecs();
    if (!pe.keys.length) key.t = 0;
    else if (pe.t >= secs - NEAR_KEY) {
      // (carried on past the end: the time it takes at an easy pace for how far the camera moved)
      const last = pe.keys.at(-1), d = Math.hypot(...key.eye.map((v, j) => v - last.eye[j])) + 0.5 * Math.hypot(...key.target.map((v, j) => v - last.target[j]));
      const zoomed = Math.abs(Math.log(mmOfFov(key.fov) / mmOfFov(last.fov)));
      key.t = secs + Math.min(6, Math.max(1.5, d / Math.max(1, (model?.span || 100) * 0.15) + zoomed * 1.5));
    } else key.t = pe.t;
    pe.keys.push(key);
    sortKeys();
    pe.t = key.t; pe.moved = false;
    pathUI();
  });
  $('pathSet').addEventListener('click', () => {
    const ki = keyAt(pe.t);
    if (ki < 0) return;
    const V = snap();
    pe.keys[ki] = { t: pe.keys[ki].t, eye: toMap(viewEye(V)), target: toMap(V.target), fov: pe.vfov };
    pe.t = pe.keys[ki].t; pe.moved = false;
    pathUI();
  });
  $('pathDel').addEventListener('click', () => {
    const ki = keyAt(pe.t);
    if (ki < 0) return;
    pe.keys.splice(ki, 1);
    sortKeys();
    pathSeek(Math.min(pe.t, pathSecs()));
  });
  $('pathZoom').addEventListener('input', (e) => {
    stopPathPlay();
    const mm = 14 * Math.pow(200 / 14, +e.target.value / 1000);
    pe.vfov = fovOfMM(mm); view.fov = screenFov(pe.vfov);
    $('pathMM').textContent = `${Math.round(mm)} mm`;
    pathMoved(); draw();
  });
  $('pathEase').addEventListener('change', (e) => { pe.ease = e.target.value; pathSeek(pe.t); });
  $('pathSecs').addEventListener('change', (e) => {
    const secs = pathSecs(), to = +e.target.value;
    if (!(secs > 0) || !(to > 0)) return;
    pe.keys.forEach((k) => { k.t *= to / secs; });
    pathSeek(pe.t * (to / secs));
  });
  $('pathEven').addEventListener('click', () => {
    const ki = keyAt(pe.t);
    pe.keys = evenTimes(pe.keys);
    pathSeek(ki >= 0 ? pe.keys[ki].t : pe.t);
  });
  $('pathClear').addEventListener('click', () => {
    if (!confirm('Clear the camera path?')) return;
    pe.keys = []; pe.t = 0; pe.look = true; pe.moved = false;
    pathUI(); draw();
  });
  $('pathDone').addEventListener('click', () => showPathEditor(false));
  $('pathMoreBtn').addEventListener('click', () => {
    const on = $('pathMore').hidden;
    $('pathMore').hidden = !on; $('pathMoreBtn').setAttribute('aria-expanded', String(on)); barSize();
  });
  // the video's shape (the frame marked on the screen): the lens of the video kept
  $('pathShape').addEventListener('change', (e) => {
    $('vidShape').value = e.target.value;
    if (pe.look) view.fov = screenFov(pe.vfov);
    pathUI(); draw();
  });
  // (the model above the bar while the path is edited: the middle of the picture is the middle of what shows)
  function barSize() {
    const h = pe.open ? $('v3Path').offsetHeight : 0;
    els.root.style.setProperty('--v3-pathbar', `${h}px`);
  }
  // (the frame on the screen changes with the bar's height: the video's lens kept)
  new ResizeObserver(() => { if (pe.open) { barSize(); if (pe.look) view.fov = screenFov(pe.vfov, guideAfter()); draw(); } }).observe($('v3Path'));
  // (the guide once the canvas has taken the new bar height: reckoned from the root's size)
  function guideAfter() {
    const w = canvas.clientWidth || 1, h = Math.max(1, els.root.clientHeight - (pe.open ? $('v3Path').offsetHeight : 0)), a = VID_ASPECT[$('vidShape').value] || w / h;
    return h / (a >= w / h ? w / a : h);
  }
  $('pathOverview').addEventListener('click', () => {
    stopPathPlay();
    if (!pe.look) { pe.look = true; pathSeek(pe.t); return; }
    pe.look = false; pe.moved = false;
    // (the whole path and what it looks at in view, from above and to one side)
    const L = localKeys(), pts = L.flatMap((k) => [k.eye, k.target]);
    const lo = [0, 1, 2].map((j) => Math.min(...pts.map((p) => p[j]))), hi = [0, 1, 2].map((j) => Math.max(...pts.map((p) => p[j])));
    const c = lo.map((v, j) => (v + hi[j]) / 2), r = Math.max(model.span * 0.3, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2);
    const aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight) || 1;
    setView({ target: c, dist: (r * 1.25) / (Math.tan(FOV / 2) * Math.min(1, aspect)), yaw: view.yaw, pitch: (55 * Math.PI) / 180, fov: FOV });
    pathUI(); draw();
  });
  function stopPathPlay() {
    if (!pe.play) return;
    pe.play = 0;
    if ($('pathPlay')) $('pathPlay').textContent = '▶';
  }
  $('pathPlay').addEventListener('click', () => {
    if (pe.play) { stopPathPlay(); pathUI(); return; }
    if (pe.keys.length < 2) return;
    const secs = pathSecs(), start = pe.t >= secs - 1e-6 ? 0 : pe.t, t0 = performance.now(), id = (pe.seq = (pe.seq || 0) + 1);
    pe.play = id; pe.moved = false;
    const step = () => {
      if (pe.play !== id || !open) return;
      const t = start + (performance.now() - t0) / 1000;
      pe.t = Math.min(secs, t);
      if (pe.look) setView(pathView(pe.t));
      pathUI(); draw();
      if (t >= secs) { stopPathPlay(); pathUI(); return; }
      requestAnimationFrame(step);
    };
    pathUI();
    requestAnimationFrame(step);
  });
  // a touch on the model stops playing; in the overview a tap on a point looks through it
  let tapAt = null;
  canvas.addEventListener('pointerdown', (ev) => { if (pe.open) { stopPathPlay(); tapAt = [ev.offsetX, ev.offsetY]; } });
  canvas.addEventListener('pointerup', (ev) => {
    if (!pe.open || !tapAt || Math.hypot(ev.offsetX - tapAt[0], ev.offsetY - tapAt[1]) > 8) return;
    tapAt = null;
    if (pe.look) return;
    const hit = pathMarks().find((m) => Math.hypot(m.x - ev.offsetX, m.y - ev.offsetY) < 22);
    if (hit) { pe.look = true; pathSeek(pe.keys[hit.i].t); }
  });

  /** Where the path's points are on the screen now (css px): [{ i, x, y }]. */
  function pathMarks() {
    if (!model || !pe.keys.length) return [];
    const w = canvas.clientWidth, h = canvas.clientHeight, { vp } = viewMatrix(view, w, h);
    return localKeys().map((k, i) => { const p = project(vp, k.eye, w, h); return p && { i, ...p }; }).filter(Boolean);
  }
  function project(m, p, w, h) {
    const cw = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    if (!(cw > 1e-3)) return null;
    const x = (m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / cw, y = (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / cw;
    return { x: (x * 0.5 + 0.5) * w, y: (0.5 - y * 0.5) * h };
  }
  /** The path drawn over the model while it is edited (on the screen only, never in the video). */
  function drawPathOverlay() {
    const cv = $('v3PathOverlay');
    if (!cv) return;
    const show = pe.open && !!model && (pe.keys.length > 0 || pe.look);
    cv.hidden = !show;
    if (!show) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1), w = canvas.clientWidth, h = canvas.clientHeight;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    const g = cv.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    if (pe.look) {
      // the video's frame: outside it dimmed, its edge and thirds marked
      const r = guide();
      g.fillStyle = 'rgba(0,0,0,.45)';
      g.fillRect(0, 0, w, r.y); g.fillRect(0, r.y + r.h, w, h - r.y - r.h); g.fillRect(0, r.y, r.x, r.h); g.fillRect(r.x + r.w, r.y, w - r.x - r.w, r.h);
      g.strokeStyle = 'rgba(255,255,255,.8)'; g.lineWidth = 1; g.strokeRect(r.x + 0.5, r.y + 0.5, r.w - 1, r.h - 1);
      g.strokeStyle = 'rgba(255,255,255,.22)'; g.beginPath();
      for (const f of [1 / 3, 2 / 3]) { g.moveTo(r.x + r.w * f, r.y); g.lineTo(r.x + r.w * f, r.y + r.h); g.moveTo(r.x, r.y + r.h * f); g.lineTo(r.x + r.w, r.y + r.h * f); }
      g.stroke();
    }
    if (!pe.keys.length) return;
    const { vp } = viewMatrix(view, w, h), P = pathOf(), secs = P.secs;
    const line = (pts, style, width, dash = []) => {
      g.strokeStyle = style; g.lineWidth = width; g.setLineDash(dash); g.beginPath();
      let on = false;
      for (const q of pts) { if (!q) { on = false; continue; } if (on) g.lineTo(q.x, q.y); else g.moveTo(q.x, q.y); on = true; }
      g.stroke(); g.setLineDash([]);
    };
    const N = Math.max(2, Math.min(400, Math.round(secs * 20)));
    const samples = Array.from({ length: N + 1 }, (_, i) => P.at((i / N) * secs));
    // what it looks at (faint, dashed), then the camera's way (with a dark edge to read on any ground)
    line(samples.map((c) => project(vp, c.target, w, h)), 'rgba(255,214,102,.55)', 1.5, [4, 5]);
    const way = samples.map((c) => project(vp, c.eye, w, h));
    line(way, 'rgba(0,0,0,.55)', 5);
    line(way, '#ffffff', 2.5);
    // the camera at the time shown (in the overview), looking where it looks
    if (!pe.look && secs >= 0) {
      const c = P.at(pe.t), a = project(vp, c.eye, w, h), b = project(vp, c.target, w, h);
      if (a && b) line([a, b], 'rgba(255,214,102,.9)', 2);
      if (a) { g.fillStyle = '#ffd666'; g.beginPath(); g.arc(a.x, a.y, 7, 0, 2 * Math.PI); g.fill(); g.strokeStyle = '#000'; g.lineWidth = 1.5; g.stroke(); }
    }
    // the points, numbered
    const ki = keyAt(pe.t);
    g.font = '600 12px system-ui, sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
    for (const m of pathMarks()) {
      g.fillStyle = m.i === ki ? '#1e88e5' : 'rgba(10,14,16,.85)';
      g.strokeStyle = '#fff'; g.lineWidth = 2;
      g.beginPath(); g.arc(m.x, m.y, 11, 0, 2 * Math.PI); g.fill(); g.stroke();
      g.fillStyle = '#fff'; g.fillText(String(m.i + 1), m.x, m.y + 0.5);
    }
  }
  $('vidPathEdit').addEventListener('click', () => {
    const k = $('vidMove').value;
    if (k !== 'path') {
      // (a move as a path to change: its points every second and a half)
      let P;
      try { P = videoPath(); } catch (e) { setStatus(e.message); return; }
      if (pe.keys.length && !confirm('Replace the camera path with this move as points?')) { showPathEditor(true); return; }
      pe.keys = pathFromMove(P, view.fov || FOV).map((q) => ({ ...q, eye: toMap(q.eye), target: toMap(q.target) }));
      pe.t = 0;
    }
    showPathEditor(true);
  });

  /** How the view is set up (kept in a project file): what shows, the colours, and where it looks from. */
  function state() {
    const o = model?.origin || [0, 0];
    return {
      open, show: view.show, colour: view.colour, exag: view.exag,
      ...(model ? { target: [view.target[0] + o[0], view.target[1] + o[1], view.target[2]], dist: view.dist, yaw: view.yaw, pitch: view.pitch, fov: view.fov } : {}),
      ...(pe.keys.length ? { path: { keys: pe.keys.map((k) => ({ t: k.t, eye: k.eye.slice(), target: k.target.slice(), fov: k.fov })), ease: pe.ease } } : {}),
    };
  }
  /** Take up a saved view (state()): what shows now, where it looks from once the model is in. */
  function applyState(st) {
    if (!st) return;
    if (['mesh', 'points', 'splats'].includes(st.show)) setShow(st.show);
    if (['photo', 'plain', 'height'].includes(st.colour)) { view.colour = st.colour; $('v3Colour').value = st.colour; }
    if (st.exag >= 1 && st.exag <= 5) { view.exag = st.exag; $('v3Exag').value = String(st.exag); $('v3ExagVal').textContent = `×${st.exag}`; }
    restore = Array.isArray(st.target) && [st.dist, st.yaw, st.pitch, ...st.target].every(Number.isFinite) ? st : null;
    const ok = (k) => Number.isFinite(k?.t) && Number.isFinite(k.fov) && [k.eye, k.target].every((p) => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite));
    if (Array.isArray(st.path?.keys) && st.path.keys.every(ok)) {
      pe.keys = st.path.keys.map((k) => ({ t: k.t, eye: k.eye.slice(), target: k.target.slice(), fov: k.fov }));
      pe.ease = st.path.ease === 'stop' ? 'stop' : 'glide';
      sortKeys(); pe.t = 0;
      $('vidPathOpt').disabled = pe.keys.length < 2;
    }
  }

  async function openView(st = null) {
    const project = getProject(), meshFile = !!project?.splatFile?.placed?.mesh, file = !!project?.splatFile?.placed && !meshFile, scan = !!project?.scan || file;
    if (!scan && !meshFile && (!project?.map || !project.recon)) return;
    if (st) { freeGPU(); model = null; applyState(st); }
    // (a phone scan: no surface, nor its settings; Photoreal, its card offering to make the splats)
    els.root.classList.toggle('v3-scan', scan);
    els.root.classList.toggle('v3-file', file);
    els.root.classList.toggle('v3-model', meshFile);
    if (meshFile) view.show = 'mesh';
    // (never something slow made by itself: Photoreal only where splats are made, or training)
    if (scan && view.show === 'mesh') setShow('splats');
    else if (view.show === 'splats' && !scan) {
      const any = Object.keys(SPLATS).some((q) => splatMade(project, q, false) || splatMade(project, q, true));
      if (!any && !splatTraining(project)) setShow('mesh');
    }
    setShow(view.show);
    splatDismissed = false;
    showOpts(false);
    hint();
    open = true;
    els.root.hidden = false;
    document.body.classList.add('v3-open');
    $('v3Close').focus({ preventScroll: true });
    showMsg('');
    $('v3Detail').value = detail.get();
    const sp = scan || view.show === 'splats';
    $('v3DownloadText').textContent = sp ? 'Download splats' : meshFile ? 'Download file' : 'Download 3D model';
    $('v3Download').title = sp ? 'Download the splats (.ply)' : meshFile ? 'The model file as it was opened' : 'Download the 3D model (the format chosen with the downloads)';
    $('v3Method').value = method.get();
    const hasDense = scan || meshFile || !!project.recon.dense || resolveMethod(project, method.get()) === 'full';
    showBtns.forEach((b) => { if (b.dataset.v3show === 'points') b.textContent = hasDense ? 'Points' : 'Tie points'; });
    if (!(await setupGPU())) return;
    load();
  }
  function close() {
    if(regions.busy()){regions.close();return;}
    if (!open) return;
    showOpts(false); $('v3Make').hidden = true;
    stopPreview(); stopRec(false); vid.cancel = true; showVideo(false);
    if (pe.open) { pe.open = false; stopPathPlay(); $('v3Path').hidden = true; els.root.classList.remove('v3-pathing'); drawPathOverlay(); }
    site.close();regions.close();environment.off();objects.close(); measures.close(); pointView = null;
    open = false; loading++;
    els.root.hidden = true;
    document.body.classList.remove('v3-open');
  }
  /** Free the GPU copies (a new map). */
  function forget() { freeGPU(); splatting = making = null; model = null; }

  // Release the duplicated rendering buffers while the archive is written.
  // The project still owns the trained arrays and the camera stays in place.
  function pauseForSave() {
    if (!G?.splats || videoBusy || making) return;
    const g = G;
    dropSplats(g.splats);
    g.splats = null;
    if (open) { showOpts(false); draw(); }
    return () => {
      if (open && G === g && view.show === 'splats') loadSplats();
    };
  }
  /**
   * A picture of the view as it is now, w × h (the same lens, so a wider shape shows more round the
   * sides): a JPEG Blob, or null (no GPU yet, nothing in view, or a video being made).
   */
  async function snapshot(w = 640, h = 480, quality = 0.82) {
    if (!open || !dev || !model || !G || videoBusy) return null;
    let T = null;
    try {
      T = videoTargets(w, h);
      const px = toRGBA(await renderFrame(T, { ...view, target: view.target.slice() }));
      const c = document.createElement('canvas');
      c.width = w; c.height = h;
      c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(px.buffer, px.byteOffset, w * h * 4), w, h), 0, 0);
      const b = await new Promise((res) => c.toBlob(res, 'image/jpeg', quality));
      c.width = c.height = 0;
      return b;
    } catch (e) { console.warn('No picture of the view', e); return null; } finally { T?.destroy(); }
  }

  return { attachPointView, open: openView, close, forget, pauseForSave, state, snapshot, get isOpen() { return open; } };
}

export { DETAIL };
