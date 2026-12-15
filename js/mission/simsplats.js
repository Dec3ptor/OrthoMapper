// Gaussian splats in the flight simulator (WebGL 2; the 3D view draws them with WebGPU, viewer3d.js,
// with the same maths): each splat a little ellipse facing the eye, its size and turn from its 3D
// shape seen from there, drawn furthest first. The order is worked out off the page's thread
// (splatsort.js), one worker for each view (the main one and the small one), so the picture never
// waits for it: each view draws with its last order meanwhile. Colours are each splat's own
// (without the angle term the 3D view adds).
import { SF, quatRot, sigmoid } from '../splat.js';

const TW = 4096; // texels a row of the data texture; three a splat

const VS = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
in uint aIdx;
uniform sampler2D uData;
uniform mat4 uView, uProj;
uniform vec4 uPx; // focal (px), viewport w, h, (unused)
uniform float uDz;
out vec4 vC; out vec2 vQ;
ivec2 at(uint i, uint k) { uint t = i * 3u + k; return ivec2(int(t % ${TW}u), int(t / ${TW}u)); }
void main() {
  vec2 corner[4] = vec2[4](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(1.0, 1.0));
  vec2 q = corner[gl_VertexID];
  gl_Position = vec4(0.0, 0.0, 2.0, 1.0); vC = vec4(0.0); vQ = q;
  vec4 a = texelFetch(uData, at(aIdx, 0u), 0), s0 = texelFetch(uData, at(aIdx, 1u), 0), s1 = texelFetch(uData, at(aIdx, 2u), 0);
  if (a.w * 255.0 <= 1.0) return;
  vec3 p = a.xyz + vec3(0.0, 0.0, uDz);
  vec3 t = (uView * vec4(p, 1.0)).xyz;
  float d = -t.z;
  if (d < 0.05) return;
  vec4 clip = uProj * vec4(t, 1.0);
  float f = uPx.x;
  vec3 J0 = vec3(f / d, 0.0, f * t.x / (d * d));
  vec3 J1 = vec3(0.0, f / d, f * t.y / (d * d));
  vec3 W0 = vec3(uView[0].x, uView[1].x, uView[2].x);
  vec3 W1 = vec3(uView[0].y, uView[1].y, uView[2].y);
  vec3 W2 = vec3(uView[0].z, uView[1].z, uView[2].z);
  vec3 T0 = J0.x * W0 + J0.y * W1 + J0.z * W2;
  vec3 T1 = J1.x * W0 + J1.y * W1 + J1.z * W2;
  vec3 S0 = vec3(s0.x, s0.y, s0.z), S1 = vec3(s0.y, s0.w, s1.x), S2 = vec3(s0.z, s1.x, s1.y);
  vec3 ST0 = vec3(dot(S0, T0), dot(S1, T0), dot(S2, T0));
  vec3 ST1 = vec3(dot(S0, T1), dot(S1, T1), dot(S2, T1));
  float A0 = dot(T0, ST0), B = dot(T0, ST1), C0 = dot(T1, ST1);
  float A = A0 + 0.3, C = C0 + 0.3;
  float op = a.w;
  float m = s1.z * d / f;
  if (m > 2.0) { float e = 1.2 / (m * m); op *= sqrt(max(0.0, (A0 + e) * (C0 + e) - B * B) / max(1e-12, A * C - B * B)); }
  if (op * 255.0 <= 1.0) return;
  float k = min(3.0, sqrt(2.0 * log(op * 255.0)));
  float mid = 0.5 * (A + C), disc = sqrt(max(0.0, mid * mid - (A * C - B * B)));
  float l1 = mid + disc, l2 = max(0.1, mid - disc);
  if (l1 > 4.0e5) return;
  vec2 v1 = vec2(B, l1 - A);
  if (dot(v1, v1) < 1e-12) v1 = vec2(1.0, 0.0);
  v1 = normalize(v1);
  vec2 v2 = vec2(-v1.y, v1.x);
  vec2 off = q.x * k * sqrt(l1) * v1 + q.y * k * sqrt(l2) * v2;
  vec2 ndc = clip.xy / clip.w;
  float reach = k * sqrt(l1) / (0.5 * min(uPx.y, uPx.z));
  if (abs(ndc.x) > 1.0 + reach || abs(ndc.y) > 1.0 + reach) return;
  vQ = q * (k / 3.0);
  gl_Position = vec4(clip.xy + off / (0.5 * uPx.yz) * clip.w, clip.zw);
  uint c = uint(s1.w);
  vC = vec4(float((c >> 16u) & 255u) / 255.0, float((c >> 8u) & 255u) / 255.0, float(c & 255u) / 255.0, op);
}`;
const FS = `#version 300 es
precision highp float;
in vec4 vC; in vec2 vQ; out vec4 o;
void main() {
  float al = min(0.99, vC.a * exp(-4.5 * dot(vQ, vQ)));
  if (al < 0.00392) discard;
  o = vec4(vC.rgb * al, al);
}`;

function compile(gl, vs, fs) {
  const sh = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

/**
 * Splats (S: SF floats each, n; positions in their own east-north-up frame) moved into the
 * simulator's frame: to(x, y) → [x, y] there (over a site's size: a turn and a shift, worked out from
 * three points), heights as they are (the layer's dz, at draw time, moves them to the ground's).
 * Returns the data to draw and the centres to sort: { data (Float32Array, 12 a splat), xyz, n, box }.
 */
export function splatsInFrame(S, n, to) {
  let ox = 0, oy = 0;
  for (let i = 0; i < n; i++) { ox += S[i * SF] / n; oy += S[i * SF + 1] / n; }
  const p0 = to(ox, oy), px = to(ox + 100, oy), py = to(ox, oy + 100);
  const a = (px[0] - p0[0]) / 100, b = (py[0] - p0[0]) / 100, c = (px[1] - p0[1]) / 100, d = (py[1] - p0[1]) / 100;
  const data = new Float32Array(Math.ceil((3 * n) / TW) * TW * 4), xyz = new Float32Array(3 * n), R = new Float64Array(9);
  const box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++) {
    const o = i * SF, X = S[o] - ox, Y = S[o + 1] - oy;
    const x = p0[0] + a * X + b * Y, y = p0[1] + c * X + d * Y, z = S[o + 2];
    quatRot(S[o + 8], S[o + 9], S[o + 10], S[o + 11], R);
    const e0 = Math.exp(S[o + 4]), e1 = Math.exp(S[o + 5]), e2 = Math.exp(S[o + 6]);
    // M = L · R · diag(e), L the frame's turn (2 × 2, z kept); Σ = M Mᵀ
    const r0 = [R[0] * e0, R[1] * e1, R[2] * e2], r1 = [R[3] * e0, R[4] * e1, R[5] * e2], r2 = [R[6] * e0, R[7] * e1, R[8] * e2];
    const m0 = [a * r0[0] + b * r1[0], a * r0[1] + b * r1[1], a * r0[2] + b * r1[2]];
    const m1 = [c * r0[0] + d * r1[0], c * r0[1] + d * r1[1], c * r0[2] + d * r1[2]];
    const dt = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const col = (Math.round(Math.min(1, Math.max(0, S[o + 12])) * 255) << 16) | (Math.round(Math.min(1, Math.max(0, S[o + 13])) * 255) << 8) | Math.round(Math.min(1, Math.max(0, S[o + 14])) * 255);
    data.set([x, y, z, sigmoid(S[o + 3]), dt(m0, m0), dt(m0, m1), dt(m0, r2), dt(m1, m1), dt(m1, r2), dt(r2, r2), S[o + 7] < 0 ? -S[o + 7] : 0, col], 12 * i);
    xyz[3 * i] = x; xyz[3 * i + 1] = y; xyz[3 * i + 2] = z;
    if (x < box[0]) box[0] = x; if (y < box[1]) box[1] = y; if (z < box[2]) box[2] = z;
    if (x > box[3]) box[3] = x; if (y > box[4]) box[4] = y; if (z > box[5]) box[5] = z;
  }
  return { data, xyz, n, box };
}

/** The splats on the GPU, with a sort for each view (key: 'main', 'inset'). */
export function splatLayer(gl, { data, xyz, n }) {
  const prog = compile(gl, VS, FS);
  const U = Object.fromEntries(['uData', 'uView', 'uProj', 'uPx', 'uDz'].map((k) => [k, gl.getUniformLocation(prog, k)]));
  const aIdx = gl.getAttribLocation(prog, 'aIdx');
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, TW, data.length / (4 * TW), 0, gl.RGBA, gl.FLOAT, data);
  const views = new Map();
  let onSorted = () => {};
  const view = (key) => {
    if (views.has(key)) return views.get(key);
    const V = { buf: gl.createBuffer(), ready: false, busy: false, next: null, spare: null, key: '', worker: null };
    gl.bindBuffer(gl.ARRAY_BUFFER, V.buf);
    gl.bufferData(gl.ARRAY_BUFFER, n * 4, gl.DYNAMIC_DRAW);
    try {
      V.worker = new Worker(new URL('../splatsort.js', import.meta.url), { type: 'module' });
      V.worker.postMessage({ xyz: xyz.slice(), n });
      V.worker.onmessage = ({ data: m }) => {
        if (!V.buf) return;
        gl.bindBuffer(gl.ARRAY_BUFFER, V.buf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, m.ord, 0, n);
        V.spare = m.ord; V.busy = false; V.ready = true;
        if (V.next && V.next.key !== V.key) sort(V, V.next);
        V.next = null;
        onSorted();
      };
      V.worker.onerror = (ev) => { ev.preventDefault?.(); V.worker?.terminate(); V.worker = null; V.busy = false; };
    } catch { V.worker = null; }
    views.set(key, V);
    return V;
  };
  // (no worker: an order by height, highest last, as a rough stand-in from above)
  const fallback = () => { const o = new Uint32Array(n); for (let i = 0; i < n; i++) o[i] = i; o.sort((p, q) => xyz[3 * p + 2] - xyz[3 * q + 2]); return o; };
  function sort(V, want) {
    if (!V.worker) {
      if (!V.ready) { gl.bindBuffer(gl.ARRAY_BUFFER, V.buf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, fallback()); V.ready = true; }
      return;
    }
    if (V.busy) { V.next = want; return; }
    V.busy = true; V.key = want.key;
    const buf = V.spare; V.spare = null;
    V.worker.postMessage({ eye: want.eye, fwd: want.fwd, key: want.key, buf }, buf ? [buf.buffer] : []);
  }
  return {
    n,
    set onSorted(fn) { onSorted = fn; },
    /** Draw for a view (key) from eye (in the sim's frame), looking along fwd; dz: heights to the sim's. */
    draw(key, { view: Vm, proj, eye, fwd, fov }, vpW, vpH, dz) {
      const V = view(key);
      // sort again once the eye has moved or turned enough (by the splats' frame: less dz)
      const e = [eye[0], eye[1], eye[2] - dz];
      const step = 0.5, k = `${Math.round(e[0] / step)},${Math.round(e[1] / step)},${Math.round(e[2] / step)},${Math.round(fwd[0] * 60)},${Math.round(fwd[1] * 60)},${Math.round(fwd[2] * 60)}`;
      if (k !== V.key && !(V.busy && V.next?.key === k)) sort(V, { eye: e, fwd, key: k });
      if (!V.ready) return false;
      gl.useProgram(prog);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(U.uData, 1);
      gl.uniformMatrix4fv(U.uView, false, Vm); gl.uniformMatrix4fv(U.uProj, false, proj);
      gl.uniform4f(U.uPx, vpH / 2 / Math.tan(fov / 2), vpW, vpH, 0); gl.uniform1f(U.uDz, dz);
      gl.bindBuffer(gl.ARRAY_BUFFER, V.buf);
      gl.enableVertexAttribArray(aIdx); gl.vertexAttribIPointer(aIdx, 1, gl.UNSIGNED_INT, 0, 0); gl.vertexAttribDivisor(aIdx, 1);
      gl.depthMask(false); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(true);
      gl.vertexAttribDivisor(aIdx, 0); gl.disableVertexAttribArray(aIdx);
      gl.activeTexture(gl.TEXTURE0);
      return true;
    },
    dispose() {
      for (const V of views.values()) { V.worker?.terminate(); gl.deleteBuffer(V.buf); V.buf = null; }
      views.clear(); gl.deleteTexture(tex); gl.deleteProgram(prog);
    },
  };
}
