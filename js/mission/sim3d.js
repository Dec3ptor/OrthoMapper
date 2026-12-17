// The flight simulator's 3D view: the mission flown over the real ground (heights from the online
// elevation tiles, with satellite pictures or the street map on top), the route, the drone, what
// its camera sees, and where each photo lands. WebGL 2, so it runs in any current browser,
// phones included. The flight itself comes from flightsim.js. Your own map can be the ground where it
// covers: this project's map and surface (or its full 3D model), or GeoTIFF files (site.js).
import { simulate, replay, footprint, cameraAxes, rayGround, localFrame } from './flightsim.js';
import { siteFromFiles, fitOffset } from './site.js';
import { splatsInFrame, splatLayer } from './simsplats.js';
import { terrariumDem } from './terrain.js';
import { lidarGround } from '../lidar.js';
import { SURROUNDINGS, tileZoom, loadTiles } from '../scene3d.js';

const D2R = Math.PI / 180, FOV = 50 * D2R;
const COLORS = ['#ff3d00', '#2979ff', '#00c853', '#d500f9', '#ffab00', '#00b8d4'];
const SPEEDS = [1, 2, 5, 10, 20, 50];
const hex = (h, a = 1) => [parseInt(h.slice(1, 3), 16) / 255, parseInt(h.slice(3, 5), 16) / 255, parseInt(h.slice(5, 7), 16) / 255, a];
const clock = (x) => {
  const r = Math.max(0, Math.round(x)), ss = String(r % 60).padStart(2, '0');
  return r >= 3600 ? `${Math.floor(r / 3600)}:${String(Math.floor(r / 60) % 60).padStart(2, '0')}:${ss}` : `${Math.floor(r / 60)}:${ss}`;
};
// metres between two [lat, lon] (close enough for a few km)
const metres = (a, b) => Math.hypot((a[0] - b[0]) * 111320, (a[1] - b[1]) * 111320 * Math.cos(a[0] * D2R));
// a take-off point further than this from every waypoint is not this mission's (one left from another area)
const FAR_HOME = 5000;
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const fmt = (n, d = 0) => (n == null || !Number.isFinite(n) ? '–' : (Math.round(n * 10 ** d) / 10 ** d || 0).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));

// ---------------- matrices (column-major, as WebGL wants) ----------------
function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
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
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
    o[c * 4 + r] = s;
  }
  return o;
}
const IDENT = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const lift = (dz) => new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, dz, 1]);

// ---------------- shaders ----------------
const TERRAIN_VS = `#version 300 es
in vec3 aPos; in vec2 aUV; uniform mat4 uMVP; out vec2 vUV; out vec3 vW;
void main() { vUV = aUV; vW = aPos; gl_Position = uMVP * vec4(aPos, 1.0); }`;
const TERRAIN_FS = `#version 300 es
precision highp float;
in vec2 vUV; in vec3 vW; uniform sampler2D uTex; uniform int uMode; uniform vec3 uSun; out vec4 o;
void main() {
  vec3 n = normalize(cross(dFdx(vW), dFdy(vW)));
  if (n.z < 0.0) n = -n;
  float l = clamp(dot(n, uSun), 0.0, 1.0);
  vec3 c;
  if (uMode == 0) c = texture(uTex, vUV).rgb * (0.8 + 0.28 * l);
  else {
    vec2 q = vW.xy / 10.0, g = abs(fract(q - 0.5) - 0.5) / max(fwidth(q), vec2(1e-4));
    float line = 1.0 - min(min(g.x, g.y), 1.0);
    c = mix(vec3(0.6, 0.65, 0.58) * (0.5 + 0.55 * l), vec3(0.3, 0.36, 0.34), line * 0.6);
  }
  o = vec4(c, 1.0);
}`;
const LINE_VS = `#version 300 es
in vec2 aCorner; in vec3 aA; in vec3 aB; in vec4 aCol; in float aS;
uniform mat4 uMVP; uniform vec2 uHalf; uniform float uWidth; uniform float uS; uniform float uFade;
out vec4 vCol;
void main() {
  vec4 pa = uMVP * vec4(aA, 1.0), pb = uMVP * vec4(aB, 1.0);
  float e = 1e-3;
  vCol = aCol;
  if (pa.w < e && pb.w < e) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  if (pa.w < e) pa = mix(pa, pb, (e - pa.w) / (pb.w - pa.w));
  if (pb.w < e) pb = mix(pb, pa, (e - pb.w) / (pa.w - pb.w));
  vec2 sa = pa.xy / pa.w * uHalf, sb = pb.xy / pb.w * uHalf, d = sb - sa;
  float l = length(d);
  d = l > 1e-4 ? d / l : vec2(1.0, 0.0);
  vec4 p = aCorner.x < 0.5 ? pa : pb;
  p.xy += vec2(-d.y, d.x) * aCorner.y * uWidth * 0.5 / uHalf * p.w;
  p.z -= 0.0003 * p.w;
  gl_Position = p;
  if (aS > uS) vCol.a *= uFade;
}`;
const FLAT_FS = `#version 300 es
precision highp float; in vec4 vCol; out vec4 o; void main() { if (vCol.a <= 0.0) discard; o = vCol; }`;
const POINT_VS = `#version 300 es
in vec3 aPos; in vec4 aCol; in float aSize; in float aT; uniform mat4 uMVP; uniform float uDpr; uniform float uT; out vec4 vCol;
void main() {
  gl_Position = uMVP * vec4(aPos, 1.0); gl_Position.z -= 0.0006 * gl_Position.w;
  gl_PointSize = aSize * uDpr; vCol = aCol; if (aT > uT) vCol.a *= 0.4;
}`;
const POINT_FS = `#version 300 es
precision highp float; in vec4 vCol; out vec4 o;
void main() { vec2 q = gl_PointCoord * 2.0 - 1.0; float r = dot(q, q); if (r > 1.0) discard; o = vec4(r > 0.5 ? vec3(0.06) : vCol.rgb, vCol.a); }`;
const SOLID_VS = `#version 300 es
in vec3 aPos; in vec4 aCol; in float aT; uniform mat4 uMVP; uniform mat4 uModel; uniform float uT; out vec4 vCol;
void main() { gl_Position = uMVP * uModel * vec4(aPos, 1.0); vCol = aCol; if (aT > uT) vCol.a = 0.0; }`;

function program(gl, vs, fs) {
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
  const u = {}, a = {};
  for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; i++) { const x = gl.getActiveUniform(p, i); u[x.name] = gl.getUniformLocation(p, x.name); }
  for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_ATTRIBUTES); i < n; i++) { const x = gl.getActiveAttrib(p, i); a[x.name] = gl.getAttribLocation(p, x.name); }
  return { p, u, a };
}

// ---------------- the drone, as triangles (metres, x right, y forward, z up) ----------------
function droneMesh() {
  const v = [];
  const tri = (a, b, c, col) => { for (const q of [a, b, c]) v.push(q[0], q[1], q[2], ...col, -1); };
  const quad = (a, b, c, d, col) => { tri(a, b, c, col); tri(a, c, d, col); };
  const box = (cx, cy, cz, sx, sy, sz, col) => {
    const x0 = cx - sx / 2, x1 = cx + sx / 2, y0 = cy - sy / 2, y1 = cy + sy / 2, z0 = cz - sz / 2, z1 = cz + sz / 2;
    const top = col.map((c, i) => (i < 3 ? Math.min(1, c * 1.25) : c)), side = col.map((c, i) => (i < 3 ? c * 0.8 : c));
    quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], top);
    quad([x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], side);
    quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], side);
    quad([x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1], side);
    quad([x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1], col);
    quad([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], col);
  };
  const grey = [0.62, 0.66, 0.68, 1], dark = [0.12, 0.13, 0.14, 1];
  box(0, 0, 0, 0.1, 0.2, 0.06, grey);
  box(0, 0.115, -0.02, 0.05, 0.04, 0.04, dark); // the camera, at the front
  const ends = [[0.13, 0.1], [-0.13, 0.1], [0.13, -0.1], [-0.13, -0.1]];
  for (const [ex, ey] of ends) {
    const l = Math.hypot(ex, ey), nx = (-ey / l) * 0.012, ny = (ex / l) * 0.012;
    quad([nx, ny, 0.01], [ex + nx, ey + ny, 0.01], [ex - nx, ey - ny, 0.01], [-nx, -ny, 0.01], grey);
    box(ex, ey, 0.02, 0.025, 0.025, 0.03, dark);
    const col = ey > 0 ? [1, 0.45, 0.15, 0.8] : [0.95, 0.97, 1, 0.75]; // front rotors tinted: which way it faces
    for (let k = 0; k < 16; k++) {
      const a0 = (k / 16) * 2 * Math.PI, a1 = ((k + 1) / 16) * 2 * Math.PI, r = 0.075;
      tri([ex, ey, 0.04], [ex + r * Math.cos(a0), ey + r * Math.sin(a0), 0.04], [ex + r * Math.cos(a1), ey + r * Math.sin(a1), 0.04], col);
    }
  }
  return new Float32Array(v);
}

/**
 * Open the simulator. o: { missions: [{ name, M (readWpml result), home? (its own take-off) }], start
 * (the mission shown first), drones (DRONES), droneKey,
 * home ([lat, lon] or null: under the first waypoint), battery (minutes), toast, onHome(latlon),
 * site(bbox) → a promise of this project's map there (site.js projectSite), or null, mine (what
 * of it to show first), planner (planning on the site: { model (sitemodel.js), margin(),
 * addFlights(list), addShot(shot, opts), undo(), state(), describe(object) }, each change a promise
 * of the plan's state { missions, summary, conflicts, error, canUndo }) }.
 */
export async function openSim(o) {
  const ui = build();
  const gl = ui.canvas.getContext('webgl2', { antialias: true, alpha: false, stencil: true, preserveDrawingBuffer: false });
  if (!gl) { ui.root.remove(); o.toast?.('This browser cannot draw 3D (no WebGL 2).'); return; }
  const aniso = gl.getExtension('EXT_texture_filter_anisotropic');
  const blank = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, blank);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([128, 128, 128, 255]));
  const P = {
    terrain: program(gl, TERRAIN_VS, TERRAIN_FS), line: program(gl, LINE_VS, FLAT_FS),
    point: program(gl, POINT_VS, POINT_FS), solid: program(gl, SOLID_VS, FLAT_FS),
  };
  const phone = Math.min(innerWidth, innerHeight) < 600 || /iPhone|Android.+Mobile/.test(navigator.userAgent);
  const st = {
    k: Math.max(0, Math.min(o.missions.length - 1, o.start || 0)), drone: o.droneKey, battery: o.battery, home: o.home, homeGiven: !!o.home, ground: localStorage.getItem('om.simGround') || 'satellite',
    t: 0, playing: false, speed: +(localStorage.getItem('om.simSpeed') || 10), follow: false, camMain: false, inset: true, prints: true, placing: false,
    want: o.mine || 'map', mine: 'map', // your own map: 'off', 'map' (its picture on its heights), 'model' (its full 3D model) or 'splats'
    chain: o.missions.length > 1, // several missions: one after another (each on a new battery)
    moved: null, // the take-off point moved here (kept for every mission near it)
  };
  // each mission's own take-off point, when it has one
  const homeOf = (k) => { const m = o.missions[k]; return st.moved || ('home' in m ? m.home : o.home) || null; };
  st.home = homeOf(st.k); st.homeGiven = !!st.home;
  let allS = [], warnOpened = false; // every mission's flight (this one's is S)
  let S = null, terr = null, tex = null, texInfo = null, B = {}, view = null, closed = false, raf = 0, lastFrame = 0, hudAt = 0, loadId = 0;
  // your map (site.js), its heights on a grid in this frame, how they were lined up, its pictures
  let mine = null, siteG = null, siteFit = null, siteMsg = '', siteTex = null, modelTex = null, splats = null, splatsFailed = '';

  // ---------------- buffers ----------------
  const corner = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, corner);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, -1, 1, -1, 1, 1, 0, -1, 1, 1, 0, 1]), gl.STATIC_DRAW);
  const droneBuf = gl.createBuffer(), droneV = droneMesh();
  gl.bindBuffer(gl.ARRAY_BUFFER, droneBuf); gl.bufferData(gl.ARRAY_BUFFER, droneV, gl.STATIC_DRAW);
  const lineSet = (data) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW); return { b, n: data.length / 11 }; };
  const setLine = (set, data) => { gl.bindBuffer(gl.ARRAY_BUFFER, set.b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW); set.n = data.length / 11; };
  const freeSet = (s) => { if (s?.b) gl.deleteBuffer(s.b); };
  // a textured mesh: vertices x, y, z, u, v; Uint32 indices
  const meshOf = (v, idx) => {
    const m = { v: gl.createBuffer(), i: gl.createBuffer(), count: idx.length };
    gl.bindBuffer(gl.ARRAY_BUFFER, m.v); gl.bufferData(gl.ARRAY_BUFFER, v, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.i); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    return m;
  };
  const freeMesh = (m) => { if (m) { gl.deleteBuffer(m.v); gl.deleteBuffer(m.i); } };
  /** A picture into a texture (made smaller when it is bigger than the GPU takes), with mipmaps. */
  function setTex(t, canvas) {
    const max = Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE), phone ? 4096 : 8192);
    let src = canvas;
    if (canvas.width > max || canvas.height > max) {
      const f = max / Math.max(canvas.width, canvas.height);
      src = document.createElement('canvas');
      src.width = Math.max(1, Math.floor(canvas.width * f)); src.height = Math.max(1, Math.floor(canvas.height * f));
      src.getContext('2d').drawImage(canvas, 0, 0, src.width, src.height);
    }
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (aniso) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
    if (src !== canvas) src.width = src.height = 0;
    return t;
  }

  // the elevation tiles' height (above sea level), in the local frame (bilinear over the grid)
  const demAbs = (x, y) => {
    if (!terr) return 0;
    const { x0, y0, cell, n, abs } = terr;
    const fx = Math.max(0, Math.min(n - 1.001, (x - x0) / cell)), fy = Math.max(0, Math.min(n - 1.001, (y - y0) / cell));
    const i = Math.floor(fx), j = Math.floor(fy), u = fx - i, v = fy - j, k = j * n + i;
    return (abs[k] * (1 - u) + abs[k + 1] * u) * (1 - v) + (abs[k + n] * (1 - u) + abs[k + n + 1] * u) * v;
  };
  // your map's height there (lined up with the tiles), NaN where it has none
  const siteAbs = (x, y) => {
    const { x0, y0, cell, nx, ny, abs } = siteG;
    const fx = (x - x0) / cell, fy = (y - y0) / cell;
    if (!(fx >= 0 && fy >= 0 && fx < nx - 1 && fy < ny - 1)) return NaN;
    const i = fx | 0, j = fy | 0, u = fx - i, v = fy - j, k = j * nx + i;
    return (abs[k] * (1 - u) + abs[k + 1] * u) * (1 - v) + (abs[k + nx] * (1 - u) + abs[k + nx + 1] * u) * v;
  };
  const siteOn = () => !!(mine && siteG && st.mine !== 'off');
  // the ground: your map's surface where it has one (trees and roofs included), else the tiles'
  const groundAbs = (x, y) => {
    if (siteOn()) { const h = siteAbs(x, y); if (h === h) return h; }
    return demAbs(x, y);
  };
  const ground = (x, y) => groundAbs(x, y) - (terr?.homeAbs ?? 0);
  // the take-off point's ground: when planning on a site, the site model's ground there (as the
  // planner's heights; off the map, the photos' own take-off height), else what is shown there
  const homeAbsAt = (x, y) => {
    if (o.planner && siteFit && mine?.kind === 'project') return o.planner.model.takeoffZ(frame.toLL(x, y)) + siteFit.offset;
    return groundAbs(x, y);
  };

  // ---------------- loading: the flight, the ground, the pictures ----------------
  const status = (s) => { ui.status.textContent = s; };
  const mission = () => o.missions[st.k];
  const droneP = () => ({ ...o.drones[st.drone], battery: st.battery });
  let frame = null;
  // a take-off point far from a mission's waypoints: not used (under its first waypoint instead)
  const farFrom = (h, M) => Math.min(...M.waypoints.map((w) => metres(h, [w.lat, w.lon])));
  function checkHome() {
    st.homeFar = 0;
    if (!st.home) return;
    const d = farFrom(st.home, mission().M);
    if (d > FAR_HOME) { st.homeFar = d; st.home = null; st.homeGiven = false; }
  }
  checkHome();
  const firstWp = (M) => [M.waypoints[0].lat, M.waypoints[0].lon];
  const homeLL = () => st.home || firstWp(mission().M);
  /** Mission k's flight (this one's, or another's from its own take-off point). */
  function fly(k = st.k) {
    const M = o.missions[k].M;
    let home = homeLL();
    if (k !== st.k) { const h = homeOf(k); home = h && farFrom(h, M) <= FAR_HOME ? h : firstWp(M); }
    frame ||= localFrame(home[0], home[1]);
    let g = null, alt = 0;
    if (terr && k === st.k) { g = ground; alt = terr.homeAbs; }
    else if (terr) { const [hx, hy] = frame.toXY(home[0], home[1]); alt = homeAbsAt(hx, hy); g = (x, y) => groundAbs(x, y) - alt; }
    // a flight as flown (its photos): their heights are this project's, which its map's fit lines up
    // with the ground here (else they are above the take-off point)
    const F = M.flown
      ? replay(M, { drone: droneP(), home, frame, ground: g, battery: st.battery, dz: M.ownFrame && siteFit && mine?.kind === 'project' ? siteFit.offset - alt : 0 })
      : simulate(M, { drone: droneP(), home, frame, ground: g, battery: st.battery, homeAlt: alt });
    F.homeAbs = alt;
    return F;
  }

  async function load() {
    const id = ++loadId;
    frame = null; terr = null;
    status('Working out the flight…');
    S = fly();
    // the ground to show, the first of these that is at most 4 km across: every mission with the
    // ways there and home; every mission; this one with its ways; this one. A mission is where it
    // flies and where its photos look, with some margin.
    const d = o.drones[st.drone];
    const pts = (F, wide) => {
      const X = [], Y = [];
      for (const g of F.segs) if (wide || g.phase === 'Mission') { X.push(g.b[0]); Y.push(g.b[1]); }
      if (wide) { X.push(F.home[0]); Y.push(F.home[1]); }
      for (const ph of F.photos.filter((_, i) => i % Math.max(1, Math.floor(F.photos.length / 300)) === 0)) {
        for (const c of footprint(ph, d.hfov, d.vfov, () => 0, { maxDist: 300 }).corners) { X.push(c[0]); Y.push(c[1]); }
      }
      return [X, Y];
    };
    const pad = 40, join = (L) => [L.flatMap((q) => q[0]), L.flatMap((q) => q[1])];
    const box = ([X, Y]) => {
      if (!X.length) return null;
      let a = Infinity, b2 = Infinity, c = -Infinity, e = -Infinity;
      for (let i = 0; i < X.length; i++) { if (X[i] < a) a = X[i]; if (X[i] > c) c = X[i]; if (Y[i] < b2) b2 = Y[i]; if (Y[i] > e) e = Y[i]; }
      return [a - pad, b2 - pad, c + pad, e + pad];
    };
    const span = (b) => (b ? Math.max(b[2] - b[0], b[3] - b[1]) : Infinity);
    const every = o.missions.length > 1 ? o.missions.map((_, k) => (k === st.k ? S : fly(k))) : [S];
    const cands = [box(join(every.map((F) => pts(F, true)))), box(join(every.map((F) => pts(F, false)))), box(pts(S, true)), box(pts(S, false))].filter(Boolean);
    let [x0, y0, x1, y1] = cands.find((bb) => span(bb) <= 4000) || cands[cands.length - 1];
    const size = Math.min(4000, Math.max(x1 - x0, y1 - y0, 200)), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    x0 = cx - size / 2; y0 = cy - size / 2;
    const n = phone ? 129 : 193, cell = size / (n - 1);
    const [s0, w0] = frame.toLL(x0, y0), [n0, e0] = frame.toLL(x0 + size, y0 + size);
    const bbox = [[s0, w0], [n0, e0]];
    const abs = new Float32Array(n * n);
    let heights = 'none';
    // this project's map, when it is there (made while the heights come)
    const siteP = !mine && o.site ? Promise.resolve().then(() => o.site(bbox)).catch(() => null) : null;
    status('Getting the ground heights…');
    try {
      // online lidar when the planner's height source is lidar (and there is some), else the tiles
      const tiles = () => terrariumDem(bbox, undefined, { maxTiles: 16 });
      if (o.lidar) status('Getting the ground heights (online lidar)…');
      const dem = await Promise.race([o.lidar ? lidarGround(bbox, { maxPixels: 1.5e6, fallback: tiles }) : tiles(), new Promise((_, rej) => setTimeout(() => rej(new Error('timed out')), o.lidar ? 60000 : 25000))]);
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        const [la, lo] = frame.toLL(x0 + i * cell, y0 + j * cell);
        abs[j * n + i] = dem.at(la, lo) ?? NaN;
      }
      let sum = 0, cnt = 0;
      for (const h of abs) if (Number.isFinite(h)) { sum += h; cnt++; }
      for (let k = 0; k < abs.length; k++) if (!Number.isFinite(abs[k])) abs[k] = cnt ? sum / cnt : 0;
      heights = dem.source;
    } catch (e) { abs.fill(0); heights = null; }
    if (siteP) {
      status('Getting your map…');
      const got = await siteP;
      if (got && !mine) mine = got;
    }
    if (id !== loadId || closed) return;
    terr = { x0, y0, cell, n, abs, size, bbox, heights, homeAbs: 0 };
    buildSite();
    terr.homeAbs = homeAbsAt(S.home[0], S.home[1]);
    S = fly();
    makeTerrain();
    makeRoute();
    makeOthers();
    if (!view) resetView();
    status('');
    describe();
    showWarnings();
    loadImagery();
    kick();
  }

  async function loadImagery() {
    const src = SURROUNDINGS[st.ground];
    if (!terr) return;
    const hcredit = terr.heights ? 'Heights: Terrarium tiles (AWS open data)' : '';
    if (!src) { texInfo = null; ui.credit.textContent = hcredit; describe(); kick(); return; }
    const id = loadId, maxTex = Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE), phone ? 2048 : 4096);
    const lat = (terr.bbox[0][0] + terr.bbox[1][0]) / 2;
    let z = tileZoom(lat, terr.size, maxTex, src.maxZ);
    // no more tiles than fit the texture
    const across = (zz) => Math.ceil((terr.size / ((156543.03392 * Math.cos(lat * D2R) * 256) / 2 ** zz))) + 1;
    while (z > 1 && across(z) * 256 > maxTex) z--;
    ui.credit.textContent = `${src.credit}${hcredit ? ` · ${hcredit}` : ''}`;
    status(`Getting the ${st.ground === 'satellite' ? 'satellite pictures' : 'street map'}…`);
    try {
      const T = await loadTiles(src, terr.bbox, z);
      if (id !== loadId || closed || SURROUNDINGS[st.ground] !== src) return;
      setTex(tex ||= gl.createTexture(), T.canvas);
      texInfo = T;
      makeTerrain();
      if (T.failed && !T.ok) { texInfo = null; status('The map pictures did not load (offline?): the ground is plain.'); } else describe();
    } catch { status('The map pictures did not load: the ground is plain.'); texInfo = null; }
    kick();
  }

  function makeTerrain() {
    const { x0, y0, cell, n, abs, homeAbs } = terr;
    const v = new Float32Array(n * n * 5), uv = [0, 0];
    // under your map, the tiles' ground is kept below it (so it never shows through)
    const low = siteOn() ? lowUnderSite() : null;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const k = j * n + i, x = x0 + i * cell, y = y0 + j * cell;
      v[5 * k] = x; v[5 * k + 1] = y; v[5 * k + 2] = (low ? Math.min(abs[k], low[k]) : abs[k]) - homeAbs;
      if (texInfo) { const [la, lo] = frame.toLL(x, y); texInfo.uv(la, lo, uv); v[5 * k + 3] = uv[0]; v[5 * k + 4] = uv[1]; }
    }
    if (!B.terrain) {
      const idx = new Uint32Array((n - 1) * (n - 1) * 6);
      let q = 0;
      for (let j = 0; j < n - 1; j++) for (let i = 0; i < n - 1; i++) {
        const a = j * n + i;
        idx.set([a, a + 1, a + n + 1, a, a + n + 1, a + n], q); q += 6;
      }
      B.terrain = { v: gl.createBuffer(), i: gl.createBuffer(), count: idx.length };
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, B.terrain.i); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, B.terrain.v); gl.bufferData(gl.ARRAY_BUFFER, v, gl.STATIC_DRAW);
    // a map with no picture of its own wears the satellite pictures
    if (siteG && !mine.image) makeSiteMesh();
  }

  // ---------------- your own map ----------------
  /** Your map on a grid in this frame (over the ground loaded), its heights lined up with the tiles'. */
  function buildSite() {
    siteG = null; siteFit = null; siteMsg = '';
    freeMesh(B.site); B.site = null; freeMesh(B.model); B.model = null;
    if (!mine || !terr) { syncMine(); return; }
    let ax = Infinity, ay = Infinity, bx = -Infinity, by = -Infinity;
    const [[s0, w0], [n0, e0]] = mine.bbox;
    for (const [la, lo] of [[s0, w0], [s0, e0], [n0, w0], [n0, e0]]) {
      const [x, y] = frame.toXY(la, lo);
      ax = Math.min(ax, x); bx = Math.max(bx, x); ay = Math.min(ay, y); by = Math.max(by, y);
    }
    ax = Math.max(ax, terr.x0); ay = Math.max(ay, terr.y0); bx = Math.min(bx, terr.x0 + terr.size); by = Math.min(by, terr.y0 + terr.size);
    if (!(bx - ax > 2 && by - ay > 2)) { siteMsg = 'outside'; syncMine(); return; }
    // its heights may be in any height system: lined up with the tiles' where both have one
    if (mine.heights) {
      const samples = [];
      for (let j = 0; j < 64; j++) for (let i = 0; i < 64; i++) {
        const x = ax + ((bx - ax) * (i + 0.5)) / 64, y = ay + ((by - ay) * (j + 0.5)) / 64, [la, lo] = frame.toLL(x, y);
        if (!mine.valid(la, lo)) continue;
        const h = mine.height(la, lo);
        if (h != null) samples.push([demAbs(x, y), h]);
      }
      if (samples.length >= 20) siteFit = fitOffset(samples);
    }
    const cell = Math.max(0.4, Math.max(bx - ax, by - ay) / (phone ? 256 : 400));
    const nx = Math.max(2, Math.ceil((bx - ax) / cell) + 1), ny = Math.max(2, Math.ceil((by - ay) / cell) + 1);
    const abs = new Float32Array(nx * ny);
    let any = 0;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const x = ax + i * cell, y = ay + j * cell, [la, lo] = frame.toLL(x, y);
      let h = NaN;
      if (mine.valid(la, lo)) {
        if (siteFit) { const z = mine.height(la, lo); if (z != null) h = z + siteFit.offset; } else h = demAbs(x, y);
      }
      abs[j * nx + i] = h;
      if (h === h) any++;
    }
    if (!any) { siteMsg = 'outside'; syncMine(); return; }
    siteG = { x0: ax, y0: ay, cell, nx, ny, abs };
    makeSiteMesh();
    if (st.want === 'model') makeModel();
    if (st.want === 'splats') makeSplats();
    syncMine();
  }
  /** The mesh of your map: its grid, the triangles it has heights for, its picture (or the tiles'). */
  function makeSiteMesh() {
    freeMesh(B.site); B.site = null;
    const { x0, y0, cell, nx, ny, abs } = siteG, img = mine.image, v = new Float32Array(nx * ny * 5), uv = [0, 0];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const k = j * nx + i, x = x0 + i * cell, y = y0 + j * cell;
      v[5 * k] = x; v[5 * k + 1] = y; v[5 * k + 2] = abs[k] === abs[k] ? abs[k] : 0;
      const src = img || texInfo;
      if (src) { const [la, lo] = frame.toLL(x, y); src.uv(la, lo, uv); v[5 * k + 3] = uv[0]; v[5 * k + 4] = uv[1]; }
    }
    const idx = new Uint32Array((nx - 1) * (ny - 1) * 6);
    let q = 0;
    const ok = (k) => abs[k] === abs[k];
    for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
      const a = j * nx + i, b = a + 1, c = a + nx + 1, d = a + nx;
      if (ok(a) && ok(b) && ok(c)) { idx[q++] = a; idx[q++] = b; idx[q++] = c; }
      if (ok(a) && ok(c) && ok(d)) { idx[q++] = a; idx[q++] = c; idx[q++] = d; }
    }
    if (!q) return;
    B.site = meshOf(v, idx.subarray(0, q));
    if (img && !siteTex) siteTex = setTex(gl.createTexture(), img.canvas);
  }
  /** This project's full 3D model, moved into this frame and up by the same amount as the map. */
  function makeModel() {
    freeMesh(B.model); B.model = null;
    const md = mine?.model;
    if (!md || !siteFit) return;
    const m = md.mesh, [ox, oy] = m.origin || [0, 0], nv = m.nv ?? m.pos.length / 3;
    // from the model's frame to this one: over a site's size, a turn and a shift (three points fix it)
    const P = (dx, dy) => { const [la, lo] = md.toLL(ox + dx, oy + dy); return frame.toXY(la, lo); };
    const p0 = P(0, 0), px = P(100, 0), py = P(0, 100);
    const a = (px[0] - p0[0]) / 100, b = (py[0] - p0[0]) / 100, c = (px[1] - p0[1]) / 100, d = (py[1] - p0[1]) / 100;
    const v = new Float32Array(nv * 5), pos = m.pos, tuv = m.uv, dz = siteFit.offset;
    for (let k = 0; k < nv; k++) {
      const X = pos[3 * k], Y = pos[3 * k + 1];
      v[5 * k] = p0[0] + a * X + b * Y; v[5 * k + 1] = p0[1] + c * X + d * Y; v[5 * k + 2] = pos[3 * k + 2] + dz;
      v[5 * k + 3] = tuv[2 * k]; v[5 * k + 4] = tuv[2 * k + 1];
    }
    B.model = meshOf(v, m.nt ? m.idx.subarray(0, m.nt * 3) : m.idx);
    if (!modelTex) modelTex = setTex(gl.createTexture(), md.canvas);
  }
  /** This project's Gaussian splats, moved into this frame (their heights at draw time, as the model's). */
  function makeSplats() {
    if (splats || splatsFailed) return;
    const sp = mine?.splats;
    if (!sp || !siteFit) return;
    try {
      const d = splatsInFrame(sp.S, sp.n, (x, y) => { const [la, lo] = sp.toLL(x, y); return frame.toXY(la, lo); });
      splats = splatLayer(gl, d);
      splats.onSorted = kick;
    } catch (e) { splatsFailed = e.message || String(e); splats = null; o.toast?.(`Could not show the splats here: ${splatsFailed}`); }
  }
  /** The lowest of your map in each cell of the tiles' grid, less half a metre, at the cells' corners. */
  function lowUnderSite() {
    const { x0, y0, cell, n } = terr, G = siteG, m = new Float32Array((n - 1) * (n - 1)).fill(Infinity);
    for (let j = 0; j < G.ny; j++) for (let i = 0; i < G.nx; i++) {
      const h = G.abs[j * G.nx + i];
      if (!(h === h)) continue;
      const ci = Math.floor((G.x0 + i * G.cell - x0) / cell), cj = Math.floor((G.y0 + j * G.cell - y0) / cell);
      if (ci < 0 || cj < 0 || ci >= n - 1 || cj >= n - 1) continue;
      const q = cj * (n - 1) + ci;
      if (h < m[q]) m[q] = h;
    }
    const low = new Float32Array(n * n).fill(Infinity);
    for (let cj = 0; cj < n - 1; cj++) for (let ci = 0; ci < n - 1; ci++) {
      const h = m[cj * (n - 1) + ci] - 0.5;
      if (h === Infinity) continue;
      for (const k of [cj * n + ci, cj * n + ci + 1, (cj + 1) * n + ci, (cj + 1) * n + ci + 1]) if (h < low[k]) low[k] = h;
    }
    return low;
  }
  function dropSite() {
    freeMesh(B.site); freeMesh(B.model); B.site = B.model = null;
    if (siteTex) gl.deleteTexture(siteTex);
    if (modelTex) gl.deleteTexture(modelTex);
    splats?.dispose(); splats = null; splatsFailed = '';
    siteTex = modelTex = null; siteG = null; siteFit = null; mine = null;
  }
  function syncMine() {
    ui.mineSeg.hidden = !mine;
    ui.mineModel.hidden = !(mine?.model && siteFit);
    ui.mineSplats.hidden = !(mine?.splats && siteFit) || !!splatsFailed;
    // (what was asked for, once it is there; until then the map)
    st.mine = st.want;
    if (st.mine === 'model' && ui.mineModel.hidden) st.mine = 'map';
    if (st.mine === 'splats' && ui.mineSplats.hidden) st.mine = 'map';
    for (const b of ui.mineSeg.querySelectorAll('button')) b.classList.toggle('on', b.dataset.m === st.mine);
    ui.mineInfo.textContent = !mine ? 'Your own map (and its heights) in place of the satellite pictures where it covers.'
      : siteMsg === 'outside' ? `${mine.name}: not under this flight.` : mine.name;
  }

  // the route, waypoints, photos and footprints of the flight S
  function makeRoute() {
    const W = S.waypoints, photoAt = new Map();
    for (const ph of S.photos) if (ph.wp >= 0 && !photoAt.has(ph.wp)) photoAt.set(ph.wp, ph);
    // each run of waypoints at one height, camera pitch and way of facing: one colour (as the planner's flights)
    const keys = [], keyOf = (i) => W[i].group ?? `${W[i].height}|${photoAt.get(i)?.pitch ?? ''}|${W[i].headingMode}`;
    const col = W.map((_, i) => {
      if (!photoAt.has(i)) return null;
      const k = keyOf(i);
      if (keys[keys.length - 1] !== k) keys.push(k);
      return COLORS[(keys.length - 1) % COLORS.length];
    });
    const shootsLeg = new Set();
    for (const g of mission().M.groups) if (g.trigger === 'multipleDistance' || g.trigger === 'multipleTiming') for (let i = g.start; i < g.end; i++) shootsLeg.add(i);
    const L = [];
    const seg = (a, b, c, s) => L.push(a[0], a[1], a[2], b[0], b[1], b[2], ...c, s);
    for (const g of S.segs) {
      if (g.len <= 0) continue;
      let c = [0.86, 0.9, 0.92, 0.9];
      if (g.phase === 'Mission' && g.wp >= 0) {
        const to = g.wp + 1, k = col[to] || (shootsLeg.has(g.wp) ? col[g.wp] || COLORS[0] : null);
        const vertical = Math.hypot(g.b[0] - g.a[0], g.b[1] - g.a[1]) < 0.5;
        if (k && !vertical) c = hex(k, 1);
      }
      seg(g.a, g.b, c, g.s0);
    }
    freeSet(B.route); B.route = lineSet(new Float32Array(L));
    // drop lines from each waypoint to the ground, and the take-off point's ring
    const D = [];
    for (const w of W) seg2(D, [w.x, w.y, w.z], [w.x, w.y, ground(w.x, w.y)], [1, 1, 1, 0.22]);
    const [hx, hy] = S.home, hz = ground(hx, hy) + 0.15;
    for (let k = 0; k < 32; k++) {
      const a0 = (k / 32) * 2 * Math.PI, a1 = ((k + 1) / 32) * 2 * Math.PI, r = 3;
      seg2(D, [hx + r * Math.cos(a0), hy + r * Math.sin(a0), ground(hx + r * Math.cos(a0), hy + r * Math.sin(a0)) + 0.15], [hx + r * Math.cos(a1), hy + r * Math.sin(a1), ground(hx + r * Math.cos(a1), hy + r * Math.sin(a1)) + 0.15], [1, 0.84, 0.1, 1]);
    }
    seg2(D, [hx - 1.6, hy, hz], [hx + 1.6, hy, hz], [1, 0.84, 0.1, 1]);
    freeSet(B.drops); B.drops = lineSet(new Float32Array(D));
    // waypoint and photo markers
    const pts = [];
    W.forEach((w, i) => { const ph = photoAt.get(i); pts.push(w.x, w.y, w.z, ...(col[i] ? hex(col[i]) : [1, 1, 1, 0.8]), col[i] ? 7 : 4, ph ? ph.t : 0); });
    for (const ph of S.photos) if (ph.wp < 0) pts.push(ph.x, ph.y, ph.z, 1, 0.85, 0.2, 1, 4.5, ph.t);
    pts.push(hx, hy, hz, 1, 0.84, 0.1, 1, 10, -1);
    if (!B.points) B.points = { b: gl.createBuffer() };
    gl.bindBuffer(gl.ARRAY_BUFFER, B.points.b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pts), gl.STATIC_DRAW);
    B.points.n = pts.length / 9;
    // where each photo lands: a grid of rays draped on the ground, faint, so overlaps show darker
    const d = o.drones[st.drone], G = S.photos.length > 1500 ? 2 : 4, F = [];
    for (const ph of S.photos) {
      const grid = [];
      const { f, r, u } = cameraAxes(ph.yaw, ph.pitch), th = Math.tan(d.hfov / 2), tv = Math.tan(d.vfov / 2);
      let ok = true;
      for (let j = 0; j <= G && ok; j++) for (let i = 0; i <= G; i++) {
        const sx = (2 * i) / G - 1, sy = 1 - (2 * j) / G;
        const dir = norm([f[0] + sx * th * r[0] + sy * tv * u[0], f[1] + sx * th * r[1] + sy * tv * u[1], f[2] + sx * th * r[2] + sy * tv * u[2]]);
        const h = rayGround([ph.x, ph.y, ph.z], dir, ground, 600);
        if (!h[3]) { ok = false; break; }
        grid.push([h[0], h[1], h[2] + 0.2]);
      }
      if (!ok) continue;
      const c = [0.25, 0.85, 1, 0.07];
      for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
        const a = grid[j * (G + 1) + i], b = grid[j * (G + 1) + i + 1], cc = grid[(j + 1) * (G + 1) + i + 1], dd = grid[(j + 1) * (G + 1) + i];
        for (const q of [a, b, cc, a, cc, dd]) F.push(q[0], q[1], q[2], ...c, ph.t);
      }
    }
    if (!B.prints) B.prints = { b: gl.createBuffer() };
    gl.bindBuffer(gl.ARRAY_BUFFER, B.prints.b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(F), gl.STATIC_DRAW);
    B.prints.n = F.length / 8;
    B.live ||= lineSet(new Float32Array(0));
    if (!B.liveFill) B.liveFill = { b: gl.createBuffer(), n: 0 };
    ui.time.max = S.stats.duration.toFixed(1);
    st.t = Math.min(st.t, S.stats.duration);
    makePlanLayers();
  }
  function seg2(arr, a, b, c) { arr.push(a[0], a[1], a[2], b[0], b[1], b[2], ...c, -1); }

  // ---------------- the view ----------------
  function resetView() {
    const xs = S.waypoints.map((w) => w.x), ys = S.waypoints.map((w) => w.y);
    // (planning on a site: the things on it too)
    if (o.planner) for (const ob of o.planner.model.objects) { const [x, y] = frame.toXY(...ob.centreLL); xs.push(x); ys.push(y); }
    const x0 = Math.min(...xs, S.home[0]), x1 = Math.max(...xs, S.home[0]), y0 = Math.min(...ys, S.home[1]), y1 = Math.max(...ys, S.home[1]);
    const span = Math.max(x1 - x0, y1 - y0, 60), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    // (a tall narrow screen sees less across: further back)
    const asp = cv.clientWidth / Math.max(1, cv.clientHeight) || 1;
    view = { target: [cx, cy, ground(cx, cy) + S.stats.maxHeight * 0.3], yaw: 25, pitch: 38, dist: (span * 1.5 + S.stats.maxHeight) * Math.max(1, 0.8 / asp) };
  }
  const eyeOf = (v) => {
    const cp = Math.cos(v.pitch * D2R), f = [Math.sin(v.yaw * D2R) * cp, Math.cos(v.yaw * D2R) * cp, -Math.sin(v.pitch * D2R)];
    return { eye: [v.target[0] - f[0] * v.dist, v.target[1] - f[1] * v.dist, v.target[2] - f[2] * v.dist], f };
  };

  function draw(now) {
    const W = ui.canvas.width, H = ui.canvas.height;
    gl.viewport(0, 0, W, H);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(0.16, 0.2, 0.22, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!S || !terr || !view) return;
    // (setting up a shot: the drone where the shot is, the main view its camera)
    const pose = st.shot ? { ...S.at(st.t), ...st.shot, phase: 'Shot', wp: -1, v: 0 } : S.at(st.t);
    if (st.follow) view.target = [pose.x, pose.y, pose.z];
    // the main view: the orbit view, or the drone's camera (4:3, letterboxed)
    const dpr = ui.canvas.width / ui.canvas.clientWidth || 1;
    const top = (ui.top.offsetHeight + 4) * dpr, bottom = (ui.bar.offsetHeight + 4) * dpr;
    ui.root.style.setProperty('--simbar', `${ui.bar.offsetHeight}px`);
    if (st.camMain || st.shot) {
      let w = W, h = (W * 3) / 4;
      if (h > H - top - bottom) { h = H - top - bottom; w = (h * 4) / 3; }
      scene({ x: (W - w) / 2, y: bottom + (H - top - bottom - h) / 2, w, h }, camOf(pose, w / h), pose, true);
    } else scene({ x: 0, y: 0, w: W, h: H }, orbitCam(W / H), pose, false);
    // the small view: the other one
    ui.inset.hidden = !st.inset;
    if (st.inset) {
      const narrow = ui.canvas.clientWidth < 700;
      const iw = Math.round(Math.min(W * (narrow ? 0.46 : 0.3), 420 * dpr)), ih = Math.round((iw * 3) / 4), m = Math.round(10 * dpr);
      // wide screens: top right; narrow ones: above the bar (and the credit line), clear of the readouts
      const y = narrow ? bottom + Math.round(16 * dpr) : H - top - ih;
      const r = { x: W - iw - m, y, w: iw, h: ih };
      Object.assign(ui.inset.style, { width: `${iw / dpr}px`, height: `${ih / dpr}px`, top: `${(H - y - ih) / dpr}px`, right: `${m / dpr}px` });
      const big = st.camMain || st.shot;
      scene(r, big ? orbitCam(iw / ih) : camOf(pose, iw / ih), pose, !big, true);
      ui.insetLabel.textContent = big ? 'Overview' : `Camera · ${fmt(pose.pitch)}° · facing ${fmt(pose.yaw)}°`;
    }
    ui.compass.style.transform = `rotate(${-view.yaw}deg)`;
    if (now - hudAt > 90 || !st.playing) { hudAt = now; hud(pose); }
  }
  function orbitCam(aspect) {
    const { eye, f } = eyeOf(view);
    const near = Math.max(0.3, view.dist / 400), far = Math.max(6000, view.dist * 20);
    const up = Math.abs(f[2]) > 0.999 ? [Math.sin(view.yaw * D2R), Math.cos(view.yaw * D2R), 0] : [0, 0, 1];
    const pr = perspective(FOV, aspect, near, far), vw = lookAt(eye, [eye[0] + f[0], eye[1] + f[1], eye[2] + f[2]], up);
    return { vp: mul(pr, vw), view: vw, proj: pr, fwd: f, eye, fov: FOV };
  }
  function camOf(pose, aspect) {
    const d = o.drones[st.drone], { f, u } = cameraAxes(pose.yaw, pose.pitch), eye = [pose.x, pose.y, pose.z - 0.05];
    // the photo's own field of view: 4:3, the long side across
    const fov = aspect >= 4 / 3 ? d.vfov : 2 * Math.atan(Math.tan(d.hfov / 2) / aspect);
    const pr = perspective(fov, aspect, 0.3, 6000), vw = lookAt(eye, [eye[0] + f[0], eye[1] + f[1], eye[2] + f[2]], u);
    return { vp: mul(pr, vw), view: vw, proj: pr, fwd: f, eye, fov };
  }

  function scene(r, cam, pose, fromDrone, inset = false) {
    gl.enable(gl.SCISSOR_TEST);
    gl.viewport(r.x, r.y, r.w, r.h); gl.scissor(r.x, r.y, r.w, r.h);
    gl.clearColor(0.55, 0.66, 0.74, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    const dpr = ui.canvas.width / ui.canvas.clientWidth || 1;
    // ground
    {
      const { p, u, a } = P.terrain;
      gl.useProgram(p);
      gl.uniformMatrix4fv(u.uMVP, false, cam.vp);
      gl.uniform3f(u.uSun, -0.45, 0.35, 0.82);
      gl.uniform1i(u.uMode, texInfo ? 0 : 1);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, texInfo ? tex : blank); gl.uniform1i(u.uTex, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, B.terrain.v);
      gl.enableVertexAttribArray(a.aPos); gl.vertexAttribPointer(a.aPos, 3, gl.FLOAT, false, 20, 0);
      gl.enableVertexAttribArray(a.aUV); gl.vertexAttribPointer(a.aUV, 2, gl.FLOAT, false, 20, 12);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, B.terrain.i);
      gl.drawElements(gl.TRIANGLES, B.terrain.count, gl.UNSIGNED_INT, 0);
      // your map, or its 3D model, on top (its heights are above sea level: moved to the take-off's)
      const own = st.mine === 'model' && B.model ? B.model : st.mine === 'splats' && splats ? null : siteOn() ? B.site : null;
      if (own) {
        const t = own === B.model ? modelTex : mine.image ? siteTex : texInfo ? tex : null;
        gl.uniformMatrix4fv(u.uMVP, false, mul(cam.vp, lift(-terr.homeAbs)));
        gl.uniform1i(u.uMode, t ? 0 : 1);
        gl.bindTexture(gl.TEXTURE_2D, t || blank);
        gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(-1, -2);
        gl.bindBuffer(gl.ARRAY_BUFFER, own.v);
        gl.vertexAttribPointer(a.aPos, 3, gl.FLOAT, false, 20, 0);
        gl.vertexAttribPointer(a.aUV, 2, gl.FLOAT, false, 20, 12);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, own.i);
        gl.drawElements(gl.TRIANGLES, own.count, gl.UNSIGNED_INT, 0);
        gl.disable(gl.POLYGON_OFFSET_FILL);
      }
      gl.disableVertexAttribArray(a.aUV);
    }
    // the splats (see-through: drawn over the ground, furthest first)
    if (st.mine === 'splats' && splats && siteFit) splats.draw(inset ? 'inset' : 'main', cam, r.w, r.h, siteFit.offset - terr.homeAbs);
    // the photos taken so far, faint on the ground: more overlap, stronger, up to six (the stencil counts)
    gl.depthMask(false);
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(-2, -4);
    if (st.prints && B.prints.n && !fromDrone) {
      gl.enable(gl.STENCIL_TEST); gl.stencilFunc(gl.GREATER, 6, 0xff); gl.stencilOp(gl.KEEP, gl.KEEP, gl.INCR);
      solid(B.prints.b, B.prints.n, cam.vp, IDENT, st.t);
      gl.disable(gl.STENCIL_TEST);
    }
    // what the camera sees now
    const live = liveFootprint(pose);
    if (!fromDrone && live.fill.length) {
      gl.bindBuffer(gl.ARRAY_BUFFER, B.liveFill.b); gl.bufferData(gl.ARRAY_BUFFER, live.fill, gl.DYNAMIC_DRAW);
      solid(B.liveFill.b, live.fill.length / 8, cam.vp, IDENT, 1e9);
    }
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.depthMask(true);
    // lines: the route (flown so far bright), drop lines, the camera's view
    const half = [r.w / 2, r.h / 2];
    if (B.others?.n && !fromDrone) lines(B.others, cam.vp, half, 1.2 * dpr, 1e12, 1);
    lines(B.route, cam.vp, half, (inset ? 2 : 3) * dpr, pose.s, 0.5);
    if (PL && !fromDrone) {
      lines(B.objs, cam.vp, half, 1.3 * dpr, 1e12, 1);
      lines(B.sel, cam.vp, half, 2.5 * dpr, 1e12, 1);
      lines(B.conf, cam.vp, half, 2.5 * dpr, 1e12, 1);
    }
    if (!fromDrone) {
      lines(B.drops, cam.vp, half, 1.2 * dpr, 1e12, 1);
      setLine(B.live, live.lines);
      lines(B.live, cam.vp, half, 1.5 * dpr, 1e12, 1);
    }
    // markers
    {
      const { p, u, a } = P.point;
      gl.useProgram(p);
      gl.uniformMatrix4fv(u.uMVP, false, cam.vp); gl.uniform1f(u.uDpr, dpr * (inset ? 0.8 : 1)); gl.uniform1f(u.uT, st.t + 1e-3);
      gl.bindBuffer(gl.ARRAY_BUFFER, B.points.b);
      const s = 36;
      gl.enableVertexAttribArray(a.aPos); gl.vertexAttribPointer(a.aPos, 3, gl.FLOAT, false, s, 0);
      gl.enableVertexAttribArray(a.aCol); gl.vertexAttribPointer(a.aCol, 4, gl.FLOAT, false, s, 12);
      gl.enableVertexAttribArray(a.aSize); gl.vertexAttribPointer(a.aSize, 1, gl.FLOAT, false, s, 28);
      gl.enableVertexAttribArray(a.aT); gl.vertexAttribPointer(a.aT, 1, gl.FLOAT, false, s, 32);
      gl.drawArrays(gl.POINTS, 0, B.points.n);
      for (const k of ['aPos', 'aCol', 'aSize', 'aT']) gl.disableVertexAttribArray(a[k]);
    }
    // the drone, drawn bigger than it is so it shows from afar
    if (!fromDrone) {
      const dist = Math.hypot(cam.eye[0] - pose.x, cam.eye[1] - pose.y, cam.eye[2] - pose.z);
      const k = Math.max(1, ((inset ? 30 : 44) * dpr / r.h) * 2 * Math.tan(cam.fov / 2) * dist / 0.3);
      const c = Math.cos(-pose.yaw * D2R), s = Math.sin(-pose.yaw * D2R);
      const M = new Float32Array([c * k, s * k, 0, 0, -s * k, c * k, 0, 0, 0, 0, k, 0, pose.x, pose.y, pose.z, 1]);
      gl.disable(gl.DEPTH_TEST); // always on top: it is in the air
      solid(droneBuf, droneV.length / 8, cam.vp, M, 1e9);
      gl.enable(gl.DEPTH_TEST);
    }
    gl.disable(gl.SCISSOR_TEST);
  }
  function solid(buf, n, vp, model, t) {
    const { p, u, a } = P.solid;
    gl.useProgram(p);
    gl.uniformMatrix4fv(u.uMVP, false, vp); gl.uniformMatrix4fv(u.uModel, false, model); gl.uniform1f(u.uT, t);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(a.aPos); gl.vertexAttribPointer(a.aPos, 3, gl.FLOAT, false, 32, 0);
    gl.enableVertexAttribArray(a.aCol); gl.vertexAttribPointer(a.aCol, 4, gl.FLOAT, false, 32, 12);
    gl.enableVertexAttribArray(a.aT); gl.vertexAttribPointer(a.aT, 1, gl.FLOAT, false, 32, 28);
    gl.drawArrays(gl.TRIANGLES, 0, n);
    for (const k of ['aPos', 'aCol', 'aT']) gl.disableVertexAttribArray(a[k]);
  }
  function lines(set, vp, half, width, sNow, fade) {
    if (!set?.n) return;
    const { p, u, a } = P.line;
    gl.useProgram(p);
    gl.uniformMatrix4fv(u.uMVP, false, vp); gl.uniform2f(u.uHalf, half[0], half[1]); gl.uniform1f(u.uWidth, width);
    gl.uniform1f(u.uS, sNow); gl.uniform1f(u.uFade, fade);
    gl.bindBuffer(gl.ARRAY_BUFFER, corner);
    gl.enableVertexAttribArray(a.aCorner); gl.vertexAttribPointer(a.aCorner, 2, gl.FLOAT, false, 0, 0); gl.vertexAttribDivisor(a.aCorner, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, set.b);
    const s = 44;
    for (const [k, n, off] of [['aA', 3, 0], ['aB', 3, 12], ['aCol', 4, 24], ['aS', 1, 40]]) {
      gl.enableVertexAttribArray(a[k]); gl.vertexAttribPointer(a[k], n, gl.FLOAT, false, s, off); gl.vertexAttribDivisor(a[k], 1);
    }
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, set.n);
    for (const k of ['aA', 'aB', 'aCol', 'aS']) { gl.vertexAttribDivisor(a[k], 0); gl.disableVertexAttribArray(a[k]); }
    gl.disableVertexAttribArray(a.aCorner);
  }
  // the camera's view now: lines from the drone to the corners of where it looks, that outline, a fill
  function liveFootprint(pose) {
    const d = o.drones[st.drone], G = 6, { f, r, u } = cameraAxes(pose.yaw, pose.pitch), th = Math.tan(d.hfov / 2), tv = Math.tan(d.vfov / 2);
    const ray = (sx, sy) => {
      const dir = norm([f[0] + sx * th * r[0] + sy * tv * u[0], f[1] + sx * th * r[1] + sy * tv * u[1], f[2] + sx * th * r[2] + sy * tv * u[2]]);
      const h = rayGround([pose.x, pose.y, pose.z], dir, ground, 400);
      // looking above the horizon: a short line that way, no outline
      return h[3] ? h : [pose.x + dir[0] * 30, pose.y + dir[1] * 30, pose.z + dir[2] * 30, false];
    };
    const ring = [];
    for (let i = 0; i < G; i++) ring.push(ray(-1 + (2 * i) / G, 1));
    for (let i = 0; i < G; i++) ring.push(ray(1, 1 - (2 * i) / G));
    for (let i = 0; i < G; i++) ring.push(ray(1 - (2 * i) / G, -1));
    for (let i = 0; i < G; i++) ring.push(ray(-1, -1 + (2 * i) / G));
    const L = [], c = [1, 1, 1, 0.85], o2 = [pose.x, pose.y, pose.z];
    for (let k = 0; k < ring.length; k++) { const a = ring[k], b = ring[(k + 1) % ring.length]; if (a[3] && b[3]) L.push(a[0], a[1], a[2] + 0.2, b[0], b[1], b[2] + 0.2, ...c, -1); }
    for (const k of [0, G, 2 * G, 3 * G]) L.push(...o2, ring[k][0], ring[k][1], ring[k][2], 1, 1, 1, 0.5, -1);
    const F = [], ctr = ray(0, 0);
    if (ring.every((q) => q[3])) for (let k = 0; k < ring.length; k++) {
      const a = ring[k], b = ring[(k + 1) % ring.length];
      for (const q of [ctr, a, b]) F.push(q[0], q[1], q[2] + 0.25, 1, 1, 1, 0.16, -1);
    }
    return { lines: new Float32Array(L), fill: new Float32Array(F) };
  }

  // ---------------- what it says ----------------
  function describe() {
    const s = S.stats, m = mission();
    ui.title.textContent = m.name;
    status(`${clock(s.duration)} · ${fmt(s.photos)} photos · ${fmt(s.distance / 1000, 2)} km · ${o.drones[st.drone].name}`);
    ui.clockAll = clock(s.duration);
  }
  function hud(pose) {
    if (st.shot) { shotHud(); return; }
    const s = S.stats, agl = pose.z - ground(pose.x, pose.y), from = Math.hypot(pose.x - S.home[0], pose.y - S.home[1]);
    let n = 0;
    for (const ph of S.photos) if (ph.t <= st.t + 1e-6) n++; else break;
    const left = Math.max(0, 1 - st.t / (s.battery * 60));
    const wp = pose.wp >= 0 ? `${s.flown ? 'Photo' : 'Waypoint'} ${pose.wp + 1} of ${s.waypoints}` : '';
    ui.hud.innerHTML =
      `<div class="sim-phase"><b>${pose.phase}</b> ${wp}</div>` +
      `<div><span>Height</span><b>${fmt(pose.z)} m</b></div><div><span>Above ground</span><b class="${agl < 5 && pose.phase !== 'Take-off' && pose.phase !== 'Landing' ? 'bad' : ''}">${fmt(agl)} m</b></div>` +
      `<div><span>Speed</span><b>${fmt(pose.v, 1)} m/s</b></div><div><span>From home</span><b>${fmt(from)} m</b></div>` +
      `<div><span>Photos</span><b>${fmt(n)} / ${fmt(s.photos)}</b></div>` +
      `<div><span>Battery</span><b class="${left < 0.15 ? 'bad' : left < 0.3 ? 'warn' : ''}">~${fmt(left * 100)}%</b></div>`;
    ui.clock.textContent = `${clock(st.t)} / ${ui.clockAll}`;
    if (document.activeElement !== ui.time) ui.time.value = st.t.toFixed(1);
    ui.play.textContent = st.playing ? '❚❚' : '▶';
    ui.play.setAttribute('aria-label', st.playing ? 'Pause' : 'Play');
  }
  function showWarnings() {
    const w = S.warnings.slice();
    if (!terr?.heights) w.unshift({ level: 'warn', text: `The ground heights did not load (offline?): the ground is shown flat${siteOn() && siteFit ? ' outside your map' : ''}, so the height above it is not known.` });
    if (mine && st.mine !== 'off') {
      if (!siteG) w.unshift({ level: 'info', text: `Your map (${esc(mine.name)}) is not under this flight.` });
      else if (siteFit) {
        const agree = siteFit.spread != null && terr?.heights ? ` (lined up with the elevation tiles to about ±${fmt(Math.max(0.5, siteFit.spread / 2), 1)} m)` : '';
        w.unshift({ level: 'info', text: mine.coarse
          ? `Over your map the ground is ${esc(mine.note)}${agree}. That is coarse: make the map with a dense point cloud and its trees and roofs count in the height above ground too.`
          : `Over your map the ground is ${esc(mine.note || 'its own heights')}${agree}: trees and roofs count in the height above ground.` });
      } else w.unshift({ level: 'info', text: 'Your map has no heights of its own: it is laid on the elevation tiles\' ground.' });
    }
    if (!st.homeGiven && S.stats.flown) w.unshift({ level: 'info', text: 'Take-off shown under the first photo: the photos do not say where it was. Options, then Move take-off, to put it where it was.' });
    else if (!st.homeGiven) w.unshift({ level: 'info', text: 'Take-off assumed under the first waypoint. Heights are above where you take off: Options, then Move take-off, to put it where you will stand.' });
    else w.unshift({ level: 'info', text: 'Heights are above the take-off point (the yellow ring): take off from there, or the whole flight moves up or down with you.' });
    if (st.homeFar) w.unshift({ level: 'warn', text: `The take-off point marked in the planner is ${fmt(st.homeFar / 1000, st.homeFar < 1e5 ? 1 : 0)} km from this mission (left from another area?), so it is not used.` });
    ui.warnList.innerHTML = w.map((x) => `<li class="${x.level}">${x.text}</li>`).join('');
    const bad = w.filter((x) => x.level === 'bad').length, warn = w.filter((x) => x.level === 'warn').length;
    ui.warnBtn.textContent = bad ? `⚠ ${bad + warn} to check` : warn ? `⚠ ${warn} to check` : 'ⓘ Notes';
    ui.warnBtn.className = `sim-chip sim-warnbtn ${bad ? 'bad' : warn ? 'warn' : ''}`;
    // (open by itself once, or when the take-off point moved: not on every mission)
    if (bad && !warnOpened && !o.planner) { ui.warn.hidden = false; warnOpened = true; } // (planning: the badge says it, the panel stays out of the way)
  }

  // ---------------- playing ----------------
  function kick() { if (!raf && !closed) raf = requestAnimationFrame(tick); }
  function tick(now) {
    raf = 0;
    if (closed) return;
    resize();
    const dt = lastFrame ? Math.min(0.1, (now - lastFrame) / 1000) : 0;
    lastFrame = now;
    if (st.playing && S) {
      st.t += dt * st.speed;
      if (st.t >= S.stats.duration) {
        st.t = S.stats.duration; st.playing = false;
        // the next mission, on a new battery
        if (st.chain && st.k < o.missions.length - 1) goMission(st.k + 1, true);
      }
    }
    draw(now);
    if (st.playing) kick(); else lastFrame = 0;
  }
  function resize() {
    const dpr = Math.min(2, devicePixelRatio || 1), w = Math.round(ui.canvas.clientWidth * dpr), h = Math.round(ui.canvas.clientHeight * dpr);
    if (ui.canvas.width !== w || ui.canvas.height !== h) { ui.canvas.width = w; ui.canvas.height = h; }
  }

  // ---------------- touch and mouse ----------------
  const ptrs = new Map();
  let downAt = null, lastTap = 0, twoMoved = 0;
  const cv = ui.canvas;
  cv.addEventListener('contextmenu', (e) => e.preventDefault());
  cv.addEventListener('pointerdown', (e) => {
    cv.setPointerCapture(e.pointerId);
    ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY, b: e.button, shift: e.shiftKey });
    if (ptrs.size === 1) downAt = { x: e.clientX, y: e.clientY, t: performance.now() };
    twoMoved = 0;
    ui.opts.hidden = true; ui.mlist.hidden = true;
  });
  cv.addEventListener('pointermove', (e) => {
    const p = ptrs.get(e.pointerId);
    if (p && st.shot) {
      // setting up a shot: one finger turns and tilts the camera (the picture follows the finger), two move it nearer or further
      const dx = e.clientX - p.x, dy = e.clientY - p.y;
      if (ptrs.size === 1) { st.shot.yaw = (st.shot.yaw - dx * 0.15 + 360) % 360; st.shot.pitch = Math.max(-90, Math.min(30, st.shot.pitch + dy * 0.15)); }
      else if (ptrs.size === 2) {
        const [a, b] = [...ptrs.values()], d0 = Math.hypot(a.x - b.x, a.y - b.y);
        p.x = e.clientX; p.y = e.clientY;
        shotMove(0, (Math.hypot(a.x - b.x, a.y - b.y) - d0) * 0.05, 0);
      }
      p.x = e.clientX; p.y = e.clientY;
      kick();
      return;
    }
    if (!p || !view || st.camMain) { if (p) { p.x = e.clientX; p.y = e.clientY; } return; }
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    if (ptrs.size === 1) {
      // as the 3D view: the ground turns with the finger (drag down to look down more)
      if (p.b === 2 || p.shift) pan(dx, dy);
      else { view.yaw = (view.yaw + dx * 0.33 + 360) % 360; view.pitch = Math.max(3, Math.min(89.5, view.pitch + dy * 0.28)); }
      p.x = e.clientX; p.y = e.clientY;
    } else if (ptrs.size === 2) {
      // two fingers: move with them, pinch to zoom, twist to turn
      const [a, b] = [...ptrs.values()];
      const before = { mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2, d: Math.hypot(a.x - b.x, a.y - b.y), ang: Math.atan2(b.y - a.y, b.x - a.x) };
      p.x = e.clientX; p.y = e.clientY;
      const after = { mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2, d: Math.hypot(a.x - b.x, a.y - b.y), ang: Math.atan2(b.y - a.y, b.x - a.x) };
      // (while following the drone, a pinch or twist keeps following: only a clear move lets go)
      twoMoved += Math.hypot(after.mx - before.mx, after.my - before.my);
      if (!st.follow || twoMoved > 40) pan(after.mx - before.mx, after.my - before.my);
      if (before.d > 10 && after.d > 10) view.dist = Math.max(5, Math.min(20000, view.dist * (before.d / after.d)));
      let da = after.ang - before.ang;
      if (da > Math.PI) da -= 2 * Math.PI;
      if (da < -Math.PI) da += 2 * Math.PI;
      view.yaw = (view.yaw - da / D2R + 360) % 360;
    } else { p.x = e.clientX; p.y = e.clientY; }
    kick();
  });
  const up = (e) => {
    ptrs.delete(e.pointerId);
    if (downAt && ptrs.size === 0 && Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y) < 8 && performance.now() - downAt.t < 450) {
      const now = performance.now();
      if (st.placing) placeHome(e);
      else if (now - lastTap < 320) centreOn(e);
      else if (PL && !st.camMain && !st.shot) pickObject(e);
      lastTap = now;
    }
    if (!ptrs.size) downAt = null;
  };
  cv.addEventListener('pointerup', up);
  cv.addEventListener('pointercancel', (e) => { ptrs.delete(e.pointerId); downAt = null; });
  cv.addEventListener('wheel', (e) => { e.preventDefault(); if (st.shot) { shotMove(0, -e.deltaY * 0.01, 0); kick(); return; } if (!view) return; view.dist = Math.max(5, Math.min(20000, view.dist * Math.exp(e.deltaY * 0.0012))); kick(); }, { passive: false });
  function pan(dx, dy) {
    if (st.follow) { st.follow = false; syncButtons(); }
    const k = (view.dist * 2 * Math.tan(FOV / 2)) / cv.clientHeight, y = view.yaw * D2R;
    const r = [Math.cos(y), -Math.sin(y)], f = [Math.sin(y), Math.cos(y)];
    view.target[0] += (-dx * r[0] + dy * f[0] / Math.max(0.3, Math.sin(view.pitch * D2R))) * k;
    view.target[1] += (-dx * r[1] + dy * f[1] / Math.max(0.3, Math.sin(view.pitch * D2R))) * k;
  }
  // the ground under a point on the screen (orbit view)
  function pick(e, surface = ground) {
    const rect = cv.getBoundingClientRect(), nx = ((e.clientX - rect.left) / rect.width) * 2 - 1, ny = 1 - ((e.clientY - rect.top) / rect.height) * 2;
    const { eye, f } = eyeOf(view), y = view.yaw * D2R, rgt = [Math.cos(y), -Math.sin(y), 0], u = cross(rgt, f), t = Math.tan(FOV / 2), asp = rect.width / rect.height;
    const d = norm([f[0] + nx * t * asp * rgt[0] + ny * t * u[0], f[1] + nx * t * asp * rgt[1] + ny * t * u[1], f[2] + nx * t * asp * rgt[2] + ny * t * u[2]]);
    const h = rayGround(eye, d, surface, view.dist * 20 + 5000);
    return h[3] ? h : null;
  }
  function centreOn(e) {
    if (st.camMain) return;
    const h = pick(e);
    if (!h) return;
    st.follow = false; syncButtons();
    view.target = [h[0], h[1], h[2]];
    view.dist = Math.max(20, view.dist * 0.6);
    kick();
  }
  function placeHome(e) {
    const h = pick(e);
    st.placing = false; ui.root.classList.remove('sim-placing'); ui.moveHome.classList.remove('on');
    if (!h) { o.toast?.('Tap on the ground.'); return; }
    st.home = frame.toLL(h[0], h[1]); st.homeGiven = true; st.moved = st.home;
    o.onHome?.(st.home);
    refly();
    if (PL) apply(PL.state(), false);
    o.toast?.('Take-off moved: heights are now above that spot.');
  }
  function refly() {
    if (!terr) return;
    // a mission mostly off the ground loaded (another mission's, far away): load it again there
    const inBox = ([x, y]) => x >= terr.x0 && y >= terr.y0 && x <= terr.x0 + terr.size && y <= terr.y0 + terr.size;
    const W = mission().M.waypoints;
    if (W.filter((w) => inBox(frame.toXY(w.lat, w.lon))).length < W.length / 2) { view = null; load(); return; }
    const [x, y] = frame.toXY(...homeLL());
    terr.homeAbs = homeAbsAt(x, y);
    S = fly();
    makeTerrain(); makeRoute(); makeOthers(); describe(); showWarnings(); kick();
  }

  // ---------------- several missions ----------------
  /** The other missions' routes, thin and pale; and every mission's numbers for the list. */
  function makeOthers() {
    allS = o.missions.map((_, k) => (k === st.k ? S : fly(k)));
    const L = [];
    allS.forEach((F, k) => {
      if (k === st.k) return;
      const dz = F.homeAbs - terr.homeAbs;
      for (const g of F.segs) if (g.len > 0) L.push(g.a[0], g.a[1], g.a[2] + dz, g.b[0], g.b[1], g.b[2] + dz, 0.85, 0.9, 1, g.phase === 'Mission' ? 0.32 : 0.12, -1);
    });
    freeSet(B.others); B.others = lineSet(new Float32Array(L));
    syncMissions();
  }
  function syncMissions() {
    const n = o.missions.length;
    ui.mbtn.hidden = n < 2;
    if (n < 2) return;
    ui.mbtn.textContent = `Mission ${st.k + 1} of ${n} ▾`;
    const tot = allS.reduce((a, F) => a + (F?.stats.duration || 0), 0), photos = allS.reduce((a, F) => a + (F?.stats.photos || 0), 0);
    ui.mtot.textContent = `${n} missions · ${clock(tot)} flying in all · ${fmt(photos)} photos · a battery each`;
    ui.chain.checked = st.chain;
    ui.mrows.innerHTML = o.missions.map((m, k) => {
      const F = allS[k], bad = F?.warnings.some((w) => w.level === 'bad');
      return `<button type="button" class="sim-mrow${k === st.k ? ' on' : ''}" data-k="${k}"><b>${k + 1}. ${esc(m.name)}</b>` +
        `<span>${F ? `${clock(F.stats.duration)} · ${fmt(F.stats.photos)} photos · ${fmt(F.stats.distance / 1000, 2)} km` : ''}${bad ? ' · <i class="bad">⚠ to check</i>' : ''}</span></button>`;
    }).join('');
  }
  /** Show mission k (from its start); playing on when `play`. */
  function goMission(k, play = false) {
    if (k < 0 || k >= o.missions.length) return;
    const was = st.k;
    st.k = k; st.t = 0; st.playing = play; lastFrame = 0;
    st.home = homeOf(k); st.homeGiven = !!st.home;
    checkHome();
    if (k !== was || !terr) refly(); else { describe(); kick(); }
    if (!play && !st.follow && S && terr) resetView();
    ui.mbtn.classList.remove('flash'); void ui.mbtn.offsetWidth; ui.mbtn.classList.add('flash');
    kick();
  }


  // ---------------- planning on the site ----------------
  // (o.planner: the mission planner's own flights. Heights here are above the take-off point, as the
  // planner's; the site model's are the map's, above the photos' take-off: moved by its ground there.)
  const PL = o.planner || null;
  let planInfo = null;
  const zOf = (pz) => pz - PL.model.takeoffZ(homeLL());
  const zBack = (z) => z + PL.model.takeoffZ(homeLL());
  const KIND_COL = { tree: [0.45, 0.95, 0.5], building: [1, 0.65, 0.3], object: [0.88, 0.88, 0.88] };
  const KIND_NAME = { tree: 'the tree', building: 'the building', object: 'it' };
  const ring = (L, pts, z, c, a) => { for (let i = 0; i < pts.length; i++) { const p = pts[i], q = pts[(i + 1) % pts.length]; L.push(p[0], p[1], z, q[0], q[1], z, ...c, a, -1); } };
  const xyOf = (ll) => frame.toXY(ll[0], ll[1]);
  /** The things on the site (faint rings at their tops), the one chosen, the places too close. */
  function makePlanLayers() {
    if (!PL || !terr) return;
    const L = [];
    for (const ob of PL.model.objects) if (ob.outlineLL.length >= 3) ring(L, ob.outlineLL.map(xyOf), zOf(ob.top) + 0.3, KIND_COL[ob.kind], 0.6);
    freeSet(B.objs); B.objs = lineSet(new Float32Array(L));
    makeSel(); makeConf();
  }
  function makeSel() {
    const L = [], s = st.sel;
    if (s) {
      const pts = s.obj.outlineLL.map(xyOf), zt = zOf(s.obj.top) + 0.3, zb = zOf(s.obj.base), c = [1, 0.92, 0.2];
      ring(L, pts, zt, c, 1); ring(L, pts, zb + 0.2, c, 0.6);
      for (let i = 0; i < pts.length; i += Math.max(1, Math.floor(pts.length / 8))) L.push(pts[i][0], pts[i][1], zb, pts[i][0], pts[i][1], zt, ...c, 0.45, -1);
      if (s.wall) {
        const a = xyOf(s.wall.aLL), b = xyOf(s.wall.bLL), w = [1, 0.3, 0.25];
        for (const [p, q] of [[[a, zb], [b, zb]], [[a, zt], [b, zt]], [[a, zb], [a, zt]], [[b, zb], [b, zt]], [[a, zb], [b, zt]]]) L.push(p[0][0], p[0][1], p[1], q[0][0], q[0][1], q[1], ...w, 1, -1);
      }
    }
    freeSet(B.sel); B.sel = lineSet(new Float32Array(L));
  }
  function makeConf() {
    const L = [], c = [1, 0.15, 0.1];
    for (const k of planInfo?.conflicts || []) {
      const [x, y] = xyOf(k.at), z = k.h, g = ground(x, y);
      L.push(x, y, g, x, y, z, ...c, 0.7, -1, x - 2, y, z, x + 2, y, z, ...c, 1, -1, x, y - 2, z, x, y + 2, z, ...c, 1, -1);
    }
    freeSet(B.conf); B.conf = lineSet(new Float32Array(L));
  }
  const planDist = () => Math.max(2, +ui.pdist.value || Math.max(8, PL.margin() + 3));
  function syncPlan() {
    if (!PL) return;
    const s = st.sel;
    ui.picked.hidden = !s; ui.pickHint.hidden = !!s;
    if (s) {
      const below = -zOf(s.obj.base);
      ui.pickName.textContent = `${PL.describe(s.obj)}${s.wall ? ` · the wall tapped is ${fmt(s.wall.length)} m long` : ''}` +
        (below > 2 ? ` · its foot is ${fmt(below)} m below the take-off` : '');
      ui.pwall.hidden = !s.wall;
    }
    if (!ui.pdist.value) ui.pdist.value = Math.max(8, Math.ceil(PL.margin() + 3));
    ui.psum.textContent = planInfo ? planInfo.summary : '';
    ui.pundo.disabled = !planInfo?.canUndo;
    const c = planInfo?.conflicts || [];
    ui.pconf.innerHTML = planInfo?.error ? `<li class="bad">${esc(planInfo.error)}</li>`
      : c.length ? `<li class="bad">Too close in ${c.length} place${c.length > 1 ? 's' : ''} (red): ${c.slice(0, 3).map((k) => `${fmt(Math.max(0, k.d), 1)} m from ${k.object ? KIND_NAME[k.object.kind].replace('it', 'something') : 'the ground'} at ${fmt(k.h)} m`).join('; ')}${c.length > 3 ? '…' : ''}. Fly further off or higher.</li>`
      : planInfo?.missions?.length ? `<li class="good">Clear of the site model by ${fmt(PL.margin())} m. Thin wires and branches may not be in it.</li>` : '';
  }
  /** The plan's state after a change: its missions shown here (the last, with the new flight), its numbers. */
  async function apply(p, set = true) {
    ui.psum.textContent = 'Planning…';
    try {
      planInfo = await p;
      if (closed) return;
      if (set && planInfo.missions.length) {
        o.missions = planInfo.missions;
        st.k = o.missions.length - 1; st.chain = o.missions.length > 1; st.t = 0; st.playing = false;
        st.home = homeOf(st.k); st.homeGiven = !!st.home; checkHome();
        refly();
      }
      if (planInfo.error) o.toast?.(`No plan made: ${planInfo.error}`);
    } catch (e) { o.toast?.(`Could not plan it: ${e.message}`); }
    makeConf(); syncPlan(); kick();
  }
  function segDist(px, py, a, b) {
    const dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy || 1, t = Math.max(0, Math.min(1, ((px - a[0]) * dx + (py - a[1]) * dy) / l2));
    return Math.hypot(px - a[0] - t * dx, py - a[1] - t * dy);
  }
  /** A tap: the thing there (and its wall nearest the tap) chosen. */
  function pickObject(e) {
    // (on the site model's surface: tree crowns too, which the map's heights may not have)
    const h = pick(e, (x, y) => { const a = PL.model.at(...frame.toLL(x, y)); return a ? Math.max(ground(x, y), zOf(a.z)) : ground(x, y); });
    if (!h) return;
    selectAt(...frame.toLL(h[0], h[1]));
  }
  function selectAt(la, lo) {
    const ob = PL.model.objectAt(la, lo, 3);
    st.sel = null;
    if (ob) {
      const [px, py] = PL.model.toXY(la, lo);
      let wall = null, wd = Infinity;
      for (const w of ob.wallsLL || []) { const d = segDist(px, py, w.a, w.b); if (d < wd) { wd = d; wall = w; } }
      st.sel = { obj: ob, wall: ob.kind === 'tree' ? null : wall };
      ui.plan.hidden = false; ui.opts.hidden = true; ui.planBtn.classList.add('on');
      // (on a phone the panel covers the lower half: the thing moved to the upper part of the view)
      if (phone && view) {
        const [cx, cy] = xyOf(ob.centreLL);
        st.follow = false; view.target = [cx, cy, zOf(ob.top)];
        view.dist = Math.max(25, Math.min(view.dist, 4 * Math.max(...ob.size) + 20));
        pan(0, -cv.clientHeight * 0.22);
      }
    } else if (!ui.plan.hidden) o.toast?.('Nothing over 2 m tall there: tap a building or a tree.');
    makeSel(); syncPlan(); kick();
    return st.sel;
  }
  const r1 = (v) => Math.round(v * 10) / 10 || 0;
  /** The highest ground (this frame's heights) at points [[x, y]] of this frame, the site model's (else what is shown). */
  const groundMax = (pts) => {
    let m = -Infinity;
    for (const [x, y] of pts) { const a = PL.model.at(...frame.toLL(x, y)); m = Math.max(m, a ? zOf(a.ground) : ground(x, y)); }
    return m;
  };
  /** Orbits round the thing chosen: one low looking across at it, one above looking down (and one between when the top is over twice the low one's height). */
  function planOrbits() {
    const ob = st.sel.obj, D = planDist(), m = PL.margin(), base = zOf(ob.base), top = zOf(ob.top), h = Math.max(1, top - base);
    const half = Math.min(ob.size[0], ob.size[1]) / 2, mid = base + 0.45 * h;
    const aim = (z) => Math.max(-80, Math.min(0, -Math.round(Math.atan2(z - mid, D + half * 0.5) / D2R)));
    // (the low one clear of the ground on its circle, a slope included)
    const c = xyOf(ob.centreLL), R = Math.max(...ob.outlineLL.map((q) => { const p = xyOf(q); return Math.hypot(p[0] - c[0], p[1] - c[1]); })) + D;
    const onRing = groundMax(Array.from({ length: 24 }, (_, k) => [c[0] + R * Math.sin((k * Math.PI) / 12), c[1] + R * Math.cos((k * Math.PI) / 12)]));
    const z1 = Math.max(base + 0.5 * h, onRing + m + 1.5), z3 = Math.max(top + Math.max(m + 1, 0.5 * D), z1 + 3);
    const zs = z3 - base > 2 * (z1 - base) ? [z1, base + Math.sqrt((z1 - base) * (z3 - base)), z3] : [z1, z3];
    const name = KIND_NAME[ob.kind] === 'it' ? 'the thing' : KIND_NAME[ob.kind];
    return zs.map((z) => ({ mPattern: 'orbit', mAlt: r1(z), mPitch: aim(z), mFront: 88, mMargin: Math.round(D), mTrigger: 'waypoint', mHover: 1, mSpeed: '', xArea: ob.outlineLL, xName: name }));
  }
  function planWall() {
    const { obj: ob, wall } = st.sel, D = Math.max(planDist(), PL.margin() + 1), base = zOf(ob.base), top = zOf(ob.top);
    // The lowest row as low as is clear of what is under the drone, D out from the wall (open
    // ground by the ground margin), following the ground along the wall; and the wall's own foot
    // (the ground just outside it), for the camera to tilt down to where the row cannot see it level.
    // Both every metre along the wall and a little past its ends (lows: the highest within 1.5 m).
    const a = xyOf(wall.aLL), b = xyOf(wall.bLL), gm = PL.groundMargin?.() ?? PL.margin();
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, u = [(b[0] - a[0]) / len, (b[1] - a[1]) / len], o = wall.out;
    const past = Math.max(8, 0.5 * D), raw = [], lows = [], feet = [];
    const sample = (t, d) => { const x = a[0] + u[0] * t + o[0] * d, y = a[1] + u[1] * t + o[1] * d; return [x, y, PL.model.at(...frame.toLL(x, y))]; };
    for (let t = -past; t <= len + past + 1e-6; t += 0.5) {
      const [x, y, q] = sample(t, D);
      raw.push([t, q ? zOf(q.object ? q.ground : q.z) + gm : ground(x, y) + gm]);
    }
    for (let k = 0; k < raw.length; k += 2) {
      let m = -Infinity;
      for (const [t, z] of raw) if (Math.abs(t - raw[k][0]) <= 1.5) m = Math.max(m, z);
      lows.push([r1(raw[k][0]), r1(Math.max(m, -1e4))]);
    }
    for (let t = 0; t <= len + 1e-6; t += Math.max(1, len / 40)) {
      const q = sample(t, 1)[2];
      if (q) feet.push([r1(t), r1(zOf(q.ground))]);
    }
    if (!feet.length) feet.push([0, r1(base)]);
    for (const L of lows) L[1] = Math.ceil(Math.max(L[1], Math.min(...feet.map((f) => f[1])) + 1.5) * 10 + 1) / 10;
    const z0 = Math.max(...lows.map((L) => L[1]));
    return [{ mPattern: 'facade', mAlt: r1(Math.max(top, z0)), mPitch: 0, mFront: 75, mSide: 65, mMargin: Math.round(D), mTrigger: 'waypoint', mHover: 1, mSpeed: '',
      xWall: { a: wall.aLL, b: wall.bLL, out: wall.out, z0, lows, feet, foot: Math.min(...feet.map((f) => f[1])) }, xArea: ob.outlineLL, xName: KIND_NAME[ob.kind] === 'it' ? 'the thing' : KIND_NAME[ob.kind] }];
  }
  function planTop() {
    const ob = st.sel.obj, D = planDist();
    return [{ mPattern: 'grid', mAlt: r1(zOf(ob.top) + Math.max(D, PL.margin() + 3)), mPitch: -90, mFront: 80, mSide: 70, mMargin: 3, mTrigger: 'waypoint', mHover: 0, mSpeed: '', mAngle: '',
      xArea: ob.rectLL || ob.outlineLL, xName: `over ${KIND_NAME[ob.kind] === 'it' ? 'the thing' : KIND_NAME[ob.kind]}` }];
  }
  // ---- a shot: the drone placed and its camera turned by hand, as the photo will be ----
  function startShot() {
    const ob = st.sel?.obj, D = planDist();
    st.follow = false; st.camMain = false; st.playing = false;
    if (ob) {
      // from where you are looking, D out from the thing, a little above its top, facing its middle
      const c = xyOf(ob.centreLL), { eye } = eyeOf(view);
      let dx = eye[0] - c[0], dy = eye[1] - c[1];
      const l = Math.hypot(dx, dy) || 1, r = Math.max(ob.size[0], ob.size[1]) / 2 + D;
      dx /= l; dy /= l;
      const x = c[0] + dx * r, y = c[1] + dy * r, z = zOf(ob.top) + 2, mid = (zOf(ob.top) + zOf(ob.base)) / 2;
      st.shot = { x, y, z, yaw: (Math.atan2(c[0] - x, c[1] - y) / D2R + 360) % 360, pitch: -Math.atan2(z - mid, r) / D2R };
    } else {
      const { f } = eyeOf(view), k = Math.min(view.dist, 40), t = view.target;
      const x = t[0] - f[0] * k, y = t[1] - f[1] * k;
      st.shot = { x, y, z: Math.max(ground(x, y) + 5, t[2] - f[2] * k), yaw: view.yaw, pitch: -view.pitch };
    }
    ui.shotbar.hidden = false; ui.plan.hidden = true; ui.root.classList.add('sim-shooting');
    syncButtons(); kick();
  }
  function endShot() { st.shot = null; ui.shotbar.hidden = true; ui.plan.hidden = false; ui.root.classList.remove('sim-shooting'); kick(); }
  /** Move the shot: sideways (right), forwards (along the view, level), up (metres). */
  function shotMove(right, fwd, upM) {
    const s = st.shot, y = s.yaw * D2R;
    s.x += Math.cos(y) * right + Math.sin(y) * fwd; s.y += -Math.sin(y) * right + Math.cos(y) * fwd;
    s.z = Math.max(ground(s.x, s.y) + 1, s.z + upM);
    kick();
  }
  // what the camera looks at, and how far
  function shotAim() {
    const s = st.shot, { f } = cameraAxes(s.yaw, s.pitch), h = rayGround([s.x, s.y, s.z], f, ground, 2000);
    return h[3] ? Math.hypot(h[0] - s.x, h[1] - s.y, h[2] - s.z) : null;
  }
  function shotHud() {
    const s = st.shot, [la, lo] = frame.toLL(s.x, s.y), agl = s.z - ground(s.x, s.y), aim = shotAim();
    const c = PL.model.clearAt(la, lo, zBack(s.z), PL.margin(), PL.groundMargin?.() ?? PL.margin());
    ui.hud.innerHTML = `<div class="sim-phase"><b>Setting up a shot</b> ${planInfo?.flights?.length ? '' : ''}</div>` +
      `<div><span>Height</span><b>${fmt(s.z)} m</b></div><div><span>Above ground</span><b class="${agl < 3 ? 'bad' : ''}">${fmt(agl)} m</b></div>` +
      `<div><span>Facing</span><b>${fmt(s.yaw)}°</b></div><div><span>Camera</span><b>${fmt(s.pitch)}°</b></div>` +
      `<div><span>To what it sees</span><b>${aim != null ? `${fmt(aim, 1)} m` : '–'}</b></div>` +
      `<div><span>Clearance</span><b class="${c ? 'bad' : ''}">${c ? `${fmt(c.d, 1)} m${c.object ? ` from ${KIND_NAME[c.object.kind].replace('it', 'something')}` : ''}` : `over ${fmt(PL.margin())} m`}</b></div>`;
  }
  function addShot() {
    const s = st.shot, [lat, lon] = frame.toLL(s.x, s.y), aim = shotAim(), ob = st.sel?.obj;
    let hd = ((s.yaw + 540) % 360) - 180;
    const shot = { lat, lon, height: r1(s.z), heading: r1(hd) || 0, pitch: Math.round(s.pitch), dist: aim ? r1(aim) : null };
    apply(PL.addShot(shot, { name: ob ? KIND_NAME[ob.kind].replace(/^it$/, 'the thing') : null, outline: ob?.outlineLL || null }));
    o.toast?.('Shot added to the plan: set up another, or Done.');
  }
  if (PL) {
    ui.planBtn.hidden = false;
    ui.planBtn.addEventListener('click', () => { if (st.shot) endShot(); ui.plan.hidden = !ui.plan.hidden; ui.planBtn.classList.toggle('on', !ui.plan.hidden); if (!ui.plan.hidden) { ui.opts.hidden = true; ui.mlist.hidden = true; } });
    ui.pclose.addEventListener('click', () => { ui.plan.hidden = true; ui.planBtn.classList.remove('on'); });
    ui.porbit.addEventListener('click', () => { if (st.sel) apply(PL.addFlights(planOrbits())); });
    ui.pwall.addEventListener('click', () => { if (st.sel?.wall) apply(PL.addFlights(planWall())); });
    ui.ptop.addEventListener('click', () => { if (st.sel) apply(PL.addFlights(planTop())); });
    ui.pshot.addEventListener('click', startShot);
    ui.pshotHere.addEventListener('click', () => { st.sel = null; makeSel(); startShot(); });
    ui.pundo.addEventListener('click', () => apply(PL.undo()));
    ui.shotbar.addEventListener('click', (e) => {
      const a = e.target.closest('button')?.dataset.a;
      if (!a || !st.shot) return;
      if (a === 'add') addShot();
      else if (a === 'done') endShot();
      else shotMove(...{ up: [0, 0, 1], down: [0, 0, -1], left: [-2, 0, 0], right: [2, 0, 0], near: [0, 2, 0], far: [0, -2, 0] }[a]);
    });
    // (on a phone the panel would cover half the site: it opens when something is tapped)
    if (!phone) { ui.plan.hidden = false; ui.planBtn.classList.add('on'); } else o.toast?.('Tap a building or a tree to plan around it (Plan for more).');
    syncPlan();
  }

  // ---------------- buttons ----------------
  function syncButtons() {
    ui.follow.classList.toggle('on', st.follow); ui.follow.setAttribute('aria-pressed', st.follow);
    ui.cam.classList.toggle('on', st.camMain); ui.cam.setAttribute('aria-pressed', st.camMain);
    for (const b of ui.groundSeg.querySelectorAll('button')) b.classList.toggle('on', b.dataset.g === st.ground);
    ui.prints.checked = st.prints; ui.insetBox.checked = st.inset;
  }
  ui.play.addEventListener('click', () => {
    if (!S) return;
    if (!st.playing && st.t >= S.stats.duration - 0.01) st.t = 0;
    st.playing = !st.playing;
    if (st.playing && !st.follow && view && view.dist > 400) { st.follow = true; view.dist = Math.min(view.dist, 160); syncButtons(); }
    lastFrame = 0; kick();
  });
  ui.time.addEventListener('input', () => { st.t = +ui.time.value; kick(); });
  ui.speed.innerHTML = SPEEDS.map((s) => `<option value="${s}">${s}×</option>`).join('');
  ui.speed.value = SPEEDS.includes(st.speed) ? st.speed : 10;
  ui.speed.addEventListener('change', () => { st.speed = +ui.speed.value; localStorage.setItem('om.simSpeed', st.speed); });
  ui.follow.addEventListener('click', () => {
    st.follow = !st.follow;
    if (st.follow && view) view.dist = Math.min(view.dist, 160);
    syncButtons(); kick();
  });
  ui.cam.addEventListener('click', () => { st.camMain = !st.camMain; syncButtons(); kick(); });
  const whole = () => { st.follow = false; st.camMain = false; resetView(); syncButtons(); ui.opts.hidden = true; kick(); };
  ui.reset.addEventListener('click', whole);
  ui.whole.addEventListener('click', whole);
  ui.compassBtn.addEventListener('click', () => { if (view) { view.yaw = 0; kick(); } });
  ui.optsBtn.addEventListener('click', () => { ui.opts.hidden = !ui.opts.hidden; if (!ui.opts.hidden) ui.mlist.hidden = true; });
  ui.warnBtn.addEventListener('click', () => { ui.warn.hidden = !ui.warn.hidden; if (!ui.warn.hidden) ui.mlist.hidden = true; });
  ui.warnClose.addEventListener('click', () => { ui.warn.hidden = true; });
  ui.groundSeg.addEventListener('click', (e) => {
    const g = e.target.closest('button')?.dataset.g;
    if (!g || g === st.ground) return;
    st.ground = g; localStorage.setItem('om.simGround', g); syncButtons();
    texInfo = null; if (terr) makeTerrain(); loadImagery(); kick();
  });
  ui.mineSeg.addEventListener('click', (e) => {
    const m = e.target.closest('button')?.dataset.m;
    if (!m || m === st.mine || !mine) return;
    st.mine = st.want = m;
    if (m === 'model' && !B.model) makeModel();
    if (m === 'splats' && !splats) { status('Getting the splats ready…'); makeSplats(); status(''); }
    syncMine(); refly();
  });
  ui.mineFile.addEventListener('change', async () => {
    const files = [...ui.mineFile.files];
    ui.mineFile.value = '';
    if (!files.length) return;
    status('Opening your map…');
    try {
      const got = await siteFromFiles(files, { maxSide: phone ? 2048 : 4096 });
      if (closed) return;
      dropSite();
      mine = got; st.mine = st.want = 'map';
      buildSite();
      if (!siteG) o.toast?.('That map is not under this flight.');
      refly();
    } catch (e) { describe(); o.toast?.(`Could not open it: ${e.message}`); }
  });
  ui.prints.addEventListener('change', () => { st.prints = ui.prints.checked; kick(); });
  ui.insetBox.addEventListener('change', () => { st.inset = ui.insetBox.checked; kick(); });
  ui.droneSel.innerHTML = Object.entries(o.drones).map(([k, d]) => `<option value="${k}">${d.name}</option>`).join('');
  ui.droneSel.value = st.drone;
  ui.droneSel.addEventListener('change', () => { st.drone = ui.droneSel.value; refly(); });
  ui.batt.value = st.battery;
  ui.batt.addEventListener('change', () => { const b = +ui.batt.value; if (b > 0) { st.battery = b; refly(); } });
  ui.moveHome.addEventListener('click', () => {
    st.placing = !st.placing;
    ui.moveHome.classList.toggle('on', st.placing); ui.root.classList.toggle('sim-placing', st.placing);
    if (st.placing) { st.camMain = false; syncButtons(); ui.opts.hidden = true; o.toast?.('Tap the ground where you will take off.'); }
  });
  ui.mbtn.addEventListener('click', () => { ui.mlist.hidden = !ui.mlist.hidden; if (!ui.mlist.hidden) { ui.warn.hidden = true; ui.opts.hidden = true; } });
  ui.mrows.addEventListener('click', (e) => {
    const b = e.target.closest('[data-k]');
    if (!b) return;
    ui.mlist.hidden = true;
    if (+b.dataset.k !== st.k) goMission(+b.dataset.k, false);
  });
  ui.chain.addEventListener('change', () => { st.chain = ui.chain.checked; });
  const close = () => {
    closed = true; cancelAnimationFrame(raf);
    splats?.dispose(); splats = null;
    removeEventListener('keydown', onKey); removeEventListener('resize', kick);
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    ui.root.remove();
    if (!document.querySelector('.view3d:not([hidden])')) document.body.classList.remove('v3-open');
  };
  const onKey = (e) => {
    if (e.key === 'Escape') { if (st.shot) endShot(); else if (!ui.opts.hidden) ui.opts.hidden = true; else if (!ui.mlist.hidden) ui.mlist.hidden = true; else close(); }
    else if ((e.key === ']' || e.key === '[') && o.missions.length > 1) goMission(st.k + (e.key === ']' ? 1 : -1), st.playing);
    else if (e.key === ' ' && e.target === document.body) { e.preventDefault(); ui.play.click(); }
  };
  ui.close.addEventListener('click', close);
  addEventListener('keydown', onKey);
  addEventListener('resize', kick);
  syncButtons();
  syncMine();
  syncMissions();
  resize();
  kick();
  try { await load(); } catch (e) { status(`Could not simulate it: ${e.message}`); }
  if (PL && !closed) apply(PL.state(), false);
  return { close, state: () => ({ t: st.t, duration: S?.stats.duration, stats: S?.stats, warnings: S?.warnings, playing: st.playing, imagery: !!texInfo, heights: terr?.heights,
    k: st.k, missions: o.missions.length, total: allS.reduce((a, F) => a + (F?.stats.duration || 0), 0), home: st.home,
    mine: st.mine, site: mine ? { name: mine.name, fit: siteFit, cells: siteG ? siteG.nx * siteG.ny : 0, mesh: B.site?.count || 0, model: B.model?.count || 0, splats: splats?.n || 0, hasSplats: mine.splats?.n || 0 } : null, ground }),
    seek(t) { st.t = Math.max(0, Math.min(S?.stats.duration || 0, t)); kick(); },
    // (for tests: planning)
    plan: () => (PL ? { sel: st.sel ? { id: st.sel.obj.id, kind: st.sel.obj.kind, wall: !!st.sel.wall } : null, shot: st.shot ? { ...st.shot } : null, info: planInfo ? { summary: planInfo.summary, conflicts: planInfo.conflicts.length, missions: planInfo.missions.length, error: planInfo.error } : null, objects: PL.model.objects.length, missions: o.missions.length, lines: { objs: B.objs?.n || 0, sel: B.sel?.n || 0, conf: B.conf?.n || 0 } } : null),
    selectAt: (la, lo) => (PL ? selectAt(la, lo) : null),
    objects: () => (PL ? PL.model.objects.map((ob) => ({ id: ob.id, kind: ob.kind, height: ob.height, area: ob.area, green: ob.green, rough: ob.rough, fill: ob.fill, base: zOf(ob.base), centreLL: ob.centreLL, zTop: zOf(ob.top), surface: ground(...xyOf(ob.centreLL)) })) : []),
    /** Where a place shows on the screen (the orbit view), in page pixels. */
    screenOf(la, lo, h) {
      const [x, y] = frame.toXY(la, lo), r = cv.getBoundingClientRect(), c = orbitCam(r.width / r.height).vp, v = [x, y, h, 1];
      const q = [0, 1, 2, 3].map((i) => c[i] * v[0] + c[4 + i] * v[1] + c[8 + i] * v[2] + c[12 + i] * v[3]);
      return [r.left + ((q[0] / q[3] + 1) / 2) * r.width, r.top + ((1 - q[1] / q[3]) / 2) * r.height];
    } };
}

// ---------------- the page ----------------
function build() {
  const root = document.createElement('div');
  root.className = 'view3d sim';
  root.setAttribute('role', 'dialog');
  root.setAttribute('aria-label', 'Flight simulation');
  root.innerHTML = `
    <canvas class="sim-canvas"></canvas>
    <div class="v3-top sim-top">
      <div class="sim-head"><div class="sim-headrow"><strong class="sim-title">Flight simulation</strong><button class="sim-mbtn" type="button" hidden></button></div><span class="v3-status sim-status">Loading…</span></div>
      <button class="sim-chip sim-warnbtn" type="button">ⓘ Notes</button>
      <button class="v3-close sim-close" type="button" aria-label="Close">✕</button>
    </div>
    <div class="sim-mlist" hidden><div class="sim-mtot"></div><label class="sim-optrow"><input type="checkbox" class="sim-chain"> Fly them one after another (each on a new battery)</label><div class="sim-mrows"></div></div>
    <div class="sim-warn" hidden><button class="sim-warnclose" type="button" aria-label="Hide">✕</button><ul class="advice sim-warnlist"></ul></div>
    <div class="sim-hud"></div>
    <div class="sim-inset"><span class="sim-insetlabel">Camera</span></div>
    <button class="v3-compass sim-compass" type="button" aria-label="Face north"><span>N</span></button>
    <div class="sim-opts" hidden>
      <div class="sim-optrow"><span>Ground</span><div class="seg sim-ground"><button type="button" data-g="satellite">Satellite</button><button type="button" data-g="map">Street map</button><button type="button" data-g="plain">Plain</button></div></div>
      <div class="sim-optrow"><span>Your map</span><div class="seg sim-mine" hidden><button type="button" data-m="off">Off</button><button type="button" data-m="map">Map</button><button type="button" data-m="model" class="sim-minemodel">3D model</button><button type="button" data-m="splats" class="sim-minesplats">Splats</button></div></div>
      <div class="sim-optrow sim-minerow"><label class="btn">Open a GeoTIFF…<input type="file" class="sim-minefile" accept=".tif,.tiff,image/tiff" multiple hidden></label><span class="muted small sim-mineinfo"></span></div>
      <label class="sim-optrow"><span>Drone</span><select class="sim-drone"></select></label>
      <label class="sim-optrow"><span>Battery (min)</span><input class="sim-batt" type="number" min="5" max="60" step="1"></label>
      <label class="sim-optrow"><input type="checkbox" class="sim-prints"> Where the photos land</label>
      <label class="sim-optrow"><input type="checkbox" class="sim-insetbox"> Small second view</label>
      <div class="sim-optrow"><button type="button" class="btn sim-movehome">Move take-off</button><span class="muted small">Heights are above where you take off.</span></div>
      <div class="sim-optrow"><button type="button" class="btn sim-whole">Show the whole route</button></div>
    </div>
    <div class="v3-bar sim-bar">
      <button class="btn sim-play" type="button" aria-label="Play">▶</button>
      <input class="sim-time" type="range" min="0" max="1" step="0.1" value="0" aria-label="Time">
      <span class="sim-clock">0:00</span>
      <select class="sim-speed" aria-label="Speed"></select>
      <button class="btn sim-follow" type="button" aria-pressed="false">Follow</button>
      <button class="btn sim-cam" type="button" aria-pressed="false">Camera</button>
      <button class="btn sim-reset" type="button" aria-label="Whole route">⟲</button>
      <button class="btn sim-planbtn" type="button" hidden>Plan</button>
      <button class="btn sim-optsbtn" type="button" aria-label="Options">⚙</button>
    </div>
    <div class="sim-plan" hidden>
      <div class="sim-optrow"><b>Plan on the site</b><span><button type="button" class="btn sim-pundo" disabled>Undo</button> <button type="button" class="btn sim-pclose" aria-label="Hide">✕</button></span></div>
      <div class="muted small sim-psum"></div>
      <div class="small sim-pickhint">Tap a building or a tree (their tops are ringed) to plan around it, or set up a shot from anywhere.</div>
      <div class="sim-picked" hidden>
        <div class="sim-pickname"></div>
        <label class="sim-optrow"><span>Distance from it (m)</span><input type="number" class="sim-pdist" min="2" max="80" step="1"></label>
        <div class="sim-pbtns"><button type="button" class="btn sim-porbit">Orbit it</button><button type="button" class="btn sim-pwall">Close-up of this wall</button><button type="button" class="btn sim-ptop">Grid over it</button><button type="button" class="btn sim-pshot">Set up a shot of it</button></div>
      </div>
      <div class="sim-optrow"><button type="button" class="btn sim-pshothere">Set up a shot from here</button></div>
      <ul class="advice sim-pconf"></ul>
    </div>
    <div class="sim-shotbar" hidden>
      <span class="small sim-shothint">Drag to turn and tilt the camera.</span>
      <div class="sim-pbtns"><button type="button" class="btn" data-a="up" aria-label="Up 1 m">▲</button><button type="button" class="btn" data-a="down" aria-label="Down 1 m">▼</button><button type="button" class="btn" data-a="left" aria-label="Left 2 m">◀</button><button type="button" class="btn" data-a="right" aria-label="Right 2 m">▶</button><button type="button" class="btn" data-a="near">Closer</button><button type="button" class="btn" data-a="far">Further</button></div>
      <div class="sim-pbtns"><button type="button" class="btn primary" data-a="add">Add this shot</button><button type="button" class="btn" data-a="done">Done</button></div>
    </div>
    <div class="sim-credit"></div>`;
  document.body.appendChild(root);
  const q = (s) => root.querySelector(s);
  return {
    root, canvas: q('.sim-canvas'), top: q('.sim-top'), bar: q('.sim-bar'), title: q('.sim-title'), status: q('.sim-status'),
    close: q('.sim-close'), hud: q('.sim-hud'), inset: q('.sim-inset'), insetLabel: q('.sim-insetlabel'), compass: q('.sim-compass span'), compassBtn: q('.sim-compass'),
    play: q('.sim-play'), time: q('.sim-time'), clock: q('.sim-clock'), speed: q('.sim-speed'), follow: q('.sim-follow'), cam: q('.sim-cam'),
    reset: q('.sim-reset'), whole: q('.sim-whole'), optsBtn: q('.sim-optsbtn'), opts: q('.sim-opts'), groundSeg: q('.sim-ground'), prints: q('.sim-prints'), insetBox: q('.sim-insetbox'),
    mineSeg: q('.sim-mine'), mineModel: q('.sim-minemodel'), mineSplats: q('.sim-minesplats'), mineFile: q('.sim-minefile'), mineInfo: q('.sim-mineinfo'),
    droneSel: q('.sim-drone'), batt: q('.sim-batt'), moveHome: q('.sim-movehome'),
    mbtn: q('.sim-mbtn'), mlist: q('.sim-mlist'), mtot: q('.sim-mtot'), chain: q('.sim-chain'), mrows: q('.sim-mrows'),
    planBtn: q('.sim-planbtn'), plan: q('.sim-plan'), psum: q('.sim-psum'), pundo: q('.sim-pundo'), pclose: q('.sim-pclose'), pickHint: q('.sim-pickhint'), picked: q('.sim-picked'), pickName: q('.sim-pickname'),
    pdist: q('.sim-pdist'), porbit: q('.sim-porbit'), pwall: q('.sim-pwall'), ptop: q('.sim-ptop'), pshot: q('.sim-pshot'), pshotHere: q('.sim-pshothere'), pconf: q('.sim-pconf'), shotbar: q('.sim-shotbar'),
    warn: q('.sim-warn'), warnList: q('.sim-warnlist'), warnBtn: q('.sim-warnbtn'), warnClose: q('.sim-warnclose'), credit: q('.sim-credit'), clockAll: '',
  };
}
