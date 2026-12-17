// Videos of the 3D view (js/video.js): the camera moves, recorded moves, sizes and the MP4 file; and
// the splat viewer's Edges setting (tidySplats in js/splat.js).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { MOVES, cameraPath, recordedPath, videoSize, muxMP4, mp4Boxes } from '../js/video.js';
import { SF, tidySplats } from '../js/splat.js';

const DEG = Math.PI / 180;
const v0 = { target: [1, 2, 3], dist: 50, yaw: 0.3, pitch: 30 * DEG };
const eye = (v) => { const c = Math.cos(v.pitch); return [v.target[0] - v.dist * Math.sin(v.yaw) * c, v.target[1] - v.dist * Math.cos(v.yaw) * c, v.target[2] + v.dist * Math.sin(v.pitch)]; };
const close = (a, b, tol = 1e-9) => assert.ok(Math.abs(a - b) <= tol, `${a} ≠ ${b}`);

test('every move starts where the view is (but rise, from low down) and stays in bounds', () => {
  for (const k of Object.keys(MOVES)) {
    if (k === 'mine') continue;
    const f = cameraPath(k, v0, 1);
    for (let i = 0; i <= 50; i++) {
      const v = f(i / 50);
      assert.ok(v.pitch >= 3 * DEG - 1e-12 && v.pitch <= 89.5 * DEG + 1e-12, `${k}: pitch`);
      assert.ok(v.dist > 0 && Number.isFinite(v.yaw), k);
      assert.deepEqual(v.target, v0.target, k);
    }
    if (k !== 'rise' && k !== 'top' && k !== 'flyby') { const s = f(0); close(s.yaw, v0.yaw); close(s.dist, v0.dist); close(s.pitch, v0.pitch); }
  }
});

test('an orbit turns once round at a steady distance and comes back to the start', () => {
  const f = cameraPath('orbit', v0, -1), a = f(0), b = f(1), m = f(0.5);
  close(b.yaw, a.yaw - 2 * Math.PI);
  eye(a).forEach((x, i) => close(x, eye(b)[i], 1e-9));
  close(m.dist, v0.dist); close(m.yaw, v0.yaw - Math.PI);
});

test('a flyby is a straight line at one height, symmetric about the middle', () => {
  const f = cameraPath('flyby', v0, 1), pts = [0, 0.25, 0.5, 0.75, 1].map((t) => eye(f(t)));
  for (const p of pts) close(p[2], pts[0][2], 1e-9);
  // (collinear: the cross product of the steps is nil)
  const d1 = [pts[4][0] - pts[0][0], pts[4][1] - pts[0][1]];
  for (const p of pts) close(d1[0] * (p[1] - pts[0][1]) - d1[1] * (p[0] - pts[0][0]), 0, 1e-6);
  // the middle: where the view is now; the ends as far either side
  eye(v0).forEach((x, i) => close(pts[2][i], x, 1e-9));
  close(Math.hypot(pts[0][0] - pts[2][0], pts[0][1] - pts[2][1]), Math.hypot(pts[4][0] - pts[2][0], pts[4][1] - pts[2][1]), 1e-9);
});

test('push in ends closer, from above looks straight down', () => {
  assert.ok(cameraPath('push', v0)(1).dist < 0.5 * v0.dist);
  close(cameraPath('top', v0)(0.3).pitch, 89 * DEG);
});

test('recorded moves: smoothed, across a turn of the yaw, and at the times between samples', () => {
  const S = [];
  for (let i = 0; i <= 90; i++) {
    const t = i / 30, yaw = ((3 + t) % (2 * Math.PI)) - (i % 2 ? 0.01 : -0.01); // (wraps past 2π; shaky)
    S.push({ t: 10 + t, target: [t, 0, 0], dist: 20 * Math.exp(t * 0.1), yaw, pitch: 0.5 });
  }
  const P = recordedPath(S);
  close(P.secs, 3, 1e-9);
  const m = P.at(1.5);
  close(m.target[0], 1.5, 1e-6);
  close(m.yaw, 4.5, 1e-3); // (no jump at 2π; the shake averaged out)
  close(m.dist, 20 * Math.exp(0.15), 0.05);
  close(m.pitch, 0.5, 1e-12);
  assert.throws(() => recordedPath([]));
});

test('video sizes: even, the shape asked, never past the largest texture', () => {
  assert.deepEqual(videoSize('16:9', 1080), [1920, 1080]);
  assert.deepEqual(videoSize('9:16', 1080), [1080, 1920]);
  assert.deepEqual(videoSize('1:1', 720), [720, 720]);
  const [w, h] = videoSize('screen', 1080, 390 / 844);
  assert.equal(w, 1080); assert.ok(h % 2 === 0 && Math.abs(h - 1080 * 844 / 390) <= 2);
  const [a, b] = videoSize('16:9', 1080, 1, 1024);
  assert.equal(a, 1024); assert.ok(b % 2 === 0 && b <= 576);
});

function fakeSamples(n, reorder) {
  // (frames' payloads: a length-prefixed byte run each; with B-frames, a decode order I P B B P B B …)
  const cts = reorder ? [0, ...Array.from({ length: n - 1 }, (_, i) => { const g = Math.floor(i / 3) * 3; return i % 3 === 0 ? Math.min(n - 1, g + 3) : g + (i % 3); })] : null;
  return Array.from({ length: n }, (_, i) => ({ data: Uint8Array.from([0, 0, 0, 3, 0x65, i, 7 + (i % 5)]).slice(0, 7 - (i % 2)), key: i % 30 === 0, cts: reorder ? cts[i] : i }));
}
function readU32(b, o) { return new DataView(b.buffer, b.byteOffset).getUint32(o); }
const find = (list, type) => list.find((x) => x.type === type);

for (const reorder of [false, true]) {
  test(`MP4: the index first, pointing at the frames (${reorder ? 'with' : 'without'} B-frames)`, () => {
    const n = 61, samples = fakeSamples(n, reorder), avcC = Uint8Array.from([1, 0x64, 0, 0x28, 0xff, 0xe1, 0, 4, 0x67, 1, 2, 3, 1, 0, 2, 0x68, 4]);
    const b = muxMP4({ width: 1920, height: 1080, fps: 30, samples, avcC });
    const top = mp4Boxes(b);
    assert.deepEqual(top.map((x) => x.type), ['ftyp', 'moov', 'mdat']);
    assert.equal(top.at(-1).start + top.at(-1).size, b.length);
    const trak = find(find(top, 'moov').kids, 'trak'), stbl = find(find(find(trak.kids, 'mdia').kids, 'minf').kids, 'stbl');
    const stco = find(stbl.kids, 'stco'), at = readU32(b, stco.start + 16);
    assert.equal(at, find(top, 'mdat').start + 8);
    // the frames, in order, where the index says
    const stsz = find(stbl.kids, 'stsz');
    assert.equal(readU32(b, stsz.start + 16), n);
    let o = at;
    for (let i = 0; i < n; i++) {
      const len = readU32(b, stsz.start + 20 + 4 * i);
      assert.equal(len, samples[i].data.length);
      assert.deepEqual(b.subarray(o, o + len), samples[i].data);
      o += len;
    }
    const stss = find(stbl.kids, 'stss');
    assert.equal(readU32(b, stss.start + 12), 3); // (frames 1, 31, 61)
    assert.equal(!!find(stbl.kids, 'ctts'), reorder);
    assert.equal(!!find(trak.kids, 'edts'), reorder);
    // the avcC as given, inside stsd
    const stsd = find(stbl.kids, 'stsd'), s = Buffer.from(b.subarray(stsd.start, stsd.start + stsd.size));
    assert.ok(s.includes(Buffer.from(avcC)));
    // the length: 61 frames at 30 a second (mvhd, 1/1000 s)
    const mvhd = find(find(top, 'moov').kids, 'mvhd');
    assert.equal(readU32(b, mvhd.start + 24), Math.round((n / 30) * 1000));
  });
}

// ---------------- the Edges setting ----------------
function splatSite() {
  let seed = 11;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const P = [];
  const add = (x, y, z, ls = [-2.3, -2.3, -2.3], op = 2) => P.push({ x, y, z, ls, op });
  // the site: a 40 m square of ground with a house, densely covered
  for (let i = 0; i < 20000; i++) { const x = rnd() * 40 - 20, y = rnd() * 40 - 20; add(x, y, Math.abs(x) < 6 && Math.abs(y) < 5 ? 5 + rnd() * 0.2 : rnd() * 0.2); }
  const core = P.length;
  // round it: a thin haze of splats spread wide (the edge seen by few photos)
  for (let i = 0; i < 300; i++) { const a = rnd() * 2 * Math.PI, r = 30 + rnd() * 30; add(r * Math.cos(a), r * Math.sin(a), rnd() * 2, [-1.5, -1.5, -1.5], 0); }
  const haze = P.length;
  add(0, 0, 2, [2.5, 2.5, 2.5]); // huge
  add(3, 3, 1, [1.2, -3.5, -3.5]); // a needle: 3.3 m long, 3 cm across
  add(-5, 4, 80); // a floater, high above
  const N = P.length, S = new Float32Array(N * SF);
  P.forEach((p, i) => { const o = i * SF; S[o] = p.x; S[o + 1] = p.y; S[o + 2] = p.z; S[o + 3] = p.op; S[o + 4] = p.ls[0]; S[o + 5] = p.ls[1]; S[o + 6] = p.ls[2]; S[o + 8] = 1; });
  return { S, N, core, haze };
}

test('Edges: tidy hides the huge, the needles, the floaters and the haze round the edge, not the site', () => {
  const { S, N, core, haze } = splatSite();
  const h = tidySplats(S, N, 1);
  let coreHidden = 0, hazeHidden = 0;
  for (let i = 0; i < core; i++) coreHidden += h[i];
  for (let i = core; i < haze; i++) hazeHidden += h[i];
  assert.ok(coreHidden / core < 0.01, `site hidden: ${coreHidden}`);
  assert.ok(hazeHidden / (haze - core) > 0.8, `haze hidden: ${hazeHidden} of ${haze - core}`);
  assert.equal(h[haze], 1, 'huge'); assert.equal(h[haze + 1], 1, 'needle'); assert.equal(h[haze + 2], 1, 'floater');
  // tidy more: hides at least as many; none: nothing
  const h2 = tidySplats(S, N, 2);
  let a = 0, b = 0;
  for (let i = 0; i < N; i++) { a += h[i]; b += h2[i]; assert.ok(h2[i] >= h[i]); }
  assert.ok(b >= a);
  let core2 = 0;
  for (let i = 0; i < core; i++) core2 += h2[i];
  assert.ok(core2 / core < 0.03, `site hidden at tidy more: ${core2}`);
  assert.ok(tidySplats(S, N, 0).every((x) => x === 0));
});
