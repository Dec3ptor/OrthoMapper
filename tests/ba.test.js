import { test } from 'node:test';
import assert from 'node:assert/strict';
import { bundleAdjust, problemFromTracks, pruneOutliers } from '../js/ba.js';
import { makeIntrinsics, rotationFromYPR, project } from '../js/camera.js';
import { rng, expSO3, mat3Mul } from '../js/linalg.js';

function synth(seed = 3) {
  const r = rng(seed);
  const gauss = () => { let s = 0; for (let i = 0; i < 6; i++) s += r(); return (s - 3) * Math.SQRT2; };
  const Ktrue = makeIntrinsics(4000, 3000, 2900, { k1: -0.08, k2: 0.03 });
  const cams = [];
  for (let row = 0; row < 4; row++) for (let col = 0; col < 6; col++) {
    const C = [col * 14 + gauss() * 0.05, row * 22, 60 + gauss() * 0.3];
    const R = mat3Mul(expSO3([gauss() * 0.01, gauss() * 0.01, gauss() * 0.01]), rotationFromYPR(row % 2 ? 180 : 0, -90, 0));
    cams.push({ R, C });
  }
  const pts = [];
  for (let i = 0; i < 1500; i++) pts.push([-20 + r() * 110, -20 + r() * 105, gauss() * 3]);
  const tracks = { start: [0], cam: [], u: [], v: [] };
  for (const X of pts) {
    let n = 0;
    cams.forEach((c, ci) => {
      const p = project(Ktrue, c.R, c.C, X[0], X[1], X[2]);
      if (p && p[0] > 0 && p[1] > 0 && p[0] < 3999 && p[1] < 2999) { tracks.cam.push(ci); tracks.u.push(p[0] + gauss() * 0.4); tracks.v.push(p[1] + gauss() * 0.4); n++; }
    });
    if (n < 2) { tracks.cam.length -= n; tracks.u.length -= n; tracks.v.length -= n; continue; }
    tracks.start.push(tracks.cam.length);
  }
  tracks.n = tracks.start.length - 1;
  return { Ktrue, cams, pts, tracks, gauss };
}

test('bundle adjustment recovers poses and distortion from noisy priors', () => {
  const { Ktrue, cams, tracks, gauss } = synth();
  const K0 = makeIntrinsics(4000, 3000, 2900 * 1.02);
  const intr = [{ K: { ...K0 }, free: ['f', 'k1', 'k2'], prior: { ...K0 }, sigma: { f: 150 } }];
  const est = cams.map((c) => {
    const priorC = [c.C[0] + gauss() * 1.5, c.C[1] + gauss() * 1.5, c.C[2] + gauss() * 0.5];
    const priorR = mat3Mul(expSO3([gauss() * 0.03, gauss() * 0.03, gauss() * 0.03]), c.R);
    return { R: priorR.slice(), C: priorC.slice(), k: 0, priorC, sigC: [3, 3, 1.5], priorR, sigR: [0.05, 0.05, 0.05] };
  });
  const camOf = new Map(cams.map((_, i) => [i, i]));
  const tr = { n: tracks.n, start: Int32Array.from(tracks.start), cam: Int32Array.from(tracks.cam), u: Float64Array.from(tracks.u), v: Float64Array.from(tracks.v) };
  const { P } = problemFromTracks(tr, camOf, est, intr);
  const r1 = bundleAdjust(P, { iters: 50, huber: 3 });
  pruneOutliers(P, 4);
  const r2 = bundleAdjust(P, { iters: 50, huber: 3 });
  assert.ok(r1.startRms > 5, 'starts far off: ' + r1.startRms);
  assert.ok(r2.rms < 0.7, 'final rms ' + r2.rms);
  assert.ok(Math.abs(intr[0].K.k1 - Ktrue.k1) < 0.01, 'k1 ' + intr[0].K.k1);
  // relative geometry: distances between cameras match truth to a few cm
  let maxErr = 0;
  for (let a = 0; a < cams.length; a++) for (let b = a + 1; b < cams.length; b++) {
    const dt = Math.hypot(...[0, 1, 2].map((i) => cams[a].C[i] - cams[b].C[i]));
    const de = Math.hypot(...[0, 1, 2].map((i) => P.cams[a].C[i] - P.cams[b].C[i]));
    maxErr = Math.max(maxErr, Math.abs(dt - de) / dt);
  }
  assert.ok(maxErr < 0.01, 'relative distance error ' + maxErr);
});
