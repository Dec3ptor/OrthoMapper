// The AI half of Detect (aiDetect.js), off the page: Segment Anything outlines every distinct thing
// in the picture from above (a grid of prompt points, as SAM's "everything" mode), then CLIP names
// each one against a list of words. Both are open models run in the browser by Transformers.js;
// they are downloaded once (from Hugging Face) and kept by the browser.

import { splatGrid, gather, objectCameras, drawObject } from './objectViews.js';

// SAM: our copy (models/), the same model with its attention worked through in slices, the same
// result with about a sixth of the memory (see models/README.md); CLIP from Hugging Face.
const MODELS = { sam: 'slimsam-77-uniform-sliced', clip: 'Xenova/clip-vit-base-patch16' };
// how the words are put for a picture from straight above, and for one from the side at an angle
const TEMPLATES = ['an aerial photo of {}.', 'a satellite image of {}.', '{}, seen from directly above.'];
const SIDE = ['a photo of {}.', 'a drone photo of {}.', 'a 3D model of {}.'];
let T = null, device = 'wasm';
const t0 = performance.now();
const say = (stage, f = null, extra = {}) => self.postMessage({ progress: true, stage, f, t: Math.round(performance.now() - t0), ...extra });

const files = {};
const progress_callback = (p) => {
  if (p.status === 'progress' && p.total) { files[p.file] = [p.loaded, p.total]; let a = 0, b = 0; for (const [l, t] of Object.values(files)) { a += l; b += t; } say('download', a / b, { mb: b / 1048576 }); }
};

// Safari and every iPhone browser (WebKit): WebKit 26's compiler runs away on ONNX Runtime's
// WebGPU-ready builds (memory grows until iOS closes the page), but not on its plain one.
const webkit = (() => { const ua = navigator.userAgent || ''; return /iPhone|iPad|iPod/.test(ua) || (/AppleWebKit/.test(ua) && !/Chrome|Chromium|Edg|OPR|Android/.test(ua)); })();

/** Transformers.js, and which device this worker runs on: the GPU if wanted and there, else the CPU. */
async function start(lib, want = 'auto') {
  T = await import(lib);
  let gpu = false;
  if (want !== 'wasm' && !webkit) try { gpu = !!(await navigator.gpu?.requestAdapter()); } catch { gpu = false; }
  const onnx = T.env.backends.onnx;
  if (!gpu && onnx?.versions?.web) {
    // the CPU only: ONNX Runtime's plain build (smaller, and the one WebKit is happy with)
    const base = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${onnx.versions.web}/dist/`;
    onnx.wasm.wasmPaths = { mjs: base + 'ort-wasm-simd-threaded.mjs', wasm: base + 'ort-wasm-simd-threaded.wasm' };
  }
  return gpu;
}

async function loadSam(lib, want) {
  const gpu = await start(lib, want);
  T.env.allowLocalModels = true; T.env.allowRemoteModels = false;
  T.env.localModelPath = new URL('../models/', import.meta.url).href;
  const samOn = async (dev) => T.SamModel.from_pretrained(MODELS.sam, { dtype: 'fp32', device: dev, progress_callback });
  let model = null;
  if (gpu) try { model = await samOn('webgpu'); device = 'webgpu'; } catch { model = null; }
  if (!model) { model = await samOn('wasm'); device = 'wasm'; }
  return { model, processor: await T.AutoProcessor.from_pretrained(MODELS.sam, { progress_callback }) };
}
const free = async (m) => { try { await m?.dispose?.(); } catch { /* ignore */ } };

/** Every thing SAM finds: { mw, mh, sx, sy, masks: [{ x0, y0, x1, y1, bits (bbox, row by row), score, area }] }. */
async function segment(sam, img, { grid = 32, batch = 8, maxMasks = 250 } = {}) {
  const { w, h, rgba } = img;
  const rgb = new Uint8ClampedArray(w * h * 3);
  for (let k = 0; k < w * h; k++) { rgb[3 * k] = rgba[4 * k]; rgb[3 * k + 1] = rgba[4 * k + 1]; rgb[3 * k + 2] = rgba[4 * k + 2]; }
  const image = new T.RawImage(rgb, w, h, 3);
  const inputs = await sam.processor(image);
  say('look', 0);
  const emb = await sam.model.get_image_embeddings(inputs);
  const [rh, rw] = inputs.reshaped_input_sizes[0]; // (the picture in SAM's 1024 square)
  // masks at half SAM's input size (the decoder's 256 doubled): about 2 pixels of the picture's 1024 each
  const lw = Math.ceil(rw / 4), lh = Math.ceil(rh / 4), mw = lw * 2, mh = lh * 2;
  // the prompt points: a grid over the parts the splats cover
  const pts = [];
  for (let j = 0; j < grid; j++) for (let i = 0; i < grid; i++) {
    const x = ((i + 0.5) / grid) * w, y = ((j + 0.5) / grid) * h;
    if (rgba[4 * (Math.floor(y) * w + Math.floor(x)) + 3]) pts.push([x, y]);
  }
  const cands = [];
  for (let s = 0; s < pts.length; s += batch) {
    const part = pts.slice(s, s + batch), B = part.length;
    const input_points = sam.processor.reshape_input_points([part.map((p) => [p])], inputs.original_sizes, inputs.reshaped_input_sizes);
    const input_labels = new T.Tensor('int64', new BigInt64Array(B).fill(1n), [1, B, 1]);
    const out = await sam.model({ ...emb, input_points, input_labels });
    const M = out.pred_masks.data, IOU = out.iou_scores.data, [, , K, H4, W4] = out.pred_masks.dims;
    for (let b = 0; b < B; b++) for (let k = 0; k < K; k++) {
      const score = IOU[b * K + k];
      if (score < 0.84) continue;
      const base = ((b * K) + k) * H4 * W4;
      // stability: the area with the cut at +1 against at −1 (as SAM's automatic masks)
      let hi = 0, lo = 0;
      for (let v = 0; v < lh; v++) for (let u = 0; u < lw; u++) { const L = M[base + v * W4 + u]; if (L > 1) hi++; if (L > -1) lo++; }
      if (!lo || hi / lo < 0.88) continue;
      // its box on the decoder's grid (a cell more round), then doubled (bilinear) and cut at 0 there
      let a0 = lw, b0 = lh, a1 = -1, b1 = -1;
      for (let v = 0; v < lh; v++) for (let u = 0; u < lw; u++) if (M[base + v * W4 + u] > 0) { if (u < a0) a0 = u; if (u > a1) a1 = u; if (v < b0) b0 = v; if (v > b1) b1 = v; }
      if (a1 < 0) continue;
      const X0 = Math.max(0, 2 * a0 - 2), X1 = Math.min(mw - 1, 2 * a1 + 3), Y0 = Math.max(0, 2 * b0 - 2), Y1 = Math.min(mh - 1, 2 * b1 + 3);
      if ((X1 - X0 + 1) * (Y1 - Y0 + 1) < 24) continue;
      const tw = X1 - X0 + 1, bits0 = new Uint8Array(tw * (Y1 - Y0 + 1));
      let x0 = mw, y0 = mh, x1 = -1, y1 = -1, area = 0;
      for (let y = Y0; y <= Y1; y++) {
        const fy = Math.min(lh - 1, Math.max(0, (y + 0.5) / 2 - 0.5)), v0 = Math.floor(fy), v1 = Math.min(lh - 1, v0 + 1), ty = fy - v0;
        for (let x = X0; x <= X1; x++) {
          const fx = Math.min(lw - 1, Math.max(0, (x + 0.5) / 2 - 0.5)), u0 = Math.floor(fx), u1 = Math.min(lw - 1, u0 + 1), tx = fx - u0;
          const L = (1 - ty) * ((1 - tx) * M[base + v0 * W4 + u0] + tx * M[base + v0 * W4 + u1]) + ty * ((1 - tx) * M[base + v1 * W4 + u0] + tx * M[base + v1 * W4 + u1]);
          if (L > 0) { bits0[(y - Y0) * tw + x - X0] = 1; area++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
        }
      }
      if (area < 24 || area > 0.85 * mw * mh) continue;
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1, box = new Uint8Array(bw * bh);
      for (let y = 0; y < bh; y++) box.set(bits0.subarray((y0 - Y0 + y) * tw + x0 - X0, (y0 - Y0 + y) * tw + x1 - X0 + 1), y * bw);
      cands.push({ x0, y0, x1, y1, bits: box, score: score * (hi / lo), area });
    }
    for (const t of [out.pred_masks, out.iou_scores, input_points, input_labels]) t?.dispose?.();
    say('outline', Math.min(1, (s + B) / pts.length));
  }
  // the same thing found from several points: keep the best of masks that mostly agree
  cands.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const c of cands) {
    let dup = false;
    for (const k of keep) {
      if (c.x0 > k.x1 || k.x0 > c.x1 || c.y0 > k.y1 || k.y0 > c.y1) continue;
      let both = 0;
      for (let y = Math.max(c.y0, k.y0); y <= Math.min(c.y1, k.y1); y++) for (let x = Math.max(c.x0, k.x0); x <= Math.min(c.x1, k.x1); x++)
        if (c.bits[(y - c.y0) * (c.x1 - c.x0 + 1) + x - c.x0] && k.bits[(y - k.y0) * (k.x1 - k.x0 + 1) + x - k.x0]) both++;
      if (both / (c.area + k.area - both) > 0.7) { dup = true; break; }
    }
    if (!dup) keep.push(c);
    if (keep.length >= maxMasks) break;
  }
  // (a mask cell is 2 of SAM's pixels: fx, fy of the picture's)
  return { mw, mh, fx: (2 * w) / rw, fy: (2 * h) / rh, masks: keep };
}

/** The words' text embeddings for a set of phrasings, each averaged over them: Float32Array (words × D). */
async function textEmbeddings(textModel, tokenizer, words, templates) {
  const texts = words.flatMap((wd) => templates.map((t) => t.replace('{}', wd)));
  let D = 0, TE = null;
  for (let q = 0; q < texts.length; q += 32) {
    const te = (await textModel(tokenizer(texts.slice(q, q + 32), { padding: true, truncation: true }))).text_embeds;
    D = te.dims[1]; TE ??= new Float32Array(texts.length * D); TE.set(te.data, q * D); te.dispose?.();
  }
  const E = new Float32Array(words.length * D), nt = templates.length;
  for (let i = 0; i < words.length; i++) {
    for (let t = 0; t < nt; t++) { const r = (i * nt + t) * D; let n2 = 0; for (let d = 0; d < D; d++) n2 += TE[r + d] ** 2; const s = 1 / Math.sqrt(n2); for (let d = 0; d < D; d++) E[i * D + d] += TE[r + d] * s; }
    let n2 = 0; for (let d = 0; d < D; d++) n2 += E[i * D + d] ** 2; const s = 1 / Math.sqrt(n2); for (let d = 0; d < D; d++) E[i * D + d] *= s;
  }
  return { E, D };
}

/**
 * Each mask's words, likeliest first: [[word, p], …]. CLIP on pictures of it: with the splats
 * (`splats`: { S, n }, `boxes`: each mask's { X0, Y0, X1, Y1, zg, zt } in the world, `geo`: the site
 * picture's { x0, y1, px }), four drawn from the splats (above and three sides, objectViews.js),
 * their probabilities averaged; else the masked crop of the site picture.
 */
async function name(img, seg, words, { batch = 8, splats = null, boxes = null, geo = null, keep = 0 } = {}) {
  const { w, h, rgba } = img;
  // the words' embeddings (CLIP's text half, then let go)
  const tokenizer = await T.AutoTokenizer.from_pretrained(MODELS.clip, { progress_callback });
  const textModel = await T.CLIPTextModelWithProjection.from_pretrained(MODELS.clip, { dtype: 'q8', device: 'wasm', progress_callback });
  const { E, D } = await textEmbeddings(textModel, tokenizer, words, TEMPLATES);
  const ES = splats ? (await textEmbeddings(textModel, tokenizer, words, SIDE)).E : null;
  await free(textModel);
  const { fx, fy } = seg;
  // CLIP's picture half
  const vision = await T.CLIPVisionModelWithProjection.from_pretrained(MODELS.clip, { dtype: 'q8', device: 'wasm', progress_callback });
  const processor = await T.AutoProcessor.from_pretrained(MODELS.clip, { progress_callback });
  const cropOf = (m) => {
    const bw = m.x1 - m.x0 + 1;
    // the crop: its box and a fifth more around, square, at least 40 pixels; outside the mask faded
    const cx = ((m.x0 + m.x1 + 1) / 2) * fx, cy = ((m.y0 + m.y1 + 1) / 2) * fy;
    const S = Math.round(Math.max(40, 1.2 * Math.max((m.x1 - m.x0 + 1) * fx, (m.y1 - m.y0 + 1) * fy)));
    const X0 = Math.round(cx - S / 2), Y0 = Math.round(cy - S / 2), crop = new Uint8ClampedArray(S * S * 3);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const px = X0 + x, py = Y0 + y, o = 3 * (y * S + x);
      if (px < 0 || py < 0 || px >= w || py >= h) { crop[o] = crop[o + 1] = crop[o + 2] = 127; continue; }
      const u = Math.floor(px / fx) - m.x0, v = Math.floor(py / fy) - m.y0;
      const inside = u >= 0 && v >= 0 && u < bw && v <= m.y1 - m.y0 && m.bits[v * bw + u];
      const k = 4 * (py * w + px);
      for (let c = 0; c < 3; c++) crop[o + c] = inside ? rgba[k + c] : 0.35 * rgba[k + c] + 0.65 * 127;
    }
    return new T.RawImage(crop, S, S, 3);
  };
  // the splats near each thing, drawn from four sides
  let grid = null;
  if (splats) grid = splatGrid(splats.S, splats.n, Math.max(geo.px * 16, 1e-6));
  // (which: 'top', the view from above; 'sides', the three at an angle)
  const pick3 = (cams, which) => (which === 'top' ? cams.slice(0, 1) : cams.slice(1));
  const viewsOf = (m, b, which) => {
    const { S } = splats, { x0, y1, px } = geo, bw = m.x1 - m.x0 + 1;
    const hh = Math.max(0, b.zt - b.zg), cellW = Math.max(fx, fy) * px;
    const rho = Math.max(4 * cellW, 0.5 * Math.hypot(b.X1 - b.X0, b.Y1 - b.Y0, hh));
    const target = [(b.X0 + b.X1) / 2, (b.Y0 + b.Y1) / 2, (b.zg + b.zt) / 2];
    const tol = Math.max(0.1 * hh, cellW);
    // (nothing above its top: a tree over a car, a taller roof next door, cut away as in a section)
    let ids = gather(grid, S, [b.X0 - 0.6 * rho, b.Y0 - 0.6 * rho, b.X1 + 0.6 * rho, b.Y1 + 0.6 * rho]).filter((i) => S[i * 16 + 2] <= b.zt + tol);
    const member = (i) => {
      const z = S[i * 16 + 2];
      if (z < b.zg - tol || z > b.zt + tol) return false;
      const u = Math.floor((S[i * 16] - x0) / px / fx) - m.x0, v = Math.floor((y1 - S[i * 16 + 1]) / px / fy) - m.y0;
      return u >= 0 && v >= 0 && u < bw && v <= m.y1 - m.y0 && !!m.bits[v * bw + u];
    };
    // (a big thing, a lawn or a road: every k-th splat, each grown to cover as much: the same look, quicker)
    const CAP = 120000;
    let Sx = S;
    if (ids.length > CAP) {
      const k = ids.length / CAP, grow = 0.5 * Math.log(k);
      const pick = []; for (let t = 0; t < ids.length; t += k) pick.push(ids[Math.floor(t)]);
      Sx = new Float32Array(pick.length * 16);
      pick.forEach((i, j) => { Sx.set(S.subarray(i * 16, i * 16 + 16), j * 16); for (let q = 4; q < 7; q++) Sx[j * 16 + q] += grow; });
      const inside = pick.map(member);
      ids = pick.map((_, j) => j);
      return pick3(objectCameras(target, rho), which).map((cam) => new T.RawImage(drawObject(Sx, ids, (j) => inside[j], cam), cam.w, cam.h, 3));
    }
    return pick3(objectCameras(target, rho), which).map((cam) => new T.RawImage(drawObject(Sx, ids, member, cam), cam.w, cam.h, 3));
  };
  const probs = (ie, b, Ew) => {
    let n2 = 0; for (let d = 0; d < D; d++) n2 += ie[b * D + d] ** 2; const s = 1 / Math.sqrt(n2);
    const logits = words.map((_, i) => { let dot = 0; for (let d = 0; d < D; d++) dot += ie[b * D + d] * s * Ew[i * D + d]; return 100 * dot; });
    const mx = Math.max(...logits), ex = logits.map((l) => Math.exp(l - mx)), sum = ex.reduce((a, c) => a + c, 0);
    return ex.map((e) => e / sum);
  };
  // CLIP's embeddings of a list of pictures, a batch at a time (rows of D)
  const embed = async (pics) => {
    const t1 = performance.now(), out = new Float32Array(pics.length * D);
    for (let q = 0; q < pics.length; q += batch) {
      const pv = await processor(pics.slice(q, q + batch));
      const emb = (await vision(pv)).image_embeds;
      out.set(emb.data, q * D);
      emb.dispose?.(); pv.pixel_values?.dispose?.();
    }
    name.clipMs = (name.clipMs || 0) + performance.now() - t1;
    return out;
  };
  const N = seg.masks.length, P = Array.from({ length: N }, () => null);
  let done = 0, work = 2.5 * N; // (the work: a picture each, then three more for about half)
  const drawn = (m, b, which) => { const t0 = performance.now(), r = viewsOf(m, b, which); name.drawMs = (name.drawMs || 0) + performance.now() - t0; return r; };
  // 1. each thing close up from straight above (drawn from the splats; else the site picture's crop)
  for (let q = 0; q < N; q += batch) {
    const ids = []; for (let i = q; i < Math.min(N, q + batch); i++) ids.push(i);
    const pics = ids.map((i) => (splats && boxes?.[i] ? drawn(seg.masks[i], boxes[i], 'top')[0] : cropOf(seg.masks[i])));
    const ie = await embed(pics);
    ids.forEach((i, j) => { P[i] = probs(ie, j, E); });
    done += ids.length; say('name', Math.min(1, done / work));
  }
  // 2. the things it is not sure of from above (the likeliest word under 60%, or under three times the
  //    next): from three sides as well, the four views' probabilities averaged (the sides with the
  //    photo phrasings)
  const unsure = [];
  if (splats) for (let i = 0; i < N; i++) {
    if (!boxes?.[i]) continue;
    const s2 = [...P[i]].sort((a, c) => c - a);
    if (s2[0] < 0.6 || s2[0] < 3 * s2[1]) unsure.push(i);
  }
  work = done + 3 * unsure.length;
  const per = 3, step = Math.max(1, Math.floor(batch / per));
  for (let q = 0; q < unsure.length; q += step) {
    const ids = unsure.slice(q, q + step), pics = [];
    for (const i of ids) pics.push(...drawn(seg.masks[i], boxes[i], 'sides'));
    // (for checking: the first `keep` such things' four pictures and what the view from above said)
    for (const [j, i] of ids.entries()) if ((name.kept?.length || 0) < keep) {
      const top = drawn(seg.masks[i], boxes[i], 'top')[0];
      (name.kept ??= []).push({ i, above: words.map((wd, k) => [wd, P[i][k]]).sort((a, c) => c[1] - a[1]).slice(0, 3), pics: [top, ...pics.slice(j * per, j * per + per)].map((p) => ({ data: p.data, w: p.width, h: p.height })) });
    }
    const ie = await embed(pics);
    ids.forEach((i, j) => {
      const sum = Float64Array.from(P[i]);
      for (let r = 0; r < per; r++) { const p = probs(ie, j * per + r, ES); for (let k = 0; k < words.length; k++) sum[k] += p[k]; }
      P[i] = Array.from(sum, (v) => v / (per + 1));
    });
    done += 3 * ids.length; say('name', Math.min(1, done / work));
  }
  name.unsure = unsure.length;
  const out = P.map((p) => words.map((wd, i) => [wd, p[i]]).sort((a, c) => c[1] - a[1]));
  await free(vision);
  return out;
}

// Two jobs, each in a worker of its own that the page closes after (a worker's WebAssembly memory
// only ever grows, so closing it is the way to hand the memory back between the two models):
//   sam: { image } → { mw, mh, fx, fy, masks (bits transferred) }
//   clip: { image, seg, words } → { names }
// Batches are small (memory goes with the batch, the result does not); smaller still after a crash.
self.onmessage = async ({ data }) => {
  try {
    const careful = !!data.careful;
    say('load', 0);
    if (data.job === 'sam') {
      const sam = await loadSam(data.lib, data.device);
      const seg = await segment(sam, data.image, { grid: device === 'webgpu' ? 32 : 24, batch: careful ? 4 : device === 'webgpu' ? 16 : 8 });
      await free(sam.model);
      self.postMessage({ done: true, ...seg, device }, seg.masks.map((m) => m.bits.buffer));
    } else {
      await start(data.lib, 'wasm');
      const names = await name(data.image, data.seg, data.words, { batch: careful ? 4 : 8, splats: data.splats, boxes: data.boxes, geo: data.geo, keep: data.keep || 0 });
      self.postMessage({ done: true, names, views: name.kept || null, ms: { draw: Math.round(name.drawMs || 0), clip: Math.round(name.clipMs || 0), things: data.seg.masks.length, sides: name.unsure || 0 } });
    }
  } catch (e) { self.postMessage({ error: e.message || String(e) }); }
};
