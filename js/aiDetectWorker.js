// The AI half of Detect (aiDetect.js), off the page: Segment Anything outlines every distinct thing
// in the picture from above (a grid of prompt points, as SAM's "everything" mode), then CLIP names
// each one against a list of words. Both are open models run in the browser by Transformers.js;
// they are downloaded once (from Hugging Face) and kept by the browser.

const MODELS = { sam: 'Xenova/slimsam-77-uniform', clip: 'Xenova/clip-vit-base-patch16' };
const TEMPLATES = ['an aerial photo of {}.', 'a satellite image of {}.', '{}, seen from directly above.'];
let T = null, sam = null, device = 'wasm';
const t0 = performance.now();
const say = (stage, f = null, extra = {}) => self.postMessage({ progress: true, stage, f, t: Math.round(performance.now() - t0), ...extra });

const files = {};
const progress_callback = (p) => {
  if (p.status === 'progress' && p.total) { files[p.file] = [p.loaded, p.total]; let a = 0, b = 0; for (const [l, t] of Object.values(files)) { a += l; b += t; } say('download', a / b, { mb: b / 1048576 }); }
};

// One model in memory at a time (a phone's tab has little): SAM, then CLIP's text half, then its
// picture half, each let go before the next.
async function loadSam(lib, want = 'auto') {
  if (!T) {
    T = await import(lib);
    T.env.allowLocalModels = false;
  }
  // the picture model on the GPU when the browser has one here (and this is not the light way),
  // else, or if that fails, the CPU, smaller (int8)
  let gpu = false;
  if (want !== 'wasm') try { gpu = !!(await navigator.gpu?.requestAdapter()); } catch { gpu = false; }
  const samOn = async (dev) => T.SamModel.from_pretrained(MODELS.sam, { dtype: dev === 'webgpu' ? 'fp32' : 'q8', device: dev, progress_callback });
  let model = null;
  if (gpu) try { model = await samOn('webgpu'); device = 'webgpu'; } catch { model = null; }
  if (!model) { model = await samOn('wasm'); device = 'wasm'; }
  sam = { model, processor: await T.AutoProcessor.from_pretrained(MODELS.sam, { progress_callback }) };
}
const free = async (m) => { try { await m?.dispose?.(); } catch { /* ignore */ } };

/** Every thing SAM finds: { mw, mh, sx, sy, masks: [{ x0, y0, x1, y1, bits (bbox, row by row), score, area }] }. */
async function segment(img, { grid = 32, batch = 48, maxMasks = 250 } = {}) {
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

/** Each mask's words, likeliest first: [[word, p], …] (CLIP on the masked crop). */
async function name(img, seg, words, { batch = 8 } = {}) {
  const { w, h, rgba } = img;
  // the words' embeddings, averaged over a few phrasings (CLIP's text half, then let go)
  const texts = words.flatMap((wd) => TEMPLATES.map((t) => t.replace('{}', wd)));
  const tokenizer = await T.AutoTokenizer.from_pretrained(MODELS.clip, { progress_callback });
  const textModel = await T.CLIPTextModelWithProjection.from_pretrained(MODELS.clip, { dtype: 'q8', device: 'wasm', progress_callback });
  let D = 0, TE = null;
  for (let q = 0; q < texts.length; q += 32) {
    const te = (await textModel(tokenizer(texts.slice(q, q + 32), { padding: true, truncation: true }))).text_embeds;
    D = te.dims[1]; TE ??= new Float32Array(texts.length * D); TE.set(te.data, q * D); te.dispose?.();
  }
  await free(textModel);
  const E = new Float32Array(words.length * D);
  for (let i = 0; i < words.length; i++) {
    for (let t = 0; t < TEMPLATES.length; t++) { const r = (i * TEMPLATES.length + t) * D; let n2 = 0; for (let d = 0; d < D; d++) n2 += TE[r + d] ** 2; const s = 1 / Math.sqrt(n2); for (let d = 0; d < D; d++) E[i * D + d] += TE[r + d] * s; }
    let n2 = 0; for (let d = 0; d < D; d++) n2 += E[i * D + d] ** 2; const s = 1 / Math.sqrt(n2); for (let d = 0; d < D; d++) E[i * D + d] *= s;
  }
  const out = [];
  const { fx, fy } = seg, BATCH = batch;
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
  for (let q = 0; q < seg.masks.length; q += BATCH) {
    const part = seg.masks.slice(q, q + BATCH);
    const pv = await processor(part.map(cropOf));
    const emb = (await vision(pv)).image_embeds, ie = emb.data;
    for (let b = 0; b < part.length; b++) {
      let n2 = 0; for (let d = 0; d < D; d++) n2 += ie[b * D + d] ** 2; const s = 1 / Math.sqrt(n2);
      const logits = words.map((_, i) => { let dot = 0; for (let d = 0; d < D; d++) dot += ie[b * D + d] * s * E[i * D + d]; return 100 * dot; });
      const mx = Math.max(...logits), ex = logits.map((l) => Math.exp(l - mx)), sum = ex.reduce((a, c) => a + c, 0);
      out.push(words.map((wd, i) => [wd, ex[i] / sum]).sort((a, c) => c[1] - a[1]));
    }
    emb.dispose?.(); pv.pixel_values?.dispose?.();
    say('name', Math.min(1, (q + part.length) / seg.masks.length));
  }
  await free(vision);
  return out;
}

self.onmessage = async ({ data }) => {
  try {
    const light = !!data.light;
    say('load', 0);
    await loadSam(data.lib, light ? 'wasm' : data.device);
    const seg = await segment(data.image, light ? { grid: 20, batch: 12, maxMasks: 150 } : { grid: device === 'webgpu' ? 32 : 24 });
    await free(sam.model); sam = null;
    const names = await name(data.image, seg, data.words, { batch: light ? 4 : 8 });
    const masks = seg.masks.map((m, i) => ({ ...m, names: names[i] }));
    self.postMessage({ done: true, mw: seg.mw, mh: seg.mh, fx: seg.fx, fy: seg.fy, masks, device, light }, masks.map((m) => m.bits.buffer));
  } catch (e) { self.postMessage({ error: e.message || String(e) }); }
};
