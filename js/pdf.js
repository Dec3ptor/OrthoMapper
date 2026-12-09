// A small PDF writer for drawing sheets: vector paths, text in the standard Helvetica fonts, JPEG images,
// transparency. Coordinates are millimetres from the top left of the page; text sizes are points.

// Helvetica and Helvetica-Bold advance widths for WinAnsi codes 32–255, 1/1000 em, two base-36 digits each
const HELV = '7q7q9vfgfgopij5b9999atg87q997q7qfgfgfgfgfgfgfgfgfgfg7q7qg8g8g8fgs7ijijk2k2ijgzlmk27qdwijfgn5k2lmijlmk2ijgzk2ijq8ijijgz7q7q7qd1fg99fgfgdwfgfg7qfgfg6666dw66n5fgfgfgfg99dw7qfgdwk2dwdwdw9a789ag87qfg7q66fg99rsfgfg99rsij99rs7qgz7q7q666699999qfgrs99rsdw99q87qdwij7q99fgfgfgfg78fg99khaafgg899kh99b4g8999999fgex7q9999a5fgn6n6n6gzijijijijijijrsk2ijijijij7q7q7q7qk2k2lmlmlmlmlmg8lmk2k2k2k2ijijgzfgfgfgfgfgfgopdwfgfgfgfg7q7q7q7qfgfgfgfgfgfgfgg8gzfgfgfgfgdwfgdw';
const HELV_BOLD = '7q99d6fgfgopk26m9999atg87q997q7qfgfgfgfgfgfgfgfgfgfg9999g8g8g8gzr3k2k2k2k2ijgzlmk27qfgk2gzn5k2lmijlmk2ijgzk2ijq8ijijgz997q99g8fg99fggzfggzfg99gzgz7q7qfg7qopgzgzgzgzatfg99gzfglmfgfgdwat7satg87qfg7q7qfgdwrsfgfg99rsij99rs7qgz7q7q7q7qdwdw9qfgrs99rsfg99q87qdwij7q99fgfgfgfg7sfg99khaafgg899kh99b4g8999999gzfg7q9999a5fgn6n6n6gzk2k2k2k2k2k2rsk2ijijijij7q7q7q7qk2k2lmlmlmlmlmg8lmk2k2k2k2ijijgzfgfgfgfgfgfgopfgfgfgfgfg7q7q7q7qgzgzgzgzgzgzgzg8gzgzgzgzgzfggzfg';
const unpack = (s) => Array.from({ length: s.length / 2 }, (_, i) => parseInt(s.slice(2 * i, 2 * i + 2), 36));
const WIDTHS = [unpack(HELV), unpack(HELV_BOLD)];
const PT = 25.4 / 72; // mm per point

// Unicode → WinAnsi (cp1252)
const CP1252 = { 0x20ac: 128, 0x201a: 130, 0x0192: 131, 0x201e: 132, 0x2026: 133, 0x2020: 134, 0x2021: 135, 0x02c6: 136, 0x2030: 137, 0x0160: 138, 0x2039: 139, 0x0152: 140, 0x017d: 142, 0x2018: 145, 0x2019: 146, 0x201c: 147, 0x201d: 148, 0x2022: 149, 0x2013: 150, 0x2014: 151, 0x02dc: 152, 0x2122: 153, 0x0161: 154, 0x203a: 155, 0x0153: 156, 0x017e: 158, 0x0178: 159, 0x2212: 45, 0x2009: 32, 0x202f: 32, 0x2192: 0x3e, 0x2264: 0x3c, 0x2265: 0x3e };
export function winAnsi(s) {
  const out = [];
  for (const ch of String(s)) {
    const c = ch.codePointAt(0);
    if (c >= 32 && c < 127) out.push(c);
    else if (c >= 160 && c <= 255) out.push(c);
    else if (CP1252[c] != null) out.push(CP1252[c]);
    else if (c === 10 || c === 9) out.push(32);
    else out.push(63); // ?
  }
  return out;
}

/** Width of a string in mm at `size` pt. */
export function textWidth(s, size, bold = false) {
  const W = WIDTHS[bold ? 1 : 0];
  let w = 0;
  for (const c of winAnsi(s)) w += W[c - 32] ?? 556;
  return (w / 1000) * size * PT;
}

/** Break text into lines no wider than maxW mm (keeps explicit line breaks). */
export function wrapText(s, size, maxW, bold = false) {
  const lines = [];
  for (const para of String(s ?? '').split('\n')) {
    let line = '';
    for (const word of para.split(/\s+/).filter(Boolean)) {
      const t = line ? `${line} ${word}` : word;
      if (line && textWidth(t, size, bold) > maxW) { lines.push(line); line = word; } else line = t;
    }
    lines.push(line);
  }
  return lines;
}

const num = (v) => { const r = Math.round(v * 1000) / 1000; return Object.is(r, -0) ? '0' : String(r); };
const hexRGB = (h) => { const n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => num(v / 255)).join(' '); };

async function zlib(bytes) {
  if (typeof CompressionStream !== 'undefined') {
    const s = new Blob([bytes]).stream().pipeThrough(new CompressionStream('deflate'));
    return new Uint8Array(await new Response(s).arrayBuffer());
  }
  const { deflateSync } = await import('node:zlib');
  return new Uint8Array(deflateSync(bytes));
}

/**
 * One page. Drawing calls take mm (y down) and a style:
 * { stroke: '#rrggbb', fill: '#rrggbb', width (mm), dash: [on, off] (mm), alpha, fillAlpha, cap: 0|1|2, join: 0|1|2 }.
 */
export class PdfPage {
  constructor(doc, w, h) { this.doc = doc; this.w = w; this.h = h; this.ops = []; this.fonts = new Set(); this.images = new Set(); this.states = new Set(); }
  get k() { return 72 / 25.4; }
  push(s) { this.ops.push(s); }
  save() { this.push('q'); }
  restore() { this.push('Q'); }
  alpha(stroke, fill) {
    if ((stroke ?? 1) === 1 && (fill ?? 1) === 1) return;
    const name = this.doc.gstate(stroke ?? 1, fill ?? 1);
    this.states.add(name); this.push(`/${name} gs`);
  }
  style(s, fillable) {
    if (s.stroke) this.push(`${hexRGB(s.stroke)} RG ${num(s.width ?? 0.25)} w ${s.cap ?? 0} J ${s.join ?? 1} j [${(s.dash || []).map(num).join(' ')}] 0 d`);
    if (s.fill && fillable) this.push(`${hexRGB(s.fill)} rg`);
    this.alpha(s.stroke ? s.alpha ?? 1 : 1, s.fill ? s.fillAlpha ?? s.alpha ?? 1 : 1);
    const f = s.fill && fillable, st = !!s.stroke;
    return f && st ? (s.evenOdd ? 'B*' : 'B') : f ? (s.evenOdd ? 'f*' : 'f') : st ? 'S' : 'n';
  }
  /** pts: [[x, y], …], or several rings [[[x, y], …], …] when s.rings. */
  path(pts, s = {}, close = false) {
    if (!pts.length) return;
    const rings = s.rings ? pts : [pts];
    this.save();
    const op = this.style(s, close || s.rings);
    const d = [];
    for (const r of rings) {
      if (r.length < 2) continue;
      d.push(`${num(r[0][0])} ${num(r[0][1])} m`);
      for (let i = 1; i < r.length; i++) d.push(`${num(r[i][0])} ${num(r[i][1])} l`);
      if (close || s.rings) d.push('h');
    }
    this.push(d.join(' ') + ' ' + op);
    this.restore();
  }
  line(x0, y0, x1, y1, s) { this.path([[x0, y0], [x1, y1]], s); }
  rect(x, y, w, h, s = {}) {
    this.save();
    const op = this.style(s, true);
    this.push(`${num(x)} ${num(y)} ${num(w)} ${num(h)} re ${op}`);
    this.restore();
  }
  circle(cx, cy, r, s = {}) {
    const c = 0.5523 * r;
    this.save();
    const op = this.style(s, true);
    this.push(`${num(cx + r)} ${num(cy)} m ${num(cx + r)} ${num(cy + c)} ${num(cx + c)} ${num(cy + r)} ${num(cx)} ${num(cy + r)} c ${num(cx - c)} ${num(cy + r)} ${num(cx - r)} ${num(cy + c)} ${num(cx - r)} ${num(cy)} c ` +
      `${num(cx - r)} ${num(cy - c)} ${num(cx - c)} ${num(cy - r)} ${num(cx)} ${num(cy - r)} c ${num(cx + c)} ${num(cy - r)} ${num(cx + r)} ${num(cy - c)} ${num(cx + r)} ${num(cy)} c h ${op}`);
    this.restore();
  }
  /** Clip what follows (until restore) to a rectangle. */
  clipRect(x, y, w, h) { this.push(`${num(x)} ${num(y)} ${num(w)} ${num(h)} re W n`); }
  /**
   * Text at (x, y), the baseline unless valign says otherwise. o: { size (pt), bold, color, align:
   * 'left' | 'center' | 'right', valign: 'baseline' | 'middle' | 'top' | 'bottom', angle (degrees,
   * anticlockwise), halo: width in mm (white unless haloColor) }.
   */
  text(str, x, y, o = {}) {
    const size = o.size ?? 8, bold = !!o.bold, font = bold ? 'F2' : 'F1';
    this.fonts.add(font);
    const fs = size * PT, w = textWidth(str, size, bold);
    const dx = o.align === 'center' ? -w / 2 : o.align === 'right' ? -w : 0;
    const dy = o.valign === 'middle' ? 0.35 * fs : o.valign === 'top' ? 0.75 * fs : o.valign === 'bottom' ? -0.22 * fs : 0;
    const a = ((o.angle || 0) * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
    // the offsets are along the text's own axes
    const X = x + dx * c + dy * s, Y = y - dx * s + dy * c;
    const hex = winAnsi(str).map((b) => b.toString(16).padStart(2, '0')).join('');
    const tm = `${num(c)} ${num(-s)} ${num(-s)} ${num(-c)} ${num(X)} ${num(Y)} Tm`;
    this.save();
    if (o.alpha != null) this.alpha(o.alpha, o.alpha);
    if (o.halo) this.push(`BT /${font} ${num(fs)} Tf ${tm} 1 Tr ${num(o.halo * 2)} w 1 j ${hexRGB(o.haloColor || '#ffffff')} RG <${hex}> Tj ET`);
    this.push(`BT /${font} ${num(fs)} Tf ${tm} 0 Tr ${hexRGB(o.color || '#000000')} rg <${hex}> Tj ET`);
    this.restore();
    return w;
  }
  /** A JPEG (from PdfDoc.jpeg) filling the box x, y, w, h. */
  image(img, x, y, w, h) {
    this.images.add(img.name);
    this.push(`q ${num(w)} 0 0 ${num(-h)} ${num(x)} ${num(y + h)} cm /${img.name} Do Q`);
  }
}

export class PdfDoc {
  constructor({ title = '', author = '', subject = '' } = {}) { this.pages = []; this.imgs = []; this.gstates = new Map(); this.info = { title, author, subject }; }
  page(w, h) { const p = new PdfPage(this, w, h); this.pages.push(p); return p; }
  gstate(ca, CA) { const k = `${num(ca)}_${num(CA)}`; if (!this.gstates.has(k)) this.gstates.set(k, { name: `GS${this.gstates.size + 1}`, CA: ca, ca: CA }); return this.gstates.get(k).name; }
  /** Register a JPEG (bytes, pixel size). Returns a handle for PdfPage.image. */
  jpeg(bytes, w, h) { const img = { name: `Im${this.imgs.length + 1}`, bytes, w, h }; this.imgs.push(img); return img; }

  async finish() {
    const enc = new TextEncoder(), parts = [], offsets = [];
    let pos = 0;
    const put = (x) => { const b = typeof x === 'string' ? enc.encode(x) : x; parts.push(b); pos += b.length; };
    const objs = []; // [id] → { dict, stream }
    const alloc = () => { objs.push(null); return objs.length; };
    const catalog = alloc(), pagesId = alloc(), info = alloc();
    const f1 = alloc(), f2 = alloc();
    objs[f1 - 1] = { dict: '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>' };
    objs[f2 - 1] = { dict: '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>' };
    const imgIds = new Map();
    for (const im of this.imgs) {
      const id = alloc();
      imgIds.set(im.name, id);
      objs[id - 1] = { dict: `<< /Type /XObject /Subtype /Image /Width ${im.w} /Height ${im.h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${im.bytes.length} >>`, stream: im.bytes };
    }
    const gsIds = new Map();
    for (const g of this.gstates.values()) { const id = alloc(); gsIds.set(g.name, id); objs[id - 1] = { dict: `<< /Type /ExtGState /CA ${num(g.CA)} /ca ${num(g.ca)} >>` }; }
    const kids = [];
    for (const p of this.pages) {
      const pid = alloc(), cid = alloc();
      kids.push(pid);
      const k = 72 / 25.4, W = p.w * k, H = p.h * k;
      const content = await zlib(enc.encode(`${num(k)} 0 0 ${num(-k)} 0 ${num(H)} cm\n` + p.ops.join('\n')));
      objs[cid - 1] = { dict: `<< /Length ${content.length} /Filter /FlateDecode >>`, stream: content };
      const fonts = [...p.fonts].map((f) => `/${f} ${f === 'F1' ? f1 : f2} 0 R`).join(' ');
      const xo = [...p.images].map((n) => `/${n} ${imgIds.get(n)} 0 R`).join(' ');
      const gs = [...p.states].map((n) => `/${n} ${gsIds.get(n)} 0 R`).join(' ');
      objs[pid - 1] = { dict: `<< /Type /Page /Parent ${pagesId} 0 R /MediaBox [0 0 ${num(W)} ${num(H)}] /Contents ${cid} 0 R /Resources << /ProcSet [/PDF /Text /ImageC] /Font << ${fonts} >> /XObject << ${xo} >> /ExtGState << ${gs} >> >> >>` };
    }
    objs[pagesId - 1] = { dict: `<< /Type /Pages /Kids [${kids.map((k) => `${k} 0 R`).join(' ')}] /Count ${kids.length} >>` };
    objs[catalog - 1] = { dict: `<< /Type /Catalog /Pages ${pagesId} 0 R >>` };
    const str = (s) => `<${'feff' + Array.from(String(s), (c) => c.charCodeAt(0).toString(16).padStart(4, '0')).join('')}>`;
    const d = new Date(), pad = (v) => String(v).padStart(2, '0');
    const date = `D:${d.getUTCFullYear()}${pad(d.getUTCMonth() + 1)}${pad(d.getUTCDate())}${pad(d.getUTCHours())}${pad(d.getUTCMinutes())}${pad(d.getUTCSeconds())}Z`;
    objs[info - 1] = { dict: `<< /Title ${str(this.info.title)} /Author ${str(this.info.author)} /Subject ${str(this.info.subject)} /Producer (OrthoMapper) /CreationDate (${date}) >>` };
    put('%PDF-1.4\n'); put(Uint8Array.from([37, 226, 227, 207, 211, 10]));
    objs.forEach((o, i) => {
      offsets[i] = pos;
      put(`${i + 1} 0 obj\n${o.dict}\n`);
      if (o.stream) { put('stream\n'); put(o.stream); put('\nendstream\n'); }
      put('endobj\n');
    });
    const xref = pos;
    put(`xref\n0 ${objs.length + 1}\n0000000000 65535 f \n${offsets.map((o) => `${String(o).padStart(10, '0')} 00000 n \n`).join('')}`);
    put(`trailer\n<< /Size ${objs.length + 1} /Root ${catalog} 0 R /Info ${info} 0 R >>\nstartxref\n${xref}\n%%EOF\n`);
    return new Blob(parts, { type: 'application/pdf' });
  }
}
