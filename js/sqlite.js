// A small SQLite database file writer, enough for a GeoPackage: tables (rowid b-trees), the indexes
// SQLite makes for PRIMARY KEY and UNIQUE constraints, and overflow pages for large values. The file
// is written in one go (bottom-up b-trees, no free pages) in the format SQLite 3 reads and writes.
// Values: null, number (integer when whole, unless the column is marked real), string, Uint8Array.

const enc = new TextEncoder();

/** SQLite variable-length integer (big-endian groups of 7 bits; 9 bytes for 64-bit values). */
export function varint(v) {
  let x = BigInt.asUintN(64, BigInt(v));
  if (x >> 56n) {
    const out = new Uint8Array(9);
    out[8] = Number(x & 0xffn); x >>= 8n;
    for (let i = 7; i >= 0; i--) { out[i] = Number(x & 0x7fn) | 0x80; x >>= 7n; }
    return out;
  }
  const b = [];
  do { b.unshift(Number(x & 0x7fn)); x >>= 7n; } while (x);
  for (let i = 0; i < b.length - 1; i++) b[i] |= 0x80;
  return Uint8Array.from(b);
}
const varintLen = (v) => varint(v).length;

const isInt = (v, real) => typeof v === 'number' && !real && Number.isInteger(v) && Math.abs(v) <= Number.MAX_SAFE_INTEGER;

/** One record (a row's values, or an index key) in SQLite's record format. */
export function record(values, realCols = null) {
  const types = [], bodies = [];
  values.forEach((v, i) => {
    const real = realCols?.has(i);
    if (v == null) { types.push(0); return; }
    if (typeof v === 'boolean') v = v ? 1 : 0;
    if (isInt(v, real)) {
      if (v === 0) { types.push(8); return; }
      if (v === 1) { types.push(9); return; }
      const size = v >= -128 && v <= 127 ? 1 : v >= -32768 && v <= 32767 ? 2 : v >= -8388608 && v <= 8388607 ? 3 : v >= -2147483648 && v <= 2147483647 ? 4 : v >= -140737488355328 && v <= 140737488355327 ? 6 : 8;
      const b = new Uint8Array(size);
      let x = BigInt.asUintN(size * 8, BigInt(v));
      for (let k = size - 1; k >= 0; k--) { b[k] = Number(x & 0xffn); x >>= 8n; }
      types.push({ 1: 1, 2: 2, 3: 3, 4: 4, 6: 5, 8: 6 }[size]); bodies.push(b);
      return;
    }
    if (typeof v === 'number') {
      const b = new Uint8Array(8);
      new DataView(b.buffer).setFloat64(0, v, false);
      types.push(7); bodies.push(b);
      return;
    }
    const bytes = typeof v === 'string' ? enc.encode(v) : v;
    types.push(bytes.length * 2 + (typeof v === 'string' ? 13 : 12)); bodies.push(bytes);
  });
  // the header holds its own size, which can change its size
  const tv = types.map(varint), tl = tv.reduce((s, b) => s + b.length, 0);
  let hs = tl + 1;
  if (varintLen(hs) > 1) hs = tl + varintLen(tl + 2);
  const size = hs + bodies.reduce((s, b) => s + b.length, 0);
  const out = new Uint8Array(size);
  let o = 0;
  out.set(varint(hs), o); o += varintLen(hs);
  for (const b of tv) { out.set(b, o); o += b.length; }
  for (const b of bodies) { out.set(b, o); o += b.length; }
  return out;
}

/** Order of index keys: NULL < numbers < text < blob; text and blobs byte by byte (BINARY). */
export function compareKeys(a, b) {
  for (let i = 0; i < Math.max(a.length, b.length); i++) {
    const c = compareValue(a[i], b[i]);
    if (c) return c;
  }
  return 0;
}
function rank(v) { return v == null ? 0 : typeof v === 'number' || typeof v === 'boolean' ? 1 : typeof v === 'string' ? 2 : 3; }
function compareValue(x, y) {
  const rx = rank(x), ry = rank(y);
  if (rx !== ry) return rx - ry;
  if (rx === 0) return 0;
  if (rx === 1) return +x - +y;
  const a = typeof x === 'string' ? enc.encode(x) : x, b = typeof y === 'string' ? enc.encode(y) : y;
  for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) return a[i] - b[i];
  return a.length - b.length;
}

/**
 * new SqliteWriter({ pageSize, applicationId, userVersion })
 *   .table(name, sql, rows, { rowid: column index of an INTEGER PRIMARY KEY (stored as the rowid),
 *          real: [column indexes always stored as floating point], indexes: [[column indexes], ...]
 *          (one per PRIMARY KEY / UNIQUE constraint that needs an index, in their order in the SQL) })
 *   .finish() → Blob
 */
export class SqliteWriter {
  constructor({ pageSize = 4096, applicationId = 0, userVersion = 0 } = {}) {
    this.P = pageSize; this.U = pageSize;
    this.appId = applicationId; this.userVersion = userVersion;
    this.pages = [null, null]; // 1-based; page 1 is the schema's root, written last
    this.schema = [];
  }
  alloc() { this.pages.push(null); return this.pages.length - 1; }

  table(name, sql, rows, { rowid = -1, real = [], indexes = [] } = {}) {
    const realCols = new Set(real);
    const ids = rows.map((r, i) => (rowid >= 0 ? r[rowid] : i + 1));
    const order = rows.map((_, i) => i).sort((a, b) => ids[a] - ids[b]);
    const cells = order.map((i) => {
      const vals = rowid >= 0 ? rows[i].map((v, k) => (k === rowid ? null : v)) : rows[i];
      return { key: ids[i], payload: record(vals, realCols) };
    });
    const root = this.buildTable(cells);
    this.schema.push(['table', name, name, root, sql]);
    indexes.forEach((cols, k) => {
      const keys = rows.map((r, i) => [...cols.map((c) => r[c]), ids[i]]).sort(compareKeys);
      const idxReal = new Set(cols.map((c, j) => (realCols.has(c) ? j : -1)).filter((j) => j >= 0));
      const iroot = this.buildIndex(keys.map((kv) => ({ payload: record(kv, idxReal) })));
      this.schema.push(['index', `sqlite_autoindex_${name}_${k + 1}`, name, iroot, null]);
    });
    return this;
  }

  // ---- cells ----
  /** Split a payload into the part kept on the page and a chain of overflow pages. */
  spill(payload, index) {
    const U = this.U, P = payload.length;
    const X = index ? Math.floor(((U - 12) * 64) / 255) - 23 : U - 35;
    if (P <= X) return { local: payload, ovfl: 0 };
    const M = Math.floor(((U - 12) * 32) / 255) - 23;
    const K = M + ((P - M) % (U - 4));
    const n = K <= X ? K : M;
    // overflow chain: each page holds the next page number and U - 4 bytes
    const rest = payload.subarray(n), per = U - 4, count = Math.ceil(rest.length / per);
    const nums = Array.from({ length: count }, () => this.alloc());
    nums.forEach((pg, k) => {
      const page = new Uint8Array(this.P), dv = new DataView(page.buffer);
      dv.setUint32(0, k + 1 < count ? nums[k + 1] : 0);
      page.set(rest.subarray(k * per, (k + 1) * per), 4);
      this.pages[pg] = page;
    });
    return { local: payload.subarray(0, n), ovfl: nums[0] };
  }
  cellBytes(parts) {
    const n = parts.reduce((s, p) => s + p.length, 0), out = new Uint8Array(n);
    let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  }
  u32(v) { const b = new Uint8Array(4); new DataView(b.buffer).setUint32(0, v); return b; }
  tableLeafCell({ key, payload }) {
    const s = this.spill(payload, false);
    return this.cellBytes([varint(payload.length), varint(key), s.local, s.ovfl ? this.u32(s.ovfl) : new Uint8Array(0)]);
  }
  indexCell({ payload }, child = 0) {
    const s = this.spill(payload, true);
    return this.cellBytes([child ? this.u32(child) : new Uint8Array(0), varint(payload.length), s.local, s.ovfl ? this.u32(s.ovfl) : new Uint8Array(0)]);
  }

  // ---- pages ----
  /** Lay out one b-tree page: type, cells (Uint8Arrays) and, for interior pages, the right-most child. */
  page(type, cells, right = 0, first = false) {
    const page = new Uint8Array(this.P), dv = new DataView(page.buffer);
    const h0 = first ? 100 : 0, interior = type === 2 || type === 5, hl = interior ? 12 : 8;
    let top = this.U;
    cells.forEach((c, i) => { top -= c.length; page.set(c, top); dv.setUint16(h0 + hl + 2 * i, top); });
    page[h0] = type;
    dv.setUint16(h0 + 1, 0);
    dv.setUint16(h0 + 3, cells.length);
    dv.setUint16(h0 + 5, top === 65536 ? 0 : top);
    page[h0 + 7] = 0;
    if (interior) dv.setUint32(h0 + 8, right);
    return page;
  }
  room(interior, first = false) { return this.U - (first ? 100 : 0) - (interior ? 12 : 8); }
  /** Cells of a level packed greedily into pages; returns the groups. */
  pack(sizes, interior, first = false) {
    const cap = this.room(interior, first), groups = [];
    let cur = [], used = 0;
    sizes.forEach((sz, i) => {
      if (cur.length && used + sz + 2 > cap) { groups.push(cur); cur = []; used = 0; }
      cur.push(i); used += sz + 2;
    });
    groups.push(cur);
    return groups;
  }

  /** Table b-tree from cells sorted by key; returns the root page number (or writes page 1). */
  buildTable(cells, rootIsFirst = false) {
    const leafCells = cells.map((c) => this.tableLeafCell(c));
    const firstFits = rootIsFirst && leafCells.reduce((s, c) => s + c.length + 2, 0) <= this.room(false, true);
    if (!cells.length || firstFits) {
      const pg = rootIsFirst ? 1 : this.alloc();
      this.pages[pg] = this.page(13, leafCells, 0, pg === 1);
      return pg;
    }
    // leaves, then interior levels: each child's largest key goes up with it
    let groups0 = this.pack(leafCells.map((c) => c.length), false);
    if (groups0.length === 1) {
      if (!rootIsFirst) { const pg = this.alloc(); this.pages[pg] = this.page(13, leafCells); return pg; }
      // page 1 has less room: two leaves under it
      const g = groups0[0], h = g.length >> 1;
      groups0 = [g.slice(0, h), g.slice(h)];
    }
    let level = groups0.map((g) => {
      const pg = this.alloc();
      this.pages[pg] = this.page(13, g.map((i) => leafCells[i]));
      return { pg, max: cells[g[g.length - 1]].key };
    });
    for (;;) {
      const cellsUp = level.map((c) => this.cellBytes([this.u32(c.pg), varint(c.max)]));
      const fitsFirst = rootIsFirst && cellsUp.slice(0, -1).reduce((s, c) => s + c.length + 2, 0) <= this.room(true, true);
      const fitsOne = cellsUp.slice(0, -1).reduce((s, c) => s + c.length + 2, 0) <= this.room(true);
      if (rootIsFirst ? fitsFirst : fitsOne) {
        const pg = rootIsFirst ? 1 : this.alloc();
        this.pages[pg] = this.page(5, cellsUp.slice(0, -1), level[level.length - 1].pg, pg === 1);
        return pg;
      }
      // groups of children: all but the last of each group become cells, the last the right pointer
      const groups = this.pack(cellsUp.map((c) => c.length), true);
      for (let g = 0; g < groups.length - 1; g++) if (groups[g + 1].length === 1 && groups[g].length > 2) groups[g + 1].unshift(groups[g].pop());
      level = groups.map((g) => {
        const pg = this.alloc();
        this.pages[pg] = this.page(5, g.slice(0, -1).map((i) => cellsUp[i]), level[g[g.length - 1]].pg);
        return { pg, max: level[g[g.length - 1]].max };
      });
    }
  }

  /** Index b-tree from entries sorted by key: interior pages hold some of the entries themselves. */
  buildIndex(entries) {
    const sizeOf = (e) => this.spillSize(e.payload, true);
    // leaves: fill each page; the entry after a full page goes up as the separator between the two
    const cap = this.room(false);
    let children = [], seps = [], cur = [], used = 0;
    const closeLeaf = () => { const pg = this.alloc(); this.pages[pg] = this.page(10, cur.map((e) => this.indexCell(e))); children.push(pg); cur = []; used = 0; };
    for (let i = 0; i < entries.length; i++) {
      const sz = sizeOf(entries[i]) + 2;
      if (cur.length && used + sz > cap) {
        if (i < entries.length - 1) { closeLeaf(); seps.push(entries[i]); continue; }
        // the last entry: the full page's own last entry goes up instead, so no page is left empty
        const sep = cur.pop(); closeLeaf(); seps.push(sep);
      }
      cur.push(entries[i]); used += sz;
    }
    closeLeaf();
    // interior levels: a page holds (child, separator) cells and a right-most child; the separator
    // after a full page goes up a level
    while (children.length > 1) {
      const icap = this.room(true), nextC = [], nextS = [];
      let cells = [], u = 0;
      const closeInterior = (right) => { const pg = this.alloc(); this.pages[pg] = this.page(2, cells.map(([c, e]) => this.indexCell(e, c)), right); nextC.push(pg); cells = []; u = 0; };
      for (let i = 0; i < seps.length; i++) {
        const sz = sizeOf(seps[i]) + 4 + 2;
        if (cells.length && u + sz > icap) {
          if (i < seps.length - 1) { closeInterior(children[i]); nextS.push(seps[i]); continue; }
          const [c, e] = cells.pop(); closeInterior(c); nextS.push(e);
        }
        cells.push([children[i], seps[i]]); u += sz;
      }
      closeInterior(children[children.length - 1]);
      children = nextC; seps = nextS;
    }
    return children[0];
  }
  spillSize(payload, index) {
    const U = this.U, P = payload.length;
    const X = index ? Math.floor(((U - 12) * 64) / 255) - 23 : U - 35;
    const head = varintLen(P);
    if (P <= X) return head + P;
    const M = Math.floor(((U - 12) * 32) / 255) - 23, K = M + ((P - M) % (U - 4));
    return head + (K <= X ? K : M) + 4;
  }

  finish() {
    // the schema table: (type, name, tbl_name, rootpage, sql), rowids 1..n, root on page 1
    const cells = this.schema.map((r, i) => ({ key: i + 1, payload: record(r) }));
    this.buildTable(cells, true);
    const n = this.pages.length - 1;
    const p1 = this.pages[1], dv = new DataView(p1.buffer);
    p1.set(enc.encode('SQLite format 3\0'), 0);
    dv.setUint16(16, this.P === 65536 ? 1 : this.P);
    p1[18] = 1; p1[19] = 1; p1[20] = 0; p1[21] = 64; p1[22] = 32; p1[23] = 32;
    dv.setUint32(24, 1); dv.setUint32(28, n); dv.setUint32(32, 0); dv.setUint32(36, 0);
    dv.setUint32(40, 1); dv.setUint32(44, 4); dv.setUint32(48, 0); dv.setUint32(52, 0);
    dv.setUint32(56, 1); dv.setUint32(60, this.userVersion); dv.setUint32(64, 0); dv.setUint32(68, this.appId);
    dv.setUint32(92, 1); dv.setUint32(96, 3045001);
    return new Blob(this.pages.slice(1), { type: 'application/x-sqlite3' });
  }
}
