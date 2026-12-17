// Minimum s-t cut of a graph by the Boykov–Kolmogorov algorithm ("An experimental comparison of
// min-cut/max-flow algorithms for energy minimization in vision", PAMI 2004), which is fast on the
// grid graphs that labelling problems give. Used for the seam lines between photos.

const NONE = -1, TERMINAL = -2, ORPHAN = -3, INF_D = 1 << 30;

export class MaxFlow {
  /** Room for up to `nodes` nodes and `edges` (two-way) edges; reset() before each use. */
  constructor(nodes, edges) {
    this.N = nodes; this.E = edges;
    this.first = new Int32Array(nodes);
    this.trCap = new Float64Array(nodes); // > 0: capacity from the source; < 0: to the sink
    this.parent = new Int32Array(nodes);
    this.sink = new Uint8Array(nodes);
    this.next = new Int32Array(nodes);
    this.ts = new Int32Array(nodes);
    this.dist = new Int32Array(nodes);
    this.head = new Int32Array(2 * edges);
    this.nextArc = new Int32Array(2 * edges);
    this.rcap = new Float64Array(2 * edges);
    this.orphans = new Int32Array(nodes + 1);
    this.reset(0);
  }

  reset(n) {
    if (n > this.N) throw new Error('MaxFlow: too many nodes');
    this.n = n; this.m = 0; this.flow = 0;
    this.first.fill(-1, 0, n);
    this.trCap.fill(0, 0, n);
  }

  /** Add cost cs for node i ending on the source side and ct for the sink side. */
  addTWeights(i, cs, ct) {
    // cutting source → i puts i with the sink, so that capacity is the cost of the sink side;
    // only the difference matters for the cut
    this.trCap[i] += ct - cs;
  }

  /** Edge i → j with capacity cap, and j → i with rev. */
  addEdge(i, j, cap, rev) {
    const a = this.m * 2;
    if (this.m++ >= this.E) throw new Error('MaxFlow: too many edges');
    this.head[a] = j; this.rcap[a] = cap; this.nextArc[a] = this.first[i]; this.first[i] = a;
    this.head[a + 1] = i; this.rcap[a + 1] = rev; this.nextArc[a + 1] = this.first[j]; this.first[j] = a + 1;
  }

  /** Solve; afterwards isSink(i) tells which side each node is on. Returns the flow pushed. */
  solve() {
    const { n, first, trCap, parent, sink, next, ts, dist, head, nextArc, rcap } = this;
    // trCap holds (cost of sink side − cost of source side): positive means an edge from the source
    for (let i = 0; i < n; i++) {
      next[i] = -1; ts[i] = 0; dist[i] = 0;
      if (trCap[i] !== 0) { sink[i] = trCap[i] < 0 ? 1 : 0; parent[i] = TERMINAL; dist[i] = 1; }
      else parent[i] = NONE;
    }
    let qFirst = -1, qLast = -1;
    const setActive = (i) => {
      if (next[i] >= 0) return;
      if (qLast >= 0) next[qLast] = i; else qFirst = i;
      qLast = i; next[i] = i;
    };
    const nextActive = () => {
      for (;;) {
        const i = qFirst;
        if (i < 0) return -1;
        if (next[i] === i) qFirst = qLast = -1; else qFirst = next[i];
        next[i] = -1;
        if (parent[i] !== NONE) return i;
      }
    };
    for (let i = 0; i < n; i++) if (parent[i] === TERMINAL) setActive(i);
    const orph = this.orphans;
    let oHead = 0, oTail = 0; // circular queue of orphans (each node is in it at most once)
    const pushOrphan = (i) => { parent[i] = ORPHAN; orph[oTail] = i; oTail = (oTail + 1) % (n + 1); };
    let time = 0, cur = -1;

    for (;;) {
      let i = cur;
      if (i >= 0 && parent[i] === NONE) i = -1;
      if (i < 0) { i = nextActive(); if (i < 0) break; }
      // grow the tree of i until it touches the other tree
      let mid = -1;
      if (!sink[i]) {
        for (let a = first[i]; a >= 0; a = nextArc[a]) {
          if (!(rcap[a] > 0)) continue;
          const j = head[a];
          if (parent[j] === NONE) { sink[j] = 0; parent[j] = a ^ 1; ts[j] = ts[i]; dist[j] = dist[i] + 1; setActive(j); }
          else if (sink[j]) { mid = a; break; }
          else if (ts[j] <= ts[i] && dist[j] > dist[i]) { parent[j] = a ^ 1; ts[j] = ts[i]; dist[j] = dist[i] + 1; }
        }
      } else {
        for (let a = first[i]; a >= 0; a = nextArc[a]) {
          if (!(rcap[a ^ 1] > 0)) continue;
          const j = head[a];
          if (parent[j] === NONE) { sink[j] = 1; parent[j] = a ^ 1; ts[j] = ts[i]; dist[j] = dist[i] + 1; setActive(j); }
          else if (!sink[j]) { mid = a ^ 1; break; }
          else if (ts[j] <= ts[i] && dist[j] > dist[i]) { parent[j] = a ^ 1; ts[j] = ts[i]; dist[j] = dist[i] + 1; }
        }
      }
      time++;
      if (mid < 0) { cur = -1; continue; }
      next[i] = i; // keep i out of the queue while it is the current node
      cur = i;
      // augment along source … tail(mid) → head(mid) … sink
      let b = rcap[mid], k;
      for (k = head[mid ^ 1]; parent[k] !== TERMINAL; k = head[parent[k]]) b = Math.min(b, rcap[parent[k] ^ 1]);
      b = Math.min(b, trCap[k]);
      for (k = head[mid]; parent[k] !== TERMINAL; k = head[parent[k]]) b = Math.min(b, rcap[parent[k]]);
      b = Math.min(b, -trCap[k]);
      rcap[mid ^ 1] += b; rcap[mid] -= b;
      for (k = head[mid ^ 1]; ; ) {
        const a = parent[k];
        if (a === TERMINAL) { trCap[k] -= b; if (!(trCap[k] > 0)) { trCap[k] = 0; pushOrphan(k); } break; }
        rcap[a] += b; rcap[a ^ 1] -= b;
        const up = head[a];
        if (!(rcap[a ^ 1] > 0)) { rcap[a ^ 1] = 0; pushOrphan(k); }
        k = up;
      }
      for (k = head[mid]; ; ) {
        const a = parent[k];
        if (a === TERMINAL) { trCap[k] += b; if (!(trCap[k] < 0)) { trCap[k] = 0; pushOrphan(k); } break; }
        rcap[a ^ 1] += b; rcap[a] -= b;
        const up = head[a];
        if (!(rcap[a] > 0)) { rcap[a] = 0; pushOrphan(k); }
        k = up;
      }
      this.flow += b;
      // adopt the orphans: a new parent in the same tree, or free them
      time++;
      while (oHead !== oTail) {
        const o = orph[oHead]; oHead = (oHead + 1) % (n + 1);
        const S = sink[o];
        let dMin = INF_D, aMin = NONE;
        for (let a0 = first[o]; a0 >= 0; a0 = nextArc[a0]) {
          if (!(S ? rcap[a0] > 0 : rcap[a0 ^ 1] > 0)) continue;
          let j = head[a0];
          if (sink[j] !== S || parent[j] === NONE) continue;
          // is j connected to its terminal, and how far?
          let d = 0;
          for (;;) {
            if (ts[j] === time) { d += dist[j]; break; }
            const a = parent[j];
            d++;
            if (a === TERMINAL) { ts[j] = time; dist[j] = 1; break; }
            if (a === ORPHAN) { d = INF_D; break; }
            j = head[a];
          }
          if (d < INF_D) {
            if (d < dMin) { aMin = a0; dMin = d; }
            for (j = head[a0]; ts[j] !== time; j = head[parent[j]]) { ts[j] = time; dist[j] = d--; }
          }
        }
        parent[o] = aMin;
        if (aMin !== NONE) { ts[o] = time; dist[o] = dMin + 1; continue; }
        // no parent: o leaves the tree; its children become orphans, and neighbours that could reach it grow again
        for (let a0 = first[o]; a0 >= 0; a0 = nextArc[a0]) {
          const j = head[a0];
          if (sink[j] !== S) continue;
          const a = parent[j];
          if (a === NONE) continue;
          if (S ? rcap[a0] > 0 : rcap[a0 ^ 1] > 0) setActive(j);
          if (a !== TERMINAL && a !== ORPHAN && head[a] === o) pushOrphan(j);
        }
      }
      next[i] = -1;
    }
    return this.flow;
  }

  /** Whether node i is on the sink side of the minimum cut (free nodes count as source side). */
  isSink(i) { return this.parent[i] !== NONE && this.sink[i] === 1; }
}
