// Small worker pool: run(type, payload, transfer) -> Promise of the worker's result.
// Workers start when a job needs one; recycle() ends idle ones so the memory they hold is given
// back (a worker keeps its heap, garbage included, for as long as it lives). cancel() rejects
// everything pending and stops running jobs immediately.

export class Pool {
  constructor(url, size) {
    this.url = url;
    this.size = Math.max(1, size);
    this.queue = [];
    this.workers = [];
    this.seq = 0;
    this.limits = new Map(); // type -> max concurrent
    this.active = new Map(); // type -> running count
  }

  spawn() {
    const w = new Worker(this.url, { type: 'module' });
    const slot = { w, job: null };
    w.onmessage = (e) => {
      const job = slot.job;
      if (!job || e.data.seq !== job.seq) return;
      if (e.data.progress != null) { job.onProgress?.(e.data.progress); return; }
      slot.job = null;
      this.active.set(job.type, (this.active.get(job.type) || 1) - 1);
      if (e.data.error) job.reject(Object.assign(new Error(e.data.error), { stack: e.data.stack }));
      else job.resolve(e.data.result);
      this.pump();
    };
    w.onerror = (e) => {
      const job = slot.job;
      slot.job = null;
      if (job) {
        this.active.set(job.type, (this.active.get(job.type) || 1) - 1);
        job.reject(new Error(e.message || 'Worker crashed (possibly out of memory).'));
      }
      // drop the broken worker; pump() starts a new one when needed
      try { w.terminate(); } catch { /* ignore */ }
      this.workers = this.workers.filter((s) => s !== slot);
      this.pump();
    };
    return slot;
  }

  /** Limit how many jobs of a type run at once (memory-heavy jobs). */
  limit(type, n) { this.limits.set(type, Math.max(1, n)); }

  run(type, payload, transfer = [], onProgress) {
    return new Promise((resolve, reject) => {
      this.queue.push({ type, payload, transfer, resolve, reject, onProgress, seq: ++this.seq });
      this.pump();
    });
  }

  pump() {
    for (;;) {
      const k = this.queue.findIndex((j) => (this.active.get(j.type) || 0) < (this.limits.get(j.type) ?? Infinity));
      if (k < 0) return;
      let slot = this.workers.find((s) => !s.job);
      if (!slot) {
        if (this.workers.length >= this.size) return;
        slot = this.spawn();
        this.workers.push(slot);
      }
      const job = this.queue.splice(k, 1)[0];
      slot.job = job;
      this.active.set(job.type, (this.active.get(job.type) || 0) + 1);
      slot.w.postMessage({ seq: job.seq, type: job.type, payload: job.payload }, job.transfer);
      job.onProgress?.({ started: true });
    }
  }

  /** End idle workers (between stages), returning their memory; new ones start on demand. */
  recycle() {
    this.workers = this.workers.filter((s) => {
      if (s.job) return true;
      try { s.w.terminate(); } catch { /* ignore */ }
      return false;
    });
  }

  get busy() { return this.queue.length + this.workers.filter((s) => s.job).length; }

  cancel() {
    const err = Object.assign(new Error('Cancelled'), { cancelled: true });
    for (const j of this.queue.splice(0)) j.reject(err);
    for (const slot of this.workers) {
      if (slot.job) slot.job.reject(err);
      try { slot.w.terminate(); } catch { /* ignore */ }
    }
    this.workers = [];
    this.active.clear();
  }

  destroy() { this.cancel(); for (const s of this.workers) s.w.terminate(); this.workers = []; }
}

/** Run an async mapper over items with at most `n` in flight; results keep input order. */
export async function mapLimit(items, n, fn) {
  const out = new Array(items.length);
  let next = 0;
  const runners = Array.from({ length: Math.min(n, items.length) }, async () => {
    while (next < items.length) { const i = next++; out[i] = await fn(items[i], i); }
  });
  await Promise.all(runners);
  return out;
}
