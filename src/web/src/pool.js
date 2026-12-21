// Pool of gram workers implementing mains.js's normalFn(items, A, n, nt, q, lags, win).
// Items (the per-strip weighted profiles) are sent once per aggregation; each call only ships the
// basis and the row window. Results come back in the original item order.

export class GramPool {
  constructor(nWorkers) {
    this.workers = [];
    for (let i = 0; i < nWorkers; i++) {
      const w = new Worker(new URL('./gram.worker.js', import.meta.url), { type: 'module' });
      this.workers.push(w);
    }
    this.nextId = 0;
    this.pending = new Map();
    for (const w of this.workers) {
      w.onmessage = (ev) => {
        const m = ev.data;
        const p = this.pending.get(m.id);
        if (!p) return;
        this.pending.delete(m.id);
        if (m.type === 'error') p.reject(new Error(m.error)); else p.resolve(m);
      };
    }
    this.items = null;
    this.gen = 0;
    this.chunks = [];
  }

  _call(w, msg, transfer = []) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      w.postMessage({ ...msg, id }, transfer);
    });
  }

  async _setItems(items) {
    this.gen++;
    this.items = items;
    const n = this.workers.length;
    // contiguous chunks of similar size
    this.chunks = [];
    const per = Math.ceil(items.length / n);
    for (let i = 0; i < n; i++) this.chunks.push([i * per, Math.min(items.length, (i + 1) * per)]);
    await Promise.all(this.workers.map((w, i) => {
      const [a, b] = this.chunks[i];
      const sub = items.slice(a, b).map((it) => ({ off: it.off, W: it.W, D: it.D }));
      return this._call(w, { type: 'items', gen: this.gen, items: sub });
    }));
  }

  normalFn() {
    return async (items, A, n, nt, q, lags, win) => {
      if (items !== this.items) await this._setItems(items);
      const parts = await Promise.all(this.workers.map((w, i) => {
        const [a, b] = this.chunks[i];
        if (a >= b) return Promise.resolve({ res: [] });
        return this._call(w, { type: 'normal', gen: this.gen, A, n, nt, q, lags, win });
      }));
      const out = [];
      for (const p of parts) for (const r of p.res) out.push(r);
      return out;
    };
  }

  terminate() { for (const w of this.workers) w.terminate(); }
}
