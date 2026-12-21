// Worker of the normal-equation pool: holds a subset of strip items, builds their normal equations.
import { normalItems } from './normal.js';

let items = [];
let gen = -1;

self.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === 'items') {
    items = m.items; gen = m.gen;
    self.postMessage({ type: 'ack', id: m.id });
  } else if (m.type === 'normal') {
    if (m.gen !== gen) { self.postMessage({ type: 'error', id: m.id, error: 'stale item generation' }); return; }
    const res = normalItems(items, m.A, m.n, m.nt, m.q, m.lags, m.win);
    const transfer = [];
    for (const r of res) transfer.push(r.M.buffer, r.b.buffer);
    self.postMessage({ type: 'normal', id: m.id, res }, transfer);
  }
};
