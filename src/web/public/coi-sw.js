// Cross-origin isolation for static hosting (e.g. GitHub Pages) where response headers can't be set.
// LibRaw's WebAssembly build uses threads (SharedArrayBuffer), which require COOP + COEP.
// Same idea as coi-serviceworker (MIT): re-serve same-origin responses with the headers added.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  event.respondWith(fetch(req).then((res) => {
    if (res.status === 0) return res;
    const h = new Headers(res.headers);
    h.set('Cross-Origin-Opener-Policy', 'same-origin');
    h.set('Cross-Origin-Embedder-Policy', 'require-corp');
    h.set('Cross-Origin-Resource-Policy', 'cross-origin');
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
  }).catch((e) => { console.error(e); throw e; }));
});
