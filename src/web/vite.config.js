import { defineConfig } from 'vite';

// libraw-wasm uses WebAssembly threads (SharedArrayBuffer): the page must be cross-origin isolated.
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  base: './',                 // relative asset paths: works under a sub-path (e.g. GitHub Pages)
  server: { headers: isolation, fs: { allow: ['..'] } },
  preview: { headers: isolation },
  worker: { format: 'es' },
  optimizeDeps: { exclude: ['libraw-wasm'] },
  build: { target: 'es2022' },
});
