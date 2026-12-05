import { defineConfig } from 'vite';
import fs from 'node:fs';
import path from 'node:path';

// The page imports the rig code from ../kit, which has no node_modules of its own: point its "three" imports at
// this folder's copy (one copy for everything), and let the dev server read ../kit and a linked node_modules.
const root = path.dirname(new URL(import.meta.url).pathname);
const nm = fs.realpathSync(path.join(root, 'node_modules'));
export default defineConfig({
  cacheDir: '.vite-cache',
  resolve: {
    alias: [
      { find: /^three$/, replacement: path.join(nm, 'three/build/three.module.js') },
      { find: /^three\/addons\//, replacement: path.join(nm, 'three/examples/jsm') + '/' },
    ],
  },
  server: { fs: { allow: [path.resolve(root, '..'), nm] } },
});
