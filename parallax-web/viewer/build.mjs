// Bundle the viewer: `node build.mjs` (what `npm run build` runs).
//
// esbuild does everything but one thing. zenoh-ts ships a WebAssembly module
// of its own (key-expression matching) and imports it the way the
// WebAssembly/ES-module integration proposal spells it —
// `import * as wasm from "./x_bg.wasm"` — which no browser implements yet and
// esbuild does not either. The plugin below is that integration, done at
// bundle time: the module's bytes are inlined, its imports are wired to the JS
// modules it names, and its exports are re-exported under their own names.

import { build } from "esbuild";
import { readFile } from "node:fs/promises";

const wasmEsm = {
  name: "wasm-esm",
  setup(b) {
    b.onLoad({ filter: /\.wasm$/, namespace: "file" }, async ({ path }) => {
      const module = await WebAssembly.compile(await readFile(path));
      const from = [...new Set(WebAssembly.Module.imports(module).map((i) => i.module))];
      const names = WebAssembly.Module.exports(module).map((e) => e.name);
      const lines = [
        `import bytes from ${JSON.stringify(path + "?bytes")};`,
        ...from.map((m, i) => `import * as m${i} from ${JSON.stringify(m)};`),
        `const { instance } = await WebAssembly.instantiate(bytes, {`,
        ...from.map((m, i) => `  ${JSON.stringify(m)}: m${i},`),
        `});`,
        ...names.map((n) => `export const ${n} = instance.exports[${JSON.stringify(n)}];`),
      ];
      return { contents: lines.join("\n"), loader: "js" };
    });
    b.onResolve({ filter: /\.wasm\?bytes$/ }, ({ path }) => ({
      path: path.slice(0, -"?bytes".length),
      namespace: "wasm-bytes",
    }));
    b.onLoad({ filter: /.*/, namespace: "wasm-bytes" }, async ({ path }) => ({
      contents: await readFile(path),
      loader: "binary",
    }));
  },
};

await build({
  entryPoints: ["viewer.js"],
  bundle: true,
  format: "esm",
  target: "es2022",
  sourcemap: true,
  outfile: "dist/viewer.js",
  plugins: [wasmEsm],
  logLevel: "info",
});
