// Serves dist/ under /neurallab/ with plain static file rules, like GitHub Pages. Run `npm run build` first.
import { createReadStream, existsSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join, normalize } from 'node:path';

const root = new URL('../dist', import.meta.url).pathname;
if (!existsSync(root)) { console.error('There is no dist folder. Run "npm run build" first.'); process.exit(1); }
const types = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.wasm': 'application/wasm', '.woff2': 'font/woff2', '.png': 'image/png' };
createServer((q, r) => {
  const path = decodeURIComponent(new URL(q.url, 'http://x').pathname);
  if (!path.startsWith('/neurallab/')) return r.writeHead(404).end();
  let file = normalize(join(root, path.slice('/neurallab'.length)));
  if (!file.startsWith(root)) return r.writeHead(403).end();
  if (existsSync(file) && statSync(file).isDirectory()) file = join(file, 'index.html');
  if (!existsSync(file)) return r.writeHead(404).end();
  r.writeHead(200, { 'content-type': types[extname(file)] ?? 'application/octet-stream' });
  createReadStream(file).pipe(r);
}).listen(Number(process.argv[2] ?? 4319));
