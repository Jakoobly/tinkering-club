import { createReadStream, existsSync } from 'node:fs';
import { createServer } from 'node:http';
import { join } from 'node:path';

const assets = new Map([
  ['/', ['index.html', 'text/html; charset=utf-8']],
  ['/styles.css', ['styles.css', 'text/css; charset=utf-8']],
  ['/dashboard.mjs', ['dashboard.mjs', 'text/javascript; charset=utf-8']],
  ['/dashboard-data.json', ['dashboard-data.json', 'application/json']],
]);

const port = Number(process.argv[2] ?? 8787);
const server = createServer((request, response) => {
  const asset = assets.get(request.url.split('?')[0]);
  if (!asset || !['GET', 'HEAD'].includes(request.method)) return response.writeHead(404).end();
  const [file, type] = asset;
  const path = join(import.meta.dirname, file);
  if (!existsSync(path)) return response.writeHead(404).end();
  response.writeHead(200, { 'Content-Type': type, 'Cache-Control': 'no-store' });
  if (request.method === 'HEAD') return response.end();
  createReadStream(path).on('error', () => response.destroy()).pipe(response);
});
server.listen(port, '127.0.0.1', () => console.log(`Forest Carbon Explorer: http://127.0.0.1:${server.address().port}/`));
