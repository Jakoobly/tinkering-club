import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, renameSync } from 'node:fs';
import { join } from 'node:path';
import { dashboardEditions, eeaDownload, eeaFolder, eeaPublicShare, referenceRepository } from './sources.mjs';

const data = join(import.meta.dirname, '..', 'data');
const reference = join(data, 'reference-output');
mkdirSync(data, { recursive: true });
if (!existsSync(reference)) {
  execFileSync('git', ['clone', '--depth', '1', referenceRepository, reference], { stdio: 'inherit' });
}

for (const { id, file, archive } of dashboardEditions) {
  const folder = join(data, 'eea', id);
  if (existsSync(join(folder, file))) continue;
  mkdirSync(folder, { recursive: true });
  const filename = archive ?? file;
  const target = join(folder, filename);
  if (!existsSync(target)) {
    console.log(`Lade ${id}/${filename}`);
    execFileSync(process.platform === 'win32' ? 'curl.exe' : 'curl', [
      '--fail', '--silent', '--show-error', '--retry', '2', '--max-time', '180',
      '--user', `${eeaPublicShare}:`, '--output', `${target}.part`,
      `${eeaDownload}${eeaFolder}${id}/${filename}`,
    ], { stdio: 'inherit' });
    renameSync(`${target}.part`, target);
  }
  if (archive) execFileSync('tar', ['-xf', target, '-C', folder], { stdio: 'inherit' });
  if (!existsSync(join(folder, file))) throw new Error(`CSV fehlt nach dem Download: ${join(folder, file)}`);
}
