// Every script the page or the workers load must at least parse: most are never imported by the
// unit tests (they need a browser), so a slip in one would otherwise only show in the page.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';

const root = new URL('..', import.meta.url).pathname;
const files = [...readdirSync(join(root, 'js')).filter((f) => f.endsWith('.js')).map((f) => join('js', f)), 'sw.js'];

test('every script parses', () => {
  const bad = [];
  for (const f of files) {
    try { execFileSync(process.execPath, ['--check', join(root, f)], { stdio: 'pipe' }); } catch (e) { bad.push(`${f}: ${String(e.stderr).split('\n').find((l) => /Error/.test(l))}`); }
  }
  assert.deepEqual(bad, []);
});
