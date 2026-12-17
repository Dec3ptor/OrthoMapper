// Which GPU the browser gave (js/gpu.js builtIn): the processor's built-in graphics on Windows in
// Chrome or Edge, where the page can't ask for the graphics card, gets the steps to change it.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { builtIn } from '../js/gpu.js';

const win = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';
const mac = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';

test('built-in graphics on Windows get the steps to use the graphics card', () => {
  for (const i of [{ vendor: 'intel', architecture: 'gen-12lp' }, { vendor: 'intel', architecture: 'xe-lpg', description: 'Intel(R) Arc(TM) Graphics' }, { vendor: 'amd', architecture: 'rdna-3', description: 'AMD Radeon(TM) Graphics' }]) {
    const r = builtIn(i, win);
    assert.ok(r.integrated, JSON.stringify(i));
    assert.match(r.fix, /chrome:\/\/flags\/#force-high-performance-gpu/);
  }
  assert.match(builtIn({ vendor: 'intel', architecture: 'gen-9' }, win + ' Edg/131.0.0.0').fix, /edge:\/\/flags/);
});

test('graphics cards, and other systems, are left alone', () => {
  for (const i of [{ vendor: 'nvidia', architecture: 'ada', description: 'NVIDIA RTX PRO 3000 Blackwell Generation Laptop GPU' }, { vendor: 'intel', architecture: 'xe-hpg', description: 'Intel(R) Arc(TM) A770 Graphics' }, { vendor: 'amd', architecture: 'rdna-3', description: 'AMD Radeon RX 7800 XT' }]) {
    assert.equal(builtIn(i, win).integrated, false, JSON.stringify(i));
    assert.equal(builtIn(i, win).fix, '');
  }
  assert.equal(builtIn({ vendor: 'intel', architecture: 'gen-12lp' }, mac).fix, '');
});
