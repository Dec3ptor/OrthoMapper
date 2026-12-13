// The photo size cap (Options → Photo size): the scale it sets and the matching size under it.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Project, PRESETS } from '../js/pipeline.js';

test('photo size cap: photos larger than the cap are used smaller; matching never above it', () => {
  const P = Project.prototype;
  assert.equal(P.capScale.call({ photoCap: 3000 }, 6000, 4000), 0.5);
  assert.equal(P.capScale.call({ photoCap: 3000 }, 2000, 1500), 1, 'smaller photos are left as they are');
  assert.equal(P.capScale.call({ photoCap: 0 }, 8064, 6048), 1, 'no cap: as taken');
  assert.equal(P.capped.call({ photoCap: 2000 }, PRESETS.max).matchSize, 2000);
  assert.equal(P.capped.call({ photoCap: 2000 }, PRESETS.high), PRESETS.high, 'under the cap: the preset as it is');
  assert.equal(P.capped.call({ photoCap: 0 }, PRESETS.max), PRESETS.max);
});
