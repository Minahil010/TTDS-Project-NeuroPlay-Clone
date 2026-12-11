// Unit tests for the dataset generators. Run with:  node --test tests/
const test = require('node:test');
const assert = require('node:assert/strict');
const DS = require('../js/datasets.js');

const all = [
  ...Object.entries(DS.classification).map(([k, d]) => ['classification', k, d]),
  ...Object.entries(DS.regression).map(([k, d]) => ['regression', k, d]),
];

for (const [type, key, ds] of all) {
  test(`${key}: size, ranges and labels`, () => {
    const pts = ds.gen(500, 0.2, DS.makeRng(1));
    assert.equal(pts.length, 500);
    for (const p of pts) {
      assert.ok(Number.isFinite(p.x) && Number.isFinite(p.y));
      if (type === 'classification') assert.ok(p.label === 1 || p.label === -1);
      else assert.ok(p.label >= -1 && p.label <= 1);
    }
    if (type === 'classification') {
      const pos = pts.filter((p) => p.label === 1).length;
      assert.ok(pos > 100 && pos < 400, `${key} should have both classes`);
    }
  });

  test(`${key}: same seed gives identical data`, () => {
    assert.deepEqual(ds.gen(100, 0.1, DS.makeRng(42)), ds.gen(100, 0.1, DS.makeRng(42)));
    assert.notDeepEqual(ds.gen(100, 0.1, DS.makeRng(42)), ds.gen(100, 0.1, DS.makeRng(43)));
  });
}

test('noise flips labels near the boundary', () => {
  const clean = DS.classification.xor.gen(500, 0, DS.makeRng(1));
  assert.ok(clean.every((p) => (p.x * p.y >= 0 ? 1 : -1) === p.label));
  const noisy = DS.classification.xor.gen(500, 0.5, DS.makeRng(1));
  assert.ok(noisy.some((p) => (p.x * p.y >= 0 ? 1 : -1) !== p.label));
});

test('rng is uniform enough and shuffle keeps every element', () => {
  const rng = DS.makeRng(5);
  let sum = 0;
  for (let i = 0; i < 10000; i++) sum += rng();
  assert.ok(Math.abs(sum / 10000 - 0.5) < 0.02);
  const arr = Array.from({ length: 50 }, (_, i) => i);
  const shuffled = DS.shuffle([...arr], DS.makeRng(5));
  assert.notDeepEqual(shuffled, arr);
  assert.deepEqual([...shuffled].sort((a, b) => a - b), arr);
});
