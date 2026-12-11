// Unit tests for the neural-network engine. Run with:  node --test tests/
const test = require('node:test');
const assert = require('node:assert/strict');
const NN = require('../js/nn.js');
const DS = require('../js/datasets.js');

const xy = (p) => [p.x, p.y];

test('buildNetwork creates the right layers and fully connected links', () => {
  const net = NN.buildNetwork([2, 4, 3, 1], NN.Activations.TANH, NN.Activations.TANH, null, ['x', 'y'], DS.makeRng(1));
  assert.deepEqual(net.map((l) => l.length), [2, 4, 3, 1]);
  assert.equal(net[0][0].id, 'x');
  assert.equal(NN.linkStats(net).total, 2 * 4 + 4 * 3 + 3 * 1);
  for (const node of net[2]) assert.equal(node.inputLinks.length, 4);
});

test('forwardProp matches a hand calculation', () => {
  const net = NN.buildNetwork([2, 1], NN.Activations.TANH, NN.Activations.LINEAR, null, ['a', 'b'], DS.makeRng(1));
  const out = net[1][0];
  out.inputLinks[0].weight = 0.5;
  out.inputLinks[1].weight = -2;
  out.bias = 0.25;
  assert.equal(NN.forwardProp(net, [2, 1]), 0.5 * 2 - 2 * 1 + 0.25);
  assert.throws(() => NN.forwardProp(net, [1]), /Expected 2 inputs/);
});

test('activation derivatives match finite differences', () => {
  const h = 1e-6;
  for (const act of Object.values(NN.Activations)) {
    for (const x of [-1.3, -0.2, 0.4, 2.1]) {
      const numeric = (act.output(x + h) - act.output(x - h)) / (2 * h);
      assert.ok(Math.abs(numeric - act.der(x)) < 1e-5, `${act.name} at ${x}`);
    }
  }
});

test('backpropagation gradients match a numerical gradient check', () => {
  // Gradient check: nudge each weight by +/- h and compare the change in
  // loss with the derivative backprop computed. This is the standard way to
  // verify a hand-written backward pass.
  const net = NN.buildNetwork([2, 3, 2, 1], NN.Activations.TANH, NN.Activations.TANH, null, ['x', 'y'], DS.makeRng(7));
  const input = [0.7, -1.2];
  const target = 1;
  const loss = () => NN.Errors.SQUARE.error(NN.forwardProp(net, input), target);
  NN.forwardProp(net, input);
  NN.backProp(net, target, NN.Errors.SQUARE);
  const h = 1e-5;
  for (let l = 1; l < net.length; l++) {
    for (const node of net[l]) {
      for (const link of node.inputLinks) {
        const w = link.weight;
        link.weight = w + h; const up = loss();
        link.weight = w - h; const down = loss();
        link.weight = w;
        const numeric = (up - down) / (2 * h);
        assert.ok(Math.abs(numeric - link.errorDer) < 1e-7, `link ${link.id}: ${numeric} vs ${link.errorDer}`);
      }
    }
  }
});

test('training reduces loss and solves the Gaussian dataset', () => {
  const rng = DS.makeRng(3);
  const data = DS.shuffle(DS.classification.gauss.gen(400, 0, rng), rng);
  const net = NN.buildNetwork([2, 4, 1], NN.Activations.TANH, NN.Activations.TANH, null, ['x', 'y'], DS.makeRng(11));
  const before = NN.meanLoss(net, data, xy);
  for (let e = 0; e < 30; e++) NN.trainEpoch(net, data, xy, 10, 0.03, 0);
  assert.ok(NN.meanLoss(net, data, xy) < before / 2);
  assert.ok(NN.accuracy(net, data, xy) > 0.97);
});

test('the circle needs squared features or hidden layers', () => {
  const rng = DS.makeRng(5);
  const data = DS.classification.circle.gen(400, 0, rng);
  const sq = (p) => [p.x * p.x, p.y * p.y];
  // No hidden layer, raw x and y: a straight line cannot separate a disc from a ring.
  const linear = NN.buildNetwork([2, 1], NN.Activations.TANH, NN.Activations.TANH, null, ['x', 'y'], DS.makeRng(2));
  // No hidden layer, but squared features make the problem linearly separable.
  const squared = NN.buildNetwork([2, 1], NN.Activations.TANH, NN.Activations.TANH, null, ['xSquared', 'ySquared'], DS.makeRng(2));
  for (let e = 0; e < 40; e++) {
    NN.trainEpoch(linear, data, xy, 10, 0.03, 0);
    NN.trainEpoch(squared, data, sq, 10, 0.03, 0);
  }
  assert.ok(NN.accuracy(linear, data, xy) < 0.75);
  assert.ok(NN.accuracy(squared, data, sq) > 0.97);
});

test('L1 regularisation removes weights, L2 only shrinks them', () => {
  const data = DS.classification.gauss.gen(200, 0, DS.makeRng(9));
  const make = (reg) => NN.buildNetwork([2, 6, 6, 1], NN.Activations.TANH, NN.Activations.TANH, reg, ['x', 'y'], DS.makeRng(4));
  const l1 = make(NN.Regularizations.L1);
  const l2 = make(NN.Regularizations.L2);
  for (let e = 0; e < 20; e++) {
    NN.trainEpoch(l1, data, xy, 10, 0.03, 0.03);
    NN.trainEpoch(l2, data, xy, 10, 0.03, 0.03);
  }
  assert.ok(NN.linkStats(l1).dead > 0);
  assert.equal(NN.linkStats(l2).dead, 0);
});

test('regression output is linear and fits the plane', () => {
  const rng = DS.makeRng(12);
  const data = DS.regression.plane.gen(400, 0, rng);
  const net = NN.buildNetwork([2, 1], NN.Activations.TANH, NN.Activations.LINEAR, null, ['x', 'y'], DS.makeRng(1));
  for (let e = 0; e < 30; e++) NN.trainEpoch(net, data, xy, 10, 0.003, 0);
  assert.ok(NN.meanLoss(net, data, xy) < 0.01);
});
