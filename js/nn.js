/**
 * NeuroPlay neural-network engine.
 *
 * A small, dependency-free feed-forward network trained with mini-batch
 * stochastic gradient descent and backpropagation. Written for clarity
 * rather than speed: every node and every link is an object, so the UI
 * can read and draw each weight, bias and activation directly.
 *
 * Works in the browser (exposes window.NN) and in Node (module.exports),
 * so the same code is unit-tested with `node --test`.
 */
(function (root) {
  'use strict';

  // ---------------------------------------------------------------------------
  // Activation functions: f(x) and its derivative f'(x)
  // ---------------------------------------------------------------------------
  const Activations = {
    TANH: {
      name: 'tanh',
      output: (x) => Math.tanh(x),
      der: (x) => { const t = Math.tanh(x); return 1 - t * t; },
    },
    RELU: {
      name: 'relu',
      output: (x) => Math.max(0, x),
      der: (x) => (x <= 0 ? 0 : 1),
    },
    SIGMOID: {
      name: 'sigmoid',
      output: (x) => 1 / (1 + Math.exp(-x)),
      der: (x) => { const s = 1 / (1 + Math.exp(-x)); return s * (1 - s); },
    },
    LINEAR: {
      name: 'linear',
      output: (x) => x,
      der: () => 1,
    },
  };

  // ---------------------------------------------------------------------------
  // Regularisation penalties on a weight w: penalty(w) and its derivative
  //   L1 = |w|        pushes small weights to exactly zero (sparse network)
  //   L2 = 0.5 * w^2  shrinks all weights smoothly (weight decay)
  // ---------------------------------------------------------------------------
  const Regularizations = {
    L1: { name: 'L1', output: (w) => Math.abs(w), der: (w) => (w < 0 ? -1 : w > 0 ? 1 : 0) },
    L2: { name: 'L2', output: (w) => 0.5 * w * w, der: (w) => w },
  };

  // Squared error: E = 0.5 * (output - target)^2, dE/doutput = output - target
  const Errors = {
    SQUARE: {
      error: (output, target) => 0.5 * Math.pow(output - target, 2),
      der: (output, target) => output - target,
    },
  };

  class Node {
    constructor(id, activation) {
      this.id = id;
      this.activation = activation;
      this.inputLinks = [];
      this.outputs = [];
      this.bias = 0.1;
      this.totalInput = 0;   // weighted sum before the activation
      this.output = 0;       // activation(totalInput)
      this.outputDer = 0;    // dE/d(output)
      this.inputDer = 0;     // dE/d(totalInput)
      this.accInputDer = 0;  // accumulated over the current mini-batch
      this.numAccumulatedDers = 0;
    }

    updateOutput() {
      this.totalInput = this.bias;
      for (const link of this.inputLinks) {
        this.totalInput += link.weight * link.source.output;
      }
      this.output = this.activation.output(this.totalInput);
      return this.output;
    }
  }

  class Link {
    constructor(source, dest, regularization, rng) {
      this.id = source.id + '-' + dest.id;
      this.source = source;
      this.dest = dest;
      this.weight = rng() - 0.5;  // uniform in [-0.5, 0.5)
      this.isDead = false;        // set when L1 drives the weight to zero
      this.errorDer = 0;
      this.accErrorDer = 0;
      this.numAccumulatedDers = 0;
      this.regularization = regularization;
    }
  }

  /**
   * Build a fully connected network.
   * @param {number[]} shape  neurons per layer, e.g. [2, 4, 2, 1]
   *                          (inputs, hidden layers..., one output)
   * @param {string[]} inputIds names of the input nodes (feature ids)
   * @param {() => number} rng random number generator in [0, 1)
   */
  function buildNetwork(shape, activation, outputActivation, regularization, inputIds, rng) {
    rng = rng || Math.random;
    const network = [];
    let id = 1;
    for (let layerIdx = 0; layerIdx < shape.length; layerIdx++) {
      const isInput = layerIdx === 0;
      const isOutput = layerIdx === shape.length - 1;
      const layer = [];
      network.push(layer);
      for (let i = 0; i < shape[layerIdx]; i++) {
        const nodeId = isInput ? inputIds[i] : String(id++);
        const node = new Node(nodeId, isOutput ? outputActivation : activation);
        layer.push(node);
        if (!isInput) {
          for (const prev of network[layerIdx - 1]) {
            const link = new Link(prev, node, regularization, rng);
            prev.outputs.push(link);
            node.inputLinks.push(link);
          }
        }
      }
    }
    return network;
  }

  /** Feed one example forward and return the network's output. */
  function forwardProp(network, inputs) {
    const inputLayer = network[0];
    if (inputs.length !== inputLayer.length) {
      throw new Error('Expected ' + inputLayer.length + ' inputs, got ' + inputs.length);
    }
    for (let i = 0; i < inputLayer.length; i++) inputLayer[i].output = inputs[i];
    for (let l = 1; l < network.length; l++) {
      for (const node of network[l]) node.updateOutput();
    }
    return network[network.length - 1][0].output;
  }

  /**
   * Backpropagation for the example most recently passed to forwardProp.
   * Computes dE/dw for every link and dE/db for every bias using the chain
   * rule, layer by layer from the output back to the first hidden layer,
   * and adds them to the mini-batch accumulators.
   */
  function backProp(network, target, errorFunc) {
    const outputNode = network[network.length - 1][0];
    outputNode.outputDer = errorFunc.der(outputNode.output, target);

    for (let l = network.length - 1; l >= 1; l--) {
      const layer = network[l];
      // dE/d(totalInput) = dE/d(output) * activation'(totalInput)
      for (const node of layer) {
        node.inputDer = node.outputDer * node.activation.der(node.totalInput);
        node.accInputDer += node.inputDer;
        node.numAccumulatedDers++;
      }
      // dE/dw = dE/d(totalInput of dest) * output of source
      for (const node of layer) {
        for (const link of node.inputLinks) {
          if (link.isDead) continue;
          link.errorDer = node.inputDer * link.source.output;
          link.accErrorDer += link.errorDer;
          link.numAccumulatedDers++;
        }
      }
      if (l === 1) continue;
      // dE/d(output of previous node) = sum over its outgoing links of w * dE/d(totalInput of dest)
      for (const node of network[l - 1]) {
        node.outputDer = 0;
        for (const link of node.outputs) node.outputDer += link.weight * link.dest.inputDer;
      }
    }
  }

  /**
   * Gradient-descent step using the averaged mini-batch gradients:
   *   w <- w - lr * mean(dE/dw) - lr * regRate * penalty'(w)
   * With L1, a weight that would cross zero is set to zero and the link is
   * marked dead, which is how L1 produces sparse networks.
   */
  function updateWeights(network, learningRate, regularizationRate) {
    for (let l = 1; l < network.length; l++) {
      for (const node of network[l]) {
        if (node.numAccumulatedDers > 0) {
          node.bias -= (learningRate * node.accInputDer) / node.numAccumulatedDers;
          node.accInputDer = 0;
          node.numAccumulatedDers = 0;
        }
        for (const link of node.inputLinks) {
          if (link.isDead || link.numAccumulatedDers === 0) continue;
          const regDer = link.regularization ? link.regularization.der(link.weight) : 0;
          link.weight -= (learningRate / link.numAccumulatedDers) * link.accErrorDer;
          const newWeight = link.weight - learningRate * regularizationRate * regDer;
          if (link.regularization === Regularizations.L1 && link.weight * newWeight < 0) {
            link.weight = 0;
            link.isDead = true;
          } else {
            link.weight = newWeight;
          }
          link.accErrorDer = 0;
          link.numAccumulatedDers = 0;
        }
      }
    }
  }

  /** Visit every node; skip the input layer when ignoreInputs is true. */
  function forEachNode(network, ignoreInputs, fn) {
    for (let l = ignoreInputs ? 1 : 0; l < network.length; l++) {
      for (const node of network[l]) fn(node);
    }
  }

  function getOutputNode(network) {
    return network[network.length - 1][0];
  }

  // ---------------------------------------------------------------------------
  // Training helpers shared by the UI and the tests
  // ---------------------------------------------------------------------------

  /**
   * One epoch: every training point is shown once, and weights are updated
   * after each mini-batch of `batchSize` points.
   * @param toInput (point) => number[] feature vector
   */
  function trainEpoch(network, points, toInput, batchSize, learningRate, regularizationRate, errorFunc) {
    errorFunc = errorFunc || Errors.SQUARE;
    points.forEach((p, i) => {
      forwardProp(network, toInput(p));
      backProp(network, p.label, errorFunc);
      if ((i + 1) % batchSize === 0) updateWeights(network, learningRate, regularizationRate);
    });
  }

  /** Mean squared-error loss over a set of points (0.5 factor dropped, as in the UI). */
  function meanLoss(network, points, toInput) {
    if (!points.length) return 0;
    let total = 0;
    for (const p of points) {
      const out = forwardProp(network, toInput(p));
      total += Math.pow(out - p.label, 2);
    }
    return total / points.length;
  }

  /** Classification accuracy: the sign of the output must match the label (-1 or +1). */
  function accuracy(network, points, toInput) {
    if (!points.length) return 0;
    let correct = 0;
    for (const p of points) {
      const out = forwardProp(network, toInput(p));
      if ((out >= 0 ? 1 : -1) === p.label) correct++;
    }
    return correct / points.length;
  }

  /** Counts for the UI: total weights, and weights removed by L1. */
  function linkStats(network) {
    let total = 0;
    let dead = 0;
    for (let l = 1; l < network.length; l++) {
      for (const node of network[l]) {
        for (const link of node.inputLinks) {
          total++;
          if (link.isDead) dead++;
        }
      }
    }
    return { total, dead };
  }

  const NN = {
    Activations, Regularizations, Errors, Node, Link,
    buildNetwork, forwardProp, backProp, updateWeights,
    forEachNode, getOutputNode, trainEpoch, meanLoss, accuracy, linkStats,
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = NN;
  else root.NN = NN;
})(typeof window !== 'undefined' ? window : this);
