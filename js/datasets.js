/**
 * NeuroPlay synthetic datasets.
 *
 * Every generator returns points {x, y, label} with x and y roughly in
 * [-6, 6]. Classification labels are -1 or +1; regression labels are in
 * [-1, 1]. `noise` is a fraction in [0, 0.5]. A seeded random number
 * generator makes every dataset reproducible from its seed, so a shared
 * link recreates exactly the same points.
 */
(function (root) {
  'use strict';

  /** Mulberry32: a small, fast, seedable PRNG returning numbers in [0, 1). */
  function makeRng(seed) {
    let a = (seed >>> 0) || 1;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const uniform = (rng, a, b) => a + rng() * (b - a);

  /** Box-Muller transform: a normally distributed sample. */
  function normal(rng, mean, variance) {
    let u = 0;
    while (u === 0) u = rng();
    const v = rng();
    return mean + Math.sqrt(variance) * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  /** In-place Fisher-Yates shuffle. */
  function shuffle(array, rng) {
    for (let i = array.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [array[i], array[j]] = [array[j], array[i]];
    }
    return array;
  }

  const dist = (ax, ay, bx, by) => Math.hypot(ax - bx, ay - by);

  // ---------------------------------------------------------------------------
  // Classification
  // ---------------------------------------------------------------------------

  /** A blue disc surrounded by an orange ring. Not linearly separable in (x, y),
   *  but separable using x^2 + y^2, which is why the squared features help. */
  function classifyCircle(numSamples, noise, rng) {
    const radius = 5;
    const points = [];
    const label = (x, y) => (dist(x, y, 0, 0) < radius * 0.5 ? 1 : -1);
    const add = (rMin, rMax) => {
      const r = uniform(rng, rMin, rMax);
      const angle = uniform(rng, 0, 2 * Math.PI);
      const x = r * Math.sin(angle);
      const y = r * Math.cos(angle);
      const nx = uniform(rng, -radius, radius) * noise;
      const ny = uniform(rng, -radius, radius) * noise;
      points.push({ x, y, label: label(x + nx, y + ny) });
    };
    for (let i = 0; i < numSamples / 2; i++) add(0, radius * 0.5);
    for (let i = 0; i < numSamples / 2; i++) add(radius * 0.7, radius);
    return points;
  }

  /** Four quadrants with alternating labels (label = sign of x*y).
   *  The classic problem a single linear model cannot solve. */
  function classifyXor(numSamples, noise, rng) {
    const padding = 0.3;
    const points = [];
    for (let i = 0; i < numSamples; i++) {
      let x = uniform(rng, -5, 5);
      x += x > 0 ? padding : -padding;
      let y = uniform(rng, -5, 5);
      y += y > 0 ? padding : -padding;
      const nx = uniform(rng, -5, 5) * noise;
      const ny = uniform(rng, -5, 5) * noise;
      points.push({ x, y, label: (x + nx) * (y + ny) >= 0 ? 1 : -1 });
    }
    return points;
  }

  /** Two Gaussian clusters. Linearly separable; more noise means more overlap. */
  function classifyGaussian(numSamples, noise, rng) {
    const variance = 0.5 + noise * 7; // noise 0 -> 0.5, noise 0.5 -> 4
    const points = [];
    const cluster = (cx, cy, label) => {
      for (let i = 0; i < numSamples / 2; i++) {
        points.push({ x: normal(rng, cx, variance), y: normal(rng, cy, variance), label });
      }
    };
    cluster(2, 2, 1);
    cluster(-2, -2, -1);
    return points;
  }

  /** Two interleaved spirals: the hardest built-in problem. */
  function classifySpiral(numSamples, noise, rng) {
    const points = [];
    const n = numSamples / 2;
    const spiral = (deltaT, label) => {
      for (let i = 0; i < n; i++) {
        const r = (i / n) * 5;
        const t = ((1.75 * i) / n) * 2 * Math.PI + deltaT;
        const x = r * Math.sin(t) + uniform(rng, -1, 1) * noise;
        const y = r * Math.cos(t) + uniform(rng, -1, 1) * noise;
        points.push({ x, y, label });
      }
    };
    spiral(0, 1);
    spiral(Math.PI, -1);
    return points;
  }

  // ---------------------------------------------------------------------------
  // Regression
  // ---------------------------------------------------------------------------

  /** A tilted plane: label = (x + y) / 10, clipped to [-1, 1]. */
  function regressPlane(numSamples, noise, rng) {
    const radius = 6;
    const points = [];
    const label = (x, y) => Math.max(-1, Math.min(1, (x + y) / 10));
    for (let i = 0; i < numSamples; i++) {
      const x = uniform(rng, -radius, radius);
      const y = uniform(rng, -radius, radius);
      const nx = uniform(rng, -radius, radius) * noise;
      const ny = uniform(rng, -radius, radius) * noise;
      points.push({ x, y, label: label(x + nx, y + ny) });
    }
    return points;
  }

  /** Six Gaussian bumps with alternating signs. */
  function regressGaussian(numSamples, noise, rng) {
    const radius = 6;
    const bumps = [[-4, 2.5, 1], [0, 2.5, -1], [4, 2.5, 1], [-4, -2.5, -1], [0, -2.5, 1], [4, -2.5, -1]];
    const scale = (d) => Math.max(0, 1 - d / 2); // distance 0 -> 1, distance >= 2 -> 0
    const label = (x, y) => {
      let best = 0;
      for (const [cx, cy, sign] of bumps) {
        const v = sign * scale(dist(x, y, cx, cy));
        if (Math.abs(v) > Math.abs(best)) best = v;
      }
      return best;
    };
    const points = [];
    for (let i = 0; i < numSamples; i++) {
      const x = uniform(rng, -radius, radius);
      const y = uniform(rng, -radius, radius);
      const nx = uniform(rng, -radius, radius) * noise;
      const ny = uniform(rng, -radius, radius) * noise;
      points.push({ x, y, label: label(x + nx, y + ny) });
    }
    return points;
  }

  const Datasets = {
    makeRng, shuffle, normal, uniform,
    classification: {
      circle: { name: 'Circle', gen: classifyCircle },
      xor: { name: 'Exclusive or', gen: classifyXor },
      gauss: { name: 'Gaussian', gen: classifyGaussian },
      spiral: { name: 'Spiral', gen: classifySpiral },
    },
    regression: {
      plane: { name: 'Plane', gen: regressPlane },
      multigauss: { name: 'Multi-Gaussian', gen: regressGaussian },
    },
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = Datasets;
  else root.Datasets = Datasets;
})(typeof window !== 'undefined' ? window : this);
