/**
 * NeuroPlay user interface.
 *
 * Holds the application state, wires the controls to the engine in nn.js,
 * and draws everything: dataset thumbnails, the network diagram with its
 * weighted links, each neuron's output map, the loss chart and the large
 * decision-boundary heatmap. All settings are mirrored in the URL hash so
 * any experiment can be bookmarked or shared.
 */
(function () {
  'use strict';

  const NN = window.NN;
  const DS = window.Datasets;

  // ---------------------------------------------------------------------------
  // Configuration
  // ---------------------------------------------------------------------------
  const LEARNING_RATES = [0.00001, 0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10];
  const REG_RATES = [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10];
  const ACTIVATIONS = { relu: NN.Activations.RELU, tanh: NN.Activations.TANH, sigmoid: NN.Activations.SIGMOID, linear: NN.Activations.LINEAR };
  const REGULARIZATIONS = { none: null, L1: NN.Regularizations.L1, L2: NN.Regularizations.L2 };
  const FEATURES = {
    x: { label: 'X₁', f: (x) => x },
    y: { label: 'X₂', f: (x, y) => y },
    xSquared: { label: 'X₁²', f: (x) => x * x },
    ySquared: { label: 'X₂²', f: (x, y) => y * y },
    xTimesY: { label: 'X₁X₂', f: (x, y) => x * y },
    sinX: { label: 'sin(X₁)', f: (x) => Math.sin(x) },
    sinY: { label: 'sin(X₂)', f: (x, y) => Math.sin(y) },
  };
  const DOMAIN = 6;         // the plane shown is [-6, 6] x [-6, 6]
  const DENSITY = 50;       // grid resolution for neuron and output maps
  const SAMPLES = { classification: 500, regression: 1200 };
  const MAX_LAYERS = 6;
  const MAX_NEURONS = 8;

  const DEFAULTS = {
    learningRate: 0.03, regularization: 'none', regularizationRate: 0, activation: 'tanh',
    problem: 'classification', dataset: 'circle', regDataset: 'plane',
    noise: 0, percTrain: 50, batchSize: 10, networkShape: [4, 2],
    features: ['x', 'y'], showTestData: false, discretize: false, seed: 0,
  };

  // ---------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------
  let state;
  let network;
  let trainData = [];
  let testData = [];
  let epoch = 0;
  let lossHistory = [];
  let playing = false;
  let hoverId = null;
  let grids = {};
  let featureGrids = {};
  const nodeEls = {};
  const linkEls = {};

  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };

  // ---------------------------------------------------------------------------
  // URL hash <-> state
  // ---------------------------------------------------------------------------
  function readHash() {
    const s = JSON.parse(JSON.stringify(DEFAULTS));
    s.seed = Math.floor(Math.random() * 1e9);
    const hash = window.location.hash.slice(1);
    for (const part of hash.split('&')) {
      const eq = part.indexOf('=');
      if (eq < 0) continue;
      const key = part.slice(0, eq);
      const val = decodeURIComponent(part.slice(eq + 1));
      const num = Number(val);
      switch (key) {
        case 'learningRate': if (LEARNING_RATES.includes(num)) s.learningRate = num; break;
        case 'regularizationRate': if (REG_RATES.includes(num)) s.regularizationRate = num; break;
        case 'noise': if (num >= 0 && num <= 50) s.noise = num; break;
        case 'percTrain': if (num >= 10 && num <= 90) s.percTrain = num; break;
        case 'batchSize': if (num >= 1 && num <= 30) s.batchSize = Math.round(num); break;
        case 'seed': if (Number.isFinite(num)) s.seed = num; break;
        case 'activation': if (val in ACTIVATIONS) s.activation = val; break;
        case 'regularization': if (val in REGULARIZATIONS) s.regularization = val; break;
        case 'problem': if (val in SAMPLES) s.problem = val; break;
        case 'dataset': if (val in DS.classification) { s.dataset = val; s.problem = 'classification'; } break;
        case 'regDataset': if (val in DS.regression) { s.regDataset = val; s.problem = 'regression'; } break;
        case 'networkShape':
          s.networkShape = val === '' ? [] : val.split(',').map(Number)
            .filter((n) => Number.isInteger(n) && n >= 1 && n <= MAX_NEURONS).slice(0, MAX_LAYERS);
          break;
        case 'features': {
          const fs = val.split(',').filter((f) => f in FEATURES);
          if (fs.length) s.features = fs;
          break;
        }
        case 'showTestData': s.showTestData = val === 'true'; break;
        case 'discretize': s.discretize = val === 'true'; break;
        default: break;
      }
    }
    return s;
  }

  function writeHash() {
    const keys = ['activation', 'learningRate', 'regularization', 'regularizationRate', 'problem',
      state.problem === 'classification' ? 'dataset' : 'regDataset', 'noise', 'percTrain', 'batchSize',
      'seed', 'showTestData', 'discretize'];
    const parts = keys.map((k) => k + '=' + encodeURIComponent(state[k]));
    parts.push('networkShape=' + state.networkShape.join(','));
    parts.push('features=' + activeFeatures().join(','));
    try { window.history.replaceState(null, '', '#' + parts.join('&')); } catch (e) { /* file:// in some browsers */ }
  }

  const activeFeatures = () => Object.keys(FEATURES).filter((f) => state.features.includes(f));
  const toInput = (p) => activeFeatures().map((f) => FEATURES[f].f(p.x, p.y));

  // ---------------------------------------------------------------------------
  // Colours: -1 -> orange, 0 -> grey, +1 -> blue
  // ---------------------------------------------------------------------------
  const NEG = [245, 147, 34];
  const MID = [232, 234, 235];
  const POS = [8, 119, 189];
  const LUT = [];
  for (let i = 0; i <= 200; i++) {
    const v = i / 100 - 1;
    const [a, b, t] = v < 0 ? [MID, NEG, -v] : [MID, POS, v];
    LUT.push([0, 1, 2].map((k) => Math.round(a[k] + (b[k] - a[k]) * t)));
  }
  const color = (v) => LUT[Math.round((Math.max(-1, Math.min(1, v)) + 1) * 100)];
  const rgb = (v) => 'rgb(' + color(v).join(',') + ')';

  // ---------------------------------------------------------------------------
  // Data and network
  // ---------------------------------------------------------------------------
  function generateData() {
    const rng = DS.makeRng(state.seed);
    const gen = state.problem === 'classification'
      ? DS.classification[state.dataset].gen
      : DS.regression[state.regDataset].gen;
    const data = DS.shuffle(gen(SAMPLES[state.problem], state.noise / 100, rng), rng);
    const split = Math.floor((data.length * state.percTrain) / 100);
    trainData = data.slice(0, split);
    testData = data.slice(split);
  }

  function reset() {
    pause();
    epoch = 0;
    lossHistory = [];
    const shape = [activeFeatures().length, ...state.networkShape, 1];
    const outAct = state.problem === 'regression' ? NN.Activations.LINEAR : NN.Activations.TANH;
    network = NN.buildNetwork(shape, ACTIVATIONS[state.activation], outAct,
      REGULARIZATIONS[state.regularization], activeFeatures(), Math.random);
    computeFeatureGrids();
    buildNetworkView();
    recordLoss();
    render();
    writeHash();
  }

  function oneEpoch() {
    epoch++;
    NN.trainEpoch(network, trainData, toInput, state.batchSize, state.learningRate, state.regularizationRate);
    recordLoss();
  }

  function recordLoss() {
    const train = NN.meanLoss(network, trainData, toInput);
    const test = NN.meanLoss(network, testData, toInput);
    lossHistory.push({ train, test });
    if (lossHistory.length > 600) lossHistory.splice(0, lossHistory.length - 600);
  }

  // Output of every neuron at every point of a DENSITY x DENSITY grid.
  function computeGrids() {
    grids = {};
    NN.forEachNode(network, true, (n) => { grids[n.id] = new Float32Array(DENSITY * DENSITY); });
    const nodes = [];
    NN.forEachNode(network, true, (n) => nodes.push(n));
    for (let j = 0; j < DENSITY; j++) {
      const y = DOMAIN - (2 * DOMAIN * (j + 0.5)) / DENSITY;
      for (let i = 0; i < DENSITY; i++) {
        const x = -DOMAIN + (2 * DOMAIN * (i + 0.5)) / DENSITY;
        NN.forwardProp(network, toInput({ x, y }));
        for (const n of nodes) grids[n.id][j * DENSITY + i] = n.output;
      }
    }
  }

  // Input feature maps never change, so they are computed once per reset.
  // Each is scaled by its largest absolute value so it fills the colour range.
  function computeFeatureGrids() {
    featureGrids = {};
    for (const f of Object.keys(FEATURES)) {
      const g = new Float32Array(DENSITY * DENSITY);
      let max = 0;
      for (let j = 0; j < DENSITY; j++) {
        for (let i = 0; i < DENSITY; i++) {
          const x = -DOMAIN + (2 * DOMAIN * (i + 0.5)) / DENSITY;
          const y = DOMAIN - (2 * DOMAIN * (j + 0.5)) / DENSITY;
          const v = FEATURES[f].f(x, y);
          g[j * DENSITY + i] = v;
          max = Math.max(max, Math.abs(v));
        }
      }
      if (max > 0) for (let k = 0; k < g.length; k++) g[k] /= max;
      featureGrids[f] = g;
    }
  }

  // ---------------------------------------------------------------------------
  // Drawing
  // ---------------------------------------------------------------------------
  const offscreen = document.createElement('canvas');
  offscreen.width = DENSITY;
  offscreen.height = DENSITY;
  const offCtx = offscreen.getContext('2d');
  const offImage = offCtx.createImageData(DENSITY, DENSITY);

  function drawGrid(canvas, grid, discretize) {
    const d = offImage.data;
    for (let k = 0; k < grid.length; k++) {
      const v = discretize ? (grid[k] >= 0 ? 1 : -1) : grid[k];
      const c = color(v);
      d[4 * k] = c[0]; d[4 * k + 1] = c[1]; d[4 * k + 2] = c[2]; d[4 * k + 3] = 255;
    }
    offCtx.putImageData(offImage, 0, 0);
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = !discretize;
    ctx.drawImage(offscreen, 0, 0, canvas.width, canvas.height);
  }

  function drawPoints(canvas, points, strokeStyle, radius) {
    const ctx = canvas.getContext('2d');
    const s = canvas.width / (2 * DOMAIN);
    ctx.lineWidth = 1;
    for (const p of points) {
      if (Math.abs(p.x) > DOMAIN || Math.abs(p.y) > DOMAIN) continue;
      ctx.beginPath();
      ctx.arc((p.x + DOMAIN) * s, (DOMAIN - p.y) * s, radius, 0, 2 * Math.PI);
      ctx.fillStyle = rgb(p.label);
      ctx.fill();
      ctx.strokeStyle = strokeStyle;
      ctx.stroke();
    }
  }

  function drawHeatmap() {
    const canvas = $('heatmap');
    let grid = grids[NN.getOutputNode(network).id];
    let caption = 'Output of the network';
    if (hoverId && (grids[hoverId] || featureGrids[hoverId])) {
      grid = grids[hoverId] || featureGrids[hoverId];
      caption = FEATURES[hoverId] ? 'Input feature ' + FEATURES[hoverId].label : 'Output of neuron ' + hoverId;
    }
    drawGrid(canvas, grid, state.discretize && !hoverId);
    drawPoints(canvas, trainData, '#ffffff', 3.2);
    if (state.showTestData) drawPoints(canvas, testData, '#000000', 3.2);
    $('heatmap-caption').textContent = caption;
  }

  function drawLossChart() {
    const canvas = $('linechart');
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (lossHistory.length < 2) return;
    const max = Math.max(...lossHistory.map((h) => Math.max(h.train, h.test)), 1e-6);
    const n = lossHistory.length;
    const line = (key, style, width) => {
      ctx.beginPath();
      lossHistory.forEach((h, i) => {
        const x = (i / (n - 1)) * (canvas.width - 2) + 1;
        const y = canvas.height - 2 - (h[key] / max) * (canvas.height - 6);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = style;
      ctx.lineWidth = width;
      ctx.stroke();
    };
    line('train', '#aaaaaa', 1.5);
    line('test', '#111111', 1.5);
  }

  function drawDatasetThumb(canvas, gen) {
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#f3f4f5';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    const pts = gen(200, 0, DS.makeRng(7));
    const s = canvas.width / (2 * DOMAIN);
    for (const p of pts) {
      ctx.fillStyle = rgb(p.label);
      ctx.fillRect((p.x + DOMAIN) * s - 1, (DOMAIN - p.y) * s - 1, 2.2, 2.2);
    }
  }

  // ---------------------------------------------------------------------------
  // Network diagram
  // ---------------------------------------------------------------------------
  function makeNode(id) {
    const div = el('div', 'node');
    div.dataset.id = id;
    const canvas = el('canvas');
    canvas.width = DENSITY;
    canvas.height = DENSITY;
    div.appendChild(canvas);
    div.addEventListener('mouseenter', () => { hoverId = id; drawHeatmap(); });
    div.addEventListener('mouseleave', () => { hoverId = null; drawHeatmap(); });
    nodeEls[id] = div;
    return div;
  }

  function buildNetworkView() {
    for (const k of Object.keys(nodeEls)) delete nodeEls[k];

    // Feature column
    const featuresEl = $('features');
    featuresEl.innerHTML = '';
    for (const f of Object.keys(FEATURES)) {
      const row = el('div', 'feature-row' + (state.features.includes(f) ? ' active' : ''));
      row.appendChild(el('span', 'fname', FEATURES[f].label));
      const node = makeNode(f);
      node.title = state.features.includes(f) ? 'Click to remove this feature' : 'Click to add this feature';
      node.addEventListener('click', () => toggleFeature(f));
      row.appendChild(node);
      featuresEl.appendChild(row);
      drawGrid(node.querySelector('canvas'), featureGrids[f], false);
    }

    // Hidden layers
    const hiddenEl = $('hidden-layers');
    hiddenEl.innerHTML = '';
    state.networkShape.forEach((count, li) => {
      const col = el('div', 'layer');
      const controls = el('div', 'layer-controls');
      const plus = el('button', 'round tiny', '+');
      plus.title = 'Add a neuron';
      plus.disabled = count >= MAX_NEURONS;
      plus.addEventListener('click', () => changeNeurons(li, 1));
      const minus = el('button', 'round tiny', '−');
      minus.title = 'Remove a neuron';
      minus.disabled = count <= 1;
      minus.addEventListener('click', () => changeNeurons(li, -1));
      controls.append(plus, minus);
      col.appendChild(controls);
      col.appendChild(el('div', 'layer-label', count + (count === 1 ? ' neuron' : ' neurons')));
      for (const node of network[li + 1]) col.appendChild(makeNode(node.id));
      hiddenEl.appendChild(col);
    });

    const n = state.networkShape.length;
    $('num-layers').textContent = n;
    $('layers-label').textContent = n === 1 ? 'hidden layer' : 'hidden layers';
    $('add-layer').disabled = n >= MAX_LAYERS;
    $('remove-layer').disabled = n === 0;
    requestAnimationFrame(drawLinks);
  }

  // Curved SVG links from each source node to each destination node.
  function drawLinks() {
    const svg = $('links');
    svg.innerHTML = '';
    for (const k of Object.keys(linkEls)) delete linkEls[k];
    const box = $('main').getBoundingClientRect();
    const anchor = (elem, side) => {
      const r = elem.getBoundingClientRect();
      return { x: (side === 'right' ? r.right : r.left) - box.left, y: r.top + r.height / 2 - box.top };
    };
    const outputNode = NN.getOutputNode(network);
    for (let l = 1; l < network.length; l++) {
      for (const node of network[l]) {
        const destEl = node === outputNode ? $('heatmap') : nodeEls[node.id];
        if (!destEl) continue;
        for (const link of node.inputLinks) {
          const srcEl = nodeEls[link.source.id];
          if (!srcEl) continue;
          const a = anchor(srcEl, 'right');
          const b = anchor(destEl, 'left');
          const mx = (a.x + b.x) / 2;
          const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
          path.setAttribute('d', `M${a.x},${a.y} C${mx},${a.y} ${mx},${b.y} ${b.x},${b.y}`);
          svg.appendChild(path);
          linkEls[link.id] = { path, link };
        }
      }
    }
    updateLinks();
  }

  function updateLinks() {
    for (const { path, link } of Object.values(linkEls)) {
      if (link.isDead) { path.style.display = 'none'; continue; }
      path.style.display = '';
      path.setAttribute('stroke', rgb(link.weight));
      path.setAttribute('stroke-width', String(Math.min(10, 1 + Math.abs(link.weight) * 12)));
      path.setAttribute('stroke-opacity', '0.85');
    }
    const stats = NN.linkStats(network);
    $('link-info').textContent = stats.total + ' weights' +
      (stats.dead ? ', ' + stats.dead + ' removed by L1 regularization' : '');
  }

  // ---------------------------------------------------------------------------
  // Render one frame
  // ---------------------------------------------------------------------------
  function render() {
    computeGrids();
    NN.forEachNode(network, true, (n) => {
      const nodeEl = nodeEls[n.id];
      if (nodeEl) drawGrid(nodeEl.querySelector('canvas'), grids[n.id], false);
    });
    drawHeatmap();
    updateLinks();
    drawLossChart();
    const last = lossHistory[lossHistory.length - 1] || { train: 0, test: 0 };
    $('loss-train').textContent = last.train.toFixed(3);
    $('loss-test').textContent = last.test.toFixed(3);
    const isClass = state.problem === 'classification';
    $('acc-box').style.display = isClass ? '' : 'none';
    if (isClass) $('acc-test').textContent = (100 * NN.accuracy(network, testData, toInput)).toFixed(1) + '%';
    $('iter-number').textContent = String(epoch).padStart(6, '0').replace(/(\d{3})(\d{3})$/, '$1,$2');
  }

  // ---------------------------------------------------------------------------
  // Playback
  // ---------------------------------------------------------------------------
  function loop() {
    if (!playing) return;
    oneEpoch();
    render();
    requestAnimationFrame(loop);
  }

  function play() {
    if (playing) return;
    playing = true;
    document.body.classList.add('playing');
    requestAnimationFrame(loop);
  }

  function pause() {
    playing = false;
    document.body.classList.remove('playing');
  }

  // ---------------------------------------------------------------------------
  // Control handlers
  // ---------------------------------------------------------------------------
  function toggleFeature(f) {
    const active = state.features.includes(f);
    if (active && state.features.length === 1) return; // keep at least one input
    state.features = active ? state.features.filter((x) => x !== f) : [...state.features, f];
    reset();
  }

  function changeNeurons(layer, delta) {
    const n = state.networkShape[layer] + delta;
    if (n < 1 || n > MAX_NEURONS) return;
    state.networkShape[layer] = n;
    reset();
  }

  function fillSelect(id, values) {
    const sel = $(id);
    sel.innerHTML = '';
    for (const v of values) sel.appendChild(new Option(String(v), String(v)));
  }

  function buildDatasetPicker() {
    const grid = $('datasets');
    grid.innerHTML = '';
    const isClass = state.problem === 'classification';
    const sets = isClass ? DS.classification : DS.regression;
    for (const [key, ds] of Object.entries(sets)) {
      const btn = el('button', 'dataset');
      btn.title = ds.name;
      btn.setAttribute('aria-label', ds.name + ' dataset');
      const current = isClass ? state.dataset : state.regDataset;
      if (key === current) btn.classList.add('selected');
      const canvas = el('canvas');
      canvas.width = 56;
      canvas.height = 56;
      btn.appendChild(canvas);
      drawDatasetThumb(canvas, ds.gen);
      btn.addEventListener('click', () => {
        if (isClass) state.dataset = key; else state.regDataset = key;
        buildDatasetPicker();
        generateData();
        reset();
      });
      grid.appendChild(btn);
    }
  }

  function syncControls() {
    $('learningRate').value = String(state.learningRate);
    $('activation').value = state.activation;
    $('regularization').value = state.regularization;
    $('regularizationRate').value = String(state.regularizationRate);
    $('problem').value = state.problem;
    for (const k of ['percTrain', 'noise', 'batchSize']) {
      $(k).value = state[k];
      $(k + '-value').textContent = state[k];
    }
    $('showTestData').checked = state.showTestData;
    $('discretize').checked = state.discretize;
  }

  function bindControls() {
    $('play-pause-button').addEventListener('click', () => (playing ? pause() : play()));
    $('next-step-button').addEventListener('click', () => { pause(); oneEpoch(); render(); });
    $('reset-button').addEventListener('click', reset);

    $('learningRate').addEventListener('change', (e) => { state.learningRate = Number(e.target.value); writeHash(); });
    $('regularizationRate').addEventListener('change', (e) => { state.regularizationRate = Number(e.target.value); writeHash(); });
    $('activation').addEventListener('change', (e) => { state.activation = e.target.value; reset(); });
    $('regularization').addEventListener('change', (e) => { state.regularization = e.target.value; reset(); });
    $('problem').addEventListener('change', (e) => {
      state.problem = e.target.value;
      buildDatasetPicker();
      generateData();
      reset();
    });

    // Sliders: show the value while dragging, regenerate the data on release.
    for (const k of ['percTrain', 'noise']) {
      $(k).addEventListener('input', (e) => { $(k + '-value').textContent = e.target.value; });
      $(k).addEventListener('change', (e) => { state[k] = Number(e.target.value); generateData(); reset(); });
    }
    $('batchSize').addEventListener('input', (e) => {
      state.batchSize = Number(e.target.value);
      $('batchSize-value').textContent = e.target.value;
      writeHash();
    });
    $('regenerate').addEventListener('click', () => {
      state.seed = Math.floor(Math.random() * 1e9);
      generateData();
      reset();
    });

    $('add-layer').addEventListener('click', () => {
      if (state.networkShape.length >= MAX_LAYERS) return;
      state.networkShape.push(2);
      reset();
    });
    $('remove-layer').addEventListener('click', () => {
      if (!state.networkShape.length) return;
      state.networkShape.pop();
      reset();
    });
    $('showTestData').addEventListener('change', (e) => { state.showTestData = e.target.checked; drawHeatmap(); writeHash(); });
    $('discretize').addEventListener('change', (e) => { state.discretize = e.target.checked; drawHeatmap(); writeHash(); });

    // Keyboard shortcuts: space = run/pause, S = step, R = reset.
    document.addEventListener('keydown', (e) => {
      if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
      if (e.code === 'Space') { e.preventDefault(); playing ? pause() : play(); }
      else if (e.key === 's' || e.key === 'S') { pause(); oneEpoch(); render(); }
      else if (e.key === 'r' || e.key === 'R') reset();
    });

    let resizeTimer;
    window.addEventListener('resize', () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(drawLinks, 100);
    });

    // "Things to try" links change the hash. writeHash uses replaceState,
    // which does not fire this event, so only real navigation lands here.
    window.addEventListener('hashchange', () => {
      init(readHash());
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  }

  function init(initialState) {
    pause();
    state = initialState;
    syncControls();
    buildDatasetPicker();
    generateData();
    reset();
  }

  // Expose a small hook for automated browser tests.
  window.NeuroPlay = {
    getState: () => JSON.parse(JSON.stringify(state)),
    getEpoch: () => epoch,
    getLoss: () => lossHistory[lossHistory.length - 1],
    trainEpochs: (n) => { for (let i = 0; i < n; i++) oneEpoch(); render(); },
  };

  fillSelect('learningRate', LEARNING_RATES);
  fillSelect('regularizationRate', REG_RATES);
  bindControls();
  init(readHash());
})();
