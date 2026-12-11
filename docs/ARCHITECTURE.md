# NeuroPlay architecture

## Design goals

1. **Runs anywhere:** a static site with no dependencies or build step. Double-clicking `index.html` works, and so does GitHub Pages.
2. **Transparent maths:** the engine is written so every weight, bias and activation can be read and drawn; no tensor library hides the computation.
3. **Testable:** the engine and data generators contain no browser code, so they run under Node's built-in test runner.

## Modules

| File | Responsibility | Browser global / Node export |
|---|---|---|
| `js/datasets.js` | Seeded PRNG (Mulberry32), Box-Muller normal samples, Fisher-Yates shuffle, six dataset generators | `window.Datasets` / `module.exports` |
| `js/nn.js` | Node and Link classes, network construction, forward pass, backpropagation, weight updates, regularisation, training and evaluation helpers | `window.NN` / `module.exports` |
| `js/app.js` | Application state, URL-hash persistence, control wiring, rendering (thumbnails, links, heatmap, loss chart), playback loop | none (an IIFE) |

The scripts use a small universal-module pattern so the same file works as a classic `<script>` (which, unlike ES modules, loads from `file://`) and as a CommonJS module in tests.

## Data flow per animation frame

```
requestAnimationFrame
  └─ oneEpoch()            nn.trainEpoch over the training points, mini-batch updates
  └─ recordLoss()          mean squared error on training and test points
  └─ render()
       ├─ computeGrids()   forward pass at 50 × 50 grid points, storing every neuron's output
       ├─ neuron thumbnails and the output heatmap, drawn via an offscreen 50 × 50 canvas, scaled up
       ├─ updateLinks()    SVG stroke colour = weight sign, width = |weight|
       └─ loss chart, loss and accuracy readouts, epoch counter
```

## Key mathematical choices

| Choice | Value | Reason |
|---|---|---|
| Loss | Squared error, ½(ŷ − y)² | Same loss for classification and regression keeps one code path |
| Classification labels | −1 and +1, tanh output | Matches the symmetric orange/blue colour scale |
| Weight initialisation | Uniform in [−0.5, 0.5], bias 0.1 | Small random weights break symmetry between neurons |
| Optimiser | Mini-batch SGD, gradients averaged per batch | The simplest optimiser to explain and to see working |
| L1 | Weights that would cross zero are zeroed and the link removed | Produces true sparsity, visible as disappearing links |
| L2 | Gradient of ½w² added to each update | Weight decay: shrinks all weights smoothly |
| Features | Not normalised | Mirrors the original; it also shows why scale matters (X₁² reaches 36) |

## Testing

| Test | What it proves |
|---|---|
| Gradient check | For every weight in a 2-3-2-1 network, backprop's ∂E/∂w agrees with a central finite difference to within 1e-7 |
| Activation derivatives | Each `der` matches the numerical derivative of `output` |
| Hand-computed forward pass | Weighted sum, bias and output activation are combined correctly |
| Learning | Loss halves and accuracy exceeds 97% on the Gaussian dataset |
| Feature engineering | The circle is unsolvable linearly from (x, y) but solved from (x², y²) |
| Regularisation | L1 removes links; L2 removes none |
| Datasets | Correct sizes, label sets, both classes present, determinism from the seed, noise flips labels |

The interface itself was checked by driving it in headless Chrome: training, play/pause, adding layers and neurons, toggling features, L1 pruning, switching to regression, hover inspection and the shared-link presets, with no console errors.
