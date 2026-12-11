# NeuroPlay: a neural network playground

**Train a small neural network in your browser and watch it learn, neuron by neuron.**

NeuroPlay is a from-scratch clone of [TensorFlow Playground](https://playground.tensorflow.org), built for the *Tools and Techniques in Data Science* course (MS Data Science). The neural-network engine, backpropagation, datasets and visualisation are all written in plain JavaScript with **no libraries and no build step**.

![NeuroPlay solving the spiral dataset](docs/screenshots/spiral.png)

## Features

| Area | What you can do |
|---|---|
| **Data** | 4 classification datasets (circle, XOR, Gaussian, spiral) and 2 regression datasets (plane, multi-Gaussian); adjust noise, train/test ratio and batch size; regenerate with a new random seed |
| **Features** | Feed in X₁, X₂, X₁², X₂², X₁X₂, sin(X₁), sin(X₂); each input shows its own map |
| **Architecture** | 0 to 6 hidden layers, 1 to 8 neurons each |
| **Training** | Learning rate, activation (ReLU, Tanh, Sigmoid, Linear), L1/L2 regularisation and rate; run, pause, single-step, reset |
| **Visualisation** | Live decision boundary; each neuron's output over the plane; links drawn by weight sign and size; training and test loss curves; test accuracy |
| **Inspection** | Hover over any neuron or input to show it in the large output view; count of weights removed by L1 |
| **Sharing** | Every setting is stored in the page address, so experiments can be bookmarked and shared |
| **Learning** | Built-in explanations and four one-click experiments (XOR, feature engineering, spiral, overfitting) |

### Beyond the original

- **Test accuracy** readout for classification, as well as loss.
- **Weight-pruning counter** that makes the effect of L1 regularisation visible.
- **Keyboard shortcuts:** <kbd>Space</kbd> run/pause, <kbd>S</kbd> step, <kbd>R</kbd> reset.
- **Automated tests** for the engine, including a numerical gradient check of backpropagation.

## Setup and running

NeuroPlay is a static website. There is nothing to install for the app itself.

### Option 1: open the file

Download or clone the repository and double-click **`index.html`**. It opens in any modern browser (Chrome, Edge, Firefox).

### Option 2: run a local web server

```bash
git clone https://github.com/<your-username>/neuroplay.git
cd neuroplay
python -m http.server 8000
```

Then open http://localhost:8000.

### Option 3: GitHub Pages (a public link)

In the repository on GitHub: **Settings → Pages → Build and deployment → Source: Deploy from a branch → Branch: `main` / `(root)` → Save**. After about a minute the site is live at `https://<your-username>.github.io/<repository-name>/`.

### Running the tests

The tests need [Node.js](https://nodejs.org) 18 or newer, and nothing else.

```bash
npm test
# or, without npm:
node --test tests/*.test.js
```

Expected result: `# pass 22` and `# fail 0`.

## How it works

```
index.html ── loads three scripts, in order:
  js/datasets.js   seeded generators for the six datasets
  js/nn.js         the neural-network engine (no UI code)
  js/app.js        state, controls, drawing, URL sharing
css/style.css      layout and colours
tests/             unit tests for datasets.js and nn.js (node:test)
docs/              architecture notes and screenshots
```

**Engine (`js/nn.js`).** A fully connected feed-forward network where every node and link is an object, so the UI can draw each weight. Training is mini-batch stochastic gradient descent on squared error:

1. **Forward pass:** each neuron computes `activation(bias + Σ weight × input)`.
2. **Backward pass:** the chain rule gives `∂E/∂w` for every weight, layer by layer from the output.
3. **Update:** after each mini-batch, `w ← w − lr · mean(∂E/∂w) − lr · λ · penalty′(w)`. With L1, a weight that would cross zero is set to zero and the link is removed.

Classification labels are −1/+1 with a tanh output; regression uses a linear output. Details are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

**Visualisation (`js/app.js`).** After every epoch, the network is evaluated on a 50 × 50 grid covering the plane. The output of every neuron at every grid point is coloured (orange = −1, blue = +1) and drawn into that neuron's thumbnail; the output neuron fills the large heatmap.

## Experiments to try

| Experiment | What it shows |
|---|---|
| XOR, no hidden layer | A linear model cannot solve XOR; one hidden layer can |
| Circle with X₁², X₂² and no hidden layer | Good features can replace network depth |
| Spiral, 3 layers, sine features | Deeper networks build complex boundaries from simple ones |
| Spiral, noise 50, 10% training data, 4 × 8 neurons | Overfitting: training loss falls while test loss rises; L2 reduces the gap |

![Overfitting: training loss low, test loss high](docs/screenshots/overfitting.png)

## Credits and licence

The idea, interaction design and visual language are inspired by **TensorFlow Playground** by Daniel Smilkov and Shan Carter (Google), released under the Apache 2.0 licence. NeuroPlay is an independent re-implementation written from scratch for educational purposes; no code was copied, and it is not affiliated with Google or TensorFlow.

Released under the MIT licence (see `LICENSE`).
