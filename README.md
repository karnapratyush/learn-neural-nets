# 🧠 Neural Networks from Scratch

A hands-on learning journey through neural networks — built **entirely with NumPy**, no PyTorch magic hidden behind the curtain. This repo covers the core mechanics of how neural networks actually work, from the math of a single neuron all the way to classifying handwritten digits on the MNIST dataset.

---

## 📁 Repository Structure

```
neural_nets/
│
├── basics/
│   ├── calculations.ipynb       # Neurons, layers, activations & loss — the building blocks
│   └── classification.ipynb     # A 4-layer network on synthetic data (regression task)
│
├── project_mnist.ipynb          # ⭐ Main project: MNIST digit classifier from scratch
│
├── cost_curve.png               # Training loss curve (saved output)
├── grid_predictions.png         # 5×5 grid of test predictions (saved output)
├── prediction_0..4.png          # Individual digit predictions with confidence bars
│
├── pyproject.toml               # Project dependencies (managed via uv)
└── README.md                    # You are here
```

---

## 🚀 What's Inside

### `basics/calculations.ipynb` — The Foundations

Covers the math that makes neural networks tick:

- **Dot products & weighted sums** — how a single neuron computes its output
- **Activation functions** — ReLU, Sigmoid, and why they're necessary
- **Layers of neurons** — batched matrix multiplication with `numpy`
- **Loss functions** — Mean Squared Error, Categorical Cross-Entropy
- **Softmax** — converting raw scores (logits) into probabilities
- **Spiral dataset** — visualising a non-linearly separable classification problem

> Think of this as the *theory* notebook. Great for understanding *why* before the *how*.

---

### `basics/classification.ipynb` — First Network

A **4-hidden-layer neural network** trained on a synthetic regression task:

| Component | Detail |
|-----------|--------|
| Architecture | 4 → 4 → 4 → 4 → 3 (input → hidden × 3 → output) |
| Activation | ReLU (hidden layers), Linear (output) |
| Loss | Mean Squared Error |
| Optimiser | Vanilla Gradient Descent |
| Data | Synthetic: Y = ReLU(W_true · X) + noise |

Key concepts demonstrated:
- **He Initialisation** — why weight initialisation matters for ReLU networks
- **Feature normalisation** — zero-mean, unit-variance scaling for stable training
- **Full backpropagation** — manually computing all gradients layer-by-layer

---

### `project_mnist.ipynb` — MNIST Digit Classifier ⭐

The centrepiece of this repo. A **3-hidden-layer neural network** that learns to classify handwritten digits (0–9) from the classic MNIST dataset — **built entirely with NumPy**, no deep learning framework used.

#### Architecture

```
Input (784)  →  Hidden 1 (128, ReLU)  →  Hidden 2 (64, ReLU)  →  Output (10, Softmax)
```

| Hyperparameter | Value |
|----------------|-------|
| Epochs | 50 |
| Learning Rate | 0.1 |
| Weight Init | He initialisation (`√(2/fan_in)`) |
| Loss | Categorical Cross-Entropy |
| Optimiser | Mini-batch Gradient Descent (full batch) |

#### Results

| Metric | Value |
|--------|-------|
| Final Test Accuracy | **~86–87%** |
| Training Set Size | 60,000 images |
| Test Set Size | 10,000 images |

> Accuracy improves significantly with more epochs or a lower learning rate. 50 epochs is intentionally kept short to show the learning curve in action.

#### Training Progress

```
Epoch   0 | Cost: 2.4882 | Train: 10.62% | Test: 14.99%
Epoch   5 | Cost: 1.9844 | Train: 43.80% | Test: 48.35%
Epoch  10 | Cost: 1.6266 | Train: 61.70% | Test: 64.39%
Epoch  20 | Cost: 1.0411 | Train: 75.17% | Test: 76.51%
Epoch  35 | Cost: 0.6791 | Train: 82.42% | Test: 83.27%
Epoch  45 | Cost: 0.5751 | Train: 84.97% | Test: 85.87%
```

#### Visualisations

**Cost curve** — how the loss drops over 50 epochs:

![Cost Curve](cost_curve.png)

**Grid predictions** — 25 random test images with predicted vs. true labels:

![Grid Predictions](grid_predictions.png)

---

## 🔑 Key Concepts Implemented

### Forward Propagation
```
Z¹ = W¹·X + b¹          # Linear combination
A¹ = ReLU(Z¹)            # Non-linear activation
Z² = W²·A¹ + b²
A² = ReLU(Z²)
Z³ = W³·A² + b³
A³ = Softmax(Z³)         # Output probabilities (Ŷ)
```

### Backpropagation (Chain Rule)
```
dZ³ = A³ - Y             # Softmax + cross-entropy gradient (elegant closed form)
dW³ = (1/m) · dZ³ · A².T
dZ² = (W³.T · dZ³) ⊙ ReLU'(Z²)   # ⊙ = element-wise multiply
dW² = (1/m) · dZ² · A¹.T
dZ¹ = (W².T · dZ²) ⊙ ReLU'(Z¹)
dW¹ = (1/m) · dZ¹ · X.T
```

### Gradient Descent Update
```
W ← W - α · ∂C/∂W        # α = learning rate
b ← b - α · ∂C/∂b
```

### Why He Initialisation?
With ReLU, roughly **half** the neurons output zero (for negative inputs). This effectively halves the variance at each layer. He init compensates by scaling weights by `√(2/fan_in)` instead of the usual `√(1/fan_in)`, keeping gradient magnitudes stable during backprop.

### Softmax Numerical Stability
```python
# Naïve (overflows for large Z):
e^Z / sum(e^Z)

# Stable (subtract max per example — same result, no overflow):
e^(Z - max(Z)) / sum(e^(Z - max(Z)))
```

---

## 🛠️ Setup & Running

This project uses [`uv`](https://github.com/astral-sh/uv) for dependency management.

```bash
# Clone the repo
git clone <your-repo-url>
cd neural_nets

# Install dependencies
uv sync

# Launch Jupyter
uv run jupyter notebook
```

**Dependencies:**

| Package | Purpose |
|---------|---------|
| `numpy` | All matrix operations (the entire network!) |
| `matplotlib` | Plotting cost curves and predictions |
| `tensorflow` | Only used to download the MNIST dataset |
| `nnfs` | Neural Networks from Scratch helper (spiral dataset) |
| `torch` | Referenced in early experiments |

> Python **3.12+** required.

---

## 📈 Things to Try

- **Increase epochs** to 200–500 and watch accuracy climb past 95%
- **Adjust learning rate** — try `0.01` (slower, stable) or `0.5` (faster, may diverge)
- **Add a third hidden layer** and observe the effect on convergence
- **Add dropout** or **L2 regularisation** to reduce overfitting
- **Plot train vs. test accuracy** over epochs to visualise the generalisation gap

---

## 📚 Learning Resources

- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) — Michael Nielsen (free book)
- [3Blue1Brown: Neural Networks playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) — visual intuition
- [Neural Networks from Scratch (NNFS)](https://nnfs.io/) — book this repo draws inspiration from

---

## 📝 Notes

- The network is intentionally **framework-free** — every operation is a NumPy matrix multiply or element-wise op. This makes it easy to see exactly what's happening at each step.
- Data is stored in **column-vector convention**: each example is a column, so `X` has shape `(features, examples)`. This is the mathematical convention used in most ML textbooks.
- The MNIST dataset is downloaded automatically via TensorFlow's Keras API on first run (~11 MB).