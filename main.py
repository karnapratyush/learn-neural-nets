"""
neural-nets: Learning neural networks from scratch with NumPy.

This package contains:
  - basics/calculations.ipynb  — Neurons, activations, loss functions
  - basics/classification.ipynb — 4-layer network on synthetic data
  - project_mnist.ipynb        — MNIST digit classifier (784 → 128 → 64 → 10)

Run the Jupyter notebooks to explore each topic interactively.
"""


def main():
    print("🧠 Neural Networks from Scratch")
    print("=" * 40)
    print()
    print("Notebooks in this repo:")
    print("  📓 basics/calculations.ipynb")
    print("     → Neurons, activations, loss functions, softmax")
    print()
    print("  📓 basics/classification.ipynb")
    print("     → 4-layer network on synthetic regression data")
    print()
    print("  📓 project_mnist.ipynb  ⭐")
    print("     → MNIST digit classifier (784 → 128 → 64 → 10)")
    print("     → Achieves ~86-87% test accuracy after 50 epochs")
    print()
    print("Launch with:  uv run jupyter notebook")


if __name__ == "__main__":
    main()
