# Measures what the neural-network decks claim about data/moons.csv beyond the
# output their own cells print (that output is saved by tools/freeze_cells.py).
#
#   nn-logistic.qmd   one neuron: one-data-at-a-time updates vs full batch
#   nn-multilayer.qmd the two-layer network, trained as the deck does: one data
#                     point per update, in data order, lr 0.1, 50 epochs. The
#                     hidden figures (16 hidden nodes without an activation
#                     function; widths 2 / 4 / 16 and the seeds picked for them),
#                     the training slide and the Tweak slide (width 4, another seed)
#
# The functions repeat the decks' code line for line: one data point is a column
# X = (x1, x2), and a weight matrix has one row per node. Log the printed numbers
# in doc/measured-log.md before a slide states them.
#
# Usage (repo root): python tools/measure_nn_moons.py

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

data = np.loadtxt(ROOT / "data" / "moons.csv", delimiter=",", skiprows=1)
X = data[:, :2]
y = data[:, 2]
Y = y.reshape(-1, 1)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def binary_cross_entropy(y, p):
    eps = 1e-10
    p = np.clip(p, eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def accuracy(y, p):
    return np.mean((p >= 0.5) == y)


# ------------------------------------------------- one neuron (nn-logistic) ----

def measure_one_neuron():
    # As in the deck, the Loss over all data is recorded by the Forward before each update,
    # so losses[k] is the Loss after k updates; the Loss after the last update is computed apart.
    w, b, lr = np.array([0.0, 0.0]), 0.0, 0.5
    losses = []
    for i in range(len(X)):
        losses.append(np.mean(binary_cross_entropy(y, sigmoid(X @ w + b))))
        delta = sigmoid(X[i] @ w + b) - y[i]
        w, b = w - lr * delta * X[i], b - lr * delta
    p = sigmoid(X @ w + b)
    rises = int(np.sum(np.diff(losses) > 0))
    print(f"[one neuron] one data at a time, lr 0.5, 1 epoch: Loss after the 200 updates "
          f"{np.mean(binary_cross_entropy(y, p)):.4f}, accuracy {accuracy(y, p):.1%}; "
          f"recorded Loss rose in {rises} of {len(losses) - 1} steps")

    w, b = np.array([0.0, 0.0]), 0.0
    losses = []
    for epoch in range(1000):
        p = sigmoid(X @ w + b)
        losses.append(np.mean(binary_cross_entropy(y, p)))
        delta = p - y
        w, b = w - lr * X.T @ delta / len(X), b - lr * np.sum(delta) / len(X)
    p = sigmoid(X @ w + b)
    print(f"[one neuron] full batch, lr 0.5, 1000 epochs: Loss after the 1000 updates "
          f"{np.mean(binary_cross_entropy(y, p)):.4f}, accuracy {accuracy(y, p):.1%}, "
          f"recorded Loss fell at every step: {bool(np.all(np.diff(losses) < 0))}, "
          f"w {w.round(3)}, b {b:.3f}")


# ------------------------------------------------- two layers (nn-multilayer) ----

def forward(X, W1, b1, W2, b2, linear=False):
    Z1 = W1 @ X + b1
    H = Z1 if linear else np.maximum(0, Z1)
    P = sigmoid(W2 @ H + b2)
    return Z1, H, P


def backward(X, y, Z1, H, P, W2, linear=False):
    delta2 = P - y
    d_W2 = delta2 @ H.T
    d_b2 = delta2
    delta1 = (W2.T @ delta2) * (1 if linear else (Z1 > 0))
    d_W1 = delta1 @ X.T
    d_b1 = delta1
    return d_W1, d_b1, d_W2, d_b2


def two_layer_accuracy(W1, b1, W2, b2, linear=False):
    correct = 0
    for i in range(len(X)):
        P = forward(X[i].reshape(-1, 1), W1, b1, W2, b2, linear)[2]
        correct += int((P[0, 0] >= 0.5) == y[i])
    return correct / len(X)


def train(width, seed, linear=False, epochs=50, lr=0.1, report=()):
    rng = np.random.default_rng(seed)
    W1, b1 = rng.normal(0, 1.0, (width, 2)), np.zeros((width, 1))
    W2, b2 = rng.normal(0, 1.0, (1, width)), np.zeros((1, 1))
    reported = {}
    for epoch in range(epochs):
        for i in range(len(X)):
            x = X[i].reshape(-1, 1)
            Z1, H, P = forward(x, W1, b1, W2, b2, linear)
            d_W1, d_b1, d_W2, d_b2 = backward(x, y[i], Z1, H, P, W2, linear)
            W1, b1, W2, b2 = W1 - lr * d_W1, b1 - lr * d_b1, W2 - lr * d_W2, b2 - lr * d_b2
        if epoch + 1 in report:
            reported[epoch + 1] = two_layer_accuracy(W1, b1, W2, b2, linear)
    return two_layer_accuracy(W1, b1, W2, b2, linear), reported


def measure_two_layers():
    acc, _ = train(16, 0, linear=True)
    print(f"[multilayer] 16 hidden nodes, no activation, seed 0: accuracy {acc:.1%}")
    _, reported = train(16, 0, report=(1, 10, 50))
    print("[multilayer] width 16, seed 0, accuracy by epoch: "
          + ", ".join(f"{e} -> {a:.1%}" for e, a in reported.items()))
    print("[multilayer] width x seed, accuracy after 50 epochs:")
    for width in (2, 4, 16):
        print(f"  width {width:2d}  " + "  ".join(f"seed {seed}: {train(width, seed)[0]:.1%}" for seed in range(10)))


if __name__ == "__main__":
    measure_one_neuron()
    measure_two_layers()
