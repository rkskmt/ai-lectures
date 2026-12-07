# Measures what the neural-network decks claim about data/moons.csv beyond the
# output their own cells print (that output is saved by tools/freeze_cells.py).
#
#   nn-logistic.qmd   one neuron: one-data-at-a-time updates vs full batch
#   nn-multilayer.qmd the hidden figures: 16 hidden neurons without an activation
#                     function; widths 2 / 4 / 16 and the seeds picked for them
#   nn-backprop.qmd   the Tweak slide (width 4, another seed, zero initialisation)
#                     and the mini-batch run
#
# The functions repeat the decks' code line for line. The hidden figure cells of
# nn-multilayer keep one data point per row of every matrix (forward / backward /
# train below); the student code of nn-backprop puts one data point per column
# and one node per row of a weight matrix (forward_cols / backward_cols /
# train_cols). The two draw the random weights in a different order, so their
# numbers differ. Log the printed numbers in doc/measured-log.md before a slide
# states them.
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


# ------------------------------------------- two layers (multilayer, backprop) ----

def forward(X, W1, b1, W2, b2, linear=False):
    Z1 = X @ W1 + b1
    H = Z1 if linear else np.maximum(0, Z1)
    P = sigmoid(H @ W2 + b2)
    return Z1, H, P


def backward(X, Y, Z1, H, P, W2, linear=False):
    delta2 = P - Y
    d_W2 = H.T @ delta2 / len(X)
    d_b2 = np.sum(delta2, axis=0) / len(X)
    delta1 = (delta2 @ W2.T) * (1 if linear else (Z1 > 0))
    d_W1 = X.T @ delta1 / len(X)
    d_b1 = np.sum(delta1, axis=0) / len(X)
    return d_W1, d_b1, d_W2, d_b2


def train(width, seed, linear=False, zero=False, batch_size=None, epochs=4000, lr=0.5):
    rng = np.random.default_rng(seed)
    W1, b1 = rng.normal(0, 1.0, (2, width)), np.zeros(width)
    W2, b2 = rng.normal(0, 1.0, (width, 1)), np.zeros(1)
    if zero:
        W1, W2 = np.zeros((2, width)), np.zeros((width, 1))
    idx = np.arange(len(X))
    for epoch in range(epochs):
        if batch_size is None:
            batches = [idx]
        else:
            rng.shuffle(idx)
            batches = [idx[start:start + batch_size] for start in range(0, len(X), batch_size)]
        for batch in batches:
            Z1, H, P = forward(X[batch], W1, b1, W2, b2, linear)
            d_W1, d_b1, d_W2, d_b2 = backward(X[batch], Y[batch], Z1, H, P, W2, linear)
            W1, b1, W2, b2 = W1 - lr * d_W1, b1 - lr * d_b1, W2 - lr * d_W2, b2 - lr * d_b2
    P = forward(X, W1, b1, W2, b2, linear)[2]
    return float(np.mean(binary_cross_entropy(Y, P))), float(accuracy(Y, P)), W2


def forward_cols(X, W1, b1, W2, b2):
    Z1 = W1 @ X.T + b1
    H = np.maximum(0, Z1)
    P = sigmoid(W2 @ H + b2)
    return Z1, H, P


def backward_cols(X, Y, Z1, H, P, W2):
    delta2 = P - Y
    d_W2 = delta2 @ H.T / len(X)
    d_b2 = np.sum(delta2, axis=1, keepdims=True) / len(X)
    delta1 = (W2.T @ delta2) * (Z1 > 0)
    d_W1 = delta1 @ X / len(X)
    d_b1 = np.sum(delta1, axis=1, keepdims=True) / len(X)
    return d_W1, d_b1, d_W2, d_b2


def train_cols(width, seed, zero=False, batch_size=None, epochs=4000, lr=0.5):
    Yc = y.reshape(1, -1)
    rng = np.random.default_rng(seed)
    W1, b1 = rng.normal(0, 1.0, (width, 2)), np.zeros((width, 1))
    W2, b2 = rng.normal(0, 1.0, (1, width)), np.zeros((1, 1))
    if zero:
        W1, W2 = np.zeros((width, 2)), np.zeros((1, width))
    idx = np.arange(len(X))
    for epoch in range(epochs):
        if batch_size is None:
            batches = [idx]
        else:
            rng.shuffle(idx)
            batches = [idx[start:start + batch_size] for start in range(0, len(X), batch_size)]
        for batch in batches:
            Z1, H, P = forward_cols(X[batch], W1, b1, W2, b2)
            d_W1, d_b1, d_W2, d_b2 = backward_cols(X[batch], Yc[:, batch], Z1, H, P, W2)
            W1, b1, W2, b2 = W1 - lr * d_W1, b1 - lr * d_b1, W2 - lr * d_W2, b2 - lr * d_b2
    P = forward_cols(X, W1, b1, W2, b2)[2]
    return float(np.mean(binary_cross_entropy(Yc, P))), float(accuracy(Yc, P)), W2


def measure_two_layers():
    loss, acc, _ = train(16, 0, linear=True)
    print(f"[multilayer] 16 hidden neurons, no activation, seed 0: Loss {loss:.4f}, accuracy {acc:.1%}")

    print("[multilayer] width x seed, full batch, lr 0.5, 4000 epochs (Loss / accuracy):")
    for width in (2, 4, 8, 16):
        cells = []
        for seed in range(5):
            loss, acc, _ = train(width, seed)
            cells.append(f"seed {seed}: {loss:.4f} / {acc:.1%}")
        print(f"  width {width:2d}  " + "   ".join(cells))

    loss, acc, W2 = train_cols(16, 0)
    print(f"[backprop] width 16, seed 0: Loss {loss:.4f}, accuracy {acc:.1%}; W2 has "
          f"{int(np.sum(W2 > 0))} positive and {int(np.sum(W2 < 0))} negative weights, "
          f"|W2| max {np.abs(W2).max():.2f}, min {np.abs(W2).min():.2f}")
    for label, kwargs in [("Tweak: width 4, seed 0", {"width": 4, "seed": 0}),
                          ("Tweak: width 4, seed 4", {"width": 4, "seed": 4}),
                          ("Tweak: width 16, weights 0", {"width": 16, "seed": 0, "zero": True})]:
        loss, acc, _ = train_cols(**kwargs)
        print(f"[backprop] {label}: Loss {loss:.4f}, accuracy {acc:.1%}")
    print("[backprop] width 4, seeds 0-9 (Loss / accuracy):")
    print("  " + "   ".join(f"seed {seed}: {train_cols(4, seed)[0]:.4f} / {train_cols(4, seed)[1]:.1%}"
                            for seed in range(10)))
    loss, acc, _ = train_cols(16, 0, zero=True, epochs=1)
    print(f"[backprop] weights 0, after 1 epoch: Loss {loss:.4f} (ln 2 = {np.log(2):.4f})")
    loss, acc, _ = train_cols(16, 0, batch_size=20, epochs=100)
    print(f"[backprop] mini-batch 20, seed 0, 100 epochs (1000 updates): Loss {loss:.4f}, accuracy {acc:.1%}")
    loss, acc, _ = train_cols(16, 0, epochs=1000)
    print(f"[backprop] full batch, seed 0, 1000 epochs (1000 updates): Loss {loss:.4f}, accuracy {acc:.1%}")


if __name__ == "__main__":
    measure_one_neuron()
    measure_two_layers()
