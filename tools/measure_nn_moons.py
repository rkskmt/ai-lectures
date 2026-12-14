# Measures what the neural-network decks claim about data/moons.csv beyond the
# output their own cells print (that output is saved by tools/freeze_cells.py).
#
#   nn-logistic.qmd   one neuron, one data point per update: the accuracy recorded
#                     during one epoch, and the accuracy after 1, 5 and 10 epochs
#   nn-multilayer.qmd the two-layer network, trained as the deck does: one data
#                     point per update, in data order, lr 0.1, 50 epochs. The
#                     hidden figures (16 hidden nodes without an activation
#                     function; widths 2 / 4 / 16 and the seeds picked for them),
#                     the training slide and the Tweak slide (width 4, another seed)
#   nn-deep.qmd       the three-layer network (two hidden layers of the same width),
#                     trained the same way: its backward against a numerical
#                     derivative, the training slide, and width x seed. Its last
#                     section stacks the data in rows: the stacked backward against
#                     the mean of the one-data-point gradients, and mini-batch
#                     training for batch size x learning rate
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


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ------------------------------------------------- one neuron (nn-logistic) ----

def one_neuron_accuracy(w, b):
    correct = 0
    for i in range(len(X)):
        correct += int((sigmoid(w @ X[i] + b) >= 0.5) == y[i])
    return correct / len(X)


def measure_one_neuron():
    # As in the deck, the accuracy over all data is recorded before each update.
    w, b, lr = np.array([0.0, 0.0]), 0.0, 0.5
    accs = []
    for i in range(len(X)):
        accs.append(one_neuron_accuracy(w, b))
        delta = sigmoid(w @ X[i] + b) - y[i]
        w, b = w - lr * delta * X[i], b - lr * delta
    drops = int(np.sum(np.diff(accs) < 0))
    print(f"[one neuron] one data at a time, lr 0.5, 1 epoch: accuracy before the first update "
          f"{accs[0]:.1%}, after the 200 updates {one_neuron_accuracy(w, b):.1%}; recorded accuracy "
          f"fell in {drops} of {len(accs) - 1} steps")

    w, b = np.array([0.0, 0.0]), 0.0
    for epoch in range(10):
        for i in range(len(X)):
            delta = sigmoid(w @ X[i] + b) - y[i]
            w, b = w - lr * delta * X[i], b - lr * delta
        if epoch + 1 in (1, 5, 10):
            print(f"[one neuron] epoch {epoch + 1}: accuracy {one_neuron_accuracy(w, b):.1%}")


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


# ------------------------------------------------- three layers (nn-deep) ----

def forward3(X, W1, b1, W2, b2, W3, b3):
    Z1 = W1 @ X + b1
    H1 = np.maximum(0, Z1)
    Z2 = W2 @ H1 + b2
    H2 = np.maximum(0, Z2)
    P = sigmoid(W3 @ H2 + b3)
    return Z1, H1, Z2, H2, P


def backward3(X, y, Z1, H1, Z2, H2, P, W2, W3):
    delta3 = P - y
    d_W3 = delta3 @ H2.T
    d_b3 = delta3
    delta2 = (W3.T @ delta3) * (Z2 > 0)
    d_W2 = delta2 @ H1.T
    d_b2 = delta2
    delta1 = (W2.T @ delta2) * (Z1 > 0)
    d_W1 = delta1 @ X.T
    d_b1 = delta1
    return d_W1, d_b1, d_W2, d_b2, d_W3, d_b3


def three_layer_accuracy(params):
    correct = 0
    for i in range(len(X)):
        P = forward3(X[i].reshape(-1, 1), *params)[4]
        correct += int((P[0, 0] >= 0.5) == y[i])
    return correct / len(X)


def init3(width, seed):
    # The order of the draws is the order of the deck's code: W1, W2, W3.
    rng = np.random.default_rng(seed)
    W1, b1 = rng.normal(0, 1.0, (width, 2)), np.zeros((width, 1))
    W2, b2 = rng.normal(0, 1.0, (width, width)), np.zeros((width, 1))
    W3, b3 = rng.normal(0, 1.0, (1, width)), np.zeros((1, 1))
    return [W1, b1, W2, b2, W3, b3]


def train3(width, seed, epochs=50, lr=0.1, report=()):
    params = init3(width, seed)
    reported = {}
    for epoch in range(epochs):
        for i in range(len(X)):
            x = X[i].reshape(-1, 1)
            Z1, H1, Z2, H2, P = forward3(x, *params)
            grads = backward3(x, y[i], Z1, H1, Z2, H2, P, params[2], params[4])
            # grads come in the order W1, b1, W2, b2, W3, b3, like params
            params = [param - lr * grad for param, grad in zip(params, grads)]
        if epoch + 1 in report:
            reported[epoch + 1] = three_layer_accuracy(params)
    return three_layer_accuracy(params), reported


def loss3(x, label, params):
    p = forward3(x, *params)[4][0, 0]
    return -(label * np.log(p) + (1 - label) * np.log(1 - p))


def measure_three_layers():
    # backward3 against a numerical derivative of every parameter, on one data point
    params = init3(4, 0)
    x, label = X[0].reshape(-1, 1), y[0]
    Z1, H1, Z2, H2, P = forward3(x, *params)
    grads = backward3(x, label, Z1, H1, Z2, H2, P, params[2], params[4])
    eps, worst = 1e-6, 0.0
    for k, grad in enumerate(grads):
        for index in np.ndindex(grad.shape):
            moved = [param.copy() for param in params]
            moved[k][index] += eps
            numerical = (loss3(x, label, moved) - loss3(x, label, params)) / eps
            worst = max(worst, abs(numerical - grad[index]))
    print(f"[deep] 2-4-4-1, seed 0, data 0: largest |numerical derivative - backward| over all "
          f"parameters = {worst:.2e}")

    _, reported = train3(8, 0, report=(1, 10, 50))
    print("[deep] 2-8-8-1, seed 0, accuracy by epoch: "
          + ", ".join(f"{e} -> {a:.1%}" for e, a in reported.items()))
    print("[deep] width of both hidden layers x seed, accuracy after 50 epochs:")
    for width in (4, 8, 16):
        print(f"  width {width:2d}  " + "  ".join(f"seed {seed}: {train3(width, seed)[0]:.1%}" for seed in range(10)))


# ------------------------- three layers, data stacked in rows (nn-deep) ----

def forward3_rows(X, W1, b1, W2, b2, W3, b3):
    # X holds one data point per row; every Z, H and P holds one per column
    Z1 = W1 @ X.T + b1
    H1 = np.maximum(0, Z1)
    Z2 = W2 @ H1 + b2
    H2 = np.maximum(0, Z2)
    P = sigmoid(W3 @ H2 + b3)
    return Z1, H1, Z2, H2, P


def backward3_rows(X, y, Z1, H1, Z2, H2, P, W2, W3):
    # The gradient of the mean Loss over the rows of X
    delta3 = P - y
    d_W3 = delta3 @ H2.T / len(X)
    d_b3 = np.sum(delta3, axis=1, keepdims=True) / len(X)
    delta2 = (W3.T @ delta3) * (Z2 > 0)
    d_W2 = delta2 @ H1.T / len(X)
    d_b2 = np.sum(delta2, axis=1, keepdims=True) / len(X)
    delta1 = (W2.T @ delta2) * (Z1 > 0)
    d_W1 = delta1 @ X / len(X)
    d_b1 = np.sum(delta1, axis=1, keepdims=True) / len(X)
    return d_W1, d_b1, d_W2, d_b2, d_W3, d_b3


def train3_minibatch(batch_size, lr, epochs, report=()):
    # As in the deck: default_rng(0) draws W1, W2, W3 (width 8), then the same
    # generator shuffles the data numbers at the start of every epoch.
    rng = np.random.default_rng(0)
    W1, b1 = rng.normal(0, 1.0, (8, 2)), np.zeros((8, 1))
    W2, b2 = rng.normal(0, 1.0, (8, 8)), np.zeros((8, 1))
    W3, b3 = rng.normal(0, 1.0, (1, 8)), np.zeros((1, 1))
    params = [W1, b1, W2, b2, W3, b3]
    idx = np.arange(len(X))
    reported = {}
    for epoch in range(epochs):
        rng.shuffle(idx)
        for start in range(0, len(X), batch_size):
            batch = idx[start:start + batch_size]
            Xb, yb = X[batch], y[batch]
            Z1, H1, Z2, H2, P = forward3_rows(Xb, *params)
            grads = backward3_rows(Xb, yb, Z1, H1, Z2, H2, P, params[2], params[4])
            params = [param - lr * grad for param, grad in zip(params, grads)]
        if epoch + 1 in report:
            P = forward3_rows(X, *params)[4]
            reported[epoch + 1] = np.mean((P[0] >= 0.5) == y)
    return reported


def measure_three_layers_stacked():
    # The stacked backward against the mean of the one-data-point backward
    params = init3(8, 0)
    Z1, H1, Z2, H2, P = forward3_rows(X, *params)
    stacked = backward3_rows(X, y, Z1, H1, Z2, H2, P, params[2], params[4])
    mean = [np.zeros_like(param) for param in params]
    for i in range(len(X)):
        x = X[i].reshape(-1, 1)
        Z1, H1, Z2, H2, P = forward3(x, *params)
        for total, grad in zip(mean, backward3(x, y[i], Z1, H1, Z2, H2, P, params[2], params[4])):
            total += grad / len(X)
    worst = max(np.max(np.abs(a - b)) for a, b in zip(stacked, mean))
    print(f"[deep stacked] 2-8-8-1, seed 0, all 200 points: largest |stacked - mean of one-point "
          f"gradients| = {worst:.2e}")

    epochs = (1, 10, 50, 200)
    print("[deep stacked] 2-8-8-1, default_rng(0), shuffled every epoch; accuracy over all data "
          "after epochs " + ", ".join(map(str, epochs)) + ":")
    for batch_size in (1, 20, 200):
        for lr in (0.1, 0.5, 1.0, 2.0):
            reported = train3_minibatch(batch_size, lr, max(epochs), report=epochs)
            print(f"  batch {batch_size:3d}  lr {lr:3.1f}  "
                  + "  ".join(f"{e}: {a:6.1%}" for e, a in reported.items()))


if __name__ == "__main__":
    measure_one_neuron()
    measure_two_layers()
    measure_three_layers()
    measure_three_layers_stacked()
