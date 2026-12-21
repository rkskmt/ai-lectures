# Measures what the neural-network decks claim about data/moons.csv beyond the
# output their own cells print (that output is saved by tools/freeze_cells.py).
#
#   nn-logistic.qmd   one neuron, one data point per update, w and b in one vector
#                     (b last, the input gets a 1 appended): the mean Loss over all
#                     data after each update of the first epoch, and the Loss and
#                     accuracy after 10 epochs
#   nn-multilayer.qmd the two-layer network 2-4-1 written as the deck's list of
#                     layers (each W with b as its last column, H 1-D with the 1
#                     appended by np.append), one data point per update in data
#                     order, lr 0.1, 50 epochs, from the deck's fixed initial values
#                     (two nearly vertical and two nearly horizontal lines, output
#                     weights 0); the Tweak slide's variant (every hidden b set to
#                     0); and, for the choice of fixed initial values, the same
#                     network from other starts. The hidden figure cells keep
#                     their own two-layer code (weights N(0, 1), b 0, seeds
#                     picked), measured by the "hidden figure" functions below.
#   nn-deep.qmd       the three-layer network 2-4-4-1 from the deck's fixed
#                     initial values: its backward against a numerical derivative,
#                     the training slide, and the mini-batch slide (batches of 20
#                     taken in data order, lr 0.1, 50 epochs) with the stacked
#                     gradient against the mean of the one-data-point gradients
#
# Log the printed numbers in doc/measured-log.md before a slide states them.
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


def relu(Z):
    return np.maximum(0, Z)


def bce(label, p):
    p = np.clip(p, 1e-10, 1 - 1e-10)
    return -(label * np.log(p) + (1 - label) * np.log(1 - p))


# ------------------------------------------------- one neuron (nn-logistic) ----

def one_neuron_mean_loss(w):
    return np.mean([bce(y[i], sigmoid(w @ np.array([X[i, 0], X[i, 1], 1.0]))) for i in range(len(X))])


def measure_one_neuron():
    w, lr = np.zeros(3), 0.5
    losses = []
    for i in range(len(X)):
        x = np.array([X[i, 0], X[i, 1], 1.0])
        w = w - lr * (sigmoid(w @ x) - y[i]) * x
        losses.append(one_neuron_mean_loss(w))
    rises = int(np.sum(np.diff(losses) > 0))
    print(f"[one neuron] mean Loss over all data after each update of epoch 1: first {losses[0]:.4f}, "
          f"last {losses[-1]:.4f}, highest {max(losses):.4f} (after update {int(np.argmax(losses)) + 1}); "
          f"it rose in {rises} of {len(losses) - 1} steps")
    w = np.zeros(3)
    for epoch in range(10):
        for i in range(len(X)):
            x = np.array([X[i, 0], X[i, 1], 1.0])
            w = w - lr * (sigmoid(w @ x) - y[i]) * x
    acc = np.mean([(sigmoid(w @ np.array([X[i, 0], X[i, 1], 1.0])) >= 0.5) == y[i] for i in range(len(X))])
    print(f"[one neuron] after 10 epochs: mean Loss {one_neuron_mean_loss(w):.4f}, accuracy {acc:.1%}")


# ------------------------------------------- the decks' network as a list of layers ----

def weighted_sum(layer, H):
    layer["H"] = np.append(H, 1.0)
    layer["Z"] = layer["W"] @ layer["H"]
    return layer["Z"]


def forward(nn, H):
    for layer in nn[:-1]:
        H = relu(weighted_sum(layer, H))
    return sigmoid(weighted_sum(nn[-1], H))


def backward(nn, P, label):
    nn[-1]["delta"] = P - label
    for i in range(1, len(nn)):
        nn[-i - 1]["delta"] = (nn[-i]["W"][:, :-1].T @ nn[-i]["delta"]) * (nn[-i - 1]["Z"] > 0)


def gradients(nn):
    return [layer["delta"].reshape(-1, 1) @ layer["H"].reshape(1, -1) for layer in nn]


def update(nn, lr):
    for layer, grad in zip(nn, gradients(nn)):
        layer["W"] = layer["W"] - lr * grad


def accuracy(nn):
    return np.mean([(forward(nn, X[i])[0] >= 0.5) == y[i] for i in range(len(X))])


def train(nn, epochs=50, lr=0.1, report=(1, 10, 50)):
    out = {}
    for epoch in range(epochs):
        loss = 0.0
        for i in range(len(X)):
            P = forward(nn, X[i])
            loss += bce(y[i], P[0])
            backward(nn, P, y[i])
            update(nn, lr)
        if epoch + 1 in report:
            out[epoch + 1] = loss / len(X)
    return out


SPREAD = [[1.0, 0.1, 0.5], [1.0, 0.1, -0.5], [0.1, 1.0, 0.5], [0.1, 1.0, -0.5]]   # the decks' first layer


def show(tag, nn, reported):
    print(f"[{tag}] Loss by epoch " + ", ".join(f"{e} -> {v:.4f}" for e, v in reported.items())
          + f"; accuracy after training {accuracy(nn):.1%}")


def measure_two_layers():
    nn = [{"W": np.array(SPREAD)}, {"W": np.zeros((1, 5))}]
    show("multilayer 2-4-1, the deck's start", nn, train(nn))
    tweak = np.array(SPREAD)
    tweak[:, -1] = 0.0
    nn = [{"W": tweak}, {"W": np.zeros((1, 5))}]
    show("multilayer 2-4-1, Tweak: every hidden b 0", nn, train(nn))
    origin = np.array([[1.0, 0.1, 0.0], [0.1, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0]])
    nn = [{"W": origin.copy()}, {"W": np.zeros((1, 5))}]
    show("multilayer 2-4-1, four lines through the origin (two diagonal), output 0", nn, train(nn))
    nn = [{"W": origin.copy()}, {"W": np.array([[1.0, -1.0, 1.0, -1.0, 0.0]])}]
    show("multilayer 2-4-1, the same lines, output weights +1 -1 +1 -1", nn, train(nn))
    print("[multilayer] random starts (every weight and b N(0, 1), default_rng(seed)), accuracy after 50 epochs:")
    for width in (2, 4, 16):
        accs = []
        for seed in range(10):
            rng = np.random.default_rng(seed)
            nn = [{"W": np.hstack([rng.normal(0, 1, (width, 2)), rng.normal(0, 1, (width, 1))])},
                  {"W": np.hstack([rng.normal(0, 1, (1, width)), rng.normal(0, 1, (1, 1))])}]
            train(nn, report=())
            accs.append(accuracy(nn))
        print(f"  width {width:2d}  " + "  ".join(f"{a:.1%}" for a in accs))


# --------------------------- the hidden figure cells of nn-multilayer (own code) ----

def hidden_figure_train(width, seed, linear=False, epochs=50, lr=0.1):
    rng = np.random.default_rng(seed)
    W1, b1 = rng.normal(0, 1.0, (width, 2)), np.zeros((width, 1))
    W2, b2 = rng.normal(0, 1.0, (1, width)), np.zeros((1, 1))
    for epoch in range(epochs):
        for i in range(len(X)):
            x = X[i].reshape(-1, 1)
            Z1 = W1 @ x + b1
            H = Z1 if linear else relu(Z1)
            P = sigmoid(W2 @ H + b2)
            delta2 = P - y[i]
            delta1 = (W2.T @ delta2) * (1 if linear else (Z1 > 0))
            W2, b2 = W2 - lr * delta2 @ H.T, b2 - lr * delta2
            W1, b1 = W1 - lr * delta1 @ x.T, b1 - lr * delta1
    Z1 = W1 @ X.T + b1
    P = sigmoid(W2 @ (Z1 if linear else relu(Z1)) + b2)
    return np.mean((P[0] >= 0.5) == y)


def measure_hidden_figures():
    print(f"[hidden figure] 16 nodes without an activation function, seed 0: "
          f"{hidden_figure_train(16, 0, linear=True):.1%}")
    print("[hidden figure] width x seed (the cells' own code), accuracy after 50 epochs:")
    for width in (2, 4, 16):
        print(f"  width {width:2d}  " + "  ".join(f"{hidden_figure_train(width, s):.1%}" for s in range(10)))


# ------------------------------------------------- three layers (nn-deep) ----

def deep_start():
    return [{"W": np.array(SPREAD)},
            {"W": np.hstack([np.eye(4), np.zeros((4, 1))])},
            {"W": np.zeros((1, 5))}]


def measure_three_layers():
    # backward against a numerical derivative of every entry of every W, on one data point.
    # Random weights (N(0, 1), default_rng(0)), not the deck's start: there the second layer
    # passes the first one's outputs on, so a node whose input is 0 has z exactly 0, on the kink
    # of ReLU, where a numerical derivative and backward (slope 0 there) need not agree.
    rng = np.random.default_rng(0)
    nn = [{"W": rng.normal(0, 1.0, (4, 3))}, {"W": rng.normal(0, 1.0, (4, 5))}, {"W": rng.normal(0, 1.0, (1, 5))}]
    x, label = X[0], y[0]
    P = forward(nn, x)
    backward(nn, P, label)
    grads = gradients(nn)
    base = bce(label, forward(nn, x)[0])
    eps, worst = 1e-6, 0.0
    for k, grad in enumerate(grads):
        for index in np.ndindex(grad.shape):
            nn[k]["W"][index] += eps
            numerical = (bce(label, forward(nn, x)[0]) - base) / eps
            nn[k]["W"][index] -= eps
            worst = max(worst, abs(numerical - grad[index]))
    print(f"[deep] 2-4-4-1, random weights, data 0: largest |numerical derivative - backward| over all W = {worst:.2e}")

    nn = deep_start()
    show("deep 2-4-4-1, the deck's start", nn, train(nn))


def measure_minibatch():
    # stacked gradient (delta @ H.T / N, the 1 appended as a row) against the mean of the
    # one-data-point gradients, on all 200 points, from the deck's start with output weights 1
    def stacked_forward(nn, H):
        for k, layer in enumerate(nn):
            layer["H"] = np.vstack([H, np.ones((1, H.shape[1]))])
            layer["Z"] = layer["W"] @ layer["H"]
            H = relu(layer["Z"]) if k < len(nn) - 1 else sigmoid(layer["Z"])
        return H

    nn = deep_start()
    nn[2]["W"] = np.array([[1.0, 1.0, 1.0, 1.0, 0.0]])
    P = stacked_forward(nn, X.T)
    backward(nn, P, y)
    stacked = [layer["delta"] @ layer["H"].T / len(X) for layer in nn]
    mean = [np.zeros_like(layer["W"]) for layer in nn]
    for i in range(len(X)):
        P = forward(nn, X[i])
        backward(nn, P, y[i])
        for total, grad in zip(mean, gradients(nn)):
            total += grad / len(X)
    worst = max(np.max(np.abs(a - b)) for a, b in zip(stacked, mean))
    print(f"[deep stacked] all 200 points: largest |stacked - mean of one-point gradients| = {worst:.2e}")

    nn = deep_start()
    out = {}
    for epoch in range(50):
        loss = 0.0
        for start in range(0, len(X), 20):
            Xb, yb = X[start:start + 20], y[start:start + 20]
            P = stacked_forward(nn, Xb.T)
            loss += np.sum(bce(yb, P[0]))
            backward(nn, P, yb)
            for layer in nn:
                layer["W"] = layer["W"] - 0.1 * layer["delta"] @ layer["H"].T / len(Xb)
        if epoch + 1 in (1, 10, 50):
            out[epoch + 1] = loss / len(X)
    P = stacked_forward(nn, X.T)
    print("[deep mini-batch] batches of 20 in data order, lr 0.1: Loss by epoch "
          + ", ".join(f"{e} -> {v:.4f}" for e, v in out.items())
          + f"; accuracy after training {np.mean((P[0] >= 0.5) == y):.1%}")


if __name__ == "__main__":
    measure_one_neuron()
    measure_two_layers()
    measure_hidden_figures()
    measure_three_layers()
    measure_minibatch()
