# Measures what mnist-project.qmd claims beyond its own printed output (that
# output and the explorer's weights come from tools/explorer_export.py).
#
# The functions repeat the deck's student code line for line (column layout:
# W1 is hidden x 784, biases are columns, P has one column per image): 784-128-10,
# ReLU, softmax + cross entropy, mini-batch gradient descent with
# np.random.default_rng(seed), weights N(0, scale), biases 0. It trains on the
# first 50,000 training images and reports the accuracy on the last 10,000
# (the validation data) after every epoch; the test accuracy after the last
# epoch is printed for the log only, as the deck reads the test data once.
#
#   recipe   the deck's run (scale 0.01, lr 0.5, batch 128, 5 epochs, seed 0)
#   init     weighted sums and Loss before training for scale 1.0 and 0.01,
#            and 5 epochs with scale 1.0 / 0.1 / 0.01 for seeds 0-2
#   tweak    the Tweak slide: full batch, lr 2.0, widths, 20 epochs, no / 255
#
# Log the printed numbers in doc/measured-log.md before a slide states them.
#
# Usage (repo root): python tools/measure_mnist.py [recipe|init|tweak ...]
#                    (no argument: all arms)
# Needs data/mnist.npz (https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz).

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MNIST = ROOT / "data" / "mnist.npz"
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"

if not MNIST.exists():
    raise FileNotFoundError(f"{MNIST} is missing: download {MNIST_URL} and put it in data/")

data = np.load(MNIST)
x_train, y_train = data["x_train"], data["y_train"]
x_test, y_test = data["x_test"], data["y_test"]
x_val, y_val = x_train[50000:], y_train[50000:]
x_train, y_train = x_train[:50000], y_train[:50000]


def relu(Z):
    return np.maximum(0, Z)


def softmax(Z):
    E = np.exp(Z)
    return E / np.sum(E, axis=0, keepdims=True)


def one_hot(y):
    Y = np.zeros((10, len(y)))
    for i in range(len(y)):
        Y[y[i], i] = 1
    return Y


def cross_entropy(Y, P):
    eps = 1e-10
    P = np.clip(P, eps, 1.0)
    return -np.sum(Y * np.log(P), axis=0)


def forward(X, W1, b1, W2, b2):
    Z1 = W1 @ X.T + b1
    H = relu(Z1)
    Z2 = W2 @ H + b2
    P = softmax(Z2)
    return Z1, H, P


def backward(X, Y, Z1, H, P, W2):
    delta2 = P - Y
    d_W2 = delta2 @ H.T / len(X)
    d_b2 = np.sum(delta2, axis=1, keepdims=True) / len(X)
    delta1 = (W2.T @ delta2) * (Z1 > 0)
    d_W1 = delta1 @ X / len(X)
    d_b1 = np.sum(delta1, axis=1, keepdims=True) / len(X)
    return d_W1, d_b1, d_W2, d_b2


def update(W1, b1, W2, b2, d_W1, d_b1, d_W2, d_b2, lr):
    W1 = W1 - lr * d_W1
    b1 = b1 - lr * d_b1
    W2 = W2 - lr * d_W2
    b2 = b2 - lr * d_b2
    return W1, b1, W2, b2


Y_train = one_hot(y_train)


def run(scale=0.01, lr=0.5, seed=0, width=128, batch_size=128, epochs=5, divide=255, label=""):
    X_train = x_train.reshape(-1, 784) / divide
    X_val = x_val.reshape(-1, 784) / divide
    X_test = x_test.reshape(-1, 784) / divide
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, scale, (width, 784))
    b1 = np.zeros((width, 1))
    W2 = rng.normal(0, scale, (10, width))
    b2 = np.zeros((10, 1))
    idx = np.arange(len(X_train))
    z2_max, rows = 0.0, []
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for epoch in range(epochs):
            rng.shuffle(idx)
            loss_sum = 0.0
            for start in range(0, len(X_train), batch_size):
                batch = idx[start:start + batch_size]
                Xb, Yb = X_train[batch], Y_train[:, batch]
                Z1, H, P = forward(Xb, W1, b1, W2, b2)
                z2_max = max(z2_max, float(np.max(np.abs(W2 @ H + b2))))
                loss_sum += np.sum(cross_entropy(Yb, P))
                d_W1, d_b1, d_W2, d_b2 = backward(Xb, Yb, Z1, H, P, W2)
                W1, b1, W2, b2 = update(W1, b1, W2, b2, d_W1, d_b1, d_W2, d_b2, lr)
            Z1, H, P = forward(X_val, W1, b1, W2, b2)
            rows.append((loss_sum / len(X_train), np.mean(np.argmax(P, axis=0) == y_val)))
        Z1, H, P = forward(X_train, W1, b1, W2, b2)
        train_acc = np.mean(np.argmax(P, axis=0) == y_train)
        Z1, H, P = forward(X_test, W1, b1, W2, b2)
        test_acc = np.mean(np.argmax(P, axis=0) == y_test)
    shown = rows if epochs <= 5 else [rows[i] for i in (0, 4, 9, 14, 19)]
    print(f"[{label or 'run'}] scale={scale} lr={lr} seed={seed} width={width} batch={batch_size} "
          f"epochs={epochs} divide={divide}\n"
          f"    train Loss {' '.join(f'{r[0]:.4f}' for r in shown)}\n"
          f"    val acc    {' '.join(f'{r[1]:.2%}' for r in shown)}"
          f"   final train acc {train_acc:.2%}   final test acc {test_acc:.2%}   max|Z2| {z2_max:.1f}", flush=True)


def before_training(scale):
    """Weighted sums and Loss of the untrained network on the first 128 training images."""
    X = x_train.reshape(-1, 784)[:128] / 255
    rng = np.random.default_rng(0)
    W1, b1 = rng.normal(0, scale, (128, 784)), np.zeros((128, 1))
    W2, b2 = rng.normal(0, scale, (10, 128)), np.zeros((10, 1))
    Z1, H, P = forward(X, W1, b1, W2, b2)
    Z2 = W2 @ H + b2
    print(f"[init] scale={scale}: max|Z1| {np.max(np.abs(Z1)):.1f}, max|Z2| {np.max(np.abs(Z2)):.1f}, "
          f"largest probability of the first image {np.max(P[:, 0]):.4f}, "
          f"Loss {np.mean(cross_entropy(Y_train[:, :128], P)):.4f} (ln 10 = {np.log(10):.4f})")


def arm_recipe():
    run(label="recipe")


def arm_init():
    for scale in (1.0, 0.01):
        before_training(scale)
    for scale in (1.0, 0.1, 0.01):
        for seed in range(3):
            run(scale=scale, seed=seed, label="init")


def arm_tweak():
    run(batch_size=50000, label="tweak full batch")
    run(lr=2.0, label="tweak lr 2.0")
    for width in (8, 32, 512):
        run(width=width, label="tweak width")
    run(epochs=20, label="tweak 20 epochs (epochs 1, 5, 10, 15, 20)")
    run(divide=1, label="tweak no / 255")


if __name__ == "__main__":
    arms = sys.argv[1:] or ["recipe", "init", "tweak"]
    for arm in arms:
        {"recipe": arm_recipe, "init": arm_init, "tweak": arm_tweak}[arm]()
