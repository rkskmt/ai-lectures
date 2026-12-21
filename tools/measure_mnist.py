# Measures what mnist-project.qmd claims beyond its own printed output (that
# output and the explorer's weights come from tools/explorer_export.py).
#
# The network code is imported from tools/explorer_export.py, which repeats the
# deck's student code line for line (a list of layers, each W with b as its last
# column; weighted_sum, forward, backward, update, make_nn): 784-128-10, ReLU,
# softmax + cross entropy, mini-batches of 128 taken in data order, lr 0.5, 5
# epochs. It trains on the first 50,000 training images and reports the accuracy
# on the last 10,000 (the validation data) after every epoch; the test accuracy
# after the last epoch is printed for the log only, as the deck reads the test
# data once.
#
#   recipe   the deck's run (make_nn: default_rng(0), weights N(0, 2 / inputs), b 0)
#   init     before training: the output layer's weighted sums and the Loss with
#            make_nn's scale and with standard deviation 1; and 5 epochs from
#            make_nn's scale with the seeds 1 and 2
#
# The deck's 演習 (handed in) changes the training settings; its results are
# not measured or logged here, because the repository is public.
#
# Log the printed numbers in doc/measured-log.md before a slide states them.
#
# Usage (repo root): python tools/measure_mnist.py [recipe|init ...]
#                    (no argument: all arms)
# Needs data/mnist.npz (https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz).

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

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


from explorer_export import backward, cross_entropy, forward, one_hot, update  # noqa: E402


def make_nn_seeded(sizes, seed, std=None):
    """make_nn of the deck with another seed, or with one standard deviation for every layer."""
    rng = np.random.default_rng(seed)
    nn = []
    for k in range(len(sizes) - 1):
        n_in, n_out = sizes[k], sizes[k + 1]
        W = np.zeros((n_out, n_in + 1))
        W[:, :-1] = rng.normal(0, np.sqrt(2 / n_in) if std is None else std, (n_out, n_in))
        nn.append({"W": W})
    return nn


Y_train = one_hot(y_train)


def run(seed=0, label=""):
    X_train = x_train.reshape(-1, 784) / 255
    X_val = x_val.reshape(-1, 784) / 255
    X_test = x_test.reshape(-1, 784) / 255
    nn = make_nn_seeded([784, 128, 10], seed)
    z_max, rows = 0.0, []
    for epoch in range(5):
        loss_sum = 0.0
        for start in range(0, len(X_train), 128):
            Xb, Yb = X_train[start:start + 128], Y_train[start:start + 128]
            P = forward(nn, Xb.T)
            z_max = max(z_max, float(np.max(np.abs(nn[-1]["Z"]))))
            loss_sum += np.sum(cross_entropy(Yb, nn[-1]["Z"]))
            backward(nn, P, Yb)
            update(nn, 0.5)
        P = forward(nn, X_val.T)
        rows.append((loss_sum / len(X_train), np.mean(np.argmax(P, axis=0) == y_val)))
    train_acc = np.mean(np.argmax(forward(nn, X_train.T), axis=0) == y_train)
    test_acc = np.mean(np.argmax(forward(nn, X_test.T), axis=0) == y_test)
    print(f"[{label or 'run'}] seed={seed}\n"
          f"    train Loss {' '.join(f'{r[0]:.4f}' for r in rows)}\n"
          f"    val acc    {' '.join(f'{r[1]:.2%}' for r in rows)}"
          f"   final train acc {train_acc:.2%}   final test acc {test_acc:.2%}   max|Z| of the output {z_max:.1f}", flush=True)


def before_training(std):
    """Weighted sums and Loss of the untrained network on the first 128 training images."""
    X = x_train.reshape(-1, 784)[:128] / 255
    nn = make_nn_seeded([784, 128, 10], 0, std)
    P = forward(nn, X.T)
    print(f"[init] {'make_nn' if std is None else f'std {std}'}: max|Z| hidden {np.max(np.abs(nn[0]['Z'])):.1f}, "
          f"output {np.max(np.abs(nn[1]['Z'])):.1f}, largest probability of the first image {np.max(P[:, 0]):.4f}, "
          f"Loss {np.mean(cross_entropy(Y_train[:128], nn[1]['Z'])):.4f} (ln 10 = {np.log(10):.4f})")


def arm_recipe():
    run(label="recipe")


def arm_init():
    for std in (None, 1.0):
        before_training(std)
    for seed in (1, 2):
        run(seed=seed, label="init")


if __name__ == "__main__":
    arms = sys.argv[1:] or ["recipe", "init"]
    for arm in arms:
        {"recipe": arm_recipe, "init": arm_init}[arm]()
