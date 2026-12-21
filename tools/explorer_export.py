# Trains the two course networks exactly as the decks do, in plain NumPy, and
# writes, in one run,
#
#   explorer/data_ai.js        weights, training snapshots and sample images for
#                              the interactive NN explorer (explorer/index.html)
#   frozen/mnist-project.npz   everything mnist-project.qmd displays from MNIST
#                              or from the trained network
#   data/model.json            the trained parameters, as the student code at the
#                              start of digit-app.qmd saves them after training as
#                              mnist-project.qmd does (read by digit-app.qmd and
#                              digit-arena.qmd; the same model is the sample of
#                              the explorer, the app and the judging page)
#
#   moons : nn-multilayer.qmd  2-16-1, data/moons.csv, one data point per
#                              update in data order, lr 0.1, 50 epochs
#                              (10,000 updates), default_rng(0), weights N(0, 1)
#   mnist : mnist-project.qmd  784-128-10, data/mnist.npz, softmax + cross
#                              entropy, batch 128 taken in data order, lr 0.5,
#                              5 epochs, make_nn (default_rng(0), weights
#                              N(0, 2 / inputs), b 0); trained on the first
#                              50,000 training images, the last 10,000 are
#                              the validation data, the test data is read once
#                              after training
#
# The moons network is the explorer's own sample of a wide hidden layer and keeps
# the two-layer code it was written with. The MNIST functions repeat the decks'
# student code line for line: the network is a list of layers, each a dict whose
# "W" has one row per node and the bias b as its last column; X and the one-hot
# labels Y are data tables (one row per data point) and a layer's H, Z and delta
# hold one column per data point. model.json is that list with the W as lists.
# The deck's data
# and training cells are `eval: false` and its hidden cells read the npz, so
# rendering neither needs data/mnist.npz nor trains. It also prints the measured
# facts that go into doc/measured-log.md (never write a number on a slide that
# was not printed by this script, by tools/measure_mnist.py or by a deck).
#
# Repeatability: NumPy with a fixed Generator gives the same random numbers
# everywhere, and on one machine with one installation two runs of this script
# write identical files. Across machines the matrix products can differ in
# their last bits (BLAS library, CPU instruction set, thread count), and 2,345
# updates amplify that, so accuracies and the listed mistakes may differ a
# little. That is why the deck's display and the explorer's weights are always
# written together, by one run: regenerate both, never one.
#
# Usage (repo root): python tools/explorer_export.py
# Needs data/mnist.npz (see MNIST_URL); data/moons.csv is committed.

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "explorer" / "data_ai.js"
FROZEN = ROOT / "frozen" / "mnist-project.npz"
MODEL = ROOT / "data" / "model.json"
MOONS = ROOT / "data" / "moons.csv"
MNIST = ROOT / "data" / "mnist.npz"
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"

ND = 4  # decimals kept in the export (accuracy of the rounded net is verified below)


def rf(x, nd=ND):
    return round(float(x), nd)


def rl(a, nd=ND):
    return [round(float(v), nd) for v in np.asarray(a).ravel()]


# ------------------------------------------------- shared student functions ----

def sigmoid(Z):
    return 1 / (1 + np.exp(-Z))


def relu(Z):
    return np.maximum(0, Z)


def binary_cross_entropy(y, p):
    eps = 1e-10
    p = np.clip(p, eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def update_moons(W1, b1, W2, b2, d_W1, d_b1, d_W2, d_b2, lr):
    W1 = W1 - lr * d_W1
    b1 = b1 - lr * d_b1
    W2 = W2 - lr * d_W2
    b2 = b2 - lr * d_b2
    return W1, b1, W2, b2


# ---------------------------------------------------------------- moons ----
# Mirrors nn-multilayer.qmd: forward and backward take one data point as a column
# X (x1, x2), and the training loop updates after every data point.

def forward_moons(X, W1, b1, W2, b2):
    Z1 = W1 @ X + b1
    H = relu(Z1)
    Z2 = W2 @ H + b2
    P = sigmoid(Z2)
    return Z1, H, P


def backward_moons(X, y, Z1, H, P, W2):
    delta2 = P - y
    d_W2 = delta2 @ H.T
    d_b2 = delta2
    delta1 = (W2.T @ delta2) * (Z1 > 0)
    d_W1 = delta1 @ X.T
    d_b1 = delta1
    return d_W1, d_b1, d_W2, d_b2


def export_moons():
    data = np.loadtxt(MOONS, delimiter=",", skiprows=1)
    X = data[:, :2]
    y = data[:, 2]

    hidden = 16
    rng = np.random.default_rng(0)
    W1 = rng.normal(0, 1.0, (hidden, 2))
    b1 = np.zeros((hidden, 1))
    W2 = rng.normal(0, 1.0, (1, hidden))
    b2 = np.zeros((1, 1))
    lr = 0.1
    epochs = 50

    snap_at = [0, 1, 10, 50, 100, 500, 1000, 2000, 5000, 10000]
    snapshots = []
    curve = {"it": [], "loss": [], "acc": []}

    def loss_acc():
        # all points at once, one per column (the explorer's readout, not the deck's code)
        P = forward_moons(X.T, W1, b1, W2, b2)[2][0]
        return float(np.mean(binary_cross_entropy(y, P))), float(np.mean((P >= 0.5) == y))

    def snap(i):
        loss, acc = loss_acc()
        # W1 is stored flat, row-major (hidden rows x 2), as explorer/index.html reads it
        snapshots.append({
            "it": i, "loss": rf(loss), "acc": rf(acc),
            "W1": rl(W1), "b1": rl(b1), "W2": rl(W2), "b2": rf(b2[0, 0]),
        })

    snap(0)
    i = 0
    for epoch in range(epochs):
        for k in range(len(X)):
            x = X[k].reshape(-1, 1)
            Z1, H, P = forward_moons(x, W1, b1, W2, b2)
            d_W1, d_b1, d_W2, d_b2 = backward_moons(x, y[k], Z1, H, P, W2)
            W1, b1, W2, b2 = update_moons(W1, b1, W2, b2, d_W1, d_b1, d_W2, d_b2, lr)
            i += 1
            if i in snap_at:
                snap(i)
            if i % 20 == 0 or i == 1:
                loss, acc = loss_acc()
                curve["it"].append(i)
                curve["loss"].append(rf(loss))
                curve["acc"].append(rf(acc))
    assert i == snap_at[-1], (i, snap_at[-1])

    print("[moons] snapshots (updates, loss, accuracy):")
    for s in snapshots:
        print(f"  it={s['it']:5d}  loss={s['loss']:.4f}  acc={s['acc']:.1%}")

    return {
        "hidden": hidden,
        "X": [[rf(a), rf(b)] for a, b in X],
        "y": [int(v) for v in y],
        "snapshots": snapshots,
        "curve": curve,
    }


# ---------------------------------------------------------------- mnist ----
# Mirrors mnist-project.qmd cell by cell; the strings are the deck's printout.

def softmax(Z):
    U = Z - np.max(Z, axis=0, keepdims=True)
    E = np.exp(U)
    return E / np.sum(E, axis=0, keepdims=True)


def one_hot(y):
    Y = np.zeros((len(y), 10))
    for i in range(len(y)):
        Y[i, y[i]] = 1
    return Y


def cross_entropy(Y, Z):
    U = Z - np.max(Z, axis=0, keepdims=True)
    log_P = U - np.log(np.sum(np.exp(U), axis=0, keepdims=True))
    return -np.sum(Y.T * log_P, axis=0)


def weighted_sum(layer, H):
    ones = np.ones((1, H.shape[1]))
    layer["H"] = np.vstack([H, ones])
    layer["Z"] = layer["W"] @ layer["H"]
    return layer["Z"]


def forward(nn, H):
    for layer in nn[:-1]:
        H = relu(weighted_sum(layer, H))
    return softmax(weighted_sum(nn[-1], H))


def backward(nn, P, Y):
    nn[-1]["delta"] = P - Y.T
    for i in range(1, len(nn)):
        nn[-i - 1]["delta"] = (nn[-i]["W"][:, :-1].T @ nn[-i]["delta"]) * (nn[-i - 1]["Z"] > 0)


def update(nn, lr):
    for layer in nn:
        N = layer["H"].shape[1]
        layer["W"] = layer["W"] - lr * layer["delta"] @ layer["H"].T / N


def make_nn(sizes):
    rng = np.random.default_rng(0)
    nn = []
    for k in range(len(sizes) - 1):
        n_in = sizes[k]
        n_out = sizes[k + 1]
        W = np.zeros((n_out, n_in + 1))
        W[:, :-1] = rng.normal(0, np.sqrt(2 / n_in), (n_out, n_in))
        nn.append({"W": W})
    return nn


def student_model(nn):
    """What the student code saves as model.json (the list of layers, each W as lists), rounded."""
    return [{"W": layer["W"].round(ND).tolist()} for layer in nn]


def load_model(path=MODEL):
    """model.json back as a network."""
    return [{"W": np.array(layer["W"])} for layer in json.loads(path.read_text(encoding="utf-8"))]


def export_mnist():
    if not MNIST.exists():
        raise FileNotFoundError(f"{MNIST} is missing: download {MNIST_URL} and put it in data/")
    data = np.load(MNIST)
    x_train, y_train = data["x_train"], data["y_train"]
    x_test, y_test = data["x_test"], data["y_test"]
    load_lines = [f"{x_train.shape} {y_train.shape}", f"{x_test.shape} {y_test.shape}", f"{y_train[:8]}"]

    X_train = x_train.reshape(-1, 784) / 255
    X_test = x_test.reshape(-1, 784) / 255
    scale_lines = [f"{X_train.shape} {X_test.shape}", f"{X_train.min()} {X_train.max()}"]

    Y_train = one_hot(y_train)
    onehot_lines = [f"{Y_train.shape}", f"{y_train[0]} {Y_train[0]}"]

    # 検証データを分ける
    X_val, Y_val, y_val = X_train[50000:], Y_train[50000:], y_train[50000:]
    X_train, Y_train, y_train = X_train[:50000], Y_train[:50000], y_train[:50000]
    split_lines = [f"{X_train.shape} {X_val.shape}"]

    # ミニバッチで学習する
    nn = make_nn([784, 128, 10])
    W_init = nn[0]["W"][:, :-1].copy()
    lr = 0.5
    batch_size = 128
    epochs = 5

    epoch_lines = []
    z2_max = 0.0
    for epoch in range(epochs):
        loss_sum = 0.0
        for start in range(0, len(X_train), batch_size):
            Xb = X_train[start:start + batch_size]
            Yb = Y_train[start:start + batch_size]
            P = forward(nn, Xb.T)
            z2_max = max(z2_max, float(np.max(np.abs(nn[-1]["Z"]))))
            loss_sum += np.sum(cross_entropy(Yb, nn[-1]["Z"]))
            backward(nn, P, Yb)
            update(nn, lr)

        P = forward(nn, X_val.T)
        acc = np.mean(np.argmax(P, axis=0) == y_val)
        epoch_lines.append(f"epoch {epoch + 1} | train loss: {loss_sum / len(X_train):.4f} | val accuracy: {acc:.2%}")
        print(f"[mnist] {epoch_lines[-1]}")
    print(f"[mnist] largest |Z| of the output layer seen in training: {z2_max:.1f}")

    # predictions over the whole test set (full precision)
    P_train = forward(nn, X_train.T)
    P = forward(nn, X_test.T)
    pred = np.argmax(P, axis=0)
    acc_full = float(np.mean(pred == y_test))
    train_acc = float(np.mean(np.argmax(P_train, axis=0) == y_train))
    print(f"[mnist] accuracy: test {acc_full:.2%} ({int(np.sum(pred != y_test))} mistakes), train {train_acc:.2%}")
    test_lines = [f"test accuracy: {acc_full:.2%}"]

    # 混同行列
    conf = np.zeros((10, 10), dtype=int)
    for i in range(len(y_test)):
        conf[y_test[i], pred[i]] += 1
    pairs = sorted(((int(conf[t, p]), t, p) for t in range(10) for p in range(10) if t != p), reverse=True)
    print("[mnist] top confusion pairs (count, true->pred):")
    for c, t, p in pairs[:6]:
        print(f"  {c:3d}  {t} -> {p}")

    # 練習問題：数字ごとの正答率
    digit_lines = []
    for d in range(10):
        mask = y_test == d
        digit_lines.append(f"{d}: {np.mean(pred[mask] == d):.1%}")
    print("[mnist] accuracy per digit: " + "  ".join(digit_lines))
    worst = int(np.argmin([np.mean(pred[y_test == d] == d) for d in range(10)]))
    row = conf[worst].copy()
    row[worst] = 0
    print(f"[mnist] lowest: digit {worst}, most often read as {int(np.argmax(row))} ({int(row.max())} images)")

    # 自信満々の間違い: mistakes sorted by the probability given to the wrong answer
    wrong = np.where(pred != y_test)[0]
    wrong_prob = P[pred[wrong], wrong]
    order = np.argsort(-wrong_prob)
    top6 = wrong[order[:6]]
    print("[mnist] most confident mistakes (p, true->pred, test index):")
    for i in top6:
        print(f"  p={P[pred[i], i]:.3f}  {y_test[i]} -> {pred[i]}  idx={i}")

    FROZEN.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        FROZEN,
        load_lines=np.array(load_lines), scale_lines=np.array(scale_lines),
        onehot_lines=np.array(onehot_lines), split_lines=np.array(split_lines),
        epoch_lines=np.array(epoch_lines), test_lines=np.array(test_lines), digit_lines=np.array(digit_lines),
        first16=x_train[:16], first16_label=y_train[:16],
        test16=x_test[:16], test16_pred=pred[:16], test16_true=y_test[:16],
        wrong8=x_test[wrong[:8]], wrong8_pred=pred[wrong[:8]], wrong8_true=y_test[wrong[:8]],
        conf=conf,
        top6=x_test[top6], top6_pred=pred[top6], top6_prob=P[pred[top6], top6], top6_true=y_test[top6],
        # one row per hidden node: the weights (without b) of the first 8 hidden nodes before and after training
        W_init8=W_init[:8], W_trained8=nn[0]["W"][:8, :-1],
    )
    print(f"[mnist] wrote {FROZEN.relative_to(ROOT)} ({FROZEN.stat().st_size:,} bytes)")

    model = student_model(nn)
    MODEL.write_text(json.dumps(model), encoding="utf-8", newline="\n")
    print(f"[mnist] wrote {MODEL.relative_to(ROOT)} ({MODEL.stat().st_size / 1024:.0f} KB)")

    # rounded weights (what the explorer ships): verify that rounding is free
    nn_r = [{"W": layer["W"].round(ND)} for layer in nn]
    pred_r = np.argmax(forward(nn_r, X_test.T), axis=0)
    acc_round = float(np.mean(pred_r == y_test))
    print(f"[mnist] test accuracy full={acc_full:.4f}  rounded({ND}dp)={acc_round:.4f}")
    if abs(acc_full - acc_round) > 0.001:
        raise RuntimeError("rounding changed the accuracy: increase ND")

    # sample strip for the draw view: one correctly read image per digit + the 6 confident mistakes
    samples = [int(np.where((y_test == d) & (pred == d))[0][0]) for d in range(10)] + [int(i) for i in top6]
    sample_dump = [{
        "px": [int(v) for v in x_test[i].ravel()],
        "label": int(y_test[i]),
    } for i in samples]

    return {
        "test_acc": rf(acc_full),
        "model": model,
        "samples": sample_dump,
    }


def main():
    data = {"moons": export_moons(), "mnist": export_mnist()}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("window.EXPLORER_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
                   encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}  ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
