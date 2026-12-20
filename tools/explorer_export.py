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
#                              entropy, batch 128, lr 0.5, 5 epochs,
#                              default_rng(0), weights N(0, 0.01); trained on
#                              the first 50,000 training images, the last
#                              10,000 are the validation data, the test data
#                              is read once after training
#
# The functions repeat the decks' student code line for line, in the decks'
# column layout: X and the one-hot labels Y are data tables (one row per data
# point), a weight matrix has one row per node (W1 is hidden x inputs), biases
# are columns, and Z1, H, Z2, P hold one column per data point (W1 @ X.T + b1,
# P - Y.T).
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


def backward(X, Y, Z1, H, P, W2):
    delta2 = P - Y.T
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
            W1, b1, W2, b2 = update(W1, b1, W2, b2, d_W1, d_b1, d_W2, d_b2, lr)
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


def forward(X, W1, b1, W2, b2):
    Z1 = W1 @ X.T + b1
    H = relu(Z1)
    Z2 = W2 @ H + b2
    P = softmax(Z2)
    return Z1, H, Z2, P


def student_model(name, W1, b1, W2, b2):
    """The dictionary the student code saves as model.json, rounded, plus the name the pages show for a sample."""
    return {"name": name, "W1": W1.round(ND).tolist(), "b1": b1.round(ND).tolist(),
            "W2": W2.round(ND).tolist(), "b2": b2.round(ND).tolist()}


def load_model(path=MODEL):
    """model.json back as the four arrays."""
    d = json.loads(path.read_text(encoding="utf-8"))
    return tuple(np.array(d[k]) for k in ("W1", "b1", "W2", "b2"))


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

    # 重みの初期値：weighted sums and Loss before training, for two scales
    init_lines = []
    for scale in [1.0, 0.01]:
        rng = np.random.default_rng(0)
        W1 = rng.normal(0, scale, (128, 784))
        b1 = np.zeros((128, 1))
        W2 = rng.normal(0, scale, (10, 128))
        b2 = np.zeros((10, 1))

        Xb, Yb = X_train[:128], Y_train[:128]
        Z1, H, Z2, P = forward(Xb, W1, b1, W2, b2)
        init_lines.append(f"std {scale} | max |Z2|: {np.max(np.abs(Z2)):.2f} "
                          f"| loss: {np.mean(cross_entropy(Yb, Z2)):.2f}")

    # ミニバッチで学習する
    rng = np.random.default_rng(0)
    W1 = rng.normal(0, 0.01, (128, 784))
    b1 = np.zeros((128, 1))
    W2 = rng.normal(0, 0.01, (10, 128))
    b2 = np.zeros((10, 1))
    W1_init = W1.copy()
    lr = 0.5
    batch_size = 128
    epochs = 5
    idx = np.arange(len(X_train))

    epoch_lines = []
    z2_max = 0.0
    for epoch in range(epochs):
        rng.shuffle(idx)
        loss_sum = 0.0
        for start in range(0, len(X_train), batch_size):
            batch = idx[start:start + batch_size]
            Xb, Yb = X_train[batch], Y_train[batch]
            Z1, H, Z2, P = forward(Xb, W1, b1, W2, b2)
            z2_max = max(z2_max, float(np.max(np.abs(Z2))))
            loss_sum += np.sum(cross_entropy(Yb, Z2))
            d_W1, d_b1, d_W2, d_b2 = backward(Xb, Yb, Z1, H, P, W2)
            W1, b1, W2, b2 = update(W1, b1, W2, b2, d_W1, d_b1, d_W2, d_b2, lr)

        Z1, H, Z2, P = forward(X_val, W1, b1, W2, b2)
        acc = np.mean(np.argmax(P, axis=0) == y_val)
        epoch_lines.append(f"epoch {epoch + 1} | train loss: {loss_sum / len(X_train):.4f} | val accuracy: {acc:.2%}")
        print(f"[mnist] {epoch_lines[-1]}")
    print(f"[mnist] largest |Z2| seen in training: {z2_max:.1f}")

    # predictions over the whole test set (full precision)
    Z1, H, Z2, P = forward(X_test, W1, b1, W2, b2)
    pred = np.argmax(P, axis=0)
    acc_full = float(np.mean(pred == y_test))
    P_train = forward(X_train, W1, b1, W2, b2)[3]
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
        onehot_lines=np.array(onehot_lines), split_lines=np.array(split_lines), init_lines=np.array(init_lines),
        epoch_lines=np.array(epoch_lines), test_lines=np.array(test_lines), digit_lines=np.array(digit_lines),
        first16=x_train[:16], first16_label=y_train[:16],
        test16=x_test[:16], test16_pred=pred[:16], test16_true=y_test[:16],
        wrong8=x_test[wrong[:8]], wrong8_pred=pred[wrong[:8]], wrong8_true=y_test[wrong[:8]],
        conf=conf,
        top6=x_test[top6], top6_pred=pred[top6], top6_prob=P[pred[top6], top6], top6_true=y_test[top6],
        # one row per hidden node: the first 8 rows of W1 before and after training
        W_init8=W1_init[:8], W_trained8=W1[:8],
    )
    print(f"[mnist] wrote {FROZEN.relative_to(ROOT)} ({FROZEN.stat().st_size:,} bytes)")

    model = student_model("見本", W1, b1, W2, b2)
    MODEL.write_text(json.dumps(model), encoding="utf-8", newline="\n")
    print(f"[mnist] wrote {MODEL.relative_to(ROOT)} ({MODEL.stat().st_size / 1024:.0f} KB)")

    # rounded weights (what the explorer ships): verify that rounding is free
    W1_r, b1_r, W2_r, b2_r = W1.round(ND), b1.round(ND), W2.round(ND), b2.round(ND)
    pred_r = np.argmax(forward(X_test, W1_r, b1_r, W2_r, b2_r)[3], axis=0)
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
