# What a trained network does in forward passes alone: candidates for the deck
# on inference (the trained MNIST network, parameters fixed, no backward).
#
#   round     parameters rounded to d decimals: accuracy and size of the text
#   shift     validation images moved by a few pixels, with and without re-centring
#   rotate    validation images rotated
#   noise     validation images with noise, inverted, thinner, thicker
#   occlude   a patch of the image erased: probability maps and changed answers
#   neurons   hidden neurons removed; neurons that never fire
#   ensemble  probabilities of networks from different seeds averaged
#   others    inputs that are not digits
#
# The network is the one of mnist-project.qmd (recipe of tools/explorer_export.py).
# Every number is measured on the validation data, as the decks compare settings there.
# Log the printed numbers in doc/measured-log.md before a slide states them.
#
# Usage (repo root): python tools/measure_inference.py OUT_DIR [arm ...]
#                    OUT_DIR receives the figures. No arm: all of them.

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter

from explorer_export import MNIST, backward, make_nn, one_hot, softmax, update
from explorer_export import forward as forward_nn

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

data = np.load(MNIST)
x_train, y_train = data["x_train"][:50000], data["y_train"][:50000]    # as mnist-project.qmd: train on 50,000
x_val, y_val = data["x_train"][50000:], data["y_train"][50000:]        # compare on the last 10,000
X_train = x_train.reshape(-1, 784) / 255
X_val = x_val.reshape(-1, 784) / 255
Y_train = one_hot(y_train)


def train(seed=0):
    """The training cell of mnist-project.qmd (make_nn; seed 0 is the deck's start), returned
    split into the weights and biases (W1, b1, W2, b2) that the analyses below work on."""
    if seed == 0:
        nn = make_nn([784, 128, 10])
    else:
        rng = np.random.default_rng(seed)
        nn = []
        for n_in, n_out in ((784, 128), (128, 10)):
            W = np.zeros((n_out, n_in + 1))
            W[:, :-1] = rng.normal(0, np.sqrt(2 / n_in), (n_out, n_in))
            nn.append({"W": W})
    for epoch in range(5):
        for start in range(0, len(X_train), 128):
            P = forward_nn(nn, X_train[start:start + 128].T)
            backward(nn, P, Y_train[start:start + 128])
            update(nn, 0.5)
    return (nn[0]["W"][:, :-1], nn[0]["W"][:, -1:], nn[1]["W"][:, :-1], nn[1]["W"][:, -1:])


def forward(X, W1, b1, W2, b2):
    """The same calculation as the deck's forward, on the split parameters (X one row per image)."""
    Z1 = W1 @ X.T + b1
    H = np.maximum(0, Z1)
    Z2 = W2 @ H + b2
    return Z1, H, Z2, softmax(Z2)


def probs(X, params):
    """Probabilities with one row per image (the transpose of the decks' P), for the tables below."""
    return forward(X, *params)[3].T


def acc(X, params):
    return float(np.mean(np.argmax(probs(X, params), axis=1) == y_val))


def centred(X):
    """Each image moved (np.roll) so that its centre of mass is at (14, 14), as in the take-home code."""
    out = np.empty_like(X)
    ys, xs = np.mgrid[0:28, 0:28]
    for i in range(len(X)):
        a = X[i].reshape(28, 28)
        total = a.sum()
        if total == 0:
            out[i] = X[i]
            continue
        dy, dx = round(14 - (a * ys).sum() / total), round(14 - (a * xs).sum() / total)
        out[i] = np.roll(a, (dy, dx), axis=(0, 1)).reshape(784)
    return out


def moved(dy, dx):
    """Test images moved by (dy, dx); pixels that leave the frame are lost, the new ones are 0."""
    out = np.zeros_like(X_val).reshape(-1, 28, 28)
    src = X_val.reshape(-1, 28, 28)
    out[:, max(dy, 0):28 + min(dy, 0), max(dx, 0):28 + min(dx, 0)] = \
        src[:, max(-dy, 0):28 + min(-dy, 0), max(-dx, 0):28 + min(-dx, 0)]
    return out.reshape(-1, 784)


def per_image(f):
    return np.stack([np.asarray(f(Image.fromarray(a)), dtype=float).reshape(784) for a in x_val]) / 255


def arm_round(params):
    print(f"[round] full precision: {acc(X_val, params):.2%}")
    for name, p in zip(["W1", "b1", "W2", "b2"], params):
        print(f"[round] {name}: min {p.min():.3f} max {p.max():.3f} std {p.std():.4f}")
    for d in [6, 4, 3, 2, 1, 0]:
        q = [p.round(d) + 0.0 for p in params]
        text = json.dumps([[float(v) for v in p.ravel()] for p in q], separators=(",", ":"))
        values = np.concatenate([p.ravel() for p in q])
        print(f"[round] decimals {d}: accuracy {acc(X_val, q):.2%}  json {len(text) / 1024:.0f} KB  "
              f"distinct values {len(np.unique(values))}  zeros {np.mean(values == 0):.1%}")
    for bits in [8, 6, 4, 3, 2]:
        levels = 2 ** (bits - 1) - 1
        q = [np.round(p / np.abs(p).max() * levels) / levels * np.abs(p).max() for p in params]
        print(f"[round] {bits} bit per parameter ({2 * levels + 1} levels per array): accuracy {acc(X_val, q):.2%}")


def arm_shift(params):
    print(f"[shift] centred validation set, not moved: {acc(centred(X_val), params):.2%}")
    for s in range(0, 9):
        right, down = moved(0, s), moved(s, 0)
        print(f"[shift] {s} px: right {acc(right, params):.2%}  left {acc(moved(0, -s), params):.2%}  "
              f"down {acc(down, params):.2%}  up {acc(moved(-s, 0), params):.2%}  "
              f"right then centred {acc(centred(right), params):.2%}")


def arm_rotate(params):
    for deg in [0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 150, 180]:
        X = per_image(lambda im: im.rotate(deg, resample=Image.BILINEAR))
        print(f"[rotate] {deg} deg: {acc(X, params):.2%}")
    X = per_image(lambda im: im.rotate(180))
    pred = np.argmax(probs(X, params), axis=1)
    for d in range(10):
        m = y_val == d
        top = np.bincount(pred[m], minlength=10)
        print(f"[rotate] 180 deg, true {d}: most often read as {top.argmax()} ({top.max() / m.sum():.1%})")


def arm_noise(params):
    rng = np.random.default_rng(0)
    for s in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]:
        X = np.clip(X_val + s * rng.normal(0, 1, X_val.shape), 0, 1)
        P = probs(X, params)
        print(f"[noise] sd {s}: {np.mean(P.argmax(axis=1) == y_val):.2%}  mean max P {P.max(axis=1).mean():.3f}")
    P = probs(1 - X_val, params)
    print(f"[noise] inverted: {np.mean(P.argmax(axis=1) == y_val):.2%}  mean max P {P.max(axis=1).mean():.3f}  "
          f"predictions {np.bincount(P.argmax(axis=1), minlength=10).tolist()}")
    print(f"[noise] thicker (MaxFilter 3): {acc(per_image(lambda im: im.filter(ImageFilter.MaxFilter(3))), params):.2%}")
    print(f"[noise] thinner (MinFilter 3): {acc(per_image(lambda im: im.filter(ImageFilter.MinFilter(3))), params):.2%}")
    for k in [2, 4, 7, 14]:
        small = x_val.reshape(-1, 28 // k, k, 28 // k, k).mean(axis=(2, 4))
        X = np.repeat(np.repeat(small, k, axis=1), k, axis=2).reshape(-1, 784) / 255
        print(f"[noise] averaged over {k}x{k} blocks ({28 // k}x{28 // k} values): {acc(X, params):.2%}")


def occlusion_map(x, label, params, size):
    """Probability of `label` with a size x size patch erased, for every centre position."""
    half, out, batch = size // 2, np.empty((28, 28)), []
    for r in range(28):
        for c in range(28):
            a = x.reshape(28, 28).copy()
            a[max(r - half, 0):r + half + 1, max(c - half, 0):c + half + 1] = 0
            batch.append(a.reshape(784))
    P = probs(np.array(batch), params)
    return P[:, label].reshape(28, 28), P.argmax(axis=1).reshape(28, 28)


def arm_occlude(params):
    pred = np.argmax(probs(X_val, params), axis=1)
    for size in [5, 7, 9]:
        fig, axes = plt.subplots(2, 10, figsize=(20, 4.4))
        for d in range(10):
            i = int(np.where((y_val == d) & (pred == d))[0][0])   # the first correctly read image of each digit
            m, answers = occlusion_map(X_val[i], d, params, size)
            axes[0, d].imshow(x_val[i], cmap="gray_r")
            axes[0, d].set_title(f"val[{i}]")
            axes[1, d].imshow(m, cmap="viridis", vmin=0, vmax=1)
            others = np.bincount(answers[answers != d], minlength=10)
            axes[1, d].set_title(f"min {m.min():.2f}")
            print(f"[occlude] patch {size}, val[{i}] (true {d}): min P {m.min():.3f}, positions where the answer changes "
                  f"{int((answers != d).sum())} of 784, to {others.tolist()}")
        for ax in axes.flat:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(OUT / f"occlude-{size}.png", dpi=80)
        plt.close(fig)
    # erasing one half or one quarter: which digit does it turn into?
    regions = {"left half": (slice(0, 28), slice(0, 14)), "right half": (slice(0, 28), slice(14, 28)),
               "top half": (slice(0, 14), slice(0, 28)), "bottom half": (slice(14, 28), slice(0, 28)),
               "left half of the upper half": (slice(0, 14), slice(0, 14)),
               "left half of the lower half": (slice(14, 28), slice(0, 14)),
               "right half of the upper half": (slice(0, 14), slice(14, 28)),
               "right half of the lower half": (slice(14, 28), slice(14, 28))}
    for name, (rs, cs) in regions.items():
        A = X_val.reshape(-1, 28, 28).copy()
        A[:, rs, cs] = 0
        p = np.argmax(probs(A.reshape(-1, 784), params), axis=1)
        print(f"[occlude] {name} erased: accuracy {np.mean(p == y_val):.2%}")
        for d in range(10):
            m = (y_val == d) & (pred == d)
            c = np.bincount(p[m], minlength=10)
            print(f"           true {d}: kept {c[d] / m.sum():.1%}, most frequent other answer "
                  f"{np.argmax(np.where(np.arange(10) == d, -1, c))} ({np.max(np.where(np.arange(10) == d, -1, c)) / m.sum():.1%})")


def arm_neurons(params):
    W1, b1, W2, b2 = params
    H = forward(X_val, *params)[1]    # one row per hidden node
    fires = np.mean(H > 0, axis=1)
    print(f"[neurons] fire for no validation image: {int(np.sum(fires == 0))} of 128; for every image: {int(np.sum(fires == 1))}; "
          f"share of images per neuron: min {fires.min():.3f} median {np.median(fires):.3f} max {fires.max():.3f}")
    drops = []
    for k in range(128):
        W = W2.copy()
        W[:, k] = 0
        drops.append(acc(X_val, (W1, b1, W, b2)))
    drops = np.array(drops)
    print(f"[neurons] one neuron removed: worst {drops.min():.2%} (neuron {drops.argmin()}), median {np.median(drops):.2%}, best {drops.max():.2%}")
    order = np.random.default_rng(0).permutation(128)
    for n in [0, 8, 16, 32, 64, 96, 112, 120]:
        W = W2.copy()
        W[:, order[:n]] = 0
        print(f"[neurons] {n} neurons removed in a fixed random order: {acc(X_val, (W1, b1, W, b2)):.2%}")


def arm_ensemble(params):
    models = [params] + [train(seed) for seed in range(1, 20)]
    P = [probs(X_val, m) for m in models]
    single = [float(np.mean(p.argmax(axis=1) == y_val)) for p in P]
    print(f"[ensemble] single networks, seeds 0-19: min {min(single):.2%} mean {np.mean(single):.2%} max {max(single):.2%}")
    for n in [1, 2, 3, 5, 10, 20]:
        mean_p = np.mean(P[:n], axis=0)
        votes = np.zeros((10000, 10))
        for p in P[:n]:
            votes[np.arange(10000), p.argmax(axis=1)] += 1
        print(f"[ensemble] first {n} networks: mean of P {np.mean(mean_p.argmax(axis=1) == y_val):.2%}  "
              f"majority vote {np.mean(votes.argmax(axis=1) == y_val):.2%}")
    avg = [np.mean([m[i] for m in models[:5]], axis=0) for i in range(4)]
    print(f"[ensemble] parameters of 5 networks averaged (not the outputs): {acc(X_val, avg):.2%}")


def arm_others(params):
    rng = np.random.default_rng(0)
    cases = {"blank": np.zeros((1, 784)), "all ink": np.ones((1, 784)),
             "uniform noise x1000": rng.random((1000, 784)),
             "20% black pixels x1000": (rng.random((1000, 784)) < 0.2).astype(float)}
    for name, X in cases.items():
        P = probs(X, params)
        print(f"[others] {name}: predictions {np.bincount(P.argmax(axis=1), minlength=10).tolist()} "
              f"mean max P {P.max(axis=1).mean():.3f}  share with max P > 0.9: {np.mean(P.max(axis=1) > 0.9):.1%}")
    P = probs(X_val, params)
    ok = P.argmax(axis=1) == y_val
    for t in [0.5, 0.7, 0.9, 0.95, 0.99]:
        m = P.max(axis=1) >= t
        print(f"[others] answers only when max P >= {t}: answered {m.mean():.1%}, accuracy of the answered {ok[m].mean():.2%}, "
              f"accuracy of the rest {ok[~m].mean():.2%}")


if __name__ == "__main__":
    arms = {"round": arm_round, "shift": arm_shift, "rotate": arm_rotate, "noise": arm_noise,
            "occlude": arm_occlude, "neurons": arm_neurons, "ensemble": arm_ensemble, "others": arm_others}
    params = train()
    print(f"[model] validation accuracy {acc(X_val, params):.2%}")
    for name in sys.argv[2:] or arms:
        arms[name](params)
