# Trains the sample networks of the JS pages that normalize the digits, as digit-app.qmd does, and writes
#
#   explorer/data_more.js   NORMALIZED_MODEL   the first 50,000 training images, normalized
#                                              (the sample of explorer/digit-app.html)
#                           MORE_MODEL         the same images plus one copy each turned by a random
#                                              angle within +-30 degrees and one with thicker strokes
#                                              (the second sample entrant of explorer/arena.html)
#
# normalize_data, rotate, thicken and the training repeat the deck's student code. The network trained on
# MNIST as it is comes from tools/explorer_export.py.
#
# Usage (repo root): python tools/normalized_samples.py      Needs data/mnist.npz.

import json

import numpy as np
from PIL import Image, ImageFilter

from explorer_export import MNIST, ROOT, backward, forward, make_nn, one_hot, student_model, update

OUT = ROOT / "explorer" / "data_more.js"


def normalize_data(x):
    out = np.zeros((len(x), 28, 28), dtype=np.uint8)
    for i in range(len(x)):
        rows, cols = np.where(x[i] > 0)
        digit = x[i][rows.min():rows.max() + 1, cols.min():cols.max() + 1]
        out[i] = np.array(Image.fromarray(digit).resize((28, 28)))
    return out


def rotate(x, angles):
    out = np.zeros((len(x), 44, 44), dtype=np.uint8)
    for i in range(len(x)):
        out[i] = np.array(Image.fromarray(np.pad(x[i], 8)).rotate(angles[i], resample=Image.BILINEAR))
    return normalize_data(out)


def thicken(x):
    return np.stack([np.array(Image.fromarray(a).filter(ImageFilter.MaxFilter(3))) for a in x])


def train(x, y):
    X, Y = x.reshape(-1, 784) / 255, one_hot(y)
    nn = make_nn([784, 128, 10])
    rng = np.random.default_rng(0)
    idx = np.arange(len(X))
    for epoch in range(5):
        rng.shuffle(idx)
        for start in range(0, len(X), 128):
            Xb, Yb = X[idx[start:start + 128]], Y[idx[start:start + 128]]
            P = forward(nn, Xb.T)
            backward(nn, P, Yb)
            update(nn, 0.5)
    return nn


def main():
    data = np.load(MNIST)
    x_train, y_train = data["x_train"][:50000], data["y_train"][:50000]
    x_test, y_test = normalize_data(data["x_test"]), data["y_test"]
    plain = normalize_data(x_train)
    rotated = rotate(x_train, np.random.default_rng(1).uniform(-30, 30, len(x_train)))
    more = np.concatenate([plain, rotated, normalize_data(thicken(x_train))])
    lines = []
    for const, name, x, y in [("NORMALIZED_MODEL", "見本", plain, y_train),
                              ("MORE_MODEL", "見本（データ拡張）", more, np.concatenate([y_train] * 3))]:
        nn = train(x, y)
        pred = np.argmax(forward(nn, (x_test.reshape(-1, 784) / 255).T), axis=0)
        print(f"{const} ({name}): test accuracy {np.mean(pred == y_test):.2%}")
        model = json.dumps(student_model(nn), ensure_ascii=False, separators=(",", ":"))
        lines.append(f"const {const} = {model};\n")
    OUT.write_text("".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
