# What adding changed copies of the training images does to the network of
# mnist-project.qmd: the candidates for the slides on more training data in
# digit-app.qmd.
#
#   baseline   data/model.json (the deck's run), on every test variant
#   rotate     training images + one copy each, turned by a random angle within
#              +-15, 30, 45, 90, 180 degrees
#   stroke     + one copy each, thinner or thicker strokes (chosen at random)
#   both       + one turned copy (+-30) and one thinner/thicker copy
#   finetune   the +-30 data again, starting from the saved parameters, 1 and 2 epochs
#   sample     not a measurement: writes explorer/data_more.js, the second sample
#              entrant of explorer/arena.html (the network of `both`); run by name
#
# Training uses the first 50,000 training images; every comparison is made on
# the last 10,000 (the validation data), as in the decks. Only `sample` reports
# a test accuracy, for the network it ships.
# Changed copies and changed validation images are centred again by their
# centre of mass; the original images are used as they are.
# The lying 6 is data/lying-six.png, a digit written in the app.
#
# Log the printed numbers in doc/measured-log.md before a slide states them.
#
# Usage (repo root): python tools/measure_augment.py [arm ...]   (no arm: all but sample)

import json
import sys

import numpy as np
from PIL import Image, ImageFilter

from explorer_export import MNIST, ROOT, backward, forward, load_model, one_hot, student_model, update

data = np.load(MNIST)
x_train, y_train = data["x_train"], data["y_train"]
x_test, y_test = data["x_test"], data["y_test"]
x_val, y_val = x_train[50000:], y_train[50000:]
x_train, y_train = x_train[:50000], y_train[:50000]
six = np.array(Image.open(ROOT / "data" / "lying-six.png").convert("L"))


def center(x):
    """As in digit-app.qmd."""
    ys, xs = np.mgrid[0:28, 0:28]
    out = np.zeros_like(x)
    for i in range(len(x)):
        total = np.sum(x[i])
        if total == 0:
            continue
        dy = round(14 - np.sum(x[i] * ys) / total)
        dx = round(14 - np.sum(x[i] * xs) / total)
        out[i] = np.roll(x[i], (dy, dx), axis=(0, 1))
    return out


def turn(x, angles):
    """Image i turned counter-clockwise by angles[i] degrees, inside the same frame, then centred."""
    out = np.zeros_like(x)
    for i in range(len(x)):
        out[i] = np.array(Image.fromarray(x[i]).rotate(angles[i], resample=Image.BILINEAR))
    return center(out)


def thin(a):
    return np.array(Image.fromarray(a).filter(ImageFilter.MinFilter(3)))


def thick(a):
    return np.array(Image.fromarray(a).filter(ImageFilter.MaxFilter(3)))


def stroke_copies(x, rng):
    """Half-way between the original and its thinned or thickened version."""
    out = np.zeros_like(x)
    pick = rng.random(len(x)) < 0.5
    for i in range(len(x)):
        other = thin(x[i]) if pick[i] else thick(x[i])
        out[i] = (x[i].astype(int) + other) // 2 if pick[i] else other
    return center(out)


def train(x, y, params=None, epochs=5, seed=0):
    rng = np.random.default_rng(seed)
    if params is None:
        W1, b1 = rng.normal(0, 0.01, (128, 784)), np.zeros((128, 1))
        W2, b2 = rng.normal(0, 0.01, (10, 128)), np.zeros((10, 1))
    else:
        W1, b1, W2, b2 = params
    X, Y = x.reshape(-1, 784) / 255, one_hot(y)
    idx = np.arange(len(X))
    for epoch in range(epochs):
        rng.shuffle(idx)
        for start in range(0, len(X), 128):
            batch = idx[start:start + 128]
            Xb, Yb = X[batch], Y[:, batch]
            Z1, H, Z2, P = forward(Xb, W1, b1, W2, b2)
            W1, b1, W2, b2 = update(W1, b1, W2, b2, *backward(Xb, Yb, Z1, H, P, W2), 0.5)
    return W1, b1, W2, b2


def predict(x, params):
    """Probabilities, one column per image (as the decks' predict)."""
    return forward(x.reshape(-1, 784) / 255, *params)[3]


TESTS = {"as is": x_val}
for deg in (15, 30, 45, 60, 90):
    for sign in (1, -1):
        TESTS[f"turned {sign * deg:+d}"] = turn(x_val, np.full(len(x_val), sign * deg))
TESTS["thick"] = center(np.stack([thick(a) for a in x_val]))
TESTS["thin (half-way)"] = center(np.stack([(a.astype(int) + thin(a)) // 2 for a in x_val]).astype(np.uint8))
TESTS["thin"] = center(np.stack([thin(a) for a in x_val]))


def report(name, params):
    print(f"[{name}]")
    for t, x in TESTS.items():
        pred = np.argmax(predict(x, params), axis=0)
        six_nine = np.mean(pred[y_val == 6] == 9), np.mean(pred[y_val == 9] == 6)
        print(f"    {t:16s} accuracy {np.mean(pred == y_val):.2%}   6 read as 9 {six_nine[0]:.2%}   9 read as 6 {six_nine[1]:.2%}")
    p = predict(six[None], params)[:, 0]
    print("    lying 6          " + "  ".join(f"{k}: {p[k]:.3f}" for k in np.argsort(-p)[:3]), flush=True)


def arm_baseline():
    report("baseline", load_model())


def turned_copies(limit):
    rng = np.random.default_rng(1)
    return turn(x_train, rng.uniform(-limit, limit, len(x_train)))


def with_copies(*copies):
    return np.concatenate([x_train, *copies]), np.concatenate([y_train] * (1 + len(copies)))


def arm_rotate():
    for limit in (15, 30, 45, 90, 180):
        report(f"original + turned within +-{limit}", train(*with_copies(turned_copies(limit))))


def arm_stroke():
    report("original + thinner/thicker", train(*with_copies(stroke_copies(x_train, np.random.default_rng(1)))))


def arm_both():
    report("original + turned within +-30 + thinner/thicker",
           train(*with_copies(turned_copies(30), stroke_copies(x_train, np.random.default_rng(1)))))


def arm_finetune():
    for epochs in (1, 2):
        report(f"saved parameters, then {epochs} epoch(s) of original + turned within +-30",
               train(*with_copies(turned_copies(30)), params=load_model(), epochs=epochs))


def arm_sample():
    W1, b1, W2, b2 = train(*with_copies(turned_copies(30), stroke_copies(x_train, np.random.default_rng(1))))
    out = ROOT / "explorer" / "data_more.js"
    model = student_model("見本（データ拡張）", W1, b1, W2, b2)
    out.write_text("const MORE_MODEL = " + json.dumps(model, ensure_ascii=False, separators=(",", ":")) + ";\n",
                   encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1024:.0f} KB), "
          f"test accuracy {np.mean(np.argmax(predict(x_test, (W1, b1, W2, b2)), axis=0) == y_test):.2%}")


if __name__ == "__main__":
    arms = {"baseline": arm_baseline, "rotate": arm_rotate, "stroke": arm_stroke, "both": arm_both, "finetune": arm_finetune}
    for arm in sys.argv[1:] or arms:
        arm_sample() if arm == "sample" else arms[arm]()
