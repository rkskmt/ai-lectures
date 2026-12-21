# Measures the accuracies of the hand-drawn lines asserted in the first part of
# logistic-regression.qmd, so that doc/measured-log.md can be written from
# this output and never from memory.
#
#   data : the 80 fish of the deck's first hidden cell (40 Salmon + 40 Sea
#          bass), read straight out of the .qmd so the two can never drift
#          apart; checked against the student-visible X of the same deck
#   lines: the vertical threshold (brightness 5.5) and the slanted line
#          weight = 120 * brightness + 1050 that the deck draws by hand
#   loop : the slide that trains one data point at a time and prints the mean
#          Loss over all fish after each update (standardized fish, Salmon and
#          Sea bass interleaved, w = 0, b = 0, lr 0.5), for 10 and 80 updates
#
# Usage: python tools/measure_logistic_regression.py    (from the repo root)

import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "logistic-regression.qmd"


def load_fish():
    src = DECK.read_text(encoding="utf-8")

    def arr(name):
        m = re.search(name + r"\s*=\s*np\.array\(\[(.*?)\]", src, re.S)
        return np.array([float(v) for v in re.findall(r"[-\d.]+", m.group(1))])

    sw, sb = arr("salmon_weights"), arr("salmon_brightness")
    bw, bb = arr("seabass_weights"), arr("seabass_brightness")
    assert len(sw) == len(sb) == len(bw) == len(bb) == 40
    X = np.array([[sb[i], sw[i]] for i in range(40)] + [[bb[i], bw[i]] for i in range(40)])
    y = np.array([1] * 40 + [0] * 40)

    # The student-visible X (one row = [brightness, weight]) must be the same fish
    m = re.search(r"\nX = np\.array\(\[(.*?)\n\]\)", src, re.S)
    rows = re.findall(r"\[([-\d.]+),\s*([-\d.]+)\]", m.group(1))
    X_student = np.array([[float(a), float(b)] for a, b in rows])
    assert np.array_equal(X, X_student), "hidden arrays differ from the student-visible X"
    return X, y


def main():
    X, y = load_fish()
    print(f"fish: {len(X)} (Salmon {np.sum(y == 1)}, Sea bass {np.sum(y == 0)})")

    print("\nhand-drawn lines")
    acc_v = np.mean((X[:, 0] < 5.5) == (y == 1))
    print(f"vertical threshold, brightness < 5.5 -> Salmon: accuracy {acc_v:.4f}")
    f = X[:, 1] - (120 * X[:, 0] + 1050)
    acc_s = np.mean((f > 0) == (y == 1))
    print(f"slanted line, f(x) > 0 -> Salmon: accuracy {acc_s:.4f}")
    assert not np.any(f == 0), "a fish lies on the slanted line"


def monitor_loop(X, y):
    X_norm = (X - X.mean(axis=0)) / X.std(axis=0)
    order = np.empty(80, dtype=int)
    order[0::2] = np.arange(0, 40)
    order[1::2] = np.arange(40, 80)
    X_norm, y = X_norm[order], y[order]

    def mean_loss(w, b):
        p = np.clip(1 / (1 + np.exp(-(X_norm @ w + b))), 1e-10, 1 - 1e-10)
        return np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p)))

    w, b, losses = np.zeros(2), 0.0, []
    for i in range(80):
        p = 1 / (1 + np.exp(-(w @ X_norm[i] + b)))
        w, b = w - 0.5 * (p - y[i]) * X_norm[i], b - 0.5 * (p - y[i])
        losses.append(mean_loss(w, b))
    rises10 = int(np.sum(np.diff([np.log(2)] + losses[:10]) > 0))
    rises80 = int(np.sum(np.diff(losses) > 0))
    print("\nmonitor loop: mean Loss after each of the first 10 updates: " + ", ".join(f"{v:.4f}" for v in losses[:10])
          + f" (rises {rises10})")
    print(f"80 updates: the Loss rises in {rises80} of 79 steps, lowest {min(losses):.4f}, last {losses[-1]:.4f}")


if __name__ == "__main__":
    main()
    monitor_loop(*load_fish())
