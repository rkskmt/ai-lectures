# Measures the numbers and observations asserted in the first part of
# logistic-regression.qmd (the hand-drawn lines and the distribution of f(x)),
# so that doc/measured-log.md can be written from this output and never from
# memory.
#
#   data : the 80 fish of the deck's first hidden cell (40 Salmon + 40 Sea
#          bass), read straight out of the .qmd so the two can never drift
#          apart; checked against the student-visible X of the same deck
#   lines: the vertical threshold (brightness 5.5) and the slanted line
#          weight = 120 * brightness + 1050 that the deck draws by hand
#   f(x) : f(x) = x2 - (120 x1 + 1050), the vertical gap (g) between a fish and
#          the slanted line, positive above it (the Salmon side)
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

    print("\n[A] hand-drawn lines")
    acc_v = np.mean((X[:, 0] < 5.5) == (y == 1))
    print(f"vertical threshold, brightness < 5.5 -> Salmon: accuracy {acc_v:.4f}")
    f = X[:, 1] - (120 * X[:, 0] + 1050)
    acc_s = np.mean((f > 0) == (y == 1))
    print(f"slanted line, f(x) > 0 -> Salmon: accuracy {acc_s:.4f}")
    assert not np.any(f == 0), "a fish lies on the slanted line"

    print("\n[B] distribution of f(x) = x2 - (120 x1 + 1050)")
    fs, fb = f[y == 1], f[y == 0]
    print(f"Salmon  : f > 0 for {np.sum(fs > 0)}/40, range {fs.min():.0f} .. {fs.max():.0f}")
    print(f"Sea bass: f < 0 for {np.sum(fb < 0)}/40, range {fb.min():.0f} .. {fb.max():.0f}")
    print(f"Salmon on the Sea bass side: {sorted(np.round(fs[fs < 0]).astype(int).tolist())}")
    print(f"Sea bass on the Salmon side: {sorted(np.round(fb[fb > 0]).astype(int).tolist())}")
    # Both classes occur only between the lowest Salmon and the highest Sea bass
    lo, hi = fs.min(), fb.max()
    print(f"both classes occur in {lo:.0f} .. {hi:.0f}; outside it one class only "
          f"({np.sum(f < lo)} fish below, all Sea bass: {np.all(y[f < lo] == 0)}; "
          f"{np.sum(f > hi)} fish above, all Salmon: {np.all(y[f > hi] == 1)})")
    bins = np.arange(-1200, 1300, 100)
    hs, _ = np.histogram(fs, bins)
    hb, _ = np.histogram(fb, bins)
    print(f"histogram bins of 100 from -1200 to 1200: max count Salmon {hs.max()}, Sea bass {hb.max()}")


if __name__ == "__main__":
    main()
