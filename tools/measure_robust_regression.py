# Measures every number asserted in the MAE part of robust-regression.qmd
# (外れ値に強い回帰) with the deck's own code, so that doc/measured-log.md can be
# written from this output and never from memory. The RANSAC part of the deck
# is measured by tools/measure_robust_regression_ransac.py.
#
#   data   : Iris (sklearn.datasets.load_iris, bundled with scikit-learn), 150
#            flowers; x = petal length (cm), t = petal width (cm), as in the deck
#   typos  : the deck multiplies the width of the two longest flowers (indices
#            BAD) by 10: "the decimal point was left out of two records"
#   fit    : MAE gradient descent on standardised length and width, starting
#            from a = b = 0, full batch, exactly as the deck's fit_mae
#   Tweak  : the Tweak rows are not rendered, so they are only measured here
#   optimum: the exact MAE minimiser, found by trying every line through two
#            records (an MAE minimiser passes through two data points) and
#            cross-checked with a linear program
#
# Usage: python tools/measure_robust_regression.py    (from the repo root)

from itertools import combinations

import numpy as np
from scipy.optimize import linprog
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression

BAD = [117, 118]                       # the two longest flowers, width x10 (decimal point left out)
X_LOW, X_HIGH = 1.0, 6.9               # the petal lengths the deck predicts at (shortest and longest)


def load_petals():
    iris = load_iris()
    return iris.data[:, 2].copy(), iris.data[:, 3].copy()


def ls_fit(x, t):
    reg = LinearRegression().fit(x.reshape(-1, 1), t)
    return reg.coef_[0], reg.intercept_


def mae_line_by_pairs(x, t):
    """Exact MAE minimiser: try the line through every pair of points with distinct x.

    Also returns every distinct line that attains the minimum (collinear points
    give the same line from several pairs, so lines are compared, not pairs)."""
    best, ties = None, []
    for i, j in combinations(range(len(x)), 2):
        if x[i] == x[j]:
            continue
        a = (t[j] - t[i]) / (x[j] - x[i])
        b = t[i] - a * x[i]
        loss = np.mean(np.abs(a * x + b - t))
        if best is None or loss < best[0] - 1e-9:
            best, ties = (loss, a, b), [(a, b)]
        elif abs(loss - best[0]) <= 1e-9:
            ties.append((a, b))
    lines = {(round(a, 6), round(b, 6)) for a, b in ties}
    return best, lines


def mae_line_by_lp(x, t):
    """Exact MAE minimiser as a linear program: min sum(u + v) s.t. a x + b - t = u - v, u, v >= 0."""
    n = len(x)
    c = np.concatenate([[0.0, 0.0], np.ones(2 * n)])
    A_eq = np.hstack([x.reshape(-1, 1), np.ones((n, 1)), -np.eye(n), np.eye(n)])
    bounds = [(None, None), (None, None)] + [(0, None)] * (2 * n)
    res = linprog(c, A_eq=A_eq, b_eq=t, bounds=bounds, method="highs")
    assert res.success, res.message
    return res.x[0], res.x[1], res.fun / n


def main():
    lengths, widths = load_petals()
    n = len(lengths)
    widths_typo = widths.copy()
    widths_typo[BAD] *= 10
    ok = np.ones(n, dtype=bool)
    ok[BAD] = False
    print(f"[data] {n} flowers; typos at {BAD}: lengths {lengths[BAD].tolist()}, "
          f"widths {widths[BAD].tolist()} -> {widths_typo[BAD].tolist()}")

    # ---- slide: 記録に打ち間違いが2つあったら / 二乗で測ると ----
    a_ok, b_ok = ls_fit(lengths, widths)
    a_typo, b_typo = ls_fit(lengths, widths_typo)
    print("\n[least squares]")
    print(f"   correct {n}: a={a_ok:.3f}  b={b_ok:.3f}   with 2 typos: a={a_typo:.3f}  b={b_typo:.3f}")
    for cm in (X_LOW, X_HIGH):
        print(f"   prediction at {cm} cm: correct {a_ok * cm + b_ok:.2f}  with typos {a_typo * cm + b_typo:.2f}")
    print(f"   actual widths: min {widths.min()}, max {widths.max()}")
    error = widths_typo - (a_ok * lengths + b_ok)
    sq_ok, sq_bad = np.sum(error[ok] ** 2), np.sum(error[BAD] ** 2)
    print(f"   residuals from the correct line: correct max {np.abs(error[ok]).max():.3f}, "
          f"mean {np.abs(error[ok]).mean():.3f}; typos {np.abs(error[BAD]).min():.2f}..{np.abs(error[BAD]).max():.2f}")
    print(f"   squared residuals: {n - 2} correct {sq_ok:.2f}, 2 typos {sq_bad:.2f}, ratio {sq_bad / sq_ok:.0f}x")

    # ---- slide: 対策：ズレを二乗せずに測る（MAE） ----
    abs_ok, abs_bad = np.sum(np.abs(error[ok])), np.sum(np.abs(error[BAD]))
    print("\n[absolute residuals from the correct line]")
    print(f"   {n - 2} correct {abs_ok:.2f}, 2 typos {abs_bad:.2f}, ratio {abs_bad / abs_ok:.2f}x")
    print(f"   typo residual / 0.1 cm = {np.abs(error[BAD]).min() / 0.1:.0f}..{np.abs(error[BAD]).max() / 0.1:.0f}")

    # ---- the deck's MAE gradient descent ----
    x = (lengths - lengths.mean()) / lengths.std()
    t = (widths_typo - widths_typo.mean()) / widths_typo.std()

    def to_cm(a, b, length):
        x_l = (length - lengths.mean()) / lengths.std()
        return (a * x_l + b) * widths_typo.std() + widths_typo.mean()

    def fit_mae(lr, n_updates):
        a, b = 0.0, 0.0
        history = []
        for i in range(n_updates):
            pred = a * x + b
            a -= lr * np.mean(np.sign(pred - t) * x)
            b -= lr * np.mean(np.sign(pred - t))
            history.append(to_cm(a, b, X_LOW))
        return a, b, history

    def slope(a, b):
        return (to_cm(a, b, X_HIGH) - to_cm(a, b, X_LOW)) / (X_HIGH - X_LOW)

    def mae_cm(a, b):
        return np.mean(np.abs(to_cm(a, b, lengths) - widths_typo))

    print("\n[MAE で fit する: lr 0.1, 100 updates]")
    a, b = 0.0, 0.0
    for i in range(1, 101):
        pred = a * x + b
        a -= 0.1 * np.mean(np.sign(pred - t) * x)
        b -= 0.1 * np.mean(np.sign(pred - t))
        if i in (1, 3, 10, 50, 100):
            print(f"   update {i:3d}: {X_LOW} cm -> {to_cm(a, b, X_LOW):.2f}   {X_HIGH} cm -> {to_cm(a, b, X_HIGH):.2f}")

    print(f"\n[揺れ続ける: lr 0.1, 300 updates, prediction at {X_LOW} cm]")
    a, b, history = fit_mae(0.1, 300)
    last = history[-50:]
    print(f"   last 50 updates: {min(last):.3f} .. {max(last):.3f} (width {max(last) - min(last):.3f})")

    print("\n[揺れる理由]")
    step = 0.1 * widths_typo.std()
    print(f"   std of widths_typo {widths_typo.std():.3f}; one step of b at lr 0.1 is at most {step:.3f} cm")
    print(f"   residuals of the correct records from the correct line: mean {np.abs(error[ok]).mean():.3f}, "
          f"max {np.abs(error[ok]).max():.3f}; share within one step {np.mean(np.abs(error[ok]) < step):.2f}")

    print(f"\n[Tweak rows (not rendered): last 50 predictions at {X_LOW} cm]")
    for lr, n_up in ((0.1, 300), (0.01, 300), (0.001, 300), (0.001, 3000)):
        a, b, history = fit_mae(lr, n_up)
        last = history[-50:]
        falling = all(h1 <= h0 for h0, h1 in zip(last, last[1:]))
        rising = all(h1 >= h0 for h0, h1 in zip(last, last[1:]))
        print(f"   lr={lr:<5} n_updates={n_up:4d}: {min(last):.4f} .. {max(last):.4f} "
              f"(width {max(last) - min(last):.4f}, monotone: {falling or rising}); "
              f"slope {slope(a, b):.4f}, MAE {mae_cm(a, b):.4f}")

    print("\n[MAE の直線を、MSE の直線と比べる: lr 0.01, 1000 updates]")
    a, b, history = fit_mae(0.01, 1000)
    print(f"   slope {slope(a, b):.3f}   {X_LOW} cm {to_cm(a, b, X_LOW):.2f}   {X_HIGH} cm {to_cm(a, b, X_HIGH):.2f}   "
          f"MAE {mae_cm(a, b):.4f}")

    print("\n[exact MAE minimiser on the records with 2 typos]")
    (loss, a_ex, b_ex), ties = mae_line_by_pairs(lengths, widths_typo)
    print(f"   pairs: slope {a_ex:.4f}   MAE {loss:.4f}   distinct lines attaining the minimum: {len(ties)}")
    a_lp, b_lp, loss_lp = mae_line_by_lp(lengths, widths_typo)
    print(f"   LP   : slope {a_lp:.4f}   MAE {loss_lp:.4f}")
    a_c, b_c = ls_fit(lengths[ok], widths[ok])
    print(f"   (for reference) least squares on the {n - 2} correct records: slope {a_c:.3f}")

    print("\n[exercise: 5 points A(0,0) B(1,1) C(2,2) D(3,3) E(2,8)]")
    px = np.array([0.0, 1.0, 2.0, 3.0, 2.0])
    pt = np.array([0.0, 1.0, 2.0, 3.0, 8.0])
    a, b = 0.0, 0.0
    for i in range(100):
        pred = a * px + b
        a -= 0.1 * 2 * np.mean((pred - pt) * px)
        b -= 0.1 * 2 * np.mean(pred - pt)
    print(f"   MSE gradient descent (lr 0.1, 100 updates): a={a:.4f} b={b:.4f}")
    a, b = 0.0, 0.0
    for i in range(10000):
        pred = a * px + b
        a -= 0.001 * np.mean(np.sign(pred - pt) * px)
        b -= 0.001 * np.mean(np.sign(pred - pt))
    print(f"   MAE gradient descent (lr 0.001, 10000 updates): a={a:.4f} b={b:.4f}")
    (loss, a_ex, b_ex), ties = mae_line_by_pairs(px, pt)
    print(f"   exact MAE minimiser: a={a_ex:.4f} b={b_ex:.4f} MAE {loss:.4f}, distinct lines attaining the minimum: {len(ties)}")


if __name__ == "__main__":
    main()
