# Measures every number asserted in the RANSAC part of robust-regression.qmd
# (外れ値に強い回帰) with the deck's own code (2-point RANSAC + least-squares
# refit), so that doc/measured-log.md can be written from this output and never
# from memory. The MAE part of the deck is measured by
# tools/measure_robust_regression.py.
#
#   data : Iris (sklearn.datasets.load_iris, bundled with scikit-learn), 150
#          flowers; x = petal length (cm), t = petal width (cm), as in the deck
#   bad  : the deck multiplies the width of the two longest flowers (indices
#          BAD) by 10: "the decimal point was left out of two records"
#   runs : the deck's RANSAC cell is unseeded, so every claim is checked over
#          many seeds here
#   fixed: the deck shows its RANSAC output and figure from hidden cells that
#          replace the random draws by fixed pairs; those pairs are read from
#          the .qmd and checked against the seeded runs
#
# Usage: python tools/measure_robust_regression_ransac.py   (from the repo root)

import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression, RANSACRegressor

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "robust-regression.qmd"

BAD = [117, 118]                       # the two longest flowers, width x10 (decimal point left out)
BAD_MANY = list(range(0, 150, 5))      # Tweak row: 30 records with the decimal point left out
THRESHOLD = 0.7                        # cm; Tweak rows try 0.1 and 30
N_TRIALS = 200                         # Tweak row tries 3
SEEDS = 300


def load_petals():
    iris = load_iris()
    return iris.data[:, 2].copy(), iris.data[:, 3].copy()


def with_typos(widths, bad):
    w = widths.copy()
    w[bad] *= 10
    return w


def ls_fit(x, t):
    reg = LinearRegression().fit(x.reshape(-1, 1), t)
    return reg.coef_[0], reg.intercept_


# ---- the deck's RANSAC (same code as the slide) ----

def ransac_line(x, t, threshold, n_trials=200, seed=None):
    """The deck's ransac_line; the deck draws from an unseeded default_rng, the tool passes a seed."""
    rng = np.random.default_rng(seed)
    best_count = 0
    for trial in range(n_trials):
        i, j = rng.choice(len(x), 2, replace=False)
        if x[i] == x[j]:
            continue
        a = (t[j] - t[i]) / (x[j] - x[i])
        b = t[i] - a * x[i]
        inliers = np.abs(a * x + b - t) < threshold
        if inliers.sum() > best_count:
            best_count, best_inliers = inliers.sum(), inliers
    a, b = ls_fit(x[best_inliers], t[best_inliers])
    return a, b, best_inliers


def ransac_line_fixed(x, t, threshold, pairs):
    """The deck's display twin of ransac_line: the random draws replaced by fixed pairs."""
    best_count = 0
    for i, j in pairs:
        if x[i] == x[j]:
            continue
        a = (t[j] - t[i]) / (x[j] - x[i])
        b = t[i] - a * x[i]
        inliers = np.abs(a * x + b - t) < threshold
        if inliers.sum() > best_count:
            best_count, best_inliers = inliers.sum(), inliers
    a, b = ls_fit(x[best_inliers], t[best_inliers])
    return a, b, best_inliers


def load_fixed_pairs():
    """Read the fixed pairs the deck's hidden cells use, so the two can never drift apart.

    Returns the figure's {"best_pair": (i, j), "bad_pair": (i, j)} and the pair
    lists passed to ransac_line_fixed, keyed by the data argument ("lengths" for
    the records, "P_x" for the exercise)."""
    src = DECK.read_text(encoding="utf-8")
    figure = {name: (int(i), int(j))
              for name, i, j in re.findall(r"^(best_pair|bad_pair)\s*=\s*\((\d+),\s*(\d+)\)", src, re.M)}
    assert set(figure) == {"best_pair", "bad_pair"}, figure
    twins = {}
    for x_name, pairs in re.findall(r"ransac_line_fixed\((\w+),\s*\w+,\s*[\d.]+,\s*(\[[^\]]*\])\)", src):
        twins[x_name] = [(int(i), int(j)) for i, j in re.findall(r"\((\d+),\s*(\d+)\)", pairs)]
    assert set(twins) == {"lengths", "P_x"}, twins
    return figure, twins


def inlier_breakdown(x, t, threshold, n_trials, full, seeds=SEEDS):
    """Slope of the refit line grouped by inlier count, for the runs that miss some inliers."""
    by_count = {}
    for s in range(seeds):
        a, b, inl = ransac_line(x, t, threshold, n_trials, seed=s)
        by_count.setdefault(int(inl.sum()), []).append(a)
    a_full = by_count[full][0]
    missed = [a for k, v in by_count.items() if k != full for a in v]
    print(f"   [n_trials={n_trials}, {seeds} seeds] {full} inliers: {len(by_count[full])} runs (slope {a_full:.2f}); "
          f"fewer: {len(missed)} runs")
    for k in sorted(by_count, reverse=True):
        if k == full:
            continue
        v = by_count[k]
        dev = max(abs(a - a_full) for a in v)
        print(f"      {k:2d} inliers x{len(v):2d}: slope {min(v):7.2f} .. {max(v):7.2f}   max |slope - {a_full:.2f}| {dev:6.2f}")
    shown_same = sum(f"{a:.1f}" == f"{a_full:.1f}" for a in missed)
    print(f"      runs with fewer inliers whose slope still prints as {a_full:.1f} (1 decimal): {shown_same}")


def ransac_stats(label, x, t, bad, threshold, n_trials, seeds=SEEDS):
    good = np.ones(len(x), bool)
    good[bad] = False
    counts, slopes, excluded_all, exact = [], [], 0, 0
    for s in range(seeds):
        a, b, inl = ransac_line(x, t, threshold, n_trials, seed=s)
        counts.append(int(inl.sum()))
        slopes.append(a)
        excluded_all += int(not inl[bad].any())
        exact += int(np.array_equal(inl, good))
    print(f"   [{label}] threshold={threshold} n_trials={n_trials}, {seeds} seeds")
    print(f"      inlier count: {dict(sorted(Counter(counts).items()))}")
    print(f"      slope: min {min(slopes):.2f}  max {max(slopes):.2f}  mean {np.mean(slopes):.2f}")
    print(f"      all {len(bad)} typos excluded: {excluded_all}/{seeds};  exactly the {len(x) - len(bad)} correct records kept: {exact}/{seeds}")


def main():
    lengths, widths = load_petals()
    n = len(lengths)
    full = n - len(BAD)
    a0, b0 = ls_fit(lengths, widths)
    res = widths - (a0 * lengths + b0)
    print(f"[clean fit, {n} flowers]")
    print(f"   a={a0:.3f}  b={b0:.3f}  residual std={res.std():.3f}  max|res|={np.abs(res).max():.3f}")
    print(f"   duplicated lengths among the {n}: {n - len(np.unique(lengths))} (two-point sampling must skip equal x)")
    order = np.argsort(lengths, kind="stable")
    print(f"   longest flowers: idx {order[-3:][::-1].tolist()} lengths {lengths[order[-3:][::-1]].tolist()} widths {widths[order[-3:][::-1]].tolist()}")
    mid = np.argsort(np.abs(lengths - lengths.mean()), kind="stable")[:4]
    print(f"   flowers nearest the mean length {lengths.mean():.2f}: idx {mid.tolist()} lengths {lengths[mid].tolist()} widths {widths[mid].tolist()}")

    good = np.ones(n, bool); good[BAD] = False
    a_c, b_c = ls_fit(lengths[good], widths[good])
    wt = with_typos(widths, BAD)
    a1, b1 = ls_fit(lengths, wt)
    print(f"\n[2 typos: indices {BAD}, lengths {lengths[BAD].tolist()}, widths {widths[BAD].tolist()} -> {wt[BAD].tolist()}]")
    print(f"   LS on the {full} correct records: a={a_c:.3f}  b={b_c:.3f}")
    print(f"   LS on all {n} with typos:        a={a1:.3f}  b={b1:.3f}")

    print(f"\n[RANSAC on the {n} records with 2 typos]")
    ransac_stats("main", lengths, wt, BAD, THRESHOLD, N_TRIALS)

    figure, twins = load_fixed_pairs()
    print(f"\n[fixed pairs in the deck's hidden cells (threshold {THRESHOLD} cm)]")
    for name, (i, j) in figure.items():
        a = (wt[j] - wt[i]) / (lengths[j] - lengths[i]); b = wt[i] - a * lengths[i]
        inl = np.abs(a * lengths + b - wt) < THRESHOLD
        print(f"   figure {name} = ({i}, {j}): lengths {lengths[i]}, {lengths[j]}; widths {wt[i]}, {wt[j]}; "
              f"typo in pair: {i in BAD or j in BAD}; inliers {inl.sum()}")
    a_t, b_t, inl_t = ransac_line_fixed(lengths, wt, THRESHOLD, twins["lengths"])
    print(f"   display twin pairs {twins['lengths']}: inliers {inl_t.sum()}, a={a_t:.3f} b={b_t:.3f}, "
          f"exactly the {full} correct records: {np.array_equal(inl_t, good)}")

    print("\n[Tweak rows]")
    ransac_stats("threshold 0.1", lengths, wt, BAD, 0.1, N_TRIALS)
    ransac_stats("threshold 30", lengths, wt, BAD, 30, N_TRIALS)
    ransac_stats("n_trials 3", lengths, wt, BAD, THRESHOLD, 3)
    inlier_breakdown(lengths, wt, THRESHOLD, 3, full=full)
    ransac_stats("n_trials 10", lengths, wt, BAD, THRESHOLD, 10)
    bad_mid = mid[:2].tolist()
    wt_mid = with_typos(widths, bad_mid)
    a_mid, b_mid = ls_fit(lengths, wt_mid)
    print(f"   [typos moved to the middle: idx {bad_mid}, lengths {lengths[bad_mid].tolist()}] LS a={a_mid:.3f} b={b_mid:.3f} "
          f"(clean a={a0:.3f} b={b0:.3f})")
    ransac_stats("typos in the middle", lengths, wt_mid, bad_mid, THRESHOLD, N_TRIALS)
    wt_many = with_typos(widths, BAD_MANY)
    a2, b2 = ls_fit(lengths, wt_many)
    print(f"   [{len(BAD_MANY)} typos] LS a={a2:.3f} b={b2:.3f}")
    ransac_stats(f"{len(BAD_MANY)} typos", lengths, wt_many, BAD_MANY, THRESHOLD, N_TRIALS)

    w = full / n
    print(f"\n[how many trials: P(no all-correct pair in N trials) = (1 - w^2)^N, w = {full}/{n}]")
    print(f"   w^2 = {w ** 2:.4f}")
    for k in (1, 3, 10, 200):
        print(f"   N={k:3d}: {(1 - w ** 2) ** k:.2e}")

    print(f"\n[sklearn RANSACRegressor on the {n} records with 2 typos]")
    sk = RANSACRegressor(LinearRegression(), residual_threshold=THRESHOLD, random_state=0).fit(lengths.reshape(-1, 1), wt)
    print(f"   a={sk.estimator_.coef_[0]:.3f} b={sk.estimator_.intercept_:.3f} inliers={sk.inlier_mask_.sum()} "
          f"typos excluded={not sk.inlier_mask_[BAD].any()}")

    print("\n[exercise: 5 points A(0,0) B(1,1) C(2,2) D(3,3) E(2,8), threshold 0.5]")
    px = np.array([0.0, 1.0, 2.0, 3.0, 2.0]); pt = np.array([0.0, 1.0, 2.0, 3.0, 8.0])
    for name, (i, j) in {"AB": (0, 1), "AE": (0, 4), "DE": (3, 4)}.items():
        a = (pt[j] - pt[i]) / (px[j] - px[i]); b = pt[i] - a * px[i]
        inl = np.abs(a * px + b - pt) < 0.5
        print(f"   line through {name}: a={a:.1f} b={b:.1f} inliers={inl.sum()} {inl.astype(int).tolist()}")
    results = Counter()
    for s in range(SEEDS):
        a, b, inl = ransac_line(px, pt, 0.5, seed=s)
        results[(round(float(a), 4), round(float(b), 4), int(inl.sum()))] += 1
    print(f"   ransac_line over {SEEDS} seeds: {dict(results)}")
    a, b, inl = ransac_line_fixed(px, pt, 0.5, twins["P_x"])
    print(f"   display twin pairs {twins['P_x']}: a={a:.4f} b={b:.4f} inliers={inl.astype(int).tolist()}")


if __name__ == "__main__":
    main()
