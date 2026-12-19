# Measures every number asserted in dimensionality-pca.qmd (次元削減と PCA), so that
# doc/measured-log.md can be written from this output and never from memory.
#
#   data : Iris (sklearn.datasets.load_iris) and the 8x8 handwritten digits
#          (sklearn.datasets.load_digits), both bundled with scikit-learn
#   PCA  : eigenvalues of the covariance matrix (np.linalg.eigh, divided by
#          n - 1), the same computation as the deck; checked against sklearn
#
# Usage: python tools/measure_dimensionality_pca.py    (from the repo root)

from itertools import combinations

import numpy as np
from sklearn.datasets import load_digits, load_iris
from sklearn.decomposition import PCA


def pca_eig(Z):
    Zc = Z - Z.mean(axis=0)
    C = Zc.T @ Zc / (len(Zc) - 1)
    lam, V = np.linalg.eigh(C)
    order = np.argsort(lam)[::-1]
    return lam[order], V[:, order].T    # one row per principal component, as in the deck


def standardize(Z):
    return (Z - Z.mean(axis=0)) / Z.std(axis=0)


iris = load_iris()
X, y = iris.data, iris.target
print("[iris]", X.shape, iris.feature_names, "targets", iris.target_names, np.bincount(y))
print("   correlation matrix:\n", np.corrcoef(X.T).round(3))
print("   ranges:", [(c.min(), c.max()) for c in X.T])

print("\n[petal length / width, standardized]")
P = standardize(X[:, 2:4])
lam, V = pca_eig(P)
print("   eigenvalues", lam.round(4), "ratio", (lam / lam.sum()).round(4), "vectors\n", V.round(4))
thetas = np.radians(np.arange(0, 181))
pv = np.array([np.var(P @ np.array([np.cos(t), np.sin(t)]), ddof=1) for t in thetas])
print(f"   brute force: max {pv.max():.4f} at {np.degrees(thetas[pv.argmax()]):.0f} deg, "
      f"min {pv.min():.4f} at {np.degrees(thetas[pv.argmin()]):.0f} deg")
a_ls, b_ls = np.polyfit(P[:, 0], P[:, 1], 1)
print(f"   least squares slope {a_ls:.4f}, PC1 slope {V[0, 1] / V[0, 0]:.4f}")

print("\n[iris, 4 features standardized]")
Xs = standardize(X)
lam4, V4 = pca_eig(Xs)
r4 = lam4 / lam4.sum()
print("   ratio", r4.round(4), "cumulative", np.cumsum(r4).round(4))
print("   components (rows = PC):\n", V4.round(2))
sk = PCA(n_components=4).fit(Xs)
print("   sklearn ratio", sk.explained_variance_ratio_.round(4), "variance", sk.explained_variance_.round(4), "eig", lam4.round(4))

print("\n[iris, 4 features unscaled]")
lamu, Vu = pca_eig(X)
ru = lamu / lamu.sum()
print("   ratio", ru.round(4), "cumulative", np.cumsum(ru).round(4))
print("   components (rows = PC):\n", Vu.round(2))
print("   feature variances", X.var(axis=0, ddof=1).round(3))

print("\n[iris, every 3-feature subset standardized]")
for idx in combinations(range(4), 3):
    l3, _ = pca_eig(standardize(X[:, list(idx)]))
    print("   ", [iris.feature_names[i] for i in idx], (l3 / l3.sum()).round(4))

print("\n[iris, 2-D projection: setosa separated?]")
Z = Xs @ V4[:2].T
for k in range(3):
    print(f"   class {k} PC1 range {Z[y == k, 0].min():.2f} .. {Z[y == k, 0].max():.2f}")

print("\n[digits]")
dg = load_digits()
D, yd = dg.data, dg.target
print("   shape", D.shape, "value range", D.min(), D.max(), "constant pixels", int(np.sum(D.std(axis=0) == 0)))
lamd, Vd = pca_eig(D)
lamd = np.clip(lamd, 0, None)
rd = lamd / lamd.sum()
cd = np.cumsum(rd)
print("   first ratios", rd[:5].round(4), "PC1+PC2", cd[1].round(4))
for p in (0.5, 0.8, 0.9, 0.95, 0.99):
    print(f"   components for {p:.0%}: {int(np.argmax(cd >= p)) + 1}")
skd = PCA().fit(D)
print("   sklearn first ratios", skd.explained_variance_ratio_[:5].round(4))

print("\n[brute force count]")
print("   4-D directions at 1 degree: about", 180 * 180 * 360 // 2)
print("   64-D: 63 angles, 180^63 = 10^%.1f" % (63 * np.log10(180)))
