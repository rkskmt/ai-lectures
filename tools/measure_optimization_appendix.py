# Measures every number asserted in the two optimization reference decks,
# optimization-local-minima-appendix.qmd (ローカルミニマムの罠) and
# newton-method-appendix.qmd (Newton法), so that doc/measured-log.md can be
# written from this output and never from memory.
#
#   function : f(x) = 0.1x^4 - x^3 + 2x^2 + 1, the two-valley quartic both
#              decks use
#   GD       : x <- x - lr * f'(x), stop when |f'(x)| < 1e-6 (the decks' code)
#   Newton   : x <- x - f'(x) / f''(x), same stopping rule
#   safe     : Newton + descent-direction check + backtracking (the decks' code)
#   scipy    : scipy.optimize.minimize from the hilltop start x0 = 1.5
#
# Usage: python tools/measure_optimization_appendix.py    (from the repo root)

import numpy as np
from scipy.optimize import minimize


def f(x):
    return 0.1 * x**4 - x**3 + 2 * x**2 + 1


def fp(x):
    return 0.4 * x**3 - 3 * x**2 + 4 * x


def fpp(x):
    return 1.2 * x**2 - 6 * x + 4


def gd(x0, lr=0.1, tol=1e-6, max_iter=10000):
    x = x0
    hist = [x]
    for _ in range(max_iter):
        g = fp(x)
        if abs(g) < tol:
            break
        x = x - lr * g
        hist.append(x)
        if abs(x) > 1e6:
            break
    return x, hist


def newton(x0, tol=1e-6, max_iter=100):
    x = x0
    hist = [x]
    for _ in range(max_iter):
        g = fp(x)
        if abs(g) < tol:
            break
        x = x - g / fpp(x)
        hist.append(x)
    return x, hist


def newton_safe(x0, max_iter=100):
    x = x0
    for _ in range(max_iter):
        g = fp(x)
        if abs(g) < 1e-8:
            break
        h = fpp(x)
        d = -g / h if h != 0 else -g
        if g * d >= 0:
            d = -g
        step = 1.0
        while f(x + step * d) > f(x) - 1e-4 * step * abs(g * d):
            step /= 2
        x = x + step * d
    return x


# Stationary points: f'(x) = x (0.4x^2 - 3x + 4)
x_left = 0.0
x_top = (3 - np.sqrt(2.6)) / 0.8
x_right = (3 + np.sqrt(2.6)) / 0.8
print("== stationary points ==")
for name, x in [("left valley", x_left), ("hilltop", x_top), ("right valley", x_right)]:
    print(f"{name:12s} x = {x:.4f}  f = {f(x):.4f}  f'' = {fpp(x):.4f}")
infl = np.sort(np.roots([1.2, -6, 4]))
print("inflection points:", np.round(infl, 4))
print("GD stability bound 2/f''(right valley) =", round(2 / fpp(x_right), 4))

print("\n== GD, lr = 0.1 ==")
for x0 in [0.5, 5.5]:
    x, h = gd(x0)
    print(f"x0 = {x0}: {len(h) - 1} updates -> x = {x:.4f}, f = {f(x):.4f}; first steps",
          [round(v, 4) for v in h[:4]], "f' =", [round(fp(v), 4) for v in h[:3]])

print("\n== GD from x0 = 5.5, learning rate sweep ==")
for lr in [0.01, 0.05, 0.1, 0.2, 0.21, 0.22, 0.25]:
    x, h = gd(5.5, lr=lr, max_iter=5000)
    tail = [round(v, 3) for v in h[-4:]]
    print(f"lr = {lr:5}: {len(h) - 1:5d} updates, last x {tail}, final |f'| = {abs(fp(x)):.2e}")

print("\n== Newton vs GD (lr 0.1), iterations to |f'| < 1e-6 ==")
for x0 in [0.5, 5.5, 7.0, -1.0]:
    xn, hn = newton(x0)
    xg, hg = gd(x0)
    print(f"x0 = {x0}: Newton {len(hn) - 1} -> {xn:.4f} | GD {len(hg) - 1} -> {xg:.4f}")
    print("   Newton path", [round(v, 6) for v in hn])
    print("   |x - x*| along Newton path", [f"{abs(v - xn):.1e}" for v in hn])

print("\n== Newton from the hillside x0 = 1.5 ==")
xn, hn = newton(1.5)
print("path", [round(v, 4) for v in hn], "f'(1.5) =", round(fp(1.5), 4),
      "f''(1.5) =", round(fpp(1.5), 4), "first step =", round(-fp(1.5) / fpp(1.5), 4))

print("\n== Newton from x0 = 4.0 ==")
xn, hn = newton(4.0)
print("path", [round(v, 4) for v in hn], "f'(4) =", fp(4.0), "f''(4) =", fpp(4.0),
      "first step =", -fp(4.0) / fpp(4.0))

print("\n== basins over 200 starts in [-1.5, 7.5] ==")
starts = np.linspace(-1.5, 7.5, 200)


def label(x):
    for name, ref in [("L", x_left), ("T", x_top), ("R", x_right)]:
        if abs(x - ref) < 0.5:
            return name
    return "?"


def runs(labels):
    out = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((labels[start], round(starts[start], 3), round(starts[i - 1], 3)))
            start = i
    return out


print("GD    ", runs([label(gd(s)[0]) for s in starts]))
print("Newton", runs([label(newton(s)[0]) for s in starts]))
print("safe  ", runs([label(newton_safe(s)) for s in starts]))
print("safe from 1.5 ->", round(newton_safe(1.5), 4), " from 4.0 ->", round(newton_safe(4.0), 4))

print("\n== scipy.optimize.minimize from x0 = 1.5 ==")
for method in ["BFGS", "Newton-CG", "trust-exact"]:
    kw = {}
    if method != "BFGS":
        kw["jac"] = lambda v: np.array([fp(v[0])])
        kw["hess"] = lambda v: np.array([[fpp(v[0])]])
    res = minimize(lambda v: f(v[0]), [1.5], method=method, **kw)
    print(f"{method:12s} x = {res.x[0]:.4f}  f = {res.fun:.4f}")

print("\n== starting points chosen for the multi-start slide ==")
for x0 in [0, 2, 6]:
    x, h = gd(float(x0))
    print(f"x0 = {x0}: {len(h) - 1} updates -> x = {x:.4f}, f = {f(x):.4f}")
x0_grid = np.linspace(-1, 7, 9)
print("grid starts", x0_grid)
print("grid ends  ", [round(gd(s)[0], 4) for s in x0_grid])

print("\n== MNIST network size (mnist-project: 784 -> 128 -> 10) ==")
n = 784 * 128 + 128 + 128 * 10 + 10
print("parameters", n, " second derivatives n^2 =", n * n,
      " bytes as float64 =", n * n * 8)

print("\n== exercise g(x) = x^4 - 8x^2 + 3x, lr 0.01 ==")


def gprime(x):
    return 4 * x**3 - 16 * x + 3


def g(x):
    return x**4 - 8 * x**2 + 3 * x


for x0 in [-3.0, 0.0, 3.0]:
    x = x0
    for _ in range(10000):
        gr = gprime(x)
        if abs(gr) < 1e-6:
            break
        x = x - 0.01 * gr
    print(f"x0 = {x0}: x = {x:.4f}, g = {g(x):.4f}")

print("\n== random-restart display (20 starts drawn once, written into the deck) ==")
draw = np.round(np.random.default_rng(2026).uniform(-1, 7, 20), 2)
print("starts", list(draw))
ends = [gd(s)[0] for s in draw]
print("left", sum(abs(e - x_left) < 0.5 for e in ends), "right", sum(abs(e - x_right) < 0.5 for e in ends))
best = int(np.argmin([f(e) for e in ends]))
print("best start", draw[best], "->", round(ends[best], 4))

print("\n== learning rates 0.1 and 0.25 in both valleys (max 300 updates) ==")
for x0 in [0.5, 5.5]:
    for lr in [0.1, 0.25]:
        x, h = gd(x0, lr=lr, max_iter=300)
        print(f"x0 = {x0}, lr = {lr}: {len(h) - 1} updates, last x {[round(v, 3) for v in h[-3:]]}")
print("f'' at the valleys:", fpp(x_left), round(fpp(x_right), 4), " 1/f'':", 1 / fpp(x_left), round(1 / fpp(x_right), 4))
print("parabola at x0 = 7:", "f'(7) =", fp(7.0), "f''(7) =", fpp(7.0), "next =", 7.0 - fp(7.0) / fpp(7.0))
