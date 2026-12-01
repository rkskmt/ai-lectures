# Writes data/moons.csv: the two-class "moons" points the neural-network
# decks train on (nn-logistic.qmd, nn-multilayer.qmd, nn-backprop.qmd).
#
# The points are drawn from random numbers, so they are generated once here
# and committed as values. The decks read the CSV; nothing a student runs
# regenerates the data, and a later scikit-learn version cannot change it.
#
#   make_moons(n_samples=200, noise=0.1, random_state=42), rounded to
#   3 decimals, columns x1, x2, y (y: 0 or 1), ASCII header.
#
# Usage (repo root): python tools/make_moons_data.py
# Rerunning must reproduce the committed file byte for byte. If it does not
# (the generator changed), keep the committed file: the measured numbers in
# doc/measured-log.md belong to it.

from pathlib import Path

import numpy as np
from sklearn.datasets import make_moons

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "moons.csv"


def main():
    X, y = make_moons(n_samples=200, noise=0.1, random_state=42)
    X = np.round(X, 3) + 0.0   # + 0.0 turns -0.0 into 0.0
    lines = ["x1,x2,y"]
    for (x1, x2), label in zip(X, y):
        lines.append(f"{x1:.3f},{x2:.3f},{int(label)}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(X)} rows, "
          f"class 0: {int(np.sum(y == 0))}, class 1: {int(np.sum(y == 1))}")
    print(f"x1 range {X[:, 0].min():.3f} .. {X[:, 0].max():.3f}, "
          f"x2 range {X[:, 1].min():.3f} .. {X[:, 1].max():.3f}")


if __name__ == "__main__":
    main()
