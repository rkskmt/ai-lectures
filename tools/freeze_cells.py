# Runs a deck's Python cells once, in slide order, and saves the output of
# its frozen cells, so that rendering the deck never trains or samples.
#
# A frozen cell is a cell that trains, samples or draws from a trained model.
# It carries
#
#     #| eval: false
#     #| label: frz-<name>
#
# Quarto shows its code (if echo: true) but does not run it. The deck shows
# the saved output instead:
#   - printed text: a hidden cell right after it, marked `# frozen display`,
#     runs `print(frozen["frz-<name>"], end="")` (`frozen` is loaded by a
#     hidden `# frozen display` cell near the top of the deck);
#   - figures: an image `<OUT>/<deck>-frz-<name>-<n>.png` placed after it.
#     It is saved through fig_cap.py (Full HD, 256 colors). A figure that
#     already has an image keeps that pixel size, so the slide does not change.
#
# This script runs every cell Quarto would run plus the frozen ones, in order
# and in one namespace, exactly as a student who copies the slides top to
# bottom would, and with --write saves
#
#     <OUT>/<deck>.json              {label: printed text} (if any frozen cell prints)
#     <OUT>/<deck>-<label>-<n>.png   figures drawn by frozen cells
#     <OUT>/<deck>.npz               arrays named in ARRAYS below (if any)
#     <OUT>/<deck>.source            hash of the source of that output
#
# Cells marked `# frozen display` are skipped (they read these files), and so
# are other `eval: false` cells (解答例, take-home code), as at render.
#
# Whether the saved output is current is decided from its source, never by
# running the deck again and comparing: the same code does not give the same
# bytes everywhere (another matplotlib version lays text out a pixel or two
# differently, which changes a figure's size; a cell that draws random numbers
# without a seed prints other numbers on every run). The source is the code
# this script runs, up to the last frozen cell, compared as a syntax tree so
# that comments (the #| options included), blank lines and spacing do not
# count, plus every file git tracks whose path that code names as a string
# literal ("data/moons.csv", "data/model.json"), by its git blob id, which
# does not depend on line-ending conversion. The syntax tree's form is
# Python's own, so every machine must run the Python version environment.yml
# pins. Not covered: files git does not track (data/mnist.npz, a fixed
# download), paths built at run time, and library versions.
#
# Usage (repo root):
#   python tools/freeze_cells.py <deck>.qmd          tell whether the source changed;
#                                                    if so, run and list what would change
#   python tools/freeze_cells.py <deck>.qmd --write  if the source changed, run and save
# Then check the slide text against the new output. To run a deck again
# although its source did not change (a library update), delete
# <OUT>/<deck>.source first.

import argparse
import ast
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import fig_cap  # noqa: E402  (same directory as this script)

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("frozen")   # relative to ROOT; the deck refers to it the same way

# Arrays a deck's hidden display cells need from the run's namespace:
# {deck: {name: function(namespace) -> array}}.
ARRAYS = {}

MARKER = "# frozen display"


def cells(text):
    """Yield (options, source) for every ```{python} cell of a qmd's text."""
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        if re.match(r"^```\{python\}\s*$", lines[i]):
            j = i + 1
            while lines[j] != "```":
                j += 1
            body = lines[i + 1:j]
            opts = {}
            for line in body:
                m = re.match(r"^#\|\s*([\w-]+):\s*(.*?)\s*$", line)
                if m:
                    opts[m.group(1)] = m.group(2).strip('"')
            yield opts, "\n".join(body)
            i = j
        i += 1


def plan(text):
    """Yield (frozen label or None, source) for every cell this script runs, in order."""
    for opts, src in cells(text):
        label = opts.get("label", "")
        frozen_cell = opts.get("eval") == "false" and label.startswith("frz-")
        if (opts.get("eval") == "false" and not frozen_cell) or MARKER in src:
            continue
        yield (label if frozen_cell else None), src


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout


def worktree_blobs(names):
    """{path: blob id} for each name that is a file git tracks, as committing it now would store it."""
    tracked = set(git("ls-files", "-z").split("\0")[:-1])    # the list ends with a NUL
    paths = sorted(n for n in names if n in tracked)
    if not paths:
        return {}
    return dict(zip(paths, git("hash-object", "--", *paths).split()))


def source_hash(text, stem, blobs):
    """Hash of what a deck's saved output depends on (see the header).

    `blobs(names)` gives {path: blob id} for the names that are tracked files.
    """
    steps = list(plan(text))
    frozen_at = [i for i, (label, _) in enumerate(steps) if label]
    if not frozen_at:
        raise ValueError(f"{stem}: no frz- cell")
    # Cells after the last frozen one change nothing that is saved, unless the
    # deck saves arrays, which are taken from the namespace after every cell.
    end = len(steps) if ARRAYS.get(stem) else frozen_at[-1] + 1
    digest = hashlib.sha256()
    names = set()
    for label, src in steps[:end]:
        tree = ast.parse(src)
        digest.update(f"{label or ''}\n{ast.dump(tree)}\n".encode("utf-8"))
        names |= {node.value for node in ast.walk(tree)
                  if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    for path, blob in sorted(blobs(names).items()):
        digest.update(f"{path} {blob}\n".encode("utf-8"))
    return digest.hexdigest()


def same_file(new, old):
    """Whether a text or array file holds the same content, ignoring how it was encoded."""
    if new.suffix == ".npz":
        with np.load(new) as a, np.load(old) as b:
            return set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)
    return new.read_bytes() == old.read_bytes()


def report(staged, saved, names):
    """Print how each produced file compares with the saved one."""
    for name in names:
        old = saved / name
        if not old.exists():
            state = "new"
        elif name.endswith(".png"):
            state = "drawn"    # figures are not compared: see the header
        else:
            state = "same" if same_file(staged / name, old) else "changed"
        detail = ""
        if state == "changed" and name.endswith(".json"):
            before = json.loads(old.read_text(encoding="utf-8"))
            after = json.loads((staged / name).read_text(encoding="utf-8"))
            detail = "  (" + ", ".join(sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))) + ")"
        print(f"{state:8}{(OUT / name).as_posix()}{detail}")


def freeze(deck, write):
    path = ROOT / deck
    stem = path.stem
    text = path.read_text(encoding="utf-8")
    saved = ROOT / OUT
    saved.mkdir(parents=True, exist_ok=True)
    record = saved / f"{stem}.source"
    source = source_hash(text, stem, worktree_blobs)
    if record.exists() and record.read_text(encoding="utf-8").strip() == source:
        print(f"{deck}: source unchanged since the output was saved; nothing to run")
        return
    print(f"{deck}: " + ("source changed since the output was saved" if record.exists()
                         else f"no {(OUT / record.name).as_posix()} yet"))

    ns = {"__name__": "__main__"}
    texts = {}
    current = {"label": None, "n": 0}
    produced = []

    with tempfile.TemporaryDirectory() as temp:
        staged = Path(temp)
        # The saved images come along so that fig_cap keeps their pixel size.
        for image in saved.glob(f"{stem}-frz-*.png"):
            shutil.copyfile(image, staged / image.name)

        def show(*args, **kwargs):
            if current["label"]:
                for num in plt.get_fignums():
                    current["n"] += 1
                    name = f"{stem}-{current['label']}-{current['n']}.png"
                    fig_cap.save_figure(plt.figure(num), staged / name)
                    produced.append(name)
            plt.close("all")

        plt.show = show
        for label, src in plan(text):
            current.update(label=label, n=0)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f"{deck}:{label or 'cell'}", "exec"), ns)
            plt.show()
            if label:
                if label in texts:
                    raise ValueError(f"{deck}: label {label} used twice")
                texts[label] = buf.getvalue()
                print(f"--- {label}\n{buf.getvalue()}", end="")
        if any(texts.values()):    # a deck whose frozen cells only draw has no text to show
            (staged / f"{stem}.json").write_text(json.dumps(texts, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            produced.append(f"{stem}.json")
        arrays = {name: f(ns) for name, f in ARRAYS.get(stem, {}).items()}
        if arrays:
            np.savez_compressed(staged / f"{stem}.npz", **arrays)
            produced.append(f"{stem}.npz")

        report(staged, saved, produced)
        if write:
            for name in produced:
                shutil.copyfile(staged / name, saved / name)
            record.write_text(source + "\n", encoding="utf-8")
            print(f"saved {len(produced)} file(s) and {(OUT / record.name).as_posix()}")
        else:
            print("nothing saved: add --write to save the output and its source hash")


if __name__ == "__main__":
    # One deck per process: a deck renders in a fresh kernel, and torch/numpy
    # global RNG state or imported modules must not carry over from another deck.
    parser = argparse.ArgumentParser(description="Run a deck's frozen cells if their source changed, and save their output.")
    parser.add_argument("deck", help="<deck>.qmd")
    parser.add_argument("--write", action="store_true", help="save the output; without it nothing is saved")
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    freeze(args.deck, args.write)
