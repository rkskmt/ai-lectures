# Build

```bash
quarto preview --port 4321   # local dev server (fixed port)
quarto render                # build to _site/
```

Frozen output (rendering never downloads data or trains a model): [tools/README.md](../tools/README.md).

**Keep the project folder small.** Quarto walks every folder of the project except `_`- and `.`-prefixed ones on each render, even when rendering one file: an unused local MathJax copy (`libs/`, 32,000 files) once added about 18 s to every render. Put downloads and tools outside the project or in a `_`-prefixed folder. `execute: daemon: true` in `_quarto.yml` keeps each deck's kernel alive for 300 s, so rendering the same deck again after an edit skips the kernel start (several seconds on Windows).

## Self-contained, reproducible builds

Each repo must build from a **fresh clone** on any machine with nothing more than `conda env create -f environment.yml` + `quarto render` (on Windows, `python setup.py` in place of `conda env create`: conda cannot extract the conda-forge `d2` package there without symlink privilege, so `setup.py` installs `d2` from its release). Do **not** rely on globally-installed tools or on running `quarto add` after cloning.

- **Commit `_extensions/`** — Quarto extensions are vendored, not regenerated. Never gitignore `_extensions/`, or a fresh clone fails to build.
- **Declare every build-time tool in `environment.yml`** — e.g. the `d2` CLI (used by the quarto-d2 diagram filter) is a `conda-forge` dependency, not a global install.
