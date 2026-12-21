# Code cells

Error-handling rules for all code: [error-handling.md](error-handling.md). Structure, names and comments of student-visible code: [code-design.md](code-design.md). Frozen cells and the figure limit: [tools/README.md](../tools/README.md).

- Code cells use `jupyter: python3`
- **NumPy is the only library the course asks students to install up front.** The course is meant to be followed with NumPy alone.
   - Where student-visible code first needs another library in a deck, its `import` line says how to get it: `import matplotlib.pyplot as plt    # pip install matplotlib` (likewise `scikit-learn`, `pillow`). A task that needs one and shows no code says so in step 0.
   - A cell that defines something later student code uses does not draw: put the plot in a hidden cell, or in a separate reference cell.
- **Assume students run Python in VSCode as normal `.py` scripts, not notebooks.** Code examples must be copy-pasteable into a Python file and still show the intended output.
- **Student-visible code must run when copied in slide order into a Python script.** Cells may reuse imports, data, and functions from earlier student-visible cells; each cell does not need to be self-contained. Student-visible code must not depend on definitions that appear only in hidden authoring cells (`echo: false`). Verify the student-visible cells in order, including `eval: false` cells, without executing hidden cells.
- **From the 2D classification lecture on, student-visible data is a feature matrix `X` (one row = one data point, e.g. one fish's `[輝度, 重さ]`) and labels `y`.** `classification-2d-boundaries.qmd` introduces this form; decks before it keep one array per feature. Do not rebuild `X` from per-feature arrays (`np.column_stack`) in a later deck: define `X` and `y` directly. Exception: `clustering-kmeans.qmd` holds two 1-D arrays on purpose, because its hand-written k-means works per coordinate (see `doc/measured-log.md`).
- **`eval: false` cells (解答例) are never executed at render — run them manually before shipping** (including network-dependent solutions).
- **String literals in student-visible code use double quotes** (`"accuracy"`, `{"User-Agent": "..."}`). Inside f-string braces keep single quotes for Python <3.12 compatibility (`f"{d['title']}"`); genuine Python repr output shows singles — leave real output as-is.
