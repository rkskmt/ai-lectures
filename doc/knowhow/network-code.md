# Changing the form of the network code

The decks share one form of the NumPy network: `nn`, a list with one dict per layer whose `W` has b as its last column, and the functions `weighted_sum`, `forward`, `backward` and `update` (why: [../code-design.md](../code-design.md); rows and columns: [../math.md](../math.md)). Nothing imports it from one place, because students copy it from the slides. A change to it is finished when all of these agree:

| Where | What to check |
|---|---|
| `nn-logistic.qmd`, `nn-multilayer.qmd`, `nn-deep.qmd`, `mnist-project.qmd`, `digit-app.qmd`, `digit-arena.qmd` | the code, and the sentences, captions and tables that name a variable or say what a function returns |
| the same decks | every 練習問題, its 解答例 and every 演習, worked through as in [../exercises.md](../exercises.md) |
| `pytorch-intro.qmd` | it quotes `backward` and compares its results with the NumPy code |
| `tools/explorer_export.py`, `tools/normalized_samples.py`, `tools/measure_*.py` | they repeat the decks' code |
| `explorer/digit-model.js` | it reads the `model.json` that `save_model` writes |
| `tools/nn_diagrams.py` | labels and shapes in the figures |
| `frozen/` | run `tools/freeze_cells.py <deck>.qmd` for each of these decks that has `frz-` cells ([tools/README.md](../../tools/README.md)) |
| `doc/` | the examples in `code-design.md`, `math.md`, `slide-clarity-rules.md`, `knowhow/explorer.md` and the description at the top of `measured-log.md` |

`grep -nE 'weighted_sum|make_nn|"delta"|"W"' *.qmd tools/*.py` lists the code.
