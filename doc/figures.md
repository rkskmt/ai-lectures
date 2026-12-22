# Figures

## Matplotlib

- **Figure text is English** ([language.md](language.md)), in hidden cells too. No deck imports a Japanese font package, so a figure on a slide has the font the student's own run shows.
- The size and color limit of displayed figures (`tools/fig_cap.py`): [tools/README.md](../tools/README.md)

## Neural network figures

Drawn by `tools/nn_diagrams.py`, not in D2; how to run it: [tools/README.md](../tools/README.md#nn-diagrams).

- **The Forward and the Backward figure of a network have the same geometry.** A parameter enters at a junction in green; its gradient leaves at the same junction in red. The student finds the gradient of $w^{[1]}_{12}$ where $w^{[1]}_{12}$ was.
- **A red arrow is labelled with the derivative by the value it leads back to**: $\partial\ell/\partial p$, $\partial\ell/\partial\mathbb{h}^{[1]}$, $\partial\ell/\partial W^{[1]}$. Do not label it with only part of the calculation that follows: $(W^{[2]})^{\mathsf T}\delta^{[2]}$ on an arrow into a hidden node reads as that node's $\delta^{[1]}$, and the derivative of the activation function is lost.
- **Symbols are those of the equations**, layer numbers included ([math.md](math.md)).
- The caption says what each kind of arrow stands for, by position as well as by colour (「縦の赤い矢印：重みとバイアスに対する勾配」).

## Sizing

- **Figure/image sizing: `#| out-width` and pixel `width` attributes do NOT work.** Shrink figures with `#| classes: fig-small` (max-height 300px) / `fig-medium` (400px) on the cell, or wrap in `::: {.fig width="60%"}`. Why: [knowhow/figure-sizing.md](knowhow/figure-sizing.md).
