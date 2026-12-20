# Figures

## Matplotlib

- **Figure text is English** ([language.md](language.md)), in hidden cells too. No deck imports a Japanese font package, so a figure on a slide has the font the student's own run shows.
- The size and color limit of displayed figures (`tools/fig_cap.py`): [tools/README.md](../tools/README.md)

## Sizing

- **Figure/image sizing: `#| out-width` and pixel `width` attributes do NOT work.** Shrink figures with `#| classes: fig-small` (max-height 300px) / `fig-medium` (400px) on the cell, or wrap in `::: {.fig width="60%"}`. Why: [knowhow/figure-sizing.md](knowhow/figure-sizing.md).
