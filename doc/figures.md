# Figures

## Matplotlib

- **Whenever using matplotlib, `import japanize_matplotlib`** — even if the current plot has no Japanese text, for consistency.
- **Do not use `rcParams['font.family']`** for Japanese — it never works reliably. `japanize_matplotlib` is the only reliable approach.
- The size and color limit of displayed figures (`tools/fig_cap.py`): [tools/README.md](../tools/README.md)

## Sizing

- **Figure/image sizing: `#| out-width` and pixel `width` attributes do NOT work.** Shrink figures with `#| classes: fig-small` (max-height 300px) / `fig-medium` (400px) on the cell, or wrap in `::: {.fig width="60%"}`. Why: [knowhow/figure-sizing.md](knowhow/figure-sizing.md).
