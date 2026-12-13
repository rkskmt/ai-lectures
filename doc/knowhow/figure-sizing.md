# Why `out-width` and pixel widths do not change a figure's size

What to write instead: [../figures.md](../figures.md) §Sizing.

- The theme's `.reveal img { width: auto; height: auto }` (custom.css) overrides HTML width/height attributes, so Quarto's `out-width` silently renders at natural size.
- With `::: {.fig width="60%"}`, figscale.lua moves a *percentage* width onto the img as an inline style, which does win over the theme CSS.
