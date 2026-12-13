# Math

- **MathJax `\vec{}` height fix:** `\vec{a}` and `\vec{b}` render at different heights because `b` has an ascender. Use `\vec{\vphantom{b}a}` to match the arrow height of shorter letters to `b`.
- **Double-struck letters (`\mathbb{w}`)** render for small letters too, from a font cleanslidekit ships (MathJax v2's own fonts hold capitals only). In a D2 label write the same `\mathbb{w}`: the vendored d2 filter (local patch 3 in `_extensions/data-intuitive/d2/d2.lua`) turns it into the Unicode letter and embeds cleanslidekit's font in the SVG, because d2 drops every letter past U+FFFF from the fonts it embeds.
- **LaTeX backslash-loss check:** slide math loses its backslashes (`\alpha`→`alpha`, `\dfrac`→`dfrac`) when the text passes through a write path that interprets escapes, such as a shell heredoc. After touching any math run
  `grep -nE '(^|[^\\a-zA-Z])(dfrac|qquad|quad|underbrace|mathbf|mathrm|leftarrow|infty|therefore)([^a-zA-Z]|$)' *.qmd`
  (these commands never appear in prose/code, so any hit is a broken formula). Greek letters (`alpha` etc.) cannot be grepped globally because matplotlib code uses `alpha=`. For those, eyeball the `$...$` spans and the rendered slide.
