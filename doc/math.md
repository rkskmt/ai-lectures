# Math

## Notation

The decks write symbols as in this table. The explanation for students sits in the deck that first uses each form: typeface, subscripts, data numbers, transpose and broadcasting in [notation.qmd](../notation.qmd) (its `#peek-notation` sums up only what that deck covers), layer numbers in `nn-multilayer.qmd#peek-two-layer-structure`, the Greek `delta` of a hidden layer in `nn-multilayer.qmd#peek-relu-derivative`. A slide that uses a form for the first time in its deck links to that explanation with a peek (`#peek-scalar-vector-matrix`, `#peek-index-position`, `#peek-transpose`, `#peek-broadcasting`).

| What is told apart | Form | Example |
|---|---|---|
| one number (scalar) | thin lowercase | $w_1$, $b$, $z$, $p$, $\ell$ |
| the number of data points, the mean Loss over them (scalars) | calligraphic capital (`\mathcal{N}`, `\mathcal{L}`) | $\mathcal{N}$, $\mathcal{L}$ |
| a list of numbers (vector) | double-struck lowercase (`\mathbb{w}`), elements written one below the other | $\mathbb{x}$, $\mathbb{w}$, $\mathbb{b}$ |
| a table of numbers (matrix) | capital | $X$, $W$, $Z$, $H$, $P$, $Y$ |
| which feature, node or class | lower right | $x_1$, $h^{[1]}_2$, $z_k$ |
| which connection | lower right, receiving node first | $w^{[1]}_{12}$: into node 1 from input 2 |
| which data point | upper right, round brackets | $x^{(i)}$, $\ell^{(i)}$ |
| which layer | upper right, square brackets | $W^{[1]}$, $\mathbb{b}^{[1]}$, $h^{[1]}_1$, $\delta^{[2]}$ |

- **One quantity has one symbol in figures, equations, captions, tables and exercises.** A figure that says $h_1$ beside an equation that says $h^{[1]}_1$ shows the student two things.
- **From the slide that introduces layer numbers on, every quantity of a layer carries its number**, also where the network has only one hidden layer: $h^{[1]}_1$, $z^{[1]}_1$, $w^{[2]}_1$. A slide that stays inside one layer may drop the number after saying so (`mnist-project.qmd`: 「ここからは出力層の重み付き和 $z^{[2]}_k$ を、softmax の入力として $z_k$ と書く」).
- Why layer and data numbers are at the upper right: a layer number at the lower right ($W_1$) puts a second meaning where $w_1$, the weight on $x_1$, has its element number.

### Rows and columns

- **A data table has one row per data point, in equations and in code.** $X$ has the shape of the CSV; for one node, $\mathbb{z} = X\mathbb{w} + b$ and `z = X @ w + b` (`notation.qmd#peek-read-logistic`). The one-hot labels `Y` and every table a function returns to the student follow it: `predict` gives one row per image, `np.linalg.eigh`'s eigenvectors are transposed on receipt so that one row is one principal component. Hidden figure cells follow it too (grid points stacked with `np.column_stack`).
- **Inside a network, one column is one data point.** $W$ has one row per node, so one data point gives $\mathbb{z} = W\mathbb{x} + \mathbb{b}$ and a batch gives $Z = WX^{\mathsf T} + \mathbb{b}$; $Z$, $H$, $P$ and $\delta$ then have one column per data point. Transpose where a table enters or leaves the network, and nowhere else: `forward(nn, Xb.T)`, `P - Y.T`, `return forward(nn, X.T).T`. The slide that first passes a batch explains the $X^{\mathsf T}$ (`nn-deep.qmd#peek-stack-data`); later code says it in a comment (`# Xb.T：1列が1データ`).
- **In code, a vector is a 1-D array** (`w`, `x`, `y`). Labels of shape (N, 1) minus an output of shape (1, N) give an (N, N) array without an error.
- **In network code b is the last column of `W`** (the last element of `w` in `nn-logistic.qmd`): the weight on an input that is always 1 (`logistic-regression.qmd#peek-bias-as-input`). Equations keep $W$ and $\mathbb{b}$ apart, so a slide that puts an equation beside the code says which part of the code's `W` it means. `logistic-regression.qmd` and `notation.qmd` hold `w` and `b` separately, and `pytorch-intro.qmd` holds `W1` and `b1` as `nn.Linear` does.

### Typeface

The typeface says what the quantity is in mathematics, not how many dimensions the array has.

- The input, weighted sums and outputs of one data point are vectors: $\mathbb{x}$, $\mathbb{z}^{[1]}$, $\mathbb{h}^{[1]}$. The capitals $X$, $Z$, $H$, $P$ start where data points are stacked; before that they would call a vector a matrix.
- With one output node, its weighted sum, output and bias are scalars: $z^{[2]}$, $p$, $b^{[2]}$. Its weights stay a matrix of one row, $W^{[2]} = (w^{[2]}_1\ \ w^{[2]}_2)$, because $W$ has the shape of the layer.
- A sum of different shapes ($X\mathbb{w} + b$, $WX^{\mathsf T} + \mathbb{b}$) is shorthand for copying the smaller one until the shapes match (broadcasting); a vector is added to every column of a matrix. `notation.qmd` defines the shorthand before any deck uses it.
- $\mathcal{N}$ and $\mathcal{L}$ are calligraphic to keep these capitals apart from matrices. They are used from `notation.qmd` on; earlier decks keep the thin $N$ and $L$.
- Greek letters have no double-struck form, so a vector or matrix of them is thin too ($\delta^{[1]}$).
- The learning rate is $\alpha$ in equations and `lr` in code.

## LaTeX and fonts

- **MathJax `\vec{}` height fix:** `\vec{a}` and `\vec{b}` render at different heights because `b` has an ascender. Use `\vec{\vphantom{b}a}` to match the arrow height of shorter letters to `b`.
- **Double-struck letters (`\mathbb{w}`)** render for small letters too, from a font cleanslidekit ships (MathJax v2's own fonts hold capitals only). In a D2 label write the same `\mathbb{w}`: the vendored d2 filter (local patch 3 in `_extensions/data-intuitive/d2/d2.lua`) turns it into the Unicode letter and embeds cleanslidekit's font in the SVG, because d2 drops every letter past U+FFFF from the fonts it embeds. Unicode has no superscript square brackets, so a layer number in a D2 label is written `W<sup>[1]</sup>` in a Markdown label.
- **LaTeX backslash-loss check:** slide math loses its backslashes (`\alpha`→`alpha`, `\dfrac`→`dfrac`) when the text passes through a write path that interprets escapes, such as a shell heredoc. After touching any math run
  `grep -nE '(^|[^\\a-zA-Z])(dfrac|qquad|quad|underbrace|mathbf|mathrm|leftarrow|infty|therefore)([^a-zA-Z]|$)' *.qmd`
  (these commands never appear in prose/code, so any hit is a broken formula). Greek letters (`alpha` etc.) cannot be grepped globally because matplotlib code uses `alpha=`. For those, eyeball the `$...$` spans and the rendered slide.
