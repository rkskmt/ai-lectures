# CLAUDE.md

This repository is public. Keep this file and `doc/` to rules and their technical reasons; leave out dates, history, who decided, and anything specific to one author's machine or tools.

## Project Overview

Quarto-based AI lecture website ("AI Lectures"). Slide decks for machine learning topics, written in Japanese.

## Tech Stack

- **Quarto** website project; slides use the vendored **cleanslidekit-revealjs** extension (theme.scss + custom.css + UI JS + Lua filters, in `_extensions/rkskmt/cleanslidekit/`)
- **Python 3** via Jupyter kernel for code cells
- **MathJax** for math rendering
- **D2** (quarto-d2) for diagrams
- Extensions: `cleanslidekit`, `d2`, `qmd-web` (all vendored; `qmd-web` lets the qmd web editor follow and live-update the published decks). Click-to-zoom images use Quarto's built-in lightbox (`lightbox: auto`; built in since Quarto 1.4, so the old `quarto-ext/lightbox` extension is not needed)

## Structure

- `_quarto.yml` — site config and resources
- `_metadata.yaml` — shared slide format settings (`cleanslidekit-revealjs` format + `d2` filter + `lightbox: auto`)
- `*.qmd` — lecture content files
- `index.qmd` — top-level listing of lectures
- `imgs/` — image assets
- `_extensions/` — Quarto extensions

## Language

- Content is written in **Japanese**
- Code comments and commit messages are in **English**
- **English/Japanese mix in slides — intentional, not a defect:**
  - Explanatory prose, annotations, and callouts: **Japanese**. Japanese data/column names stay Japanese where natural. The exception is printed tables, which are ASCII-only (see Conventions).
  - **Key technical terms get English alongside Japanese at first appearance** (e.g. 過学習（overfitting）, 固有値（eigenvalue）). This is a feature — students must learn the English. When auditing, **add the English where a term first appears without it** (this is worth a dedicated inspection pass).
  - **Capitalisation of the English:** in a slide heading (`##`) or a box headline that names a method, the English is in Title Case (`## 過学習（[Overfitting]{.en}）`, `[k-Nearest Neighbors]{.en}`); in body text it is lowercase like any English common noun (`最近傍（[nearest neighbor]{.en}）`), except expansions of an acronym (`[Area Under the Curve]{.en}`). A variable keeps its case (`k-fold`, `k-Nearest`).
  - **Standard English in matplotlib figures is fine — leave it.** Axis/label/title text that is itself a term a student should know (e.g. `Iteration Trajectory`, `inertia`, `Convergence Point`) is good exposure; do not Japanize it just for uniformity. Use Japanese in figures only when the text is *explanation* aimed at understanding, not a term.

## Teaching Philosophy

Use Python as the vehicle, but frame concepts as broadly as possible. Where a concept is universal (e.g., iteration, container, method), note that it exists across languages. Prefer language-agnostic expressions alongside Python-specific ones.

## Matplotlib

- **Whenever using matplotlib, `import japanize_matplotlib`** — even if the current plot has no Japanese text, for consistency.
- **Do not use `rcParams['font.family']`** for Japanese — it never works reliably. `japanize_matplotlib` is the only reliable approach.
- **Displayed figures are limited to 1920x1080 and 256 colors by `tools/fig_cap.py`.** Pixels beyond Full HD only add weight. matplotlib sets a size only through `figsize` x dpi, so the module replaces its PNG output and redraws a figure that is over the limit at a lower dpi (shrinking a finished PNG blurs it and makes the file larger). It loads at kernel start through `_environment` (`IPYTHONDIR=.ipython`) and `.ipython/profile_default/startup/`; decks need no code for it. `tools/freeze_cells.py` saves through the same limit and keeps the pixel size of an image that already exists, so a rerun does not change the slide.

## Conventions

- `##` delimits slides (do not use `---`)
- `_metadata.yaml` applies the `cleanslidekit-revealjs` format (+ `d2` filter and `lightbox: auto`) to all `.qmd` files; theme, CSS, and UI JS ship from `_extensions/rkskmt/cleanslidekit/`
- **Theme classes and their attributes are catalogued in `_extensions/rkskmt/cleanslidekit/_schema.yml`** (`.table-style`, `.table-compact`, `.fig`, `.peek`, badges, …, each with its attributes); the kit's snippets sit beside it in `_snippets.json`. Read the schema before proposing or writing layout markup instead of guessing class names. It ships inside the vendored theme, so it is current on every clone.
- **Do not add frontmatter to `index.qmd`.** Quarto **merges** (not overwrites) `format` from `_metadata.yaml` and the file, so adding `format: html` causes it to render in both formats and trigger a `rename` error. Raw HTML (e.g. `<details>/<summary>`) is fine — it needs no frontmatter.
- **Do not use `listing:` in `index.qmd` either.** Same reason — it requires `format: html`, which conflicts.
- `render: ["*.qmd"]` in `_quarto.yml` prevents `.md` files (e.g. CLAUDE.md) from being rendered
- **When adding a new `.qmd`, add it to `index.qmd`.** It is the site's only navigation: every page renders as revealjs slides, so the Quarto website navbar is never displayed — do not maintain a `navbar` in `_quarto.yml`.
- **`search-ui.js` provides site-wide full-text search**: a 検索 button + modal on every deck (shipped by the cleanslidekit extension) and the inline box on `index.qmd` (`#search-input`/`#search-results`). It reads Quarto's generated `search.json` and deep-links to slides via `#/slide-id` — no per-lecture maintenance. Quarto never removes the entries of renamed or deleted slides when single decks are rendered, so the `post-render` script in `_quarto.yml` (shipped by the extension) does it after every render.
- **Never add numbers to slide section headers or `index.qmd` link text.** Numbered slides (e.g. `## １. ...`) and numbered links (e.g. `第N回`) break on reorder — every insert or swap requires renaming every entry after it. Use plain titles only (e.g. `## 汎化性能を測る`, `[過学習と汎化](classification-evaluation.qmd)`).
- Use Quarto callouts (`.callout-note`) for key concepts. **Give a callout its title with the `title="…"` attribute** (`::: {.callout-tip title="…"}`), never with a `##` heading inside it: `##` is the slide delimiter, and only a callout reads it as a title; the same line in a `.takeaway` or any other div starts a new slide.
- **Consider bullet points when parallel items would read better as a list; it depends on the slide.** **Exercise/task statements:** a 練習問題 or 演習 uses the exam-problem register — directive and concise beats polite filler, as long as it doesn't turn harsh:
   - **Problem statement**: one prose sentence in **命令形** (`…を自分のコードで確かめよ`, `…を実装せよ`). Name the concrete action (`CSVで読み込み`), not vague framing (`〜を使って`).
   - **Steps**: a numbered list in **体言止め** — drop trailing する/出す (`columns で列名を確認`, `平均を比較`). Setup (data download) is **step 0** so the whole list aligns.
   - **Required outputs are explicit**: state them in parentheses (`（差分値も表示）`) instead of leaving what to print implicit.
   - Do NOT cram instructions into bullets or arrow chains (`まず予想 → 何度ちがう？ → 自分で書く`), and don't spoon-feed what students can discover with a taught tool.
- **Every sentence on a slide must be written for the student — author-side circumstances are never slide content.** Litmus test: *does the student gain anything from reading this line?* Banned categories:
   - **Authoring/build decisions**: 「（この節だけでも実行できるよう、読み込みから用意）」「本スライドは `"directory"` を使っている — 教室のWi-Fiが切れても動くように」
   - **Curriculum decisions** — especially naming untaught material only to exclude it: 「`.plot.bar()` は今回は使わない」「だから3Dはこの回で扱った」
   - **Lecture-structure narration / pedagogical-effect claims**: 「今回は「◯◯」の回」「〜が体感できる」 "this builds intuition for △△"
   - Meta-information may stay only if reframed as a fact useful to the student: 「ここまで触ってきた動くグラフも、こうして保存したHTMLの埋め込み」 is fine; 「実は本スライドは以下のように埋め込んでいる」 is not.
   Teaching intent belongs in conversation, design notes, or `doc/` — never in the deck.
- **Never require untaught syntax.** Exercises (練習問題 and 演習) must be solvable with only what earlier slides have introduced — a one-line preview in a callout is fine, quizzing on it is not. Related consistency checks: introduce a feature on its **first** use (not silently one slide early), and back-references must be literally true (「前ページのコード」 only if it *is* the previous page; otherwise 「さっきのコード」).
- Code cells use `jupyter: python3`
- **Assume students run Python in VSCode as normal `.py` scripts, not notebooks.** Code examples must be copy-pasteable into a Python file and still show the intended output.
- **Student-visible code must run when copied in slide order into a Python script.** Cells may reuse imports, data, and functions from earlier student-visible cells; each cell does not need to be self-contained. Student-visible code must not depend on definitions that appear only in hidden authoring cells (`echo: false`). Verify the student-visible cells in order, including `eval: false` cells, without executing hidden cells.
- **From the 2D classification lecture on, student-visible data is a feature matrix `X` (one row = one data point, e.g. one fish's `[輝度, 重さ]`) and labels `y`.** `classification-2d-boundaries.qmd` introduces this form; decks before it keep one array per feature. Do not rebuild `X` from per-feature arrays (`np.column_stack`) in a later deck: define `X` and `y` directly (author correction, 2026-11-28). Exception: `clustering-kmeans.qmd` holds two 1-D arrays on purpose, because its hand-written k-means works per coordinate (see `doc/measured-log.md`).
- **`eval: false` cells (解答例) are never executed at render — run them manually before shipping** (including network-dependent solutions).
- **練習問題 and 演習 are two different things; the slide title says which.** Both are done outside class.
   - **練習問題** (`## 練習問題：…`): practice that is not handed in. It gets a 解答例 (a `code-fold` cell for code) whenever it has a definite answer.
   - **演習** (`## 演習：… {.badge-practice}`): work students hand in. It gets no 解答例, and its answer is not written anywhere in this repository (tools, `doc/`, commit messages), because the repository is public.
- **Any data file a code cell reads must have a download link in the slide body.** Students run the copied code on their own machine, so a bare `pd.read_csv("data/foo.csv")` / `np.loadtxt("data/foo.csv")` fails unless they can obtain `foo.csv`. Put `[foo.csv](data/foo.csv)` in the slide text and tell them to place it in their `data/` folder. Never show runnable student code that reads a data file without a download link for that file. (Exception: hidden `echo: false` figure cells may read committed CSVs without a link — students use the live/download code shown in the `code-fold` block instead.)
- **Never fabricate figure data.** A chart presented as the result of a dataset, API, or training run must be computed from that real data — no `np.linspace` + noise stand-ins. For network sources, fetch once, commit the CSV under `data/`, load it in a hidden cell, and show the real acquisition code in a `code-fold`. Interpretation bullets must describe features actually present in the data — verify every number/claim against the file before writing it.
- **Fixed display, random student code: keep them separate (author rule, 2026-11-10).** Everything the slide shows (printed output, figures, numbers in the text) comes from fixed code and is identical on every render. Code the student copies may use randomness where the lesson needs it (random initial centroids, random restarts). When a student cell is random, show it with `#| eval: false` and produce the displayed output from a hidden (`echo: false`) twin that runs the same code with the random step replaced by fixed values: explicit point indices, or values captured once by the measurement tool (a figure rendered once and reused). Do not fix the display with a global seed; one added random call anywhere would change every later output. Check the `eval: false` cells by running all student-visible cells in order as one script.
   - Slide text never states what changes from run to run: no success rates or frequencies over random initialisations (「4割ほど」「1000回中406回」). State the property instead (「良い答えに着く保証はない」「回数を増やすほど着きやすい」).
   - Synthetic data drawn from random numbers that students use is generated once by a tool and either written into the deck as values or committed as a CSV under `data/` that the decks read (`tools/make_moons_data.py` → `data/moons.csv`), so a refactor never changes the data or forces re-measuring and re-selecting.
- **Do not use notebook-only display style** such as a bare `df`, `df.head()`, `df.shape`, `series`, or expression as the final line when the goal is to show output. Use `print(...)` for textual/tabular output (e.g. `print(df.head())`, `print(df.shape)`). Use plotting calls like `plt.show()` when the goal is a figure.
- **Printed tables are ASCII-only.** Any output whose columns are lined up with spaces (`print(df)`, `df.to_string()`, hand-formatted f-string rows) uses half-width ASCII for column names, row labels and cell values, and no marker symbols such as `★`. Cause: the slide's code font draws a half-width character at 0.55em but a full-width one at 1em, and pandas pads by character count, so one full-width character shifts every column after it. The shift appears both on the slide and in the student's terminal. `¥` is half-width and fine. Japanese goes in standalone lines outside the aligned rows (a title line, a summary line such as `min cost: …`).
- For large tables or arrays, show only a small, intentional preview such as `print(df.head())`; do not dump all rows unless the full output is pedagogically necessary (a 20-row dump buries the point).
- **One slide = one idea.** Split a slide at its conceptual seam when it carries two ideas, never because of its height. **Vertical overflow is fine**: slides scroll, and a figure, output or callout below the 720px fold is not a defect. Do not measure, check or report slide overflow in audits or reviews.
- **String literals in student-visible code use double quotes** (`"数学I"`, `{"User-Agent": "..."}`). Inside f-string braces keep single quotes for Python <3.12 compatibility (`f"{d['title']}"`); genuine Python repr output shows singles — leave real output as-is.
- **Figure/image sizing: `#| out-width` and pixel `width` attributes do NOT work.** The theme's `.reveal img { width: auto; height: auto }` (custom.css) overrides HTML width/height attributes, so Quarto's `out-width` silently renders at natural size. Shrink figures with `#| classes: fig-small` (max-height 300px) / `fig-medium` (400px) on the cell, or wrap in `::: {.fig width="60%"}` — figscale.lua moves a *percentage* width onto the img as an inline style, which does win over the theme CSS.
- **Highlight marker (`==text==`):** `hl.lua` filter turns `==text==` into a highlighted span (white text + cyan outline). Since cleanslidekit v1.4.0 phrases with spaces work too (`==a b==`); a literal `a == b` or an unclosed `==` stays untouched. `[a b]{.hl}` also still works.
- **MathJax `\vec{}` height fix:** `\vec{a}` and `\vec{b}` render at different heights because `b` has an ascender. Use `\vec{\vphantom{b}a}` to match the arrow height of shorter letters to `b`.
- **Double-struck letters (`\mathbb{w}`)** render for small letters too, from a font cleanslidekit ships (MathJax v2's own fonts hold capitals only). In a D2 label write the same `\mathbb{w}`: the vendored d2 filter (local patch 3 in `_extensions/data-intuitive/d2/d2.lua`) turns it into the Unicode letter and embeds cleanslidekit's font in the SVG, because d2 drops every letter past U+FFFF from the fonts it embeds.
- **LaTeX backslash-loss check:** slide math loses its backslashes (`\alpha`→`alpha`, `\dfrac`→`dfrac`) when the text passes through a write path that interprets escapes, such as a shell heredoc. After touching any math run
  `grep -nE '(^|[^\\a-zA-Z])(dfrac|qquad|quad|underbrace|mathbf|mathrm|leftarrow|infty|therefore)([^a-zA-Z]|$)' *.qmd`
  (these commands never appear in prose/code, so any hit is a broken formula). Greek letters (`alpha` etc.) cannot be grepped globally because matplotlib code uses `alpha=`. For those, eyeball the `$...$` spans and the rendered slide.

## Deck-writing policies

Apply to every deck:

- **Decide each slide from its purpose; never apply a pattern uniformly.** Every convention in this file exists for a purpose, and so does every form that works on one slide. Before writing a slide, name what its reader cannot yet read or do and what the slide must add; each title, code line, comment and note is there for that. When a form fits one slide, do not copy it to the others: ask, slide by slide, whether the same reason holds there.
   - Example (`numpy-recipes.qmd`, written for a reader who knows only basic Python): the NumPy code comes first because it is what the slide teaches. A plain-Python equivalent (`for`, list `+`) follows it only on slides where the NumPy line cannot be read without one, to show that the line does nothing more than the loop the reader already knows. It is not added to every slide.
   - Example: data is defined as lists before the arrays only on a slide that then uses those lists (`l1 + l2` next to `np.concatenate([a, b])`). Elsewhere the array is written directly.
   - A title says what the reader wants to do. It does not restate the syntax, and it does not describe the scene in which some other deck happens to use the function.
   - Symptoms of the failure: the same supplement on every slide; a line that exists only to force a pattern (`np.array(list(a) + list(b))`); a title that reads like a code comment.
- **The fewer words on a slide, the better.** A projected slide is looked at, not read: let the figure carry the point and keep only the text the figure cannot say. Example: the （参考） slide on nearest-neighbour image enlargement in `knn-curse.qmd` is one line of text, then the original and the enlarged image side by side, with no code and no explanation of the mechanism.
- **The fish are only the introductory case study.** Salmon / Sea bass introduce classification in the first decks because the setting is easy to picture; after that they have no special status. This is a general machine-learning course, not a course for the fishing industry: state methods and algorithms in general terms (data, label, point), and for each later topic use whatever data shows the concept best (synthetic points, a real dataset, images, text, …). Do not carry the fish into later decks for continuity, and do not phrase titles, explanations or metaphors around fish out of habit.
- **Do not ration slides.** One concept may use the full 動機（問いかけ）→ 実験/図 → 組み立て → 観察 sequence; "one slide = one idea" works toward **more** slides, not fewer (typical deck: 18–25).
- **Figures, code, and interactivity are investments that lower explanation cost** — when in doubt, add them. In particular: (1) every function that appears as a formula also gets its **curve** (sigmoid, ReLU, softmax, −log, …); (2) every network gets a **D2 structure diagram** (no code-only or math-only component definitions); (3) interactive versions (explorer, plotly) beat static images.
- **Write procedures as readable code, not library calls.** Library functions (`train_test_split`, `cross_val_score`, …) go in a (参考) slide.
- **A figure must show what happens at a glance.** No step-by-step flow diagrams.
- **New library APIs get a minimal behavior demo at first use** (`np.loadtxt`, `keepdims=True`; in the PyTorch reference deck `tensor` ops, `backward()`, `nn.Linear`, …) before they appear inside a model.
- **Do not copy the output into the prose, and never state running times.** The printed output and the figure already show the numbers; prose that repeats them (loss values, accuracies, sampled names) only creates text that must be re-checked against the output whenever it changes. In prose, write only what the output cannot say: the property it shows (「val は窓2で底を打つ」), or a prediction made before running it (`ln 75 = 4.3175`). Running times (「約20分」「このPCで」「数秒」) depend on the machine and go stale: never write them; say it is slow, or how many updates, if it matters.
- **Numbers must have provenance**: assertive numbers and observation callouts may only come from **[doc/measured-log.md](doc/measured-log.md)** — measure with `tools/` first, log it, then write the slide.
- Interactive assets: the NN explorer (`explorer/index.html`) runs on the weights that `tools/explorer_export.py` trains with the decks' NumPy code; pick the view via URL hash (`#view=boundary` moons NN with clickable hidden-unit fold lines + epoch slider; `#view=draw` MNIST canvas with the real preprocessing; `#view=weights` first-layer weight gallery) and embed per-deck as an iframe. Students save their parameters as `model.json` (`name`, `W1`, `b1`, `W2`, `b2`; one hidden layer of any width) and drop it on the explorer, on the app (`explorer/digit-app.html`) or, all of them at once, on the judging page (`explorer/arena.html`), which scores every network on a digit written live. Reading and checking the file, the forward pass and the preprocessing are in `explorer/digit-model.js`, shared by the three pages; a submitted file is only ever parsed as JSON, never executed. TensorFlow Playground can be iframed. Plotly figures: `fig.write_html("iframes/…", include_plotlyjs="directory")` + `::: {.plotly-iframe src=…}`; `iframes/` is regenerated by hidden cells at render (gitignored + registered as resources).

## Error Handling

- **No `getattr`** — use direct attribute access (`obj.attr`).
- **Never swallow failures.** Wrong type, missing value, missing package, or unexpected state must raise an error, not be hidden by `try/except`, `continue`, `pass`, a silent fallback/default, or `.get()` when the key must exist.
- Prefer an immediate crash with a stack trace. It points directly at the source of the problem; a swallowed failure lets corrupted state propagate and usually surfaces later as a harder-to-debug bug.
- If a lecture needs a dependency, add it to `environment.yml`. Do not add fallback code for a missing dependency.

## Build

```bash
quarto preview --port 4321   # local dev server (fixed port)
quarto render                # build to _site/
```

**Rendering never downloads data or trains a model.** A deck whose student code downloads or trains shows that code with `eval: false`; everything it displays comes from one run of that code saved by a tool. The general tool is `tools/freeze_cells.py <deck>.qmd --write` (without `--write` it saves nothing): a cell carrying `#| eval: false` and `#| label: frz-<name>` is run by the tool (with every cell before it, in slide order) and its printed text and figures go to `frozen/<deck>.json` and `frozen/<deck>-frz-<name>-<n>.png`; a hidden cell marked `# frozen display` prints the text and the figure is placed as an image (`nn-logistic.qmd`, `nn-backprop.qmd`, `pytorch-intro.qmd`). `mnist-project.qmd` uses `tools/explorer_export.py` → `frozen/mnist-project.npz` instead, because the same run writes the explorer's weights and the two must agree; that run also writes the trained parameters `data/model.json`, so after it rerun `tools/measure_augment.py sample` (the second sample entrant of `explorer/arena.html`) and `tools/freeze_cells.py --write` for `digit-app.qmd` and `digit-arena.qmd`. The export and the MNIST cells of `digit-app.qmd`, `digit-arena.qmd` and `pytorch-intro.qmd` need `data/mnist.npz`, which is downloaded once and not committed (the tool's error message gives the URL). Reason: a deploy renders the changed decks, and a render that downloads or trains makes every small edit cost minutes.

**The tool decides from the source whether the saved output is current, and never by comparing output.** `frozen/<deck>.source` holds a hash of the code the tool runs up to the last frozen cell, taken as a syntax tree (comments, `#|` options and spacing do not count), and of every git-tracked file that code names as a string literal (`data/moons.csv`, `data/model.json`), by blob id. The tool runs the deck only when that hash differs, so run it with `--write` after editing any deck that has frozen cells; it does nothing when only slide text or comments changed. Output cannot be compared: another matplotlib version draws a figure a pixel or two different in size, and a cell that draws random numbers without a seed prints other numbers on every run. The syntax tree's form is Python's own, which is why every machine runs the Python version `environment.yml` pins. Not covered: untracked files (`data/mnist.npz`, a fixed download), paths built at run time, library versions. To run a deck again although its source did not change (a library update), delete its `frozen/<deck>.source`.

**Keep the project folder small.** Quarto walks every folder of the project except `_`- and `.`-prefixed ones on each render, even when rendering one file: an unused local MathJax copy (`libs/`, 32,000 files) once added about 18 s to every render. Put downloads and tools outside the project or in a `_`-prefixed folder. `execute: daemon: true` in `_quarto.yml` keeps each deck's kernel alive for 300 s, so rendering the same deck again after an edit skips the kernel start (several seconds on Windows).

## Self-contained, reproducible builds

Each repo must build from a **fresh clone** on any machine with nothing more than `conda env create -f environment.yml` + `quarto render` (on Windows, `python setup.py` in place of `conda env create`: conda cannot extract the conda-forge `d2` package there without symlink privilege, so `setup.py` installs `d2` from its release). Do **not** rely on globally-installed tools or on running `quarto add` after cloning.

- **Commit `_extensions/`** — Quarto extensions are vendored, not regenerated. Never gitignore `_extensions/`, or a fresh clone fails to build.
- **Declare every build-time tool in `environment.yml`** — e.g. the `d2` CLI (used by the quarto-d2 diagram filter) is a `conda-forge` dependency, not a global install.

## Style or functionality changes

Most tasks are content editing — the conventions above are all you need.

When changing CSS, theme, JavaScript, or `_metadata.yaml`: read **[doc/troubleshooting.md](doc/troubleshooting.md)** first. It covers which `custom.css` copy to edit (the extension one — the root copy is overwritten on render), the Pandoc vs reveal CSS layers, and cache-clearing steps.

**JavaScript robustness:** Inline JS in `_metadata.yaml` must be defensive. On slow networks, DOM elements or `Reveal` may not be ready when scripts run. Wrap operations in `try/catch` and check for existence (`if (!window.Reveal) return;`). Uncaught errors can break other scripts (e.g., MathJax) loaded on the same page.

**Event listener priority:** Inline JS in `.qmd` files loses to Quarto/revealjs event handlers by default. To intercept keyboard events before revealjs, use capture phase and stop propagation:
```javascript
document.addEventListener('keydown', function(e) {
  e.preventDefault();
  e.stopImmediatePropagation();
  // ...
}, true);  // capture phase
```

## Deploy

```bash
quarto publish gh-pages --id gh-pages --no-render --no-prompt
```

https://rkskmt.github.io/ai-lectures/

- Render only the changed decks; never re-render the whole site to deploy.
- Publish a deck as soon as a change to it is pushed, without waiting to be asked. The qmd web editor's preview is the published deck: until it is published again, whoever edits that deck there sees the old output of every changed cell.

## Reference Docs

- **[doc/troubleshooting.md](doc/troubleshooting.md)** — CSS/style changes: which custom.css to edit, Pandoc vs reveal layers, cache issues
- **[doc/engaging-lecture-design.md](doc/engaging-lecture-design.md)** — lecture design playbook (cold open, 問いかけ→めくり, one-dataset-per-section). **Read before writing or restructuring any lecture.**
- **[doc/slide-tone-rules.md](doc/slide-tone-rules.md)** — wording/tone rules (functional titles, no game/drama vocabulary, precision over vividness). **Read before writing or reviewing any slide text.**
- **[doc/slide-clarity-rules.md](doc/slide-clarity-rules.md)** — rules for removing ambiguity from symbols, values, equations, code, and cross-slide references, with worked examples from the logistic-regression deck. **Read before writing or reviewing technical explanations.**
- **[doc/measured-log.md](doc/measured-log.md)** — the verified numbers behind every assertive slide claim (see Deck-writing policies). Log new measurements here before citing them.
