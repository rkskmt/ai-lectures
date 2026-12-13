# Deck writing: language, slide text, exercises, policies

Code cells, data and figures: [doc/deck-code.md](deck-code.md). Slide markup, theme classes and math: [doc/deck-markup.md](deck-markup.md).

## Language

- Content is written in **Japanese**
- Code comments and commit messages are in **English**
- **English/Japanese mix in slides — intentional, not a defect:**
  - Explanatory prose, annotations, and callouts: **Japanese**.
  - **Code is English except comments and docstrings**: everything a cell prints or draws (`print` output, figure titles, axis labels, legends, tick labels, annotations) and every other string literal.
  - **Key technical terms get English alongside Japanese at first appearance** (e.g. 過学習（overfitting）, 固有値（eigenvalue）). This is a feature — students must learn the English. When auditing, **add the English where a term first appears without it** (this is worth a dedicated inspection pass).
  - **Capitalisation of the English:** in a slide heading (`##`) or a box headline that names a method, the English is in Title Case (`## 過学習（[Overfitting]{.en}）`, `[k-Nearest Neighbors]{.en}`); in body text it is lowercase like any English common noun (`最近傍（[nearest neighbor]{.en}）`), except expansions of an acronym (`[Area Under the Curve]{.en}`). A variable keeps its case (`k-fold`, `k-Nearest`).

## Teaching Philosophy

Use Python as the vehicle, but frame concepts as broadly as possible. Where a concept is universal (e.g., iteration, container, method), note that it exists across languages. Prefer language-agnostic expressions alongside Python-specific ones.

## Conventions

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
- **練習問題 and 演習 are two different things; the slide title says which.** Both are done outside class.
   - **練習問題** (`## 練習問題：…`): practice that is not handed in. It gets a 解答例 (a `code-fold` cell for code) whenever it has a definite answer.
   - **演習** (`## 演習：… {.badge-practice}`): work students hand in. It gets no 解答例, and its answer is not written anywhere in this repository (tools, `doc/`, commit messages), because the repository is public.
- **One slide = one idea.** Split a slide at its conceptual seam when it carries two ideas, never because of its height. **Vertical overflow is fine**: slides scroll, and a figure, output or callout below the 720px fold is not a defect. Do not measure, check or report slide overflow in audits or reviews.

## Deck-writing policies

Apply to every deck:

- **Decide each slide from its purpose; never apply a pattern uniformly.** Every convention in these documents exists for a purpose, and so does every form that works on one slide. Before writing a slide, name what its reader cannot yet read or do and what the slide must add; each title, code line, comment and note is there for that. When a form fits one slide, do not copy it to the others: ask, slide by slide, whether the same reason holds there.
   - Example (`numpy-recipes.qmd`, written for a reader who knows only basic Python): the NumPy code comes first because it is what the slide teaches. A plain-Python equivalent (`for`, list `+`) follows it only on slides where the NumPy line cannot be read without one, to show that the line does nothing more than the loop the reader already knows. It is not added to every slide.
   - Example: data is defined as lists before the arrays only on a slide that then uses those lists (`l1 + l2` next to `np.concatenate([a, b])`). Elsewhere the array is written directly.
   - Symptoms of the failure: the same supplement on every slide; a line that exists only to force a pattern (`np.array(list(a) + list(b))`); a title that reads like a code comment.
- **The fewer words on a slide, the better.** A projected slide is looked at, not read: let the figure carry the point and keep only the text the figure cannot say. Example: the （参考） slide on nearest-neighbour image enlargement in `knn-curse.qmd` is one line of text, then the original and the enlarged image side by side, with no code and no explanation of the mechanism.
- **The fish are only the introductory case study.** Salmon / Sea bass introduce classification in the first decks because the setting is easy to picture; after that they have no special status. This is a general machine-learning course, not a course for the fishing industry: state methods and algorithms in general terms (data, label, point), and for each later topic use whatever data shows the concept best (synthetic points, a real dataset, images, text, …). Do not carry the fish into later decks for continuity, and do not phrase titles, explanations or metaphors around fish out of habit.
- **Do not ration slides.** One concept may use the full 動機 → 実験/図 → 組み立て → 観察 sequence; "one slide = one idea" works toward **more** slides, not fewer (typical deck: 18–25).
- **Figures, code, and interactivity are investments that lower explanation cost** — when in doubt, add them. In particular: (1) every function that appears as a formula also gets its **curve** (sigmoid, ReLU, softmax, −log, …); (2) every network gets a **D2 structure diagram** (no code-only or math-only component definitions); (3) interactive versions (explorer, plotly) beat static images.
- **Write procedures as readable code, not library calls.** Library functions (`train_test_split`, `cross_val_score`, …) go in a (参考) slide.
- **A figure must show what happens at a glance.** No step-by-step flow diagrams.
- **New library APIs get a minimal behavior demo at first use** (`np.loadtxt`, `keepdims=True`; in the PyTorch reference deck `tensor` ops, `backward()`, `nn.Linear`, …) before they appear inside a model.
- **Do not copy the output into the prose, and never state running times.** The printed output and the figure already show the numbers; prose that repeats them (loss values, accuracies, sampled names) only creates text that must be re-checked against the output whenever it changes. In prose, write only what the output cannot say: the property it shows (「val は窓2で底を打つ」), or a prediction made before running it (`ln 75 = 4.3175`). Running times (「約20分」「このPCで」「数秒」) depend on the machine and go stale: never write them; say it is slow, or how many updates, if it matters.
- **Numbers must have provenance**: assertive numbers and observation callouts may only come from **[doc/measured-log.md](measured-log.md)** — measure with `tools/` first, log it, then write the slide.
- Interactive assets (the NN explorer, TensorFlow Playground, Plotly figures): [doc/explorer.md](explorer.md)
