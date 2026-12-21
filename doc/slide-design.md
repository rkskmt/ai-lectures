# Slide design: what a slide holds; figures, code and interactivity

## Teaching Philosophy

Use Python as the vehicle, but frame concepts as broadly as possible. Where a concept is universal (e.g., iteration, container, method), note that it exists across languages. Prefer language-agnostic expressions alongside Python-specific ones.

## Deck-writing policies

Apply to every deck:

- **Decide each slide from its purpose; never apply a pattern uniformly.** Every convention in these documents exists for a purpose, and so does every form that works on one slide. Before writing a slide, name what its reader cannot yet read or do and what the slide must add; each title, code line, comment and note is there for that. When a form fits one slide, do not copy it to the others: ask, slide by slide, whether the same reason holds there.
   - Example (`numpy-recipes.qmd`, written for a reader who knows only basic Python): the NumPy code comes first because it is what the slide teaches. A plain-Python equivalent (`for`, list `+`) follows it only on slides where the NumPy line cannot be read without one, to show that the line does nothing more than the loop the reader already knows. It is not added to every slide.
   - Example: data is defined as lists before the arrays only on a slide that then uses those lists (`l1 + l2` next to `np.concatenate([a, b])`). Elsewhere the array is written directly.
   - Symptoms of the failure: the same supplement on every slide; a line that exists only to force a pattern (`np.array(list(a) + list(b))`); a title that reads like a code comment.
- **One slide = one idea.** Split a slide at its conceptual seam when it carries two ideas, never because of its height. **Vertical overflow is fine**: slides scroll, and a figure, output or callout below the 720px fold is not a defect. Do not measure, check or report slide overflow in audits or reviews.
- **The fewer words on a slide, the better.** A projected slide is looked at, not read: let the figure carry the point and keep only the text the figure cannot say. Example: the （参考） slide on nearest-neighbour image enlargement in `knn-curse.qmd` is one line of text, then the original and the enlarged image side by side, with no code and no explanation of the mechanism.
   - **Do not write a line for the reader to keep for later.** Readers do not store what a slide says: a line its own slide does not use is skipped, and every added line makes the rest less likely to be read. Write a fact on the slide that uses it, in plain words, and leave out what the figure already shows. "Adding one line is enough" is the writer's sense of completeness, not the reader's understanding; when a slide seems to need one more line, look first for what can go.
      - Example (`mnist-project.qmd`): the digit-network figure has no note naming the longest bar "max" and its digit "argmax" ahead of the softmax slide. The slide that contrasts hard and soft choices states what it uses in place (「hardな選び方（argmax）: [0, 1, 0]」).
- **The fish are only the introductory case study.** Salmon / Sea bass introduce classification in the first decks because the setting is easy to picture; after that they have no special status. This is a general machine-learning course, not a course for the fishing industry: state methods and algorithms in general terms (data, label, point), and for each later topic use whatever data shows the concept best (synthetic points, a real dataset, images, text, …). Do not carry the fish into later decks for continuity, and do not phrase titles, explanations or metaphors around fish out of habit.
- **Do not ration slides.** One concept may use the full 動機 → 実験/図 → 組み立て → 観察 sequence; "one slide = one idea" works toward **more** slides, not fewer (typical deck: 18–25).
- **Figures, code, and interactivity are investments that lower explanation cost** — when in doubt, add them. In particular: (1) every function that appears as a formula also gets its **curve** (sigmoid, ReLU, softmax, −log, …); (2) every network gets a **structure diagram** (no code-only or math-only component definitions). Use the [NN diagram generator](../tools/README.md#nn-diagrams) for neural networks and D2 for general process diagrams; (3) interactive versions (explorer, plotly) beat static images.
- **Write procedures as readable code, not library calls.** Library functions (`train_test_split`, `cross_val_score`, …) go in a (参考) slide.
- **A figure must show what happens at a glance.** No step-by-step flow diagrams.
- **New library APIs get a minimal behavior demo at first use** (`np.loadtxt`, `keepdims=True`; in the PyTorch reference deck `tensor` ops, `backward()`, `nn.Linear`, …) before they appear inside a model.
- Interactive assets (the NN explorer, TensorFlow Playground, Plotly figures): [interactive.md](interactive.md)
