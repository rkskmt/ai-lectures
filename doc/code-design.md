# Designing student-visible code

How to decide the structure, names and comments of code a student reads on a slide. Mechanics of code cells (where they run, frozen output, quoting): [code-cells.md](code-cells.md). Errors: [error-handling.md](error-handling.md).

The reader is a student who knows only what the earlier slides taught. Code that is correct but built from idioms the student has not seen, or from lines whose reason only the writer knows, is unreadable to that reader. Every rule below protects that reader.

None of the rules below is a pattern to stamp on every slide ([slide-design.md](slide-design.md), first policy). Before writing a cell, a comment or a name, decide what that slide does for the student, and choose the form from that: a slide that implements a network, one that checks a hand calculation and one that trains each need different code around the same functions.

## 1. Build the code from the deck's own concepts

- **Before writing, list what the deck has already defined**: its units (a layer is "weighted sum → activation"; a node is one circle, one row of $W$), its symbols ($\mathbb{x}$, $\mathbb{h}^{[k]}$, $\delta^{[k]}$), and the facts earlier decks established ($b$ is the weight on an input that is always 1). Every structure in the code maps to one of these. A structure that maps to none of them is a new concept and needs its own slide, or it does not belong.
- **Do not import the shape of a library or framework.** Splitting a layer into a `Linear` part and a `ReLU` part, wrapping parts in classes, or building a registry of functions is how frameworks organise code for their own users. In a deck whose figures draw a layer as one box, the code has one function per box.
   - Example (`nn-deep.qmd`): the general network is a list `nn` with one dict per layer, holding `W` with $b$ as its last column; `weighted_sum`, `forward`, `backward`, `update` are plain functions. No class, no `Linear`/`ReLU` parts, no `make_layer`.
- **Orient data as the figures and equations do.** If the equations make one row of $W$ one node, the code does too. When two figures seem to ask for different orientations (a node's weights drawn vertically, the nodes of a layer also drawn vertically), keep the orientation the equations already fixed and show the other reading in a caption; do not switch the whole course to a new orientation for one slide.

## 2. Every line has a reason the reader can see

- **Inherited lines are not reasons.** A value, argument or pattern copied from an earlier cell or from habit (a seed passed as an argument, a zero bias, a width, a print schedule `[1, 10, 50]`, an `accuracy` helper, a parameter named `X`) stays only if the current slide needs it. Ask for each line: what does the student lose if it goes? If nothing, delete it.
- **No special case without a reason that holds for this deck.** A line that treats one value unlike its neighbours makes the student ask why. Implementation know-how that the lesson is not about (the scale of random initial weights, starting b at 0) may be applied quietly, with a one-line comment that names it; it does not get a slide of its own.
- **Do not compute a value and throw it away.** A loop that applies ReLU to the output layer and then returns `sigmoid(Z)` instead is a loop shaped for the writer's convenience. Give the different step its own line.
- **One name, one meaning.** Do not use the same name for a local variable and a stored field with a different meaning, and keep the deck's meaning of a letter. In the network code `H` is the value that flows between layers: what one layer outputs is what the next one receives, so `forward` uses the one name for both. A stored field that differs from the variable of the same name says how in its comment (`layer["H"]` is the received value with the 1 for b added).

## 3. Decide from where the reader is now

- **Solve the problem of the current slide only.** Do not choose a form because a later section (batches, a later deck, an appendix) will need it. When the later section arrives, it introduces the change as the answer to the problem it has just met.
   - Example (`nn-deep.qmd`): while data passes one point at a time, `weighted_sum` appends the 1 that b multiplies with `np.append`. The batch section, where several points arrive as columns, shows that one appended 1 no longer fits and only then adds a row of 1s with `np.vstack`.
   - Example (`nn-deep.qmd`, `digit-app.qmd`): the moons data and MNIST already come in mixed order, so the training loops take their batches in data order; shuffling enters in `digit-app.qmd`'s `train`, the first place that trains on data concatenated kind by kind, with the reason in its comment.
- **A function redefined under the same name says what changes for its caller.** Every later cell and exercise gets the new version, so the slide that replaces it states what stays the same and what the caller must now pass.
   - Example (`nn-deep.qmd`): the batch `weighted_sum` replaces the one that takes a single data point. Its slide says that `forward` and `backward` stay as they are, and that a single data point is from then on passed as one column, `X[i:i + 1].T` instead of `X[i]`.
- **Never justify a choice by a sample dataset.** A width, seed or initial value picked because it scored well on the deck's data, or an argument that holds because that data happens to sit around the origin, fits the sample and breaks on the next input. Choose sizes for readability (a width that matches what the slide explains, small enough to read) and accept a result that is good enough.

## 4. Use only the student's tools

- **Count every construct the student has not seen**: classes, functions stored in dicts, `reversed`, `zip`, stacking functions, keyword arguments. Each needs either an earlier slide or a minimal demo before it appears inside a model ([slide-design.md](slide-design.md)). Prefer a form built from taught tools: negative indices (`nn[-1]`, `nn[-i - 1]`), slices, slice assignment.
- **Prefer the form whose numbers mean something.** `range(1, len(nn))`, read as "pass `delta` back once per hidden layer", beats `range(2, len(nn) + 1)` or `reversed(range(len(nn) - 1))`, whose bounds the reader must reconstruct.

## 5. Make the data structure read like the network

- A literal that defines the network shows its structure at a glance: one line per layer, parts that belong together side by side (`W` holds a node's weights and its $b$ in one row), shapes that say how many nodes and inputs there are.
- A small network writes its starting values in the literal itself, so the definition shows both the structure and where training starts. A network too large to write out (MNIST) is built from its layer sizes by one function (`make_nn`) that returns the same list.

## 6. Comments say what the code does not

- **Comment only where the code is not self-explanatory.** `def relu(Z): return np.maximum(0, Z)` needs none; `init_weights` does, because its name does not say what values it sets. Do not add a comment to every function to make them uniform.
- **Name the object.** "学習前の値" says nothing: of what? Write "各層の W を乱数で初期化", and leave out what is obvious from the context (the argument is `nn`; do not repeat it).
- Write the comment in the deck's terms (重み付き和, delta, 接続元の値), not in terms the deck has not introduced.

## Before showing code

Read it once as the student: from the previous slide, line by line, asking for each line what it is for and whether the student can already read it. Rewrite what fails before showing it to anyone.
