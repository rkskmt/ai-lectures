# `explorer/`: the pages and `model.json`

Views and embedding in a deck: [../interactive.md](../interactive.md).

- Students save their network as `model.json`: the list of layers of the NumPy code, `[{"W": …}, {"W": …}]`, where each `W` has one row per node and the bias b as its last column (784 inputs, one hidden layer of any width, 10 outputs). They drop it on the explorer, on the app (`explorer/digit-app.html`) or, all of them at once, on the judging page (`explorer/arena.html`), which scores every network on a digit written live.
- The files carry no name. The explorer and the app show the file name; the judging page gives each network a UUID when it reads the file and shows its first 8 characters. Only the samples have a `name` key.
- The app and the judging page shrink the drawing to 28×28 and normalize it as `normalize_data` in `digit-app.qmd` does (`DigitModel.shrink`, `DigitModel.normalize`, the latter with the filter of Pillow's `resize`), so they need networks trained on normalized digits. `digit-app.html#align=off` leaves the normalization out and starts with the network trained on MNIST as it is; `#align=choose` puts the normalization behind a switch; neither can save training data. A saved digit is the drawing before normalization.
- The explorer (`explorer/index.html`) shows the network of `mnist-project.qmd`, trained on MNIST as it is, so it gives a drawing the form of MNIST instead (long side 20, centre of mass in the middle: `DigitModel.read`).
- Reading and checking the file, the forward pass and the preprocessing are in `explorer/digit-model.js`, shared by the three pages; a submitted file is only ever parsed as JSON, never executed.
