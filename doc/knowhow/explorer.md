# `explorer/`: the pages and `model.json`

Views and embedding in a deck: [../interactive.md](../interactive.md).

- Students save their parameters as `model.json` (`name`, `W1`, `b1`, `W2`, `b2`; one hidden layer of any width) and drop it on the explorer, on the app (`explorer/digit-app.html`) or, all of them at once, on the judging page (`explorer/arena.html`), which scores every network on a digit written live.
- Reading and checking the file, the forward pass and the preprocessing are in `explorer/digit-model.js`, shared by the three pages; a submitted file is only ever parsed as JSON, never executed.
