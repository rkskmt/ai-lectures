# Render speed

**Keep the project folder small.** Quarto walks every folder of the project except `_`- and `.`-prefixed ones on each render, even when rendering one file: an unused local MathJax copy (`libs/`, 32,000 files) slows every render. Put downloads and tools outside the project or in a `_`-prefixed folder. `execute: daemon: true` in `_quarto.yml` keeps each deck's kernel alive for 300 s, so rendering the same deck again after an edit skips the kernel start (several seconds on Windows).

Rendering never downloads data or trains a model: [tools/README.md](../../tools/README.md).
