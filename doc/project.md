# Project

## Project Overview

Quarto-based AI lecture website ("AI Lectures"). Slide decks for machine learning topics, written in Japanese.

## Tech Stack

- **Quarto** website project; slides use the vendored **cleanslidekit-revealjs** extension (theme.scss + custom.css + UI JS + Lua filters, in `_extensions/rkskmt/cleanslidekit/`)
- **Python 3** via Jupyter kernel for code cells
- **MathJax** for math rendering
- **D2** (quarto-d2) for process diagrams; `tools/nn_diagrams.py` draws the neural network figures (`imgs/nn-*.svg`)
- Extensions: `cleanslidekit`, `d2`, `qmd-web` (all vendored; `qmd-web` lets the qmd web editor follow and live-update the published decks). Click-to-zoom images use Quarto's built-in lightbox (`lightbox: auto`; built in since Quarto 1.4, so the old `quarto-ext/lightbox` extension is not needed)

## Structure

- `_quarto.yml` — site config and resources
- `_metadata.yaml` — shared slide format settings (`cleanslidekit-revealjs` format + `d2` filter + `lightbox: auto`)
- `*.qmd` — lecture content files
- `index.qmd` — top-level listing of lectures
- `imgs/` — image assets
- `_extensions/` — Quarto extensions
