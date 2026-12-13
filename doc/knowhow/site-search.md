# Site search

- **`search-ui.js` provides site-wide full-text search**: a 検索 button + modal on every deck (shipped by the cleanslidekit extension) and the inline box on `index.qmd` (`#search-input`/`#search-results`). It reads Quarto's generated `search.json` and deep-links to slides via `#/slide-id` — no per-lecture maintenance. Quarto never removes the entries of renamed or deleted slides when single decks are rendered, so the `post-render` script in `_quarto.yml` (shipped by the extension) does it after every render.
