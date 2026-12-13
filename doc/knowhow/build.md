# Build

```bash
quarto preview --port 4321   # local dev server (fixed port)
quarto render                # build to _site/
```

Frozen output (rendering never downloads data or trains a model): [tools/README.md](../../tools/README.md).

- `render: ["*.qmd"]` in `_quarto.yml` prevents `.md` files (e.g. CLAUDE.md) from being rendered
