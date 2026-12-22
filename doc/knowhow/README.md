# doc/knowhow/: know-how for when the situation comes up

Ordinary deck editing does not need these files. Find the row for your situation and read that file. The rules for editing decks are in [../README.md](../README.md).

## Something does not behave as expected

| Situation | Read |
|---|---|
| a figure's size does not change | [figure-sizing.md](figure-sizing.md) |
| a displayed figure has fewer pixels or colors than the code asked for | [tools/README.md](../../tools/README.md) |
| a render is slow | [render-speed.md](render-speed.md) |
| a CSS change does not show | [css.md](css.md), then [stale-cache.md](stale-cache.md) |
| a change to `_metadata.yaml`, the extension's CSS or JavaScript, or a `.qmd` does not appear | [stale-cache.md](stale-cache.md) |
| frozen output looks stale, or the freeze tool does not run a deck again | [tools/README.md](../../tools/README.md) |
| a fresh clone does not build | [fresh-clone.md](fresh-clone.md) |
| the site search lists a slide that was renamed or deleted | [site-search.md](site-search.md) |
| `quarto render` stops with a `rename` error on `index.html` | [../index-and-site.md](../index-and-site.md) |

## Before you change something

| Before … | Read |
|---|---|
| previewing or building the site | [build.md](build.md) |
| adding a folder, a download or many files to the project | [render-speed.md](render-speed.md) |
| changing `environment.yml`, `_quarto.yml`, `_extensions/` or `setup.py` | [fresh-clone.md](fresh-clone.md) |
| changing CSS or the theme | [css.md](css.md) |
| changing JavaScript or `_metadata.yaml` | [style-changes.md](style-changes.md) |
| changing `tools/` (figure limit, frozen output, measurements) | [tools/README.md](../../tools/README.md) |
| changing `explorer/` | [explorer.md](explorer.md) |
| changing the form of the network code (`nn`, `weighted_sum`, `forward`, `backward`, `update`) | [network-code.md](network-code.md) |
