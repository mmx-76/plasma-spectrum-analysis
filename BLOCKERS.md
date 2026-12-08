# Blockers: things only the owner can do

Everything in the brief is done. The code is on GitHub at <https://github.com/mmx-76/plasma-spectrum-analysis> (public, branch `main`). The data are never committed (`data/` is in `.gitignore`).

## 1. Turn on GitHub Pages for the explorer

The README links to the live explorer at <https://mmx-76.github.io/plasma-spectrum-analysis/>. That link works once Pages is on:

1. Open the repository's *Settings → Pages*.
2. Under *Build and deployment*, choose *Deploy from a branch*.
3. Pick the branch `main` and the folder `/docs`, then save.

The site appears a minute or two later. The page is self-contained, so it also works opened straight from disk (`docs/index.html`).

## 2. Optional: the name in LICENSE

The MIT licence names "Max M", the git user name configured on this machine. Change it if you want your full name there.

## For later (not blocking)

- **Camera images.** As the brief asked, the extractor skips `image.npy`. The ten verified archive parts are kept in `data/raw/` (48.8 GB), so the images can be extracted later without downloading again.
