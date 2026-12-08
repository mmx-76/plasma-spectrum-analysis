# Blockers: things only the owner can do

Everything else in the brief is done and committed on the `main` branch: the full real-data run, the figures, the explorer, the README, the tests and the decisions log.

## 1. Push to GitHub

The GitHub CLI (`gh`) is not installed on this machine, so no GitHub repository was created or pushed.

1. Create an empty **private** repository at <https://github.com/new>, for example `plasma-oes-analysis`. Add no README, licence or .gitignore, so the histories don't clash.
2. From this repository's folder, run:

   ```bash
   git remote add origin https://github.com/<your-user>/plasma-oes-analysis.git
   git push -u origin main
   ```

   Or, once `gh` is installed and logged in (`gh auth login`), one command does both steps:

   ```bash
   gh repo create plasma-oes-analysis --private --source . --push
   ```

The data are never committed (`data/` is in `.gitignore`), so the push is small: the largest file is `docs/index.html` (7.7 MB).

## 2. Optional: publish the explorer with GitHub Pages

Go to *Settings → Pages → Build and deployment → Deploy from a branch*, then choose `main` and the folder `/docs`.

GitHub Pages on a **private** repository needs a paid GitHub plan. On a free account, make the repository public first. The page is self-contained, so it also works opened straight from disk.

## 3. Optional: the name in LICENSE

The MIT licence names "Max M", the git user name configured on this machine. Change it if you want your full name there.

## For later (not blocking)

- **Camera images.** As the brief asked, the extractor skips `image.npy`. The ten verified archive parts are kept in `data/raw/` (48.8 GB), so the images can be extracted later without downloading again.
