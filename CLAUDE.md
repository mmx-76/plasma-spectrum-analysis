# Working rules for this repository

These rules come from the project owner. They apply to any agent or person working here.

## How to work
- Don't ask the owner questions. Make sensible calls, log them in `DECISIONS.md` and keep going.
- If something that only the owner can do blocks you, finish everything else and list it in `BLOCKERS.md`.
- Use only public information.

## Git
- Commit after each meaningful step, with clear messages.
- No `Co-Authored-By` lines or other AI attribution in commit messages or pull request descriptions. Commits are authored as "Max M" only.
- The repository is <https://github.com/mmx-76/plasma-spectrum-analysis> (public). Push to `origin main`.
- Never commit data. `data/` is in `.gitignore`. Only small derived results (figures, metrics tables, the HTML explorer) are committed.

## Data handling
- The download must be resumable and checksum-verified (Zenodo md5 per part, xz CRC64 per block). Watch disk space.
- Leave the optical images (`image.npy`) for later: the extractor skips them but the archive parts are kept so they can be extracted later.
- If zenodo.org is unreachable, build and test everything on the synthetic stand-in (`python run_all.py --synthetic`), so the real run stays just `python run_all.py`.

## Deliverables
- A recruiter-facing `README.md`: question, data, method, key figures, results, limitations, how to reproduce, dataset credit.
- A self-contained interactive HTML explorer in `docs/` (GitHub Pages ready, no network needed).
- One command that rebuilds everything: `python run_all.py`. Pinned dependencies (`requirements.txt`), a few `pytest` tests, runnable on a laptop CPU.

## Project conventions
- Code lives in `src/plasma_oes/`. `run_all.py` adds `src/` to `sys.path`, so no install step is needed.
- Data directory: `data/` (override with `--data-dir` or the `PLASMA_OES_DATA` environment variable).
- Train/test splits must keep every run (one 5-frame recipe step, see `DECISIONS.md`) entirely on one side. Never use a random frame-level split except to reproduce the authors' protocol for comparison.
- Run the tests with `python -m pytest`.
