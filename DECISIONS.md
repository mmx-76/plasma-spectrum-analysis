# Decisions log

Judgement calls made while building this project, with the reason for each. Newest last.

## Data access

1. **Full archive, kept on disk.** The Zenodo record (DOI 10.5281/zenodo.7704879, v1.0, CC BY 4.0) is one `.tar.xz` split into ten 4.88 GB byte-chunks (48.8 GB total, 132.8 GB uncompressed). zenodo.org was reachable, so the real data is used (the synthetic stand-in is kept for tests and `--synthetic` demos). The parts stay on disk after extraction so the optical images can be extracted later without downloading again.
2. **Parallel byte-range download.** Single connections to Zenodo ran at 2–15 MB/s in a quick test; six parallel connections gave ~14 MB/s combined. The downloader fetches 256 MiB segments over 8 connections. Each segment's file size *is* its progress, so resuming needs no state file. A part is accepted only when the md5 of the reassembled file matches the manifest.
3. **Committed manifest.** `reference/zenodo_7704879_manifest.json` stores the file names, sizes and md5 sums from the Zenodo API on 2026-12-08. The pipeline verifies against this copy, so a silent change to the record would be detected rather than absorbed.
4. **Disk-space guard.** Before downloading, the remaining bytes, one extra part (needed briefly while a part is reassembled) and 8 GB of headroom for later stages must fit in free space. During the download, it stops cleanly if free space drops below 5 GB.

## Understanding the archive (from probing it with HTTP range requests)

5. **The archive is multi-block xz.** It has 5,279 independently compressed 24 MiB blocks, and the index at the end of the last part lists every block's offset. This allows (a) parallel extraction on all CPU cores and (b) a `--sample` mode that downloads only a random subset of blocks, each verified by its own CRC64. The full run still uses the md5-verified parts.
6. **Layout.** `generative_model-fluorocarbon_data_set/` holds three tool-log CSVs (train/val/test) and `data_in_files/{train,val,test}_paired<N>/` folders. Each folder holds `tool.npy` (9 float64 values), `spectra.npy` (3072 float32) and `image.npy` (96×128×3 float32). The folders appear in shuffled order, so every block mixes spectra with images and the whole archive must be read to get every spectrum.
7. **`tool.npy` column order** is `index, RF2_NET, RF1_NET, Ar_FLOW, O2_FLOW, CF4_FLOW, SF6_FLOW, APC_PRESSURE, DC_BIAS`, the same as the CSV header. Element 0 is the chronological frame index (checked against the CSV: `train_paired400505` ↔ CSV row 400505 ↔ index 447568). Negative flow noise is clipped to 0 in `tool.npy` but not in the CSVs.
8. **Images skipped.** Per the brief, `image.npy` members are read past without being stored (about 92 % of the uncompressed bytes).

## What a "run" is

9. **No run ID exists**, so it was reconstructed from the chronological index of all 812,500 frames:
   - Six contiguous chemistry sessions: Ar (frames 0–49,999), CF4/O2 (50,000–274,999), Ar/O2 (275,000–424,999), O2 (425,000–474,999), SF6/O2 (475,000–524,999, where CF4 also flows at ~20 sccm in the last 10,479 frames), and SF6/O2 (525,000–812,499).
   - Within a session, the tool moves to a **new random recipe every 5 frames**: ICP power, table power, pressure and flows all change together at `index % 5 == 0`. That is 162,500 distinct recipe steps. The first frame of a step carries the transition transient.
   - **Decision:** a *run* = one 5-frame recipe step (`step = index // 5`). It is the unit that shares one process condition, so all its frames go to the same side of every split.
   - **Stricter check:** results are also reported with contiguous blocks of 1,000 steps (5,000 frames, about 1/160 of the data) held out together. This also guards against slow chamber drift making neighbouring steps look alike.
10. **The authors' split keeps whole recipe steps together** (130,001 / 16,249 / 16,250 steps = 650,005 / 81,245 / 81,250 frames for train / val / test). Each CSV's rows are shuffled, but every 5-frame step sits entirely in one split, so no test frame shares a process condition with a training frame. *Correction:* an earlier note here, based on a 7-block sample, said the split was frame-level and leaky. The full extraction shows it is not, and the claim was withdrawn before any result used it. Their split is still random *in time*: the nearest training frame is usually only a few frames away from a test frame, so slow chamber drift is shared between train and test. The time-blocked split (decision 9) tests that. The shipped `train/val/test` labels are used as-is to reproduce their protocol.

## Units and labels

11. **Physical units** come from the full-scale factors in the authors' demo notebook: ICP (RF2) 3000 W, table (RF1) 600 W, pressure 100 mTorr, flows 2× their maximum (Ar 70, O2 50, CF4 84, SF6 52 sccm). **DC bias has no published scale**, so it is reported in normalised units (0–1 of the logged range). The authors' RMSE plots multiply by 1000, which hints at a ~1000 V full scale, but that is not stated, so no volts are claimed.
12. **DC-bias ceiling.** About 1.9 % of frames read exactly 1.0 (the logged maximum). These are censored readings, so they are excluded from DC-bias training and scoring, as the authors also did (`DC_BIAS < 1.0`).
13. **Plasma-off frames** (ICP power below 5 % of full scale, 493 frames, nearly all at the first frame of a step) are excluded from modelling.
14. **Gas-mix label** = which gases flow above 2 % of the normalised range, decided per recipe step from the median flow. Classes are Ar, O2, Ar/O2, CF4/O2, SF6/O2, plus CF4/SF6/O2 for the 10,479 frames where CF4 was left on during an SF6/O2 session. Combinations covering fewer than 0.5 % of frames (a few dozen frames) are labelled `other` and left out of classification.

## Tooling

15. **No deep-learning framework.** Everything runs on scikit-learn and NumPy on a laptop CPU: PCA, ridge, PLS, gradient boosting and a small MLP. That keeps the comparison with the authors' GPU-trained ConvNeXt autoencoder honest about the cost difference.
16. **No pyarrow/parquet.** Tables are stored as CSV / `.npz`, which keeps the dependency set small.
17. **No GitHub CLI** (`gh`) on this machine, so the repo is not pushed automatically. The push command is in `BLOCKERS.md`.
