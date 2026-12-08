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
   - Within a session, the recipe changes **every 5 frames** (at `index % 5 == 0`): 162,500 recipe steps in all. ICP and table power are drawn at random for each step, while pressure climbs in stairs and the flows sweep slowly up and down (triangle waves), so neighbouring steps resemble each other. The first frame of a step carries the transition transient. *Correction:* an earlier version of this entry said every setting was random per step; the full data shows only the two powers are.
   - **Decision:** a *run* = one 5-frame recipe step (`step = index // 5`). It is the unit that shares one process condition, so all its frames go to the same side of every split.
   - **Stricter check:** results are also reported with contiguous blocks of 1,000 steps (5,000 frames, about 1/160 of the data) held out together. Because pressure and flows sweep slowly, a held-out step usually has near-twins a few steps away; whole blocks remove them, and also guard against slow chamber drift. (On the 6,000-frame synthetic stand-in, blocks shrink to 35 frames so there are still ~170 of them.)
10. **The authors' split keeps whole recipe steps together** (130,001 / 16,249 / 16,250 steps = 650,005 / 81,245 / 81,250 frames for train / val / test). Each CSV's rows are shuffled, but every 5-frame step sits entirely in one split, so no test frame shares a process condition with a training frame. *Correction:* an earlier note here, based on a 7-block sample, said the split was frame-level and leaky. The full extraction shows it is not, and the claim was withdrawn before any result used it. Their split is still random *in time*: the nearest training frame is usually only a few frames away from a test frame, so slow chamber drift is shared between train and test. The time-blocked split (decision 9) tests that. The shipped `train/val/test` labels are used as-is to reproduce their protocol.

## Units and labels

11. **Physical units** come from the full-scale factors in the authors' demo notebook: ICP (RF2) 3000 W, table (RF1) 600 W, pressure 100 mTorr, flows 2× their maximum (Ar 70, O2 50, CF4 84, SF6 52 sccm). **DC bias has no published scale**, so it is reported in normalised units (0–1 of the logged range). The authors' RMSE plots multiply by 1000, which hints at a ~1000 V full scale, but that is not stated, so no volts are claimed.
12. **DC-bias ceiling.** About 1.9 % of frames read exactly 1.0 (the logged maximum). These are censored readings, so they are excluded from DC-bias training and scoring, as the authors also did (`DC_BIAS < 1.0`).
13. **Plasma-off frames** (ICP power below 5 % of full scale, 493 frames, nearly all at the first frame of a step) are excluded from modelling.
14. **Gas-mix label** = which gases flow above 2 % of the normalised range, decided per recipe step from the median flow. Classes are Ar, O2, Ar/O2, CF4/O2, SF6/O2, plus CF4/SF6/O2 for the 10,480 frames (2,096 steps) where CF4 was left on during an SF6/O2 session. Combinations covering fewer than 0.5 % of frames (a few dozen frames) are labelled `other` and left out of classification.

## Tooling

15. **No deep-learning framework.** Everything runs on scikit-learn and NumPy on a laptop CPU: PCA, ridge, gradient boosting, logistic regression and a small MLP. That keeps the comparison with the authors' GPU-trained ConvNeXt autoencoder honest about the cost difference.
16. **No pyarrow/parquet.** Tables are stored as CSV / `.npz`, which keeps the dependency set small.
17. **No GitHub CLI** (`gh`) on this machine, so the repo is not pushed automatically. The push command is in `BLOCKERS.md`.

## Extraction

18. **Flow deadband in `tool.npy`.** Flow readings at or below 0.01 of the normalised range are stored as exactly 0 in `tool.npy`; the CSVs keep the raw values (−0.009 to +0.01). Above that the two agree exactly. The `tool.npy` values are used, and the 2 % gas-on threshold (decision 14) sits above the deadband.
19. **Extraction check.** One pass over all 5,279 xz blocks (12 processes, 5.0 minutes) read 3,250,005 tar members with no broken member chain between blocks. All 812,500 spectra were joined to their tool vectors, with none unmatched. The split sizes (650,005 / 81,245 / 81,250) match the authors' CSVs.

## Spectra

20. **Wavelength axis.** The authors' cubic calibration is kept. Against 62 strong, isolated NIST lines of the feed gases its RMS residual is 0.466 nm. A re-fit reached 0.443 nm, short of the 30 % improvement required to replace it. The spectrometer shifts between sessions, so each gas mix gets a constant offset, estimated from its ten strongest clean lines and removed before line assignment: Ar −0.03, O2 −0.30, Ar/O2 −0.27, CF4/O2 −0.37, SF6/O2 −0.24, CF4/SF6/O2 −0.37 nm. The FWHM of each mix's strongest line is 0.94–1.47 nm, so lines closer than about 1 nm merge (the O I 777 triplet is always one peak).
21. **Spectra are scaled 0–1 per frame.** The authors scaled every spectrum in the archive so its minimum is 0 and its brightest pixel 1. Absolute brightness is gone; relative intensities and line ratios are what carry information, and ratios also cancel the scaling.
22. **Background offset.** Between the lines, each scaled spectrum sits on a near-flat level of about 0.5–0.7 % of the brightest line, and this level changes from step to step. It is not in the tool log. Inside pure gases the logged settings do not explain it (cross-validated R² −0.12 for Ar, 0.06 for O2), while in CF4/O2 they do (0.80), because real broadband emission contributes there. It dominates a naive PCA of square-root spectra: in Ar, PC1 holds 75.5 % of the variance and tracks the background with Spearman ρ 0.996. **Decision:** the PCA maps use each spectrum minus its own 10th percentile, on a linear scale, so their components describe line changes. The prediction models use square-root spectra as they are, because whatever the background carries is fair input.
23. **Line identification.**
    - **Candidates:** NIST ASD lines of elements that can be in the chamber: the feed gases, Si from the wafer, and H and N as impurities.
    - **Score:** log NIST relative intensity, minus a wavelength-mismatch penalty (σ 0.25 nm, window ±0.6 nm), plus 0.7 for neutral lines, minus 1.0 for impurities.
    - **Strongest-line rule:** a species is used only if its strongest lines in the 200–1080 nm range are among the peaks, so a faint H-ε line without H-α is rejected.
    - **Molecular band heads** (OH, N2, N2+, CN, CH, CO, C2, O2+, each only where the mix has its elements) win when no atomic line lies within 0.25 nm.
    - **Second order:** a peak with no match is labelled second order if a stronger peak sits at half its wavelength.
    - **"Firm"** means a neutral feed-gas line within 0.4 nm whose species' strongest line is also seen, with no other species of similar score and no band head within 1 nm. Everything else that has a label is "tentative".
    - **Result:** 378 peaks: 181 firm (all Ar I, O I, F I or S I), 172 tentative, 25 unassigned. Figures label only firm lines.

## Modelling

24. **Survey size and features.** The cross-validated survey (every target × three split schemes) uses 10,000 recipe steps, about 50,000 frames, so `python run_all.py` stays near ten minutes on a laptop CPU (`--max-steps` raises it). Features are 50 principal components of square-root spectra, fitted on the training fold only (15,000 rows).
    - **Models:** ridge and histogram gradient boosting for every setting; logistic regression for the gas mix; a small MLP (128-64) only for DC bias, the target the authors modelled.
    - **Single-gas folds:** a fold whose training part holds only one gas mix gets no gas-mix classifier. This only happens on tiny data.
25. **Full-scale DC-bias comparison.** To compare like with like, DC bias is also modelled on every frame with DC < 1.0. That gives 637,801 training frames under the authors' split, the same count as theirs. Three input sets are used: the three settings the authors used (RF1, RF2, pressure), the spectrum (50 PCs), and both. Each is scored on the authors' test split and on a time-blocked hold-out (one fifth of the 5,000-frame blocks).
26. **No random frame-level split.** The authors' split already keeps steps whole (decision 10), so no comparison needs a frame-level split, and none is used (CLAUDE.md allows one only to reproduce their protocol).
