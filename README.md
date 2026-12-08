# What does a plasma's light tell you?

**Optical emission spectroscopy (OES) of an industrial ICP etch tool.** 812,500 spectra are matched to NIST emission lines, mapped with PCA, and used to predict the tool's settings from the spectrum alone. Every run stays on one side of every train/test split.

The whole project runs in Python on a laptop CPU from public data. One command, `python run_all.py`, downloads the data and rebuilds every table, figure and the interactive explorer.

**[Open the interactive explorer](https://mmx-76.github.io/plasma-spectrum-analysis/)** to browse the spectra, line trends, PCA map and prediction results.

![Mean emission spectrum of each gas mix, with the strongest identified lines](figures/fig2_mean_spectra.png)

## The question

OES is the cheapest in-situ sensor on a plasma etch tool: a fibre on a viewport and a spectrometer, with nothing touching the wafer. Fabs use it for endpoint detection, fault detection and chamber matching. This project asks **how much the spectrum alone tells you about the plasma**:

1. Which emission lines are there, and how do they change with the gas mix and the tool settings?
2. What structure does PCA find in the spectra?
3. Can the spectrum predict the gas mix and the logged settings (RF powers, pressure, flows, DC bias) for runs it has never seen?
4. How does that compare with the dataset authors' deep-learning approach?

## Key results

- **Line identification.** 378 peaks were found in the six mean spectra. 181 are firm matches to NIST lines (Ar I, O I, F I, S I), 172 are tentative (ion lines, impurities, molecular bands) and 25 stay unassigned. The authors' wavelength calibration agrees with 62 NIST lines to 0.47 nm RMS, and a drift of up to 0.37 nm between sessions was found and corrected.
- **Line ratios track the process.** In Ar/O2, the actinometry ratio O I 844.6 / Ar I 750.4 rises with the O2 fraction (Spearman ρ = 0.82 over 30,000 recipe steps). In SF6/O2, F I 703.7 / O I 844.6 falls with it (ρ = −0.93).
- **PCA finds the process knobs.** Inside each chemistry, the first principal component follows one setting:
  - ICP power in Ar (ρ = 0.86);
  - pressure in O2 (0.70);
  - the O2 fraction in Ar/O2, CF4/O2 and SF6/O2 (−0.70, −0.94, −0.92).

  Across all chemistries, 7 components hold 95 % of the variance.
- **The spectrum alone reads most settings, even on stretches of time the model never saw** (5,000-frame blocks held out together):

  | Setting | R² | Error (MAE) |
  |---|---|---|
  | ICP power | 0.92 | 134 W (4.5 % of full scale) |
  | Pressure | 0.90 | 4.5 mTorr |
  | O2 fraction | 0.96 | 0.028 |
  | DC bias (full-data model) | 0.87 | 6.3 % of its range |

  Gas-mix classification is 99.6 % accurate.
- **How the split is made changes the answer.** With random (run-grouped) splits, Ar flow looks predictable (R² 0.68). Holding out whole blocks of time drops it to 0.12. The flows sweep slowly, so a random split lets the model match a test step to near-identical neighbours. ICP power, pressure and O2 fraction barely move under the stricter split, so that information really is in the spectrum.
- **With the settings included, gradient boosting on a laptop CPU nearly matches the authors' GPU-trained deep generative model** for DC bias, on their own split:

  | Inputs | Authors' MAE | This project's MAE |
  |---|---|---|
  | Spectrum + settings | 0.0107 (their inputs also include camera images) | 0.0116 |
  | Settings alone | 0.083 | 0.081 |
  | Spectrum | 0.034 (spectrum + image) | 0.052 (spectrum only) |

- **A data quirk, found and handled.** The dataset authors scaled every spectrum to 0–1. Even so, the level between the lines varies from step to step, nothing in the tool log explains it in pure Ar or O2, and it dominates a naive PCA (75 % of the variance in pure Ar). The PCA maps here remove it.

**Interactive explorer:** [open it online](https://mmx-76.github.io/plasma-spectrum-analysis/), or open [`docs/index.html`](docs/index.html) in any browser. It is a single self-contained page (no network needed). It covers spectra and line tables per gas mix, line-ratio trends, a clickable PCA map that rebuilds the spectrum behind any point, and every prediction result.

## Data

The **Fluorocarbon ICP data set** (Daly, Fieldsend, Hassall and Tabor, Zenodo 2023, CC BY 4.0) was recorded on an Oxford Instruments PlasmaPro 100 ICP etcher processing silicon. Each of its 812,500 frames pairs three things:

- an **OES spectrum**: 3,072 pixels covering about 200–1,080 nm, scaled 0–1 per frame by the authors;
- a **camera image** of the plasma. It is not used here, but the archive is kept so the images can be extracted later;
- the **tool log**: ICP (source) and table (bias) RF power, Ar, O2, CF4 and SF6 flows, chamber pressure and DC bias.

![Timeline of the recording: six sessions, five chemistries](figures/fig1_dataset_timeline.png)

The recording runs through six chemistry sessions. Inside a session the recipe changes every 5 frames. The two RF powers are random for each step, while the pressure climbs in stairs and the flows sweep slowly up and down. **A run here is one 5-frame recipe step**, and no split ever puts frames of the same step on both sides.

| Gas mix | Frames | Recipe steps |
|---|---:|---:|
| SF6/O2 | 326,975 | 65,395 |
| CF4/O2 | 224,965 | 44,993 |
| Ar/O2 | 150,000 | 30,000 |
| Ar | 50,000 | 10,000 |
| O2 | 50,000 | 10,000 |
| CF4/SF6/O2 (CF4 left on at the end of an SF6/O2 session) | 10,480 | 2,096 |
| other (transient combinations, left out) | 80 | 16 |

The archive is 48.8 GB in ten parts.
- **Download:** resumes after an interruption and checks every part's MD5 against a committed copy of the Zenodo manifest.
- **Extraction:** decompresses the archive's 5,279 independent xz blocks in parallel, each checked by its CRC64. It keeps the spectra and logs and skips the images (92 % of the bytes).
- **Result:** all 812,500 frames, extracted in 5 minutes.

## Method

1. **Emission lines.**
   - Take the mean spectrum of each gas mix and find its peaks to a fraction of a pixel.
   - Match each peak to the NIST Atomic Spectra Database, using only elements that can be in the chamber: the feed gases, Si from the wafer, and H and N as impurities.
   - Check consistency: a weak line is accepted only if its species' strongest line is also seen.
   - Label molecular band heads (C2 Swan, CO Ångström, O2+, OH, N2...) only where the mix contains their elements, and detect second-order images.
   - Mark each label *firm* or *tentative* ([DECISIONS.md](DECISIONS.md) #23). The calibration is checked against NIST and the per-session wavelength offsets are removed.
2. **Line trends.** Integrate the intensities of 15 diagnostic lines in every frame, then compute the rank correlation of recipe-step medians with each setting, inside each gas mix. Every spectrum is scaled to its brightest line, so a line intensity is already a ratio to that line.
3. **PCA.** Each spectrum minus its own background level, on a linear scale. One PCA runs across all mixes (equal frames per mix) and one inside each mix.
4. **Prediction.**
   - **Features:** 50 principal components of square-root spectra, fitted on the training data only.
   - **Models:** ridge regression and histogram gradient boosting for every setting, a small MLP for DC bias, and logistic regression for the gas mix.
   - **Splits** (all run-grouped):
     - the authors' own train/test split (whole recipe steps, random in time);
     - 5-fold cross-validation grouped by recipe step;
     - 5-fold cross-validation grouped by **5,000-frame time block**, the strict test.
   - **Scale:** the survey uses 10,000 random recipe steps. DC bias is also modelled on every usable frame (637,801 training frames, the same as the authors) for the comparison.

## Results

### Emission lines follow the process

![Line ratios against the settings that drive them](figures/fig3_line_ratios.png)

- **O atoms in Ar/O2.** O I 844.6 nm relative to Ar I 750.4 nm (actinometry) rises steadily with the O2 share of the flow.
- **F atoms in SF6/O2.** F I 703.7 relative to O I 844.6 falls as O2 replaces SF6.
- **Power in Ar.** The Ar I 763.5 / 811.5 ratio rises with ICP power (ρ = 0.81).

Correlations for every detected key line and setting are in `results/line_setting_correlations.csv` and the explorer's *Line trends* tab.

### PCA: inside one chemistry, PC1 is a process knob

![PCA inside three gas mixes, coloured by the setting PC1 follows](figures/fig6_pca_within_mix.png)

Across all six mixes, PC1–PC3 explain 49 %, 23 % and 12 % of the variance, and the mixes separate cleanly (`figures/fig5_pca_map.png`). Inside a single mix, the leading components line up with individual settings (`results/pca_within_mix.csv`). The second and third components usually follow pressure or ICP power.

### Reading the settings from the spectrum

![R² of each setting under three run-grouped splits](figures/fig7_prediction_r2.png)

Spectrum only, gradient boosting, **time-blocked** 5-fold cross-validation (survey of 10,000 recipe steps; flows are scored only in the mixes that use that gas):

| Setting | R² | MAE | MAE, % of full scale |
|---|---:|---:|---:|
| ICP (source) power | 0.92 | 134 W | 4.5 |
| Table (bias) power | 0.66 | 64 W | 10.7 |
| Pressure | 0.90 | 4.5 mTorr | 4.5 |
| O2 fraction of the flow | 0.96 | 0.028 | 2.8 |
| CF4 flow | 0.88 | 6.0 sccm | 7.1 |
| SF6 flow | 0.84 | 4.4 sccm | 8.4 |
| O2 flow | 0.69 | 5.6 sccm | 11.2 |
| Ar flow | 0.12 | 14.0 sccm | 20.0 |
| DC bias (normalised) | 0.76 | 0.085 | 8.5 |
| Gas mix (6 classes) | accuracy 99.6 % (balanced 95.4 %) | | |

- **Source power and pressure are easy; table power is hard.** In an ICP, the source power sets the plasma density and with it the light. The table (bias) power mainly sets the energy of ions hitting the wafer, which changes the bulk plasma's emission much less.
- **Gas mix.** The lower balanced accuracy comes from the small CF4/SF6/O2 class. It sits in two or three time blocks, so holding them out leaves the model few examples, and 27 % of its frames are called SF6/O2.

![Predicted vs logged on held-out stretches of time](figures/fig9_predicted_vs_logged.png)

### Comparison with the authors

![DC-bias error compared with the authors' published results](figures/fig8_dc_bias_vs_authors.png)

MAE of normalised DC bias on frames below the 1.0 ceiling (the authors' filter):

| Inputs | Authors: generative autoencoder + dense NN (GPU) | This project, authors' split (CPU) | This project, time-blocked |
|---|---:|---:|---:|
| Settings only (RF1, RF2, pressure) | 0.0825 (validation) | 0.0813 | 0.0857 |
| Spectrum (authors: spectrum + camera image) | 0.034 | 0.0521 | 0.0627 |
| Spectrum (authors: + image) + settings | 0.0107 | 0.0116 | 0.0147 |

- **Close, but not the same inputs.** The authors' encoder also sees the camera image, so their spectrum rows are not like-for-like.
- **Their settings-only baseline leaves out the gas flows.** With all seven logged settings, gradient boosting reaches a DC-bias MAE of 0.020 without any spectrum (survey). Much of what the spectrum adds to the three-setting model is the chemistry the flows would have given.
- **Their split is fair but forgiving.** It keeps recipe steps whole, yet the nearest training frame is typically 2 frames away from a test frame. Under the time-blocked hold-out that gap is about 1,550 frames, and every error grows by 5–27 %.

All numbers are in `results/dc_bias_full_scale.csv` and `results/comparison_with_authors.json`.

### A data quirk worth knowing about

![The unlogged background offset and what explains it](figures/fig10_background_offset.png)

After the authors' 0–1 scaling, the level between the lines (about 0.5–0.7 % of the brightest line) still varies from step to step, and the tool log does not explain it in pure Ar or O2. A naive PCA spends its first component on it: 75 % of the variance in Ar, ρ = 0.996 with the background. The PCA maps therefore subtract each spectrum's own background level first.

## Limitations

- **Relative intensities only.** The archive's spectra are min–max scaled per frame, so absolute brightness, often the most useful OES signal, is gone. Only ratios and spectral shape remain.
- **Resolution about 1–1.5 nm.** Close lines blend (the O I 777 triplet is one peak), and molecular bands are labelled only tentatively from a short list of band heads. Some strong features have no firm assignment, for example the band near 438 nm in all the fluorinated mixes.
- **DC bias has no published scale**, so it is reported in normalised units (0–1 of the logged range), as the authors did.
- **One tool, one campaign, randomised recipes.** The time-blocked split tests generalisation over time inside this campaign. It does not test transfer to another chamber, wafer type or production recipe.
- **Survey scale.** The cross-validated survey uses 10,000 of the 162,500 recipe steps to keep the run near ten minutes. Only DC bias is modelled on the full data.
- **The camera images are not used.** The authors' best spectrum-only result also uses them.
- **The authors' numbers come from their published notebooks.** Their settings-only score is a validation MAE (no test score was saved).

## Reproduce

Needs Python 3.10+ and, for the real data, about 60 GB of free disk. Tested with Python 3.12 on Windows 11, CPU only (20 threads, 32 GB RAM).

```bash
git clone https://github.com/mmx-76/plasma-spectrum-analysis.git
cd plasma-spectrum-analysis
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt

python run_all.py --synthetic     # ~3 min, no download: the whole pipeline on a small synthetic stand-in
python run_all.py                 # the real data: 48.8 GB download, then ~17 min of compute
python -m pytest                  # unit tests (line assignment, run-grouped splits, download, extraction)
```

| Option | Effect |
|---|---|
| `--synthetic` | Small synthetic stand-in with the same layout; outputs go to `data/synthetic/outputs/`. |
| `--sample 0.05` | Downloads a random 5 % of the archive's xz blocks (under 3 GB) for a quick look at real data; `--sample 0.01` runs end to end in about 4 minutes. |
| `--data-dir PATH` or `PLASMA_OES_DATA` | Where the data lives (default `./data`). |
| `--from-stage S`, `--until S` | Rerun part of the pipeline: `download`, `extract`, `dataset`, `lines`, `pca`, `predict`, `figures`, `explorer`. Finished stages are skipped. |
| `--max-steps N` | Recipe steps in the prediction survey (default 10,000). |

Run times on the test machine:

| Stage | Time |
|---|---|
| Download (network-bound) | about 14 min |
| Extraction | 5 min |
| Tables, lines, PCA | about 1.5 min |
| Prediction | about 9 min |
| Figures and explorer | about 10 s |

The data never enter git: `data/` is ignored, and only small derived results are committed.

## Repository layout

```
run_all.py                 one command for the whole pipeline
src/plasma_oes/
  download.py              resumable, MD5-checked Zenodo download (parallel byte ranges)
  extract.py, xzblocks.py  parallel multi-block xz + tar scan; spectra to a float16 memmap
  dataset.py               frames and recipe-step tables, gas-mix labels, physical units
  nist.py, wavelength.py   NIST ASD line lists (cached) and the pixel-to-wavelength calibration
  lines.py                 peaks, line identification, calibration check, line trends
  pca.py                   PCA maps and the background-offset diagnostic
  predict.py               run-grouped splits, models, the comparison with the authors
  figures.py, explorer.py  static figures and the self-contained HTML explorer
  synthetic.py             synthetic stand-in archive with the same layout
  config.py, pipeline.py   paths, constants and the stage runner
results/                   metrics and tables (CSV / JSON)
figures/                   the figures above
docs/index.html            interactive explorer (GitHub Pages ready)
reference/                 Zenodo manifest (sizes, MD5) and cached NIST line lists
tests/                     pytest suite
DECISIONS.md               every judgement call, with the reason
```

## Credits and licence

- **Data:** G. A. Daly, J. E. Fieldsend, G. Hassall and G. R. Tabor, *Data-driven plasma modelling: Fluorocarbon ICP data set* (v1.0), Zenodo, 2023. [doi:10.5281/zenodo.7704879](https://doi.org/10.5281/zenodo.7704879), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data are not redistributed here; `run_all.py` downloads them from Zenodo.
- **Paper:** G. A. Daly, J. E. Fieldsend, G. Hassall and G. R. Tabor, "Data-driven plasma modelling: surrogate collisional radiative models of fluorocarbon plasmas from deep generative autoencoders", *Machine Learning: Science and Technology* 4, 035035 (2023). [doi:10.1088/2632-2153/aced7f](https://doi.org/10.1088/2632-2153/aced7f)
- **Authors' code**, read for their protocol and published numbers: [gregdaly/generative_modelling_for_optical_plasma_diagnostics](https://github.com/gregdaly/generative_modelling_for_optical_plasma_diagnostics)
- **Line data:** A. Kramida, Yu. Ralchenko, J. Reader and NIST ASD Team, *NIST Atomic Spectra Database* (version 5.x), [physics.nist.gov/asd](https://physics.nist.gov/asd). Cached in `reference/nist/`.
- **Molecular band heads:** R. W. B. Pearse and A. G. Gaydon, *The Identification of Molecular Spectra*.
- **Code:** MIT licence, see [LICENSE](LICENSE).
