# The AuNR-SMA dataset

The data behind the paper are in our public
[Google Drive folder](https://drive.google.com/drive/folders/10ib3a317GnvsV7skDOs4LRmjGoQxSwdk):
the simulated single-particle spectra that every fit needs, the measured spectra, the TEM size data
and the stored fit results from which the published figures were drawn. This page describes what
each folder holds, which original (v0) notebook used it and which paper figure depends on it.

## Getting the data

```bash
uv run scripts/download_data.py                        # into ./data
uv run scripts/download_data.py --output /path/to/data  # anywhere else
export AUNR_SMA_DATA=/path/to/data                      # then tell the package where it is
```

The folder holds 1,745 files, 4.34 GB (4,344,039,187 bytes). The script mirrors it, then checks
every file listed in [`data_manifest.csv`](../data_manifest.csv) for presence, size and SHA-256, and
exits with an error if anything differs. Re-running it resumes an interrupted download. Files that
already exist are skipped, so delete a file that fails verification before re-running. If every
listed file is already present with the right size, the script only verifies and does not contact
Google Drive (`--force-download` contacts it anyway); `--skip-verify` skips the check. Google Drive
sometimes refuses large downloads for a while ("too many users have viewed or downloaded this
file"); in that case, wait and re-run. The script does the downloading with `aunr_sma.download`,
whose `ensure(patterns)` fetches only the files that match some patterns; the getting-started
notebook uses it to download what each of its sections reads.

Finally, the script extracts the Fig 4j aggregates from `Edge_cutoff_data/edge_cutoff_data.zip`
into `Edge_cutoff_data/edge_cutoff_data/` (6.2 GB more; `--no-extract` skips this). The archive
uses Deflate64 compression, which Python's `zipfile` cannot read, so the script calls `unzip`
(Info-ZIP, installed on macOS and most Linux systems) or, failing that, 7-Zip (`7z`, `7zz` or
`7za`); `bsdtar` cannot read Deflate64. Files already extracted with the right size are skipped.
Without either tool, the script prints the command to run and exits with an error. To extract by
hand:

```bash
unzip -o "$AUNR_SMA_DATA/Edge_cutoff_data/edge_cutoff_data.zip" \
      -d "$AUNR_SMA_DATA/Edge_cutoff_data/edge_cutoff_data"
```

`aunr_sma.config.data_dir()` finds the dataset from an explicit argument, then the `AUNR_SMA_DATA`
environment variable, then `./data` in the working directory.

## License

The dataset does not state a license, and the code's MIT license does not cover it. Please contact
us before redistributing the data.

## The 795 nm and 790 nm cut-offs

Two numbers in the folder and file names work together and are intentional. A spectrum is analyzed
only if its longitudinal plasmon peak lies **above 795 nm** (`aunr_sma.config.PEAK_THRESHOLD_NM`),
and the fitted part of the spectrum is **truncated at 790 nm** (`aunr_sma.config.TRUNCATION_NM`):
the fit uses wavelengths of 790 nm and above, so there are always at least 5 nm of data between the
edge of the window and the peak. "790 nm on" in a name refers to this truncation. Spectra that do
not return to baseline on the red edge are fitted with a **650 nm** blue edge instead
(`aunr_sma.config.CONSTRAINED_BLUE_EDGE_NM`); their result files end in `650_nm_on.joblib`. In v0,
the 795 nm gate is applied after fitting (fits are generated for peaks at 790 nm or above), and the
figures differ: some compare with `>`, some with `>=`, and the Fig 3a–d path applies no 795 nm gate
(A5-03). v1 reproduces this for the figures; [known_issues.md](known_issues.md) lists the details.
For new spectra, `analyze_spectrum` and `run_batch` apply the 795 nm gate before fitting by default
(`paper_filters=False` reproduces v0).

## Contents

Notebook abbreviations (all in tag [v0.0.0](https://github.com/smglsn12/AuNR-SMA/tree/v0.0.0)):
**Main** = `AuNR_SMA_Use_and_analysis.ipynb`, **Fig1** = `Figure 1 and overlap examples.ipynb`,
**Edge** = `Edge_cutoff_threshold_selection.ipynb`, **Flow** = `flowchart_overlap_bar_plots.ipynb`,
**App2** = `Application_2_code.ipynb` and `Application_2_Fig.ipynb`, **NaBH4-1** / **NaBH4-2** =
`NaBH4_in_diglyme_experiments.ipynb` / `NaBH4_in_diglyme_experiments_2.ipynb`, **HT-val** =
`high_throughput_validation_data_processing.ipynb`, **HT-raw** =
`raw_data_analysis_unlabeled_HT_run.ipynb`.

The three datasets highlighted in the README (simulated spectra, validation set, unlabeled HT run)
are loaded as tables by `aunr_sma.datasets`; the tables below list the files behind them.

Stored fit results (`.joblib`) are pickled v0 `Deconvolution_Output` objects, or lists of them for
spectra whose fit was uncertain. Sizes are as downloaded, in decimal units (1 MB = 10⁶ bytes).

### Folders

| Folder | Contents | v0 notebook | Paper figure / table | Size |
|---|---|---|---|---|
| `Au NR Profiles (for size prediction model)/` | 4 joblibs of simulated absorption spectra. `AuNR_Profiles_1_23_21.joblib` is the basis set of the paper's fits: 46 diameters (5–50 nm) × 491 lengths (10–500 nm) × 1299 wavelengths (401–1699 nm) of orientation-averaged absorption cross sections (m²) of rods with hemispherical ends in water (permittivity 1.8), from SCUFF-EM with the Johnson and Christy optical constants. Only the 10,754 rods with an aspect ratio above 1.5 and up to 10 were simulated; the other cells hold zeros. The other three (aspect-ratio and sphere matrices) are loaded by v0 but used only by fit variants that were dropped in v1. | every `Absorption_decon(...)` call (Main, Fig1) | any new fit: Fig 1c–d, 4a, 4c, 4g–h; regenerating any stored fit | 1,145 MB |
| `All Spectra Corrected 11_23/` | 255 CSV spectra of the validation samples: 253 digitized literature spectra and our `Long Rod` and `Short_Rod_Wang` samples. The HT validation spectra are in `Nimbus_070721_post_clean_use.csv`. | Main (cells 014, 020, 070, 072) | Fig 4a, 4c, 4g, 4h (re-fitted); input of the Fig 2 validation fits | 4.3 MB |
| `PAPER FILES 790 nm on processed/` | The validation fits used in the paper. `790 nm on with true vals/` (67 files, renamed without the run prefix/suffix) holds the fits with known sizes; `790 nm on not used/` holds `Fit Uncertian/` (20), `No true vals/` (15) and `Crazy synthesis conditions/` (19). Curated by hand (see below). | Main (cell 052), Flow, Edge | Fig 2e–i, 4b, 4d, 4e, 4j (the 790 nm bar), 4l | 541 MB |
| `040424_validation/` | Raw outputs of the v0 validation-fit runs, sorted by hand into `790 nm on with true vals/` (76) and `790 nm on red cutoff not used/` (`Fit Uncertian/` 27, `No true vals/` 15, `Crazy synthesis conditions/` 3). File names keep the run prefix (`len_dia_correlation…`, `len_dia_rel_std…`) and suffix (`790_nm_on`, `650_nm_on`). | Main (cells 014, 017 write here), Fig1 | Fig 1c–d, 2b–d, SI S1 and S2 (the Long Rod fit, `len_dia_rel_stdLong Rod650_nm_on.joblib`) | 541 MB |
| `790 nm on red cutoff processed/` | Fits of the spectra that do not return to baseline, made with the 790 nm truncation instead of the 650 nm procedure: `790 nm on red cutoff with true vals/` (56) and `790 nm on red cutoff not used/` (19). | Flow (cells 18–20), Edge (cells 7–8) | Fig 4k (red bar) | 410 MB |
| `Edge_cutoff_data/` | `edge_cutoff_data.zip`: the per-cut-off aggregates for the edge-cut-off study (contents below). | Edge (cells 16–22) | Fig 4j | 836 MB (6.2 GB extracted) |
| `TEM_Results/` | TEM size measurements: 64 `.mat` files (HT and manually measured samples, e.g. `A7_070721.mat`, `Long Rod.mat`), 38 CSV and 4 XLSX files for literature samples (`Murphy_Run_*`, `Sizes_Katy_*`), and a `README.txt` (`H1_Post_Clean` is actually well G7). | Main (cells 002, 004: attached to each fit) | truth values in Fig 2 and 4j–l; needed to regenerate the validation fits (stored fits already contain them) | 11.9 MB |
| `Nimbus_033021_fits/` | 44 fits of the unlabeled 03/31/2021 HT plate (Application 1). | Main (cell 079) | Fig 3a–d (via `Spectra_amts_predicted_sizes.joblib`) | 86 MB |
| `unlabeled_spec_from_lit/` | Digitized literature spectra, one sub-folder per source article, split into `No Size Information/` (501 CSVs, the Application 3 inputs), `Complete Size Information/` and similar; plus a zip of the same tree. | Main (cell 012) | Fig 3i–l (inputs) | 22 MB |
| `unlabeled_spectra_fits/` | Fits of the literature spectra without size information: 113 accepted fits, and 35 uncertain fits moved by hand into `fit_uncertian/`. | Main (cells 037–050) | Fig 3i–l | 301 MB |
| `Application_2_data/` | `ML_models.joblib` (the fitted `GridSearchCV` objects), `Nimbus_070721_labeled_HT_Run.csv` (labeled HT validation run) and `Spectra_amts_predicted_sizes.joblib` (reagent amounts and predicted sizes). | App2 | Tables S1–S2, Fig 3e–h | 8.2 MB |
| `Unlabeled_HT_Run_Raw_data/` | Raw NIRVANA spectra exports and NIMBUS input sheets of the 03/31/2021 HT plate, recipe notes, and the processed spectra. | HT-raw | inputs of Fig 3a–d (and so of Application 2) | 20 MB |
| `Validation_HT_Run_data/` | The 07/07/2021 HT validation plate: NIMBUS input sheet, spectra before cleaning (`Nimbus_070721_pre_clean.csv`) and the merged amounts-and-spectra tables `Fact*.csv`. | HT-val | SI Fig S9 | 6.7 MB |
| `NaBH4_in_diglyme_experiments/` | NIRVANA exports, NIMBUS inputs and processed spectra of the NaBH4 stock-batch test. | NaBH4-1 | SI Fig S6 | 4.4 MB |
| `NaBH4_in_diglyme_experiments_2/` | NIRVANA exports and processed spectra of the fresh vs aged (24 h) NaBH4-in-diglyme test. | NaBH4-2 | SI Fig S5 as published; v1 draws other samples (KI-097) | 18 MB |
| `Lab_Experiments_And_Visualization/` | Our manual (bench) syntheses: `all_data_*.csv` (reagents, NaBH4 solvent and age, notes and spectra per sample; `all_data_071621.csv` is the latest and contains every sample of the earlier tables), the lab's own analysis notebooks (e.g. `Visualize_Data_old.ipynb`, `Solvent_Study_NaBH4.ipynb`) and `Nimbus_070721_post_clean_use.csv`. | none (its own lab notebooks) | SI Fig S5 as drawn by v1 (samples 020420b and 021120c, KI-097) | 8.6 MB |

### Files at the top level

| File | Contents | v0 notebook | Paper figure / table | Size |
|---|---|---|---|---|
| `790_nm_on.joblib` | 47 validation fits that pass the filters: the paper's 41 plus 6 others. No cell in the repository creates it (see below). | Flow (cells 6–7), Edge (cell 10) | Fig 2i (the published histogram), Fig 4k (blue bar), Fig 4l (one-fit bar), SI Fig S3 | 377 MB |
| `Size DF Corrections 11_23.csv` | Reported size statistics (true values) of the literature validation samples. | Main (cell 002), Edge, Flow | truth values in Fig 2 and 4j–l | 14 kB |
| `Long Rod.csv` | Spectrum of the manually measured long-rod sample (also in `All Spectra Corrected 11_23/`). | Fig1 | Fig 1c–d, 2a, SI Fig S1 | 11 kB |
| `Nirvana_data_processed_033021.csv` | Processed spectra of the 95 wells of the unlabeled 03/31/2021 HT plate. | Main (cell 008) | input of the Fig 3a–d fits | 745 kB |
| `Nirvana_data_processed_033021_amts.csv` | The same wells with their reagent amounts. | Main (cell 083) | Fig 3a–d | 748 kB |
| `Spectra_amts_predicted_sizes.joblib` | Pickled DataFrame of reagent amounts and predicted sizes per well (also in `Application_2_data/`). | Main (cell 090), App2 | Fig 3a–d, Fig 3e–h, Table S2 | 687 kB |
| `Nimbus_070721_post_clean_use.csv` | Spectra of the 07/07/2021 HT validation plate after cleaning. | Main (cells 015, 017) | input of the HT validation fits in Fig 2 | 329 kB |

### `edge_cutoff_data.zip`

The archive holds 16 joblibs, one per tested cut-off. For each tested truncation *c* = 700, 710, …,
850 nm, Edge cell 16 kept the validation fits whose red edge is complete, whose peak lies above
*c* + 5 nm and whose mean diameter exceeds 6 nm (leaving out the `Zhang_2021` spectra), and saved
them as `<c+5>_nm_on.joblib`.
`795_nm_on.joblib` is therefore the paper's setting (truncation 790 nm, peak above 795 nm). Fig 4j
plots, for each file, the mean overlap and the number of the fits made with the variable cut-off
(fits made with the 650 nm procedure are left out).

v1 expects the extracted files in `Edge_cutoff_data/edge_cutoff_data/` inside the dataset folder,
where `scripts/download_data.py` puts them: `aunr_sma.analysis.figure_data.fig4j_edge_cutoff()` reads
them from there unless it is given another folder, and its error message gives the extraction
command when they are missing.

| File | Size (bytes) | File | Size (bytes) |
|---|---:|---|---:|
| `705_nm_on.joblib` | 438,198,713 | `785_nm_on.joblib` | 383,086,511 |
| `715_nm_on.joblib` | 430,448,859 | `795_nm_on.joblib` | 367,080,646 |
| `725_nm_on.joblib` | 420,504,970 | `805_nm_on.joblib` | 376,076,881 |
| `735_nm_on.joblib` | 413,877,464 | `815_nm_on.joblib` | 366,831,564 |
| `745_nm_on.joblib` | 408,719,018 | `825_nm_on.joblib` | 361,847,787 |
| `755_nm_on.joblib` | 398,590,463 | `835_nm_on.joblib` | 357,065,988 |
| `765_nm_on.joblib` | 393,970,754 | `845_nm_on.joblib` | 345,310,100 |
| `775_nm_on.joblib` | 387,319,445 | `855_nm_on.joblib` | 343,644,626 |

Total 6,192,573,789 bytes uncompressed. `scripts/make_data_manifest.py` lists every file under the
dataset folder, so move `Edge_cutoff_data/edge_cutoff_data/` aside before regenerating the manifest;
the download script's verification ignores files that are not in the manifest.

## Provenance caveats

Several stored folders were curated by hand, or produced by code that is not in the repository.
Figures drawn from them can be checked against the stored files, but not regenerated end to end from
the raw spectra. IDs in brackets are issue IDs from [known_issues.md](known_issues.md).

- **`PAPER FILES 790 nm on processed/`** holds renamed copies of fit results, sorted by hand; no
  cell creates the folder, and the run that generated the fits is not recorded (A3-36, A5-08). Its
  set of 41 validation spectra was also curated: five samples present at the 800 nm cut-off are
  missing at 790 nm (A6-07).
- **`040424_validation/`** was sorted into its sub-folders by hand (A3-36).
- **`790_nm_on.joblib`** is loaded by Flow and Edge, but no cell writes a file of that name; it is an
  older snapshot holding the 41 paper spectra plus 6 others (A6-06). The published Fig 2i histogram
  matches this file (42 overlaps), not the 41-spectrum set.
- **`790 nm on red cutoff processed/`**: no cell runs the red-cut-off fitting function, and files
  were moved between sub-folders by hand (A3-36).
- **`Nimbus_033021_fits/`** is read from a folder that the recorded fitting cell does not write to,
  so the smoothing used for these fits must be read from the stored objects (A3-36, A5-08).
- **`unlabeled_spectra_fits/fit_uncertian/`** was moved into place by hand.
- **Edge-cut-off fits for 700–780 nm** come from code that is not in the repository; only the
  aggregated joblibs in `edge_cutoff_data.zip` remain (A3-36).
- **`Spectra_amts_predicted_sizes.joblib`** was written by a cell that is now commented out, and
  `Nirvana_data_processed_033021*.csv` are probably renamed outputs of HT-raw.

## Shipped with the package

- **`src/aunr_sma/resources/si_s8_tip_geometry.csv`**: the two SCUFF-EM spectra behind SI Fig S8
  (a 24 x 56.988 nm gold rod with hemispherical and with flat tips), taken from our simulation
  folder, which is not on Google Drive. Provenance is in the file's header (KI-071).

## Not on Google Drive

- **`AuNR Simulations/DF_Full_1_20_2021.joblib`**, which v0 used for Fig 1b and for the dotted
  single-particle spectra in Fig 1d. Those panels cannot be regenerated from the public data.
- The raw per-cut-off prediction folders behind Fig 4j (only the aggregates in the zip are shared).
