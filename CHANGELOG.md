# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Behavior that affects
published results is never changed silently: it is preserved and listed in
[docs/known_issues.md](docs/known_issues.md). Entries become the release notes on GitHub, so links in
them are absolute.

## [Unreleased]

## [1.0.1] - 2026-11-29

### Added

- `PipelineResult.rejected` and `PipelineResult.summary()`: a rejected spectrum carries the reason
  (the test, the measured value and the threshold), and `summary()` describes any result in one
  line, so the output of `run_batch` splits directly into accepted and rejected spectra
  ([Using AuNR-SMA on new spectra](https://github.com/smglsn12/AuNR-SMA/blob/main/README.md#using-aunr-sma-on-new-spectra)).
- `aunr_sma.datasets`: the paper's three datasets as tables for reuse. `simulated_rods()` and
  `simulated_spheres()` give the simulated single-particle spectra; `validation_set()` and
  `validation_particles()` give the synthesis conditions, spectra and TEM sizes (every measured
  rod) of the 32 validation samples: 30 HT samples with their reagent volumes, and our manual
  syntheses `Long Rod` and `Short_Rod_Wang`, whose synthesis conditions are not in the dataset;
  `ht_run()` gives the synthesis conditions, spectra and
  AuNR-SMA sizes of the 95 wells of the unlabeled HT run. The README has a
  [Datasets](https://github.com/smglsn12/AuNR-SMA/blob/main/README.md#datasets) section on them.
- KI-099 in
  [docs/known_issues.md](https://github.com/smglsn12/AuNR-SMA/blob/main/docs/known_issues.md)
  records why the TEM labels of Application 2 use only the rods inside the simulated size range
  (length above 10 nm, diameter between 5 and 50 nm): they are combined with AuNR-SMA predictions,
  which cannot describe rods outside it. The rule reproduces all 30 labels from the TEM files.
- `aunr_sma.download`: `ensure(patterns)` downloads the dataset files that match some patterns
  and are missing, into their folders, and checks them against the manifest (size and SHA-256);
  `scripts/download_data.py` now uses it. `gdown` is a dependency, and the manifest ships with the
  package.
- `notebooks/getting_started.ipynb`: a short tour for new users, saved with its outputs. Each
  section downloads the data it reads the first time it runs (about 640 MB in all); with the data
  in place it runs in about a minute. It fits one spectrum with `analyze_spectrum` and a batch with `run_batch`;
  plots the simulated rod and sphere spectra, the validation set with its synthesis routes,
  spectra and TEM-measured rods, and the HT run with its predicted sizes (Fig. 3a–d); retrains the
  Application 2 random forests (Fig. 3e–h) and uses them to predict the sizes of new reagent
  volumes; and shows the literature spectra without size labels with their sources and predicted
  sizes (Fig. 3i–l)
  ([notebook](https://github.com/smglsn12/AuNR-SMA/blob/main/notebooks/getting_started.ipynb)).
- A pull request title check: titles follow Conventional Commits
  ([CONTRIBUTING.md](https://github.com/smglsn12/AuNR-SMA/blob/main/CONTRIBUTING.md#pull-request-titles)).

### Changed

- `verification/run_t3.py --sets all` re-fits every stored fit behind a published number (968,
  about 50 minutes with 8 processes), and the release procedure runs it before each release.
  Of the 337 re-fits behind the main workflow (Fig 2e–i and Fig 3), 335 reproduce the stored
  fits within 1e-3; the other two are knife-edge fits whose outcome depends on the machine, and
  with fresh fits only one contour band of Fig 3a–b changes visibly
  ([docs/verification.md](https://github.com/smglsn12/AuNR-SMA/blob/main/docs/verification.md#t3-v1-re-fits-against-the-stored-paper-results)).
  T3 now counts best-fit moments within 1e-2 relative as agreeing (1e-3 before), and the
  smoothing checks accept machine-dependent differences up to 1e-12 (GitHub's Linux runners
  differ from the stored targets by up to 6.9e-14).
- `analyze_spectrum` and `run_batch` apply the paper's selection to new spectra by default
  (`paper_filters=True`): screening, a longitudinal peak above 795 nm and a complete red edge, as
  the paper applied to its unlabeled HT spectra. A spectrum that fails is rejected: the new
  `PipelineResult.rejected` gives the reason, and no result is returned or saved for it.
  `paper_filters=False` reproduces v0.0.0 and v1.0.0 exactly; the v0-compatible wrappers
  `run_fit_on_all` and `run_fit_on_all_red_cutoff` keep the filters off. The published figures
  and tables do not change (KI-001 and KI-003 in
  [docs/known_issues.md](https://github.com/smglsn12/AuNR-SMA/blob/main/docs/known_issues.md)).
- The "Verify v1 reproduction" workflow runs when a release lands in `main`, and can still be
  started by hand; a release is tagged once it passes
  ([docs/releasing.md](https://github.com/smglsn12/AuNR-SMA/blob/main/docs/releasing.md)).
  It downloads only the dataset files its checks read, listed in `verification/required_data.txt`
  (785 of 1,745 files, 3.2 GB of 4.3 GB), with the new `--files` option of
  `scripts/download_data.py`.

### Fixed

- `scripts/download_data.py` no longer stops when Google Drive refuses a file of the folder: it
  retries the download up to three times, after pauses of 60 s and 120 s, and skips the files
  already downloaded.

## [1.0.0] - 2026-11-29

This release rebuilds the manuscript code as an installable package that gives the same results
and figures as v0.0.0
([how this was checked](https://github.com/smglsn12/AuNR-SMA/blob/main/docs/verification.md)),
except SI Fig. S5, which draws other samples (see Changed).

### Added

- Installable package `aunr_sma` (Python >= 3.12) with a public API: `analyze_spectrum` and
  `run_batch` run the paper's automated procedure on one or many spectra and save v0's result
  files; `AbsorptionDeconvolution` runs one fit with explicit settings; `DeconvolutionOutput` is the
  result container, with v0's attribute names.
- `aunr_sma.legacy.load`, which reads the result files shipped with the paper on the current stack.
- `aunr_sma.analysis`: the paper's overlap metric, the validation statistics and the data behind
  each figure panel, computed from the stored results (Fig. 2, 3i–l, 4b–l, SI Figs. S1–S3).
- `aunr_sma.workflows`: high-throughput plate processing, Application 1 (Fig. 3a–d), Application 2
  (Tables S1–S2 and Fig. 3e–h, with the row order and seeds as explicit arguments) and the data of
  SI Figs. S5, S6 and S9.
- Rebuilds of SI Figs. S4, S7 and S8, whose generating code is not in v0
  (`aunr_sma.analysis.si_extra`, KI-071). S7 is a three-case analysis of a sample with spheres and
  unreacted growth solution (rods only; rods, spheres and growth solution all fitted; sphere amount
  fixed from TEM), and its panel is the TEM-informed case. S8's two simulated spectra ship with
  the package (`aunr_sma/resources/si_s8_tip_geometry.csv`).
- `aunr_sma.plotting` and two notebooks, `notebooks/paper_figures.ipynb` and
  `notebooks/supplementary_figures.ipynb`, that regenerate the paper and SI figures.
- Unit tests in `tests/`, run by CI on every push, and a reproduction suite in `verification/`
  (golden tests against v0 and the paper, the v0-vs-v1 equivalence harness and the re-fit harness),
  run by hand or with the manual "Verify v1 reproduction" workflow.
- `scripts/download_data.py`: downloads the dataset, checks it against `data_manifest.csv`
  (SHA-256), skips Google Drive when the dataset is already complete, and extracts the Fig. 4j
  aggregates from their Deflate64 archive.
- Documentation: [data](https://github.com/smglsn12/AuNR-SMA/blob/main/docs/data.md),
  [verification](https://github.com/smglsn12/AuNR-SMA/blob/main/docs/verification.md),
  [migration from v0](https://github.com/smglsn12/AuNR-SMA/blob/main/docs/migration_from_v0.md),
  [releasing](https://github.com/smglsn12/AuNR-SMA/blob/main/docs/releasing.md) and
  [docs/known_issues.md](https://github.com/smglsn12/AuNR-SMA/blob/main/docs/known_issues.md), which documents
  98 issues of v0 (bugs, quirks, paper/code differences and provenance gaps).
- Locked environment managed with uv (`uv.lock`); CI (lint, unit tests on Python 3.12–3.14, build)
  and a release workflow; MIT license and citation metadata.

### Changed

- Current scientific Python stack (numpy 2, pandas 3, scipy 1.18, numba 0.68, matplotlib 3.11,
  scikit-learn 1.9) in place of the 2021 environment. The API changes this required do not change
  results.
- One configurable data directory (`AUNR_SMA_DATA`) instead of hard-coded Windows paths. Library
  code no longer draws, shows or writes files as a side effect.
- Inputs that crashed v0 on paths no paper result takes now raise clear errors.
- Spectrum CSVs are parsed with pandas' current float parser; values can differ from the stored
  inputs by 1 ulp (KI-092 in docs/known_issues.md). The published figures use the stored results.
- SI Fig. S5 compares two manual syntheses of one recipe, made with a fresh and with a 7-day-old
  NaBH4 stock in diglyme (samples 020420b and 021120c), instead of the published robot wells, whose
  records give different synthesis conditions (KI-097 in
  [docs/known_issues.md](https://github.com/smglsn12/AuNR-SMA/blob/main/docs/known_issues.md)). It reads the
  dataset folder `Lab_Experiments_And_Visualization/`, now part of `data_manifest.csv`.

### Removed

- The v0 modules and notebooks from the source tree, and the unused fit variants, classes and
  helpers that no paper result depends on. All remain available in
  [v0.0.0](https://github.com/smglsn12/AuNR-SMA/tree/v0.0.0).

### Fixed

- None. Known v0 bugs are preserved so that results match the paper (SI Fig. S5 is the one change,
  see above); they are listed in
  [docs/known_issues.md](https://github.com/smglsn12/AuNR-SMA/blob/main/docs/known_issues.md).

## [0.0.0] - 2024-12-17

Original code accompanying the manuscript, as submitted.

[Unreleased]: https://github.com/smglsn12/AuNR-SMA/compare/v1.0.1...dev
[1.0.1]: https://github.com/smglsn12/AuNR-SMA/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/smglsn12/AuNR-SMA/compare/v0.0.0...v1.0.0
[0.0.0]: https://github.com/smglsn12/AuNR-SMA/releases/tag/v0.0.0
