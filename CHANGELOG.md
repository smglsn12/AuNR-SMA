# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Behaviour that affects
published results is never changed silently: it is preserved and listed in
[KNOWN_ISSUES.md](KNOWN_ISSUES.md). Entries become the release notes on GitHub, so links in
them are absolute.

## [Unreleased]

Work towards 1.0.0, the production release that reproduces the results of v0.0.0.

### Added

- Installable package `aunr_sma` (src layout, Python >= 3.12).
- Locked environment managed with uv (`uv.lock`).
- Test suite: fast unit tests plus data regression tests against values recorded from v0.
- Continuous integration (lint, tests on Python 3.12-3.14, build) and a release workflow.
- `scripts/download_data.py` to download and verify the dataset; `data_manifest.csv`.
- Notebooks that regenerate the paper and supplementary figures.

### Changed

- Modern scientific Python stack (numpy 2, pandas >= 2.2, current scipy, numba, matplotlib and
  scikit-learn) in place of the 2021 environment.

### Removed

- Dead experimental fit variants and unused classes. They remain available in v0.0.0.

### Fixed

- None. Behaviour is preserved, including known v0 issues; see
  [KNOWN_ISSUES.md](https://github.com/smglsn12/AuNR-SMA/blob/main/KNOWN_ISSUES.md).

## [0.0.0] - 2024-12-17

Original code accompanying the manuscript, as submitted.

[Unreleased]: https://github.com/smglsn12/AuNR-SMA/compare/v0.0.0...dev
[0.0.0]: https://github.com/smglsn12/AuNR-SMA/releases/tag/v0.0.0
