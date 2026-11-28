# AuNR-SMA: automated gold nanorod spectral morphology analysis

[![CI](https://github.com/smglsn12/AuNR-SMA/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/smglsn12/AuNR-SMA/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.1021%2Facsnano.4c09753-blue.svg)](https://doi.org/10.1021/acsnano.4c09753)

AuNR-SMA extracts the length and diameter distribution of a gold nanorod (AuNR) sample from its
UV-vis-NIR absorption spectrum. It fits a two-dimensional population of simulated single-particle
spectra to the measured spectrum and returns the length, diameter and aspect-ratio distributions.
This repository is the code accompanying Gleason *et al.*, "Automated Gold Nanorod Spectral
Morphology Analysis Pipeline", *ACS Nano* **2024**, 18, 34646
([doi:10.1021/acsnano.4c09753](https://doi.org/10.1021/acsnano.4c09753)).

## Versions

- **v1 (this release)** is the production version: an installable Python package with a locked
  environment, tests and notebooks that regenerate the paper figures. It reproduces the results of
  v0.0.0; [docs/verification.md](docs/verification.md) describes how this was checked, and
  [docs/migration_from_v0.md](docs/migration_from_v0.md) maps the v0 code to v1. **Use v1.**
- **[v0.0.0](https://github.com/smglsn12/AuNR-SMA/releases/tag/v0.0.0)** is the exact code submitted
  with the manuscript, kept unchanged for provenance. It loads its data from hard-coded Windows
  paths and was run on a 2021 software stack, so it does not run as is.

## Installation

AuNR-SMA needs Python 3.12 or newer (CI tests 3.12, 3.13 and 3.14). The recommended set-up uses
[uv](https://docs.astral.sh/uv/), which installs the locked dependency versions from `uv.lock`:

```bash
git clone https://github.com/smglsn12/AuNR-SMA.git
cd AuNR-SMA
uv sync
```

To install the package into another environment with pip, straight from GitHub:

```bash
pip install "git+https://github.com/smglsn12/AuNR-SMA@v1.0.0"
```

## Data

The simulated single-particle spectra that every fit needs, the measured spectra and the stored
results behind the paper figures are in a public
[Google Drive folder](https://drive.google.com/drive/folders/10ib3a317GnvsV7skDOs4LRmjGoQxSwdk).
Download and verify it with:

```bash
uv run scripts/download_data.py                      # into ./data, then checks every checksum
uv run scripts/download_data.py --output /path/to/aunr-sma-data
```

The download is 1,745 files and 4.3 GB (checksums in `data_manifest.csv`). Re-running the command
resumes an interrupted download, and skips Google Drive entirely when every file is already there.
The script then extracts the per-cut-off aggregates behind Fig. 4j from
`Edge_cutoff_data/edge_cutoff_data.zip` into `Edge_cutoff_data/edge_cutoff_data/` (a further
6.2 GB, needed only for Fig. 4j; `--no-extract` skips it). The archive uses Deflate64 compression,
which needs `unzip` or 7-Zip. The package looks for the dataset in the `AUNR_SMA_DATA` environment
variable, then in `./data`:

```bash
export AUNR_SMA_DATA=/path/to/aunr-sma-data
```

[docs/data.md](docs/data.md) describes every folder and which figure depends on it.

## Quickstart

`analyze_spectrum` runs the paper's automated procedure on one spectrum, a two-column CSV of
wavelength (nm) and absorbance. One fit takes 10–40 s and about 1.6 GB of memory.

```python
from aunr_sma import analyze_spectrum
from aunr_sma.config import data_dir

spectra = data_dir() / "All Spectra Corrected 11_23"
result = analyze_spectrum(spectra / "Long Rod.csv", smoothing_params=(51, 3))
print(result.route, result.uncertain)  # constrained_650 [False]
print(result.output.prediction_summary())  # 107.0(24.3) 19.1(4.3) 5.7(0.9)
```

The summary is the predicted mean (SD) of the length and the diameter in nm and of the aspect
ratio; it equals the result stored for the paper. `result.route` says which procedure ran:
`constrained_650` (baseline between the peaks: fit from 650 nm, 4-parameter model first, 5-parameter
model if that is uncertain), `variable_cutoff` (baseline reached on the red edge: fit from 790 nm),
or the reason the spectrum was skipped. `result.output` is a `DeconvolutionOutput`:
`predicted_sizes()` gives the unrounded values, `best_fit()[0]` the fitted 46 × 491
diameter-by-length population, and `fit_results` everything v0 stored. For a spectrum whose fit is
uncertain at both stages, `output` is the list `['Better Spectrum Please', first, second]`.

`run_batch` processes many spectra, in parallel if asked, and writes one result file per spectrum
with v0's file names into an existing folder (in a script, run it under
`if __name__ == "__main__":`, as any code that starts worker processes):

```python
from pathlib import Path

from aunr_sma import DeconvolutionOutput, run_batch

Path("results").mkdir(exist_ok=True)
csvs = sorted(spectra.glob("Chang_2018_Figure_3_*.csv"))
for r in run_batch(csvs, smoothing_params=(51, 3), output_dir="results", processes=4):
    summary = r.output.prediction_summary() if isinstance(r.output, DeconvolutionOutput) else "-"
    print(f"{r.name:27}{r.route:17}{summary}")
```

```text
Chang_2018_Figure_3_Blue   constrained_650  42.3(5.3) 6.9(0.9) 6.4(1.0)
Chang_2018_Figure_3_Green  constrained_650  72.8(18.2) 9.3(2.2) 7.9(1.2)
Chang_2018_Figure_3_Pink   constrained_650  144.2(26.5) 17.4(3.2) 8.0(1.2)
Chang_2018_Figure_3_Red    constrained_650  60.3(7.0) 11.5(3.9) 5.7(1.5)
Chang_2018_Figure_3_Yellow constrained_650  Failed Fit, all fits hit bounds
```

As in v0, the procedure does not apply the paper's post-hoc filters (longitudinal peak above
795 nm, spectrum complete on the red edge, mean diameter above 6 nm): the paper drops
`Chang_2018_Figure_3_Pink`, whose spectrum ends at its peak, only in the analysis
(`aunr_sma.analysis.validation`; KI-001 and KI-003 in [KNOWN_ISSUES.md](KNOWN_ISSUES.md)).
`Chang_2018_Figure_3_Yellow` shows a v0 rule that v1 keeps: when every start point fails but the
failed fits agree, the failure is saved as the result (KI-017).

`AbsorptionDeconvolution` runs one fit with explicit settings, for example with the fit window
starting at 800 nm instead of 790 nm, as in the edge-cut-off study of Fig. 4j:

```python
from aunr_sma import AbsorptionDeconvolution

decon = AbsorptionDeconvolution(
    spectra / "Xingchen_Figure3_red.csv", smoothing_parameters=(51, 3), blue_edge_location=800
)
output = decon.fit_frontend(
    "len_dia_correlation", simulation_baseline=False, rebaseline_spectrum=True
)
print(output.prediction_summary())  # 47.2(3.0) 10.9(0.9) 4.3(0.4)
```

The result files shipped with the paper are pickles of v0 objects; `aunr_sma.legacy.load` reads
them into the same `DeconvolutionOutput` class:

```python
from aunr_sma import legacy

stored = legacy.load(
    data_dir() / "PAPER FILES 790 nm on processed" / "790 nm on with true vals" / "Long Rod.joblib"
)
print(stored.prediction_summary(), stored.true_values)
# 107.0(24.3) 19.1(4.3) 5.7(0.9) [115.8, 15.0, 20.2, 2.8, 5.8, 0.9]
```

## Reproducing the paper figures

The figures of the main text and of the Supporting Information are regenerated by two notebooks,
`notebooks/paper_figures.ipynb` and `notebooks/supplementary_figures.ipynb`. They draw the figures
from the stored results in the dataset; Fig. 4j also needs the extracted edge-cut-off aggregates
(see [Data](#data)). With the dataset in place, open them with:

```bash
uv run --with jupyterlab jupyter lab notebooks/
```

A few panels had no surviving code and are rebuilt (Fig. 1b approximately; SI Fig. S7 as a
three-case analysis whose panel is the TEM-informed fit; SI Figs. S4 and S8, whose two simulated
spectra ship with the package); KI-071 in [KNOWN_ISSUES.md](KNOWN_ISSUES.md) lists them with the
reasons.

## How the analysis works

AuNR-SMA uses a library of single-particle absorption spectra, simulated with SCUFF-EM for nanorods
on a 1 nm grid of lengths (10–500 nm) and diameters (5–50 nm). A candidate population is a 2D
Gaussian over length and diameter (length mean and standard deviation, diameter mean and standard
deviation, and their correlation); weighting each single-particle spectrum by the population and
summing gives a simulated ensemble spectrum. The measured spectrum is smoothed with a
Savitzky–Golay filter, baseline-subtracted and normalised, and the population parameters are fitted
by least squares from several starting points (mean lengths of 50, 100 and 150 nm, with the initial
aspect ratio taken from the longitudinal peak position); a fit that reaches a parameter bound
counts as failed. Only the longitudinal plasmon region is fitted, to avoid absorption from spheres
and unreacted growth solution: a spectrum is analysed only if its longitudinal peak lies above
**795 nm**, and the fitted window is truncated at **790 nm**, so there are always at least 5 nm of
data between the window edge and the peak (stored results named "790 nm on" use this truncation).
If the spectrum returns to its baseline on the red edge, the five-parameter model is fitted on that
window and the lowest-χ² fit that hits no bound is kept. Otherwise the window starts at 650 nm, the
simulated spectrum is re-baselined, and a four-parameter model (one relative standard deviation
shared by length and diameter) is tried before the five-parameter model; a result is accepted only
if exactly one stable fit emerges, and the spectrum is otherwise discarded as uncertain. Accuracy
on validation samples is scored with an overlap coefficient: the sum of the point-wise minimum of
the predicted 2D distribution and a normal distribution built from the measured (TEM or reported)
means and standard deviations.

## Verification

v1 was checked against v0 in four tiers ([docs/verification.md](docs/verification.md) gives the
numbers and the commands). Every number computed from the stored results (figures, overlaps,
tables) equals v0's recorded notebook output exactly. v0 and v1 run in the same environment give
bit-identical results on 40 cases covering every branch of the procedure. Re-fitting 241 stored
paper results on the current software stack reproduces every routing and stability decision, and
the fitted moments within 1e-3 relative for 237 of them; the four exceptions are ill-conditioned
fits that move the same way with v0 on this stack (v0 itself reproduces its stored results only to
about 1e-3 across platforms). Application 2 (Table S2) is reproduced exactly for the deterministic
models and statistically for the unseeded random forests and gradient boosting; the Fig 3e–h forests use
the settings and seeds that best reproduce the published panels (`FIG3EH_PUBLISHED_SETTINGS`).

## Tests

```bash
uv run pytest                 # unit tests; no dataset needed; CI runs them on every push
uv run pytest verification    # reproduction suite; needs the dataset
```

The reproduction suite in `verification/` pins v1.0.0 to the results of v0 and the paper, logged
bugs included. It is run by hand (locally, or with the "Verify v1 reproduction" workflow on
GitHub), not on every push. A later change that deliberately alters results, such as fixing a bug
listed in KNOWN_ISSUES.md, is expected to make it fail and must be recorded in
[CHANGELOG.md](CHANGELOG.md) and [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

## Known issues

v1 preserves every v0 behaviour that shapes the published numbers, including bugs and quirks (for
example, v0 applies the 795 nm peak gate after fitting, with small differences between figures).
These are documented in [KNOWN_ISSUES.md](KNOWN_ISSUES.md) rather than fixed, because fixing them
would change published results.

## Repository layout

The v0 code is not in this tree; it is in tag
[v0.0.0](https://github.com/smglsn12/AuNR-SMA/tree/v0.0.0).

```text
src/aunr_sma/                   the package
  __init__.py                   analyze_spectrum, run_batch, AbsorptionDeconvolution, ...
  config.py                     dataset location and the 795 / 790 / 650 nm constants
  pipeline.py                   procedure for one spectrum: route, fits, stability test, saving
  results.py                    DeconvolutionOutput, the result container (v0 attribute names)
  legacy.py                     loader for the result files written by v0
  core/                         preprocessing, numba kernels, population model, fit models
  io/                           spectra, simulated profiles, TEM data
  analysis/                     overlap metric, validation statistics, data of each figure panel
  workflows/                    high-throughput plates, Applications 1 and 2, NaBH4 experiments
  plotting/                     figure functions
notebooks/
  paper_figures.ipynb           Figures 1-4
  supplementary_figures.ipynb   Supporting Information figures
tests/                          unit tests (no dataset)
verification/                   reproduction suite: golden tests (tests/), T2 and T3 harnesses
scripts/                        download_data.py, make_data_manifest.py
docs/                           data, verification, migration from v0, releasing
data/                           the dataset (not in git; see Data)
```

## Citing

If you use AuNR-SMA, please cite the article (GitHub's "Cite this repository" button reads
[CITATION.cff](CITATION.cff)):

> S. P. Gleason, J. C. Dahl, M. Elzouka, X. Wang, D. O. Byrne, H. Cho, M. Gababa, R. S. Prasher,
> S. Lubner, E. M. Chan and A. P. Alivisatos, "Automated Gold Nanorod Spectral Morphology Analysis
> Pipeline", *ACS Nano* **2024**, 18 (51), 34646–34655. https://doi.org/10.1021/acsnano.4c09753

```bibtex
@article{gleason2024aunrsma,
  title   = {Automated Gold Nanorod Spectral Morphology Analysis Pipeline},
  author  = {Gleason, Samuel P. and Dahl, Jakob C. and Elzouka, Mahmoud and Wang, Xingzhi and
             Byrne, Dana O. and Cho, Hannah and Gababa, Mumtaz and Prasher, Ravi S. and
             Lubner, Sean and Chan, Emory M. and Alivisatos, A. Paul},
  journal = {ACS Nano},
  year    = {2024},
  volume  = {18},
  number  = {51},
  pages   = {34646--34655},
  doi     = {10.1021/acsnano.4c09753}
}
```

## Licence

The code is released under the [MIT licence](LICENSE). The dataset on Google Drive does not state a
licence; contact the authors before redistributing it. The article itself is published under
CC-BY-NC-ND 4.0.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).
