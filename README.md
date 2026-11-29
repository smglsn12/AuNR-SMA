# AuNR-SMA: automated gold nanorod spectral morphology analysis

[![CI](https://github.com/smglsn12/AuNR-SMA/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/smglsn12/AuNR-SMA/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.1021%2Facsnano.4c09753-blue.svg)](https://doi.org/10.1021/acsnano.4c09753)

AuNR-SMA predicts the length and diameter distribution of a gold nanorod (AuNR) sample from its
UV-vis-NIR absorption spectrum. It deconvolves the measured spectrum into a two-dimensional (2D)
length × diameter population using single-particle spectra simulated with SCUFF-EM on a 1 nm grid
of lengths (10–500 nm) and diameters (5–50 nm). Weighting each single-particle spectrum by a 2D
Gaussian population and summing gives a mixture spectrum, and the population parameters are fitted
so that this mixture spectrum matches the sample. AuNR-SMA returns the predicted length, diameter
and aspect ratio (AR) distributions. This repository is the code for Gleason *et al.*, "Automated
Gold Nanorod Spectral Morphology Analysis Pipeline", *ACS Nano* **2024**, 18, 34646
([doi:10.1021/acsnano.4c09753](https://doi.org/10.1021/acsnano.4c09753)).

## Versions

- **v1.0.0 (this release)** is an installable Python package with a locked environment, tests and
  two notebooks that regenerate the figures and tables of the paper. It reproduces the results of
  v0.0.0 (see [Verification](#verification)). Use v1 for new work.
- **[v0.0.0](https://github.com/smglsn12/AuNR-SMA/releases/tag/v0.0.0)** is the code submitted
  with the manuscript, kept unchanged. It reads its data from hard-coded Windows paths and was run
  on a 2021 software stack, so it does not run as is.
  [docs/migration_from_v0.md](docs/migration_from_v0.md) maps each part of v0 to v1.

## Installation

AuNR-SMA requires Python 3.12 or newer (CI tests 3.12, 3.13 and 3.14). We recommend
[uv](https://docs.astral.sh/uv/), which installs the dependency versions locked in `uv.lock`:

```bash
git clone https://github.com/smglsn12/AuNR-SMA.git
cd AuNR-SMA
uv sync
```

To install the package into another environment with pip:

```bash
pip install "git+https://github.com/smglsn12/AuNR-SMA@v1.0.0"
```

## Data

The simulated spectra, measured spectra, TEM data and stored fit results are in a public
[Google Drive folder](https://drive.google.com/drive/folders/10ib3a317GnvsV7skDOs4LRmjGoQxSwdk)
(1,745 files, 4.3 GB). The download script verifies every file against `data_manifest.csv` and
resumes an interrupted download when re-run:

```bash
uv run scripts/download_data.py                      # into ./data
uv run scripts/download_data.py --output /path/to/aunr-sma-data
export AUNR_SMA_DATA=/path/to/aunr-sma-data          # needed if the data are not in ./data
```

The script also extracts the Fig. 4j aggregates (6.2 GB, Deflate64, which requires `unzip` or
7-Zip; `--no-extract` skips this). [docs/data.md](docs/data.md) describes every folder.

## Reproducing the paper figures

- `notebooks/paper_figures.ipynb`: the data panels of Figures 1–4.
- `notebooks/supplementary_figures.ipynb`: Supporting Information (SI) Figures S1–S9 and
  Tables S1–S2.

Each section names the v0 notebook cells it reproduces and the known issues that affect it. Most
panels are drawn from the stored fit results; SI Fig. S7 runs a fit that takes about 10 minutes.

```bash
uv run --with jupyterlab jupyter lab notebooks/
```

## Method in brief

Only the longitudinal plasmon region is fitted, to avoid absorption from spheres and unreacted
growth solution. The paper analyzes a spectrum only if its longitudinal peak lies above **795 nm**
and truncates the fit window at **790 nm**, so there are always at least 5 nm of data between the
window edge and the peak. Each spectrum then follows one of two routes:

- `variable_cutoff`: if the spectrum returns to its baseline on the red edge, the five-parameter
  model (length and diameter means and SDs, and their correlation) is fitted from 790 nm.
- `constrained_650`: otherwise, a four-parameter model (one relative SD shared by length and
  diameter) and then, if needed, the five-parameter model are fitted from 650 nm, and the result is
  kept only if exactly one stable fit emerges.

## Using AuNR-SMA on new spectra

`analyze_spectrum` runs the paper's procedure on one spectrum (a two-column CSV of wavelength in nm
and absorbance; about 10–40 s and 1.6 GB of memory per fit):

```python
from aunr_sma import analyze_spectrum
from aunr_sma.config import data_dir

spectra = data_dir() / "All Spectra Corrected 11_23"
result = analyze_spectrum(spectra / "Long Rod.csv", smoothing_params=(51, 3))
print(result.route, result.uncertain)  # constrained_650 [False]
print(result.output.prediction_summary())  # 107.0(24.3) 19.1(4.3) 5.7(0.9)
```

`result.route` names the route taken, `output.prediction_summary()` gives the mean (SD) of the
length and diameter in nm and of the AR, and `output.predicted_sizes()` the unrounded values.

`run_batch` fits many spectra, in parallel with `processes`, and writes v0-named result files into
an existing folder (in a script, call it under `if __name__ == "__main__":`):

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

The paper's post-hoc filters (peak above 795 nm, spectrum complete on the red edge, mean diameter
above 6 nm) are not applied automatically, so new results should be checked against them (KI-001
and KI-003 in [KNOWN_ISSUES.md](KNOWN_ISSUES.md)); the paper drops `Chang_2018_Figure_3_Pink`, whose
spectrum ends at its peak. The "Failed Fit" line is a v0 rule that v1 keeps: when every start point
fails but the failed fits agree, the failure is saved as the result (KI-017).

`AbsorptionDeconvolution` runs one fit with explicit settings, here with the fit window starting at
800 nm as in the edge-cut-off study of Fig. 4j:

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

`aunr_sma.legacy.load` reads the stored v0 result files into the same `DeconvolutionOutput` class:

```python
from aunr_sma import legacy

stored = legacy.load(
    data_dir() / "PAPER FILES 790 nm on processed" / "790 nm on with true vals" / "Long Rod.joblib"
)
print(stored.prediction_summary(), stored.true_values)
# 107.0(24.3) 19.1(4.3) 5.7(0.9) [115.8, 15.0, 20.2, 2.8, 5.8, 0.9]
```

## Verification

v1 was checked against v0 in four tiers ([docs/verification.md](docs/verification.md)):

- **T1:** every number computed from the stored results equals v0's recorded notebook output.
- **T2:** v0 and v1 run in the same environment give bit-identical results on 40 cases covering
  every branch of the procedure.
- **T3:** re-fitting 241 stored results on the current stack reproduces every routing and stability
  decision, and the fitted moments within 1e-3 relative for 237. The four exceptions are
  ill-conditioned fits that are sensitive to floating-point differences between software stacks;
  the figures are unaffected because they are drawn from the stored fits.
- **T4:** the deterministic models reproduce their 30 published Table S2 entries to 0.1%; the
  unseeded random forests and gradient boosting are reproduced statistically, and Fig. 3e–h lies
  3.0–3.3 px RMS from the published markers.

```bash
uv run pytest                 # unit tests; no dataset needed; CI runs them on every push
uv run pytest verification    # reproduction suite; needs the dataset
```

The reproduction suite is run by hand, locally or with the "Verify v1 reproduction" workflow on
GitHub.

## Differences from v0 and from the published figures

v1 keeps every v0 behavior that shapes a published number, including bugs, and documents them in
[KNOWN_ISSUES.md](KNOWN_ISSUES.md) (98 entries) rather than fixing them. v1 departs from v0 or from
the published figures in three places:

- **SI Fig. S5** shows two manual syntheses with a fresh and a 7-day-old NaBH4 stock (samples
  020420b and 021120c), because the robot records give the published wells different conditions
  ([KI-097](KNOWN_ISSUES.md#ki-097--si-s5-compares-two-different-recorded-synthesis-conditions-likely-a-robot-glitch)).
- **Panels without surviving code or data are rebuilt:** Fig. 1b and Fig. 1d's dotted curves
  approximately, SI Fig. S4 from Long Rod's TEM sizes, SI Fig. S8 from the SCUFF-EM spectra shipped
  with the package, and SI Fig. S7 as a three-case analysis, because its pre-release fitting code
  was not kept
  ([KI-071](KNOWN_ISSUES.md#ki-071--figures-that-cannot-be-regenerated-from-the-repository)).
- **Hand-drawn elements** added at figure assembly are not reproduced
  ([KI-070](KNOWN_ISSUES.md#ki-070--panels-edited-after-export)).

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

## License

The code is released under the [MIT license](LICENSE). The dataset on Google Drive does not state a
license; please contact us before redistributing it. The article is published under
CC BY-NC-ND 4.0.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).
