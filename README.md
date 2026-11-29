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

The repository also shares the [datasets](#datasets) behind the paper: simulated absorption spectra
of single gold nanorods and near-spherical particles, a validation set of syntheses with their
reagent volumes and TEM-measured sizes, and an unlabeled HT run with the sizes AuNR-SMA predicts.

## Versions

- **v1.0.1 (this release)** is an installable Python package with a locked environment, tests and
  two notebooks that regenerate the figures and tables of the paper. It reproduces the results of
  v0.0.0 (see [Verification](#verification)). Use v1 for new work.
- **[v0.0.0](https://github.com/smglsn12/AuNR-SMA/releases/tag/v0.0.0)** is the code submitted
  with the manuscript, kept unchanged. It reads its data from hard-coded Windows paths and was run
  on a 2021 software stack, so it does not run as is.
  [docs/migration_from_v0.md](docs/migration_from_v0.md) maps each part of v0 to v1.

## Datasets

This repository shares three datasets that can be reused independently of AuNR-SMA. Once the data
are downloaded ([Data](#data)), `aunr_sma.datasets` loads each as a table. Sizes are in nm,
reagent volumes in µL, and size statistics are the mean and standard deviation (SD) of the
particles.

**1. Simulated single-particle spectra.** Absorption spectra of single gold particles simulated
with SCUFF-EM from 401 to 1699 nm in 1 nm steps:

- Nanorods with hemispherical ends, a diameter of 5–50 nm, a length of 10–500 nm in 1 nm steps
  and an AR above 1.5 and up to 10 (10,754 spectra). Each spectrum is the orientation-averaged
  absorption cross section (m²) of the rod in water (permittivity 1.8), computed with the optical
  constants of gold of Johnson and Christy. Every AuNR-SMA fit uses them as its basis set; 48 of
  the smallest rods (5–12 nm wide, 10–21 nm long) contain negative absorption (KI-098).
- Near-spherical particles, simulated in the same way, with an AR of 1.0–1.6 in steps of 0.1 and a
  long axis of 10–100 nm in 1 nm steps (637 spectra). 124 of these simulations failed and hold zeros or negative absorption,
  mostly for long axes below about 18 nm, so `simulated_spheres()` leaves them out by default
  (KI-098 in [docs/known_issues.md](docs/known_issues.md)).

```python
from aunr_sma import datasets

rods = datasets.simulated_rods()  # 10,754 rows (diameter_nm, length_nm), one column per nm
spectrum = rods.loc[(20, 80)]  # 20 nm x 80 nm rod; its absorption peaks at 836 nm
spheres = datasets.simulated_spheres()  # 513 spectra, rows (aspect_ratio, long_axis_nm)
```

**2. Validation set: synthesis conditions and TEM sizes.** 32 samples, each with its absorption
spectrum (400–1300 nm) and the length, diameter and AR of every rod measured by TEM (50,138 rods
in total). 30 come from our high-throughput (HT) validation syntheses, each with its seven reagent
volumes (water, CTAB, HAuCl4, AgNO3, hydroquinone and two NaBH4 additions), and two from our manual
syntheses, `Long Rod` and `Short_Rod_Wang`, whose synthesis conditions are not in the dataset. The
sample sizes use every measured rod, as the Fig. 2 validation does, so they describe the whole
sample. The paper's Application 2 models were trained on the 30 HT samples with sizes from the
rods inside the simulated size range only, to match the AuNR-SMA predictions they were combined
with (KI-099 in [docs/known_issues.md](docs/known_issues.md)).

```python
validation = datasets.validation_set()  # 32 rows: well and reagents (HT only), TEM sizes
validation = datasets.validation_set(spectra=True)  # and the spectrum, one column per nm
particles = datasets.validation_particles()  # one row per measured rod
```

The Fig. 2 validation also uses 253 spectra digitized from published articles, with the sizes the
articles report (`All Spectra Corrected 11_23/` and `Size DF Corrections 11_23.csv`);
`aunr_sma.analysis.figure_data.fig2_validation_table()` gives the 41 Fig. 2 samples with their
measured and predicted sizes.

**3. Unlabeled HT run with AuNR-SMA sizes.** The 95 wells of our 03/31/2021 HT plate vary the same
seven reagent volumes and have no TEM measurement. AuNR-SMA predicted the size distribution of 43
of them (Fig. 3a–d); the other wells have no prediction (NaN). With the validation set, these
wells train the Application 2 models from reagent volumes to sizes (Fig. 3e–h, Tables S1–S2).

```python
wells = datasets.ht_run()  # 95 rows: reagents and AuNR-SMA sizes
wells = datasets.ht_run(spectra=True)  # and the processed spectrum (450–1300 nm)
```

The raw spectra and synthesis input sheets of the HT run are in `Unlabeled_HT_Run_Raw_data/`, and
[docs/data.md](docs/data.md) describes every file of the dataset.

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
pip install "git+https://github.com/smglsn12/AuNR-SMA@v1.0.1"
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

To fetch only the files a task reads, `aunr_sma.download.ensure` takes file patterns relative to
the dataset folder and downloads the matching files that are missing:

```python
from aunr_sma import download

download.ensure(["Au NR Profiles (for size prediction model)/AuNR_Profiles_1_23_21.joblib"])
```

Fitting your own spectra needs only this file, the simulated rod spectra (235 MB).

## Getting started

`notebooks/getting_started.ipynb` is a short tour of the package and the datasets. It fits one
spectrum and a batch, plots the simulated spectra, the validation set with its TEM measurements and
the HT run with its predicted sizes, trains the Application 2 models to predict sizes from new
reagent volumes, and shows the literature spectra without size labels with their predicted sizes.
It needs no separate set-up of the data: each section downloads the files it reads the first time
it runs (about 640 MB in all, about 10 minutes), and with the data in place the notebook runs in
about a minute.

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

`analyze_spectrum` analyzes one spectrum and `run_batch` analyzes many. Both run the paper's
automated procedure ([Method in brief](#method-in-brief)) and take the same input:

- **Spectrum:** a CSV file with two columns, wavelength in nm and absorbance, that covers the
  longitudinal peak and the red edge. The first row is read as a header (KI-006), and spectra that
  are not on a 1 nm grid are interpolated onto one (KI-093). A spectrum held in memory can be
  passed as `(name, wavelengths, absorbance)`.
- **Smoothing:** `smoothing_params=(window, order)` of the Savitzky–Golay filter. The paper used
  (51, 3) for the literature spectra and (101, 3) for our HT validation spectra (KI-049).

One fit takes about 10–40 s and 1.6 GB of memory.

By default, each spectrum must pass the selection the paper applied to the HT spectra, which have
no measured size: the longitudinal peak is the maximum of the spectrum (screening) and lies above
795 nm, and the red edge is complete (the smoothed fit window ends below 0.5 of its maximum). A
spectrum that fails is rejected: `rejected` gives the reason, and there is no `output` and no
result file. v0 applied the last two tests only in its analysis notebooks, and
`paper_filters=False` reproduces v0 and v1.0.0 exactly (KI-001 and KI-003 in
[docs/known_issues.md](docs/known_issues.md)). The paper's third filter, a TEM mean diameter above
6 nm, needs a measured size and applies only to the validation set.

### One spectrum: `analyze_spectrum`

Use `analyze_spectrum` for a single sample, or to try smoothing settings before a batch:

```python
from aunr_sma import analyze_spectrum
from aunr_sma.config import data_dir

spectra = data_dir() / "All Spectra Corrected 11_23"
result = analyze_spectrum(spectra / "Long Rod.csv", smoothing_params=(51, 3))
print(result.route, result.rejected, result.uncertain)  # constrained_650 None [False]
print(result.summary())  # 107.0(24.3) 19.1(4.3) 5.7(0.9)
```

`analyze_spectrum` prints nothing and writes a result file only when `output_dir` names an existing
folder. `result.summary()` gives the mean (SD) of the length and diameter in nm and of the AR, or
the rejection reason, and `result.output.predicted_sizes()` the unrounded values. Two outcomes pass
the filters without giving sizes: a fit whose start points all fail but agree, kept as in v0
("Failed Fit, all fits hit bounds", KI-017), and a 650 nm fit with no single stable result ("no
unique fit"; `output` is `['Better Spectrum Please', first, second]`).

### Many spectra: `run_batch`

Use `run_batch` for a folder of spectra, such as the wells of a plate. It analyzes each spectrum as
`analyze_spectrum` does, in parallel worker processes (`processes`; use at most 4 to stay within
memory), writes one result file per accepted spectrum into `output_dir`, and returns the results in
input order. The worker processes require a script to call it under `if __name__ == "__main__":`.

```python
from pathlib import Path

from aunr_sma import run_batch
from aunr_sma.config import data_dir

if __name__ == "__main__":
    spectra = data_dir() / "All Spectra Corrected 11_23"
    csvs = sorted(spectra.glob("Chang_2018_Figure_3_*.csv"))
    Path("results").mkdir(exist_ok=True)
    results = run_batch(csvs, smoothing_params=(51, 3), output_dir="results", processes=4)
    for r in results:
        print(f"{r.name:27}{r.summary()}")
    rejected = [r for r in results if r.rejected]
    print(f"{len(results) - len(rejected)} accepted, {len(rejected)} rejected")
```

```text
Chang_2018_Figure_3_Blue   42.3(5.3) 6.9(0.9) 6.4(1.0)
Chang_2018_Figure_3_Green  rejected: red edge at 0.98 of the maximum, not below 0.5 (incomplete spectrum)
Chang_2018_Figure_3_Pink   rejected: red edge at 1.00 of the maximum, not below 0.5 (incomplete spectrum)
Chang_2018_Figure_3_Red    60.3(7.0) 11.5(3.9) 5.7(1.5)
Chang_2018_Figure_3_Yellow rejected: red edge at 0.63 of the maximum, not below 0.5 (incomplete spectrum)
2 accepted, 3 rejected
```

Three of the five spectra end before the absorbance falls to half its maximum on the red edge, and
the paper drops the same three. `results/` holds the two accepted fits under v0's file names (e.g.
`len_dia_rel_stdChang_2018_Figure_3_Blue650_nm_on.joblib`), and `joblib.load` reads one back as a
`DeconvolutionOutput`. Inputs with the same sample name write the same file; `run_batch` warns
about them before it starts (KI-007).

### Advanced: explicit settings and stored results

`AbsorptionDeconvolution` runs one fit with explicit settings and no filters, here with the fit
window starting at 800 nm as in the edge-cut-off study of Fig. 4j:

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
- **T3:** re-fitting, with the current code, the 337 stored fits behind the main workflow (790 nm
  cutoff; Fig. 2e–i and Fig. 3) reproduces 335 of them within 1e-3 relative. The other two sit on
  a knife-edge between two nearly equal solutions, where floating-point differences between
  machines decide which one the fit finds: with a fresh fit, Application 1 well F5 moves one
  contour band in Fig. 3a–b (and shifts the Fig. 3e–h forests trained on it slightly), and one
  literature spectrum's length SD in Fig. 3i–l moves by 1.9%, which is not visible in the
  histograms. The notebooks draw the figures from the stored fits.
- **T4:** the deterministic models reproduce their 30 published Table S2 entries to 0.1%; the
  unseeded random forests and gradient boosting are reproduced statistically, and Fig. 3e–h lies
  3.0–3.3 px RMS from the published markers.

```bash
uv run pytest                 # unit tests; no dataset needed; CI runs them on every push
uv run pytest verification    # reproduction suite; needs the dataset
```

On GitHub, the "Verify v1 reproduction" workflow runs the reproduction suite when a release lands
in `main`, and it can also be started by hand; a release is tagged once it passes
([docs/releasing.md](docs/releasing.md)).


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
