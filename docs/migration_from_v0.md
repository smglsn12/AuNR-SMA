# Moving from v0 to v1

This page is for readers who know the manuscript code, tag
[v0.0.0](https://github.com/smglsn12/AuNR-SMA/tree/v0.0.0): `AuNR_Automated_Analysis.py`,
`Input_Object_Creation.py` and the analysis notebooks. It says where each piece of the paper path
went in the v1 package `aunr_sma`, what was dropped, which v0 behavior v1 keeps on purpose, and
what changed because of the current software stack. Most v1 docstrings name their v0 source
(search them for "v0:").

Notebook abbreviations are those of [known_issues.md](known_issues.md): **Main** =
`AuNR_SMA_Use_and_analysis.ipynb`, **Fig1** = `Figure 1 and overlap examples.ipynb`, **Edge** =
`Edge_cutoff_threshold_selection.ipynb`, **Flow** = `flowchart_overlap_bar_plots.ipynb`,
**App2-code** / **App2-fig** = `Application_2_code.ipynb` / `Application_2_Fig.ipynb`, **NaBH4-1** /
**NaBH4-2** = `NaBH4_in_diglyme_experiments.ipynb` / `_2.ipynb`, **HT-val** =
`high_throughput_validation_data_processing.ipynb`, **HT-raw** =
`raw_data_analysis_unlabeled_HT_run.ipynb`.

## At a glance

| v0 | v1 |
|---|---|
| `AuNR_Automated_Analysis.py`, class `Absorption_decon` | `aunr_sma.AbsorptionDeconvolution` (`aunr_sma.core`), `aunr_sma.io.spectra`, `aunr_sma.io.profiles` |
| `AuNR_Automated_Analysis.py`, class `Deconvolution_Output` | `aunr_sma.DeconvolutionOutput` (`aunr_sma.results`), `aunr_sma.analysis.overlap`, `aunr_sma.io.tem` |
| `Input_Object_Creation.py`, class `test_spectra_fit` | `aunr_sma.analysis.validation` |
| Main cell 4, `run_fit_on_all`; Edge cell 3, `run_fit_on_all_red_cutoff` | `aunr_sma.analyze_spectrum`, `aunr_sma.run_batch` (`aunr_sma.pipeline`) |
| analysis cells of Main, Fig1, Edge and Flow | `aunr_sma.analysis.figure_data` (one function per panel) |
| App2-code, App2-fig, NaBH4-1/2, HT-val, HT-raw | `aunr_sma.workflows` |
| plotting inside the library and the notebooks | `aunr_sma.plotting` |
| the nine notebooks | `notebooks/paper_figures.ipynb` and `notebooks/supplementary_figures.ipynb` |
| `joblib.load` of a stored result | `aunr_sma.legacy.load` |
| hard-coded `C:/Users/...` paths | `aunr_sma.config.data_dir()` (argument, `AUNR_SMA_DATA`, or `./data`) |

A typical v0 session and its v1 equivalent:

```python
# v0 (Main cells 2-4, 14): notebook function, results written to a hard-coded folder
for spectrum in glob.glob("All Spectra Corrected 11_23/*.csv"):
    run_fit_on_all(spectrum, output_filepath="Predictions/790 nm on/", smoothing_params=(51, 3))

# v1
from aunr_sma import run_batch
from aunr_sma.config import data_dir

csvs = sorted((data_dir() / "All Spectra Corrected 11_23").glob("*.csv"))
results = run_batch(
    csvs,
    output_dir="results/790 nm on",
    smoothing_params=(51, 3),
    processes=4,
    paper_filters=False,
)
```

Each `PipelineResult` holds the route, the stability verdicts and, in `output`, exactly what v0's
`run_fit_on_all` returned (a result object, the `['Better Spectrum Please', first, second]` list,
or `None`). Saved files keep v0's names. Without `paper_filters=False`, v1 also applies the paper's
filters and drops the spectra that fail them, which v0 left to the analysis notebooks
([KI-001](known_issues.md#ki-001--the-795-nm-peak-gate-is-applied-after-fitting-differently-per-figure),
[KI-003](known_issues.md#ki-003--completeness-fwhm-on-the-red-edge-is-tested-only-after-fitting)).

## `AuNR_Automated_Analysis.py`

### Module functions

| v0 | v1 |
|---|---|
| `calculate_spectrum` (numba) | `aunr_sma.core.kernels.calculate_spectrum` (same loops, `@njit`) |
| `compute_ar_dist` (numba) | `aunr_sma.core.kernels.compute_ar_dist` |
| `ar_matrix_correction`, `gaussian`, `multivariate_skewnorm` | removed ([KI-089](known_issues.md#ki-089--unused-helpers-and-options-in-absorption_decon)) |

### `Absorption_decon` → `aunr_sma.AbsorptionDeconvolution`

The class keeps only the constructor settings the paper uses (smoothing on, no blue baseline, no
red-edge threshold) and the two paper fit types. Its arguments after the spectrum are keyword-only,
the defaults are v0's (smoothing `(13, 3)`, `min_longitudinal_threshold=0.12`), and it draws
nothing.

```python
# v0
decon = Absorption_decon(
    "Long Rod.csv",
    smooth_spectrum=True,
    blue_baseline=False,
    show_sim=False,
    smoothing_parameters=(51, 3),
    blue_edge_location=650,
)
output = decon.fit_frontend(
    "len_dia_correlation_rel_std", simulation_baseline=True, rebaseline_spectrum=True
)

# v1
from aunr_sma import AbsorptionDeconvolution

decon = AbsorptionDeconvolution(
    "Long Rod.csv", smoothing_parameters=(51, 3), blue_edge_location=650
)
output = decon.fit_frontend(
    "len_dia_correlation_rel_std", simulation_baseline=True, rebaseline_spectrum=True
)
```

| v0 (`AAA.py` lines) | v1 |
|---|---|
| `__init__` (90–422): read, name, round and regrid, smooth, trim, guess AR, thresholds | `aunr_sma.core.preprocessing.prepare_spectrum` → `PreparedSpectrum` (the `spectrum` attribute of `AbsorptionDeconvolution`) |
| reading the CSV (188–192) | `aunr_sma.io.spectra.read_spectrum_csv` |
| sample name from the first "." (194–201) | `aunr_sma.io.spectra.sample_name`, `find_name_collisions` |
| rounding and 1 nm regridding (210–229) | `aunr_sma.core.preprocessing.round_and_regrid` |
| profile loading (126) | `aunr_sma.io.profiles.load_profiles` (one file instead of four) |
| size grids (131, 155–171) | `aunr_sma.core.grids.default_lengths`, `default_diameters`, `default_aspect_ratios`, `default_profile_aspect_ratios` |
| `find_longitudinal_threshold` | `aunr_sma.core.preprocessing.find_longitudinal_threshold` |
| `set_wavelength_scale` | `aunr_sma.core.preprocessing.set_wavelength_scale` |
| `guess_AR` | `aunr_sma.core.preprocessing.guess_ar` |
| `find_longitudinal` | `aunr_sma.core.preprocessing.find_longitudinal` |
| `smooth_spectrum` (without the plot) | `aunr_sma.core.preprocessing.smooth_spectrum` |
| `bivariate_gaussian_len_dia` | `aunr_sma.core.population.bivariate_gaussian_len_dia` |
| `create_spectrum_bivariate_longitudinal` (with `ar_matrix=[]`) | `aunr_sma.core.population.model_spectrum` |
| `fit_len_dia_correlation`, `fit_len_dia_correlation_rel_std` | `aunr_sma.core.models.fit_len_dia_correlation`, `fit_len_dia_correlation_rel_std` (pure); `AbsorptionDeconvolution.fit_seed` (keeps v0's state on the object) |
| the in-place re-baselining inside those methods | `aunr_sma.core.deconvolution.rebaseline` |
| `create_x0s`, `create_bounds`, `check_x0s` | `aunr_sma.core.multistart.create_x0s`, `create_bounds`, `check_x0s` |
| bound test inside `full_fit` (5649–5670) | `aunr_sma.core.multistart.hit_bound` |
| `full_fit`, generic branch (5513–5706) | `aunr_sma.core.multistart.full_fit`; `AbsorptionDeconvolution.full_fit` |
| `fit_frontend` (`fit_type != 'all'`) | `AbsorptionDeconvolution.fit_frontend` |
| `calc_size_distributions_from_population` | `aunr_sma.core.population.size_distributions` (and `aspect_ratio_matrix`) |
| `sim` (computation) | `AbsorptionDeconvolution.simulate` → `Simulation`; the figures it drew are in `aunr_sma.plotting` |
| the other 21 fit variants, `fit_bootstrap`, sphere and AR-matrix helpers, `set_baseline` | removed ([KI-088](known_issues.md#ki-088--unused-fit-variants-and-full_fit-branches), [KI-089](known_issues.md#ki-089--unused-helpers-and-options-in-absorption_decon)) |

`fit_results`, `x0`, `fits`, `bad_fits`, `best_fit`, `bounds`, `population_matrix`,
`reduced_chi` and the `normal_*_distribution` attributes keep v0's names and contents.

### `Deconvolution_Output` → `aunr_sma.DeconvolutionOutput`

The constructor and every attribute name are v0's, so stored and fresh results are
interchangeable. Stored files load with `aunr_sma.legacy.load(path)`; plain `joblib.load` fails
because the module `AuNR_Automated_Analysis` no longer exists.

| v0 | v1 |
|---|---|
| `add_true_vals` | `DeconvolutionOutput.add_true_vals` |
| `add_tems`, `process_tems` | `aunr_sma.io.tem.read_tem_file`, `particles_from_mat`, `particles_from_table`; stored particles: `DeconvolutionOutput.tem_sizes()` |
| `display_predicted_values` | `DeconvolutionOutput.prediction_summary` (also `best_fit`, `predicted_sizes`, `primary_fit_type`) |
| `calc_overlap_from_lit` (the paper's metric) | `aunr_sma.analysis.overlap.overlap_with_projected_normal`; the matrices it plotted: `aunr_sma.analysis.figure_data.overlap_illustration` |
| `bivariate_gaussian_len_dia` (zero covariance) | `aunr_sma.analysis.overlap.projected_normal_density` |
| `calculate_overlap` (TEM histogram) | `aunr_sma.analysis.overlap.overlap_with_tem_histogram`; `true_pop_matrix`: `tem_population_matrix` |
| `tabulate_results` | no single function: the truth it wrote into its header is `aunr_sma.analysis.validation.table_header_truth` (rounding: `aunr_sma.io.tem.truth_statistics`), the prediction text is `prediction_summary`, the overlap is above; v1 does not write `output_table` |
| `plot_distributions`, `plot_all_distributions` | `aunr_sma.analysis.figure_data.fig2_size_distributions` plus `aunr_sma.plotting` |
| `compare_to_true_vals`, `show_best_fits`, `get_true_vals`, `generate_true_predicted_distributions`, `plot_true_distributions`, `compare_distributions_to_tem` | removed ([KI-090](known_issues.md#ki-090--unused-parts-of-deconvolution_output-tem_sizes-and-input_object)) |

### `TEM_sizes`

Removed ([KI-090](known_issues.md#ki-090--unused-parts-of-deconvolution_output-tem_sizes-and-input_object)): no
paper path used it. `aunr_sma.io.tem.TEMSizes` is a new container for per-particle sizes, not a
port.

## `Input_Object_Creation.py`

| v0 | v1 |
|---|---|
| `Input_Object` | removed ([KI-090](known_issues.md#ki-090--unused-parts-of-deconvolution_output-tem_sizes-and-input_object)) |
| `test_spectra_fit` (building a validation set) | `aunr_sma.analysis.validation`: `load_samples`, `select_samples` (the notebooks' post-hoc filters), `validation_table` |
| stored `test_spectra_fit` objects (`790_nm_on.joblib`, the edge-cutoff aggregates) | load as `aunr_sma.legacy.LegacyTestSpectraFit`; `aunr_sma.analysis.validation.samples_from_aggregate` |
| `test_spectra_fit.r_squared` | `aunr_sma.analysis.validation.v0_parity_statistics` (as printed), `parity_statistics`, `parity_points`; Fig 2e–h: `figure_data.fig2_parity` |
| `test_spectra_fit.visualize_overlaps` | `aunr_sma.analysis.validation.overlap_summary`, `sample_overlap`, `overlap_histogram` |

## Notebooks

| v0 notebook (cells) | v1 |
|---|---|
| Main 3 `extract_spectra` | not ported: pass each plate well as `(name, wavelengths, absorbance)` to `analyze_spectrum` or `run_batch` |
| Main 4 `run_fit_on_all` | `aunr_sma.analyze_spectrum`; v0-shaped wrapper `aunr_sma.pipeline.run_fit_on_all`; first pass `pipeline.classify_spectrum`; stability test `pipeline.is_fit_uncertain` |
| Main 10, 12, 14, 17, 19, 20 (fitting runs) | `aunr_sma.run_batch` with the stored smoothing parameters |
| Main 22–34 (start-point traces, Fig 4g/h) | `AbsorptionDeconvolution.fit_frontend(..., store_fits=True)` |
| Main 39–50 (Fig 3i–l) | `figure_data.fig3_unlabeled_selection`, `fig3_unlabeled_histograms`, `parse_prediction_summary` |
| Main 52–64 (Fig 2e–i) | `figure_data.fig2_selection`, `fig2_validation_table`, `fig2_parity`, `fig2i_overlaps` |
| Main 74–76 (Fig 4b, d, e) | `figure_data.fig4_example_spectra` |
| Main 81 `visualize_predictions`, 83–84, 90 | `aunr_sma.workflows.application1.load_fit_predictions`, `predicted_sizes_table`, `stored_predicted_sizes_table` |
| Main 102–106 `twod_synthesis_visualization` (Fig 3a–d) | `aunr_sma.workflows.application1.fig3_contour_data` |
| Fig1 (Fig 1c/1d, Fig 2b–d, SI S1, S2 row 3) | `AbsorptionDeconvolution.simulate`, `figure_data.fig2_size_distributions`, `si_s1_overlap_illustration`, `si_s2_projection_examples` |
| Edge 3 `run_fit_on_all_red_cutoff` | `aunr_sma.analyze_spectrum(..., procedure="red_cutoff")`; wrapper `aunr_sma.pipeline.run_fit_on_all_red_cutoff` |
| Edge 14–15 (SI S3), 16–22 (Fig 4j) | `figure_data.si_s3_examples`, `fig4j_edge_cutoff` |
| Flow 6 `extract_uncertian_fits`, 6–24 (Fig 2i published, Fig 4k, 4l) | `aunr_sma.analysis.validation.uncertain_fit_samples`; `figure_data.uncertain_fit_selection`, `fig2i_overlaps`, `red_cutoff_selection`, `fig4k_cutoff_type`, `fig4l_fit_uncertainty` |
| App2-code 1–4, 5, 8, 9 `fit_all_models`, 12–18 (Tables S1, S2) | `aunr_sma.workflows.application2.application2_dataset` / `assemble_dataset`, `order_rows`, `PARAM_GRID`, `grid_search` / `grid_search_all`, `table_s2` |
| App2-fig 6–11 (Fig 3e–h) | `aunr_sma.workflows.application2.fig3eh_data` |
| HT-raw 0–23 (`get_plate`, detector step, stitching, merge) | `aunr_sma.workflows.plates.read_plate`, `read_nirvana`, `detector_step`, `stitch_and_baseline`, `merge_amounts`, `process_ht_plate`, `unlabeled_ht_run` |
| NaBH4-1 2–14 (SI S6) | `aunr_sma.workflows.nabh4.stock_solution_run`, `si_s6_data` |
| NaBH4-2 8–12 (SI S5) | none: v1's `aunr_sma.workflows.nabh4.si_s5_data` draws other samples (manual syntheses 020420b and 021120c, KI-097) |
| HT-val 2–8 (SI S9) | `aunr_sma.workflows.ht_validation.si_s9_inputs`, `si_s9_data` |

All figures are drawn by `notebooks/paper_figures.ipynb` (main text) and
`notebooks/supplementary_figures.ipynb` (Supporting Information), which call the functions above
and `aunr_sma.plotting`.

## What was dropped

v1 ports only the code that a paper figure, table or stored result depends on. Everything else
stays available in [tag v0.0.0](https://github.com/smglsn12/AuNR-SMA/tree/v0.0.0) and is listed,
with evidence that no paper path reaches it, in [known_issues.md §5](known_issues.md#5-dead-code-removed-in-v1):

- 21 of the 23 fit variants of `Absorption_decon`, `fit_bootstrap`, and the sphere, AR-matrix and
  skew-normal code ([KI-088](known_issues.md#ki-088--unused-fit-variants-and-full_fit-branches));
- unused helpers, options and attributes of `Absorption_decon`, including three of the four
  profile files it loaded ([KI-089](known_issues.md#ki-089--unused-helpers-and-options-in-absorption_decon));
- the unused methods of `Deconvolution_Output`, and the classes `TEM_sizes` and `Input_Object`
  ([KI-090](known_issues.md#ki-090--unused-parts-of-deconvolution_output-tem_sizes-and-input_object));
- notebook cells and helper functions whose output reaches no paper item
  ([KI-091](known_issues.md#ki-091--dead-notebook-cells-and-helpers)).

Also gone, without changing any number: plots and files produced as side effects of library
calls, writes into the working directory, global matplotlib settings, and hard-coded data paths
([KI-074](known_issues.md#ki-074--hard-coded-windows-paths) to
[KI-076](known_issues.md#ki-076--plotting-side-effects-in-library-code)). Inputs that crashed
v0 on paths the paper never takes now raise a clear error instead
([KI-078](known_issues.md#ki-078--constructor-inputs-that-crash-or-misbehave),
[KI-094](known_issues.md#ki-094--run_fit_on_all-without-an-output-folder-fails-after-fitting)).

## Behavior v1 keeps on purpose

v1 reproduces every v0 behavior that shapes a published number, including bugs; they are logged
in [known_issues.md §1](known_issues.md#1-behaviours-that-shape-published-results-preserved-in-v1),
not fixed. The ones a v0 user is most likely to meet:

- the 795 nm peak gate is applied after fitting, with `>=` or `>` depending on the figure, while
  fitting skips only peaks below 790 nm ([KI-001](known_issues.md#ki-001--the-795-nm-peak-gate-is-applied-after-fitting-differently-per-figure));
  v1 exposes the threshold and its inclusivity as parameters (`aunr_sma.config.PEAK_THRESHOLD_NM`,
  `aunr_sma.analysis.validation.SelectionFilters`), and for new spectra `analyze_spectrum` and
  `run_batch` apply it before fitting unless `paper_filters=False`;
- sample names end at the first "." in the path, so results can overwrite each other
  ([KI-007](known_issues.md#ki-007--sample-names-stop-at-the-first--in-the-path-results-overwrite-each-other));
  v1 applies the rule below the input folder and warns about clashes;
- reported statistics come from the last model evaluation, and the best start point is an
  arg-min over near-tied χ² ([KI-010](known_issues.md#ki-010--reported-statistics-come-from-the-last-model-evaluation-not-the-optimum),
  [KI-011](known_issues.md#ki-011--the-best-restart-is-an-arg-min-over-χ-values-that-are-often-tied));
- the stability test and its behavior when every start point fails
  ([KI-016](known_issues.md#ki-016--one-stable-fit-mean-lengths-within-1-nm-of-a-moving-reference),
  [KI-017](known_issues.md#ki-017--when-every-restart-fails-the-stability-test-runs-on-the-failed-restarts));
- result objects keep v0's positional field mix-up and list layouts with sentinel strings
  ([KI-020](known_issues.md#ki-020--result-objects-store-some-fields-under-the-wrong-names),
  [KI-021](known_issues.md#ki-021--fit-results-are-positional-lists-with-sentinel-strings));
- truths rounded to 0.1 nm with NumPy rounding, and the paper's overlap metric with its quirks
  ([KI-023](known_issues.md#ki-023--details-of-the-papers-overlap-metric),
  [KI-024](known_issues.md#ki-024--tem-truths-are-rounded-to-01-nm-by-numpy-via-a-text-round-trip));
- figure-specific quirks such as the truncated SDs of Fig 3j and the variable-cut-off subset of
  Fig 4j ([KI-033](known_issues.md#ki-033--fig-3j-standard-deviations-of-10-nm-or-more-lose-their-decimals),
  [KI-036](known_issues.md#ki-036--fig-4j-bars-use-only-the-variable-cutoff-790-nm-procedure-spectra)).

Where v0 relied on chance (the unseeded Application 2 shuffle and tree ensembles), v1 makes the row
order and the seeds explicit arguments; the defaults are the recovered Table S2 order and the
published Fig 3e–h test split ([KI-039](known_issues.md#ki-039--table-s2-unseeded-shuffle-and-unseeded-tree-ensembles),
[KI-040](known_issues.md#ki-040--fig-3eh-the-seed-set-in-the-notebook-does-not-seed-the-shuffle)).

## Changes forced by the current stack

v0 ran on Python 3.7 with numpy 1.21, pandas 1.3, scipy ≤ 1.7, numba 0.53, matplotlib 3.5 and
scikit-learn 1.0 ([KI-072](known_issues.md#ki-072--software-environment-of-the-published-runs)).
v1 requires Python ≥ 3.12 and locks numpy 2.5, pandas 3.1, scipy 1.18, numba 0.68, matplotlib 3.11
and scikit-learn 1.9 in `uv.lock`. The changes this needed, none of which changes a published
number ([KI-085](known_issues.md#ki-085--api-changes-in-current-python-numpy-pandas-scipy-and-matplotlib)
lists them all):

- **CSV parsing.** The stored inputs were parsed with pandas' pre-1.3 "legacy" float parser, which
  pandas 3 does not have; v1's values can differ by 1 ulp, and a fit from the CSV by about 3e-8. To
  reproduce a stored fit exactly, fit the arrays stored in the result
  ([KI-092](known_issues.md#ki-092--current-pandas-parses-the-spectrum-csvs-1-ulp-differently)).
- **pandas copy-on-write.** v0 rounded the wavelengths of a DataFrame in place; v1 copies them.
- **numpy 2.** `np.trapz` → `np.trapezoid` (the same code).
- **numba.** `@jit` → `@njit`; the kernels' loops are unchanged, so sums are bit-identical.
- **scikit-learn.** `GaussianProcessRegressor()` now optimizes its default kernel; v1 passes v0's
  fixed `ConstantKernel(1) * RBF(1)` explicitly. `ML_models.joblib` (scikit-learn 1.0 objects) does
  not load on scikit-learn ≥ 1.5; the row order recovered from it once, in the paper-era
  environment, is the constant `aunr_sma.workflows.application2.TABLE_S2_ROW_ORDER`
  ([KI-086](known_issues.md#ki-086--stored-result-files-reference-v0-module-paths-and-old-library-internals)).
- **pandas merge order.** pandas 1.3 sorted a merge on a non-unique index by well name; v1 sorts
  explicitly where v0's data relied on it.
- **Stored pickles.** Result files reference v0's modules and pandas 1.3 internals;
  `aunr_sma.legacy.load` maps them onto v1 classes, and every array loads bit-identically.
- **Deflate64.** The edge-cut-off archive cannot be read by Python's `zipfile`;
  `scripts/download_data.py` extracts it with `unzip` or 7-Zip
  ([KI-095](known_issues.md#ki-095--the-edge-cutoff-archive-uses-deflate64-which-python-cannot-read)).
- **Plotting.** v0's plotting cells used matplotlib calls that current versions removed (for example
  `tick.label` and `plt.colorbar` without axes); v1's figures are drawn by new code in
  `aunr_sma.plotting`, which leaves global matplotlib settings alone.

[docs/verification.md](verification.md) describes how v1 was shown to give the same results as v0.
