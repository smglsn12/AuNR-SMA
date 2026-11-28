# How v1 was checked against v0

v1 (`aunr_sma`) is a rewrite of the manuscript code, tag
[v0.0.0](https://github.com/smglsn12/AuNR-SMA/tree/v0.0.0), as an installable package on a current
software stack. Its purpose is to give the same results and the same paper figures. This page
describes how that was checked, what the checks found, what they do not cover, and how to repeat
them.

## Summary

The standard has four tiers. It was agreed with the author before the port started, because
re-running a fit does not give bit-identical numbers even with v0 itself (see
[Baseline](#baseline-how-well-does-v0-reproduce-itself)).

| Tier | Question | Criterion | Result |
|---|---|---|---|
| T1 | Do the numbers that v1 computes from the stored results (figures, overlaps, tables) match the outputs recorded in v0's notebooks? | equal to ≤ 1e-12 relative; same counts and sample sets | every value equal (difference 0) |
| T2 | Does v1 compute exactly what v0 computes when both run in the same environment? | bit-identical arrays, scalars, decisions and saved files | 40 of 40 cases identical; 1,834 of 1,834 preprocessing inputs identical |
| T3 | Do v1 re-fits reproduce the stored paper results, which were made on a 2021 stack? | same routing and stability verdicts; fitted moments within 1e-3 relative | verdicts 241 of 241; moments 237 of 241 (4 misses, explained below) |
| T4 | Does v1 reproduce Application 2 (Table S2, Fig 3e–h), which v0 never seeded? | deterministic models exact with the recovered row order; random forests and gradient boosting statistically | deterministic models reproduced; RF/GB statistically; Fig 3e–h matched to the published markers (3.0–3.3 px RMS) |

T2 shows that the refactor changed nothing. T1 shows that the figure numbers come out as the
authors' notebooks printed them. T3 shows that a fresh fit on the current stack lands where the
paper's fits did, within the spread that v0 itself shows across platforms. The checks are kept in
the repository as a reproduction suite (`verification/`) that can be re-run at any time; see
[Re-running the checks](#re-running-the-checks).

## Environments

- **v1 checks:** macOS arm64, Python 3.13.9, numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, numba 0.68.1,
  matplotlib 3.11.2, scikit-learn 1.9.1 (the versions in `uv.lock`).
- **Paper-era reference environment** (used for the baseline and to extract data from the
  scikit-learn 1.0 model file): CPython 3.7.9 x86_64 under Rosetta, numpy 1.21.5, pandas 1.3.5,
  scipy 1.7.3, numba 0.53.1, scikit-learn 1.0.2, joblib 1.1.0, matplotlib 3.5.1. The authors'
  notebooks printed the same numpy, pandas, numba, matplotlib and joblib versions on Windows; their
  scipy and scikit-learn versions were not recorded ([KI-072](../KNOWN_ISSUES.md#ki-072--software-environment-of-the-published-runs)).
- **Dataset:** the complete Google Drive folder (1,745 files, 4.34 GB), checked against the SHA-256
  manifest `data_manifest.csv`; the sizes of the top-level files were cross-checked against the
  Drive metadata and the edge-cut-off zip was CRC-checked.

## Baseline: how well does v0 reproduce itself?

Before setting tolerances, unmodified v0 was run in the paper-era environment on 190 stored
spectra (PAPER FILES "with true vals" 67 and "Fit Uncertian" 20; `040424_validation` "with true
vals" 76 and "Fit Uncertian" 27), giving 234 compared outputs:

- Every decision was identical: skip or fit, procedure, fit type, and accepted versus "all fits
  hit bounds".
- The size statistics were not bit-identical: median relative difference 3e-6, maximum 9.0e-4.
  χ² agreed within 5e-7 and the overlap within 1.5e-3.
- The winning start point changed in about half of the spectra; the χ² values of the competing
  start points are tied to about 1e-10, and the reported values agree.
- The authors' own two stored runs of the same spectra (`PAPER FILES` and `040424_validation`)
  differ by up to 7.6e-4.

Why v0 does not reproduce itself exactly: the smoothed input differs by about 1e-14 between
platforms (LAPACK and libm), and `curve_fit`'s finite-difference Jacobian and bounded
trust-region steps amplify that into differences of up to about 1e-3 in the fitted moments. The
stored inputs were also parsed with pandas' pre-1.3 ("legacy") float parser: they equal
`pd.read_csv(..., float_precision='legacy')` bit for bit, not pandas 1.3.5's default parser (1-ulp
differences), and pandas 3 no longer offers the legacy parser. One fit takes 13–32 s and about
1.6 GB of memory.

This is why the tiers are split: bit-identity is required only where it is achievable (T2, same
environment; T1, computations on stored results), and re-fits against the 2021 results (T3) are
held to 1e-3 relative, slightly above the spread v0 shows itself.

## T1: numbers computed from stored results

Every number below was computed by v1 from the stored result files and compared with v0's recorded
notebook output (or with v0's code replayed on the same files). All differences are 0.

- **Fig 2 selection** (Main cell 55): 41 kept; 12 incomplete, 4 too close to the threshold, 10 too
  thin; all 67 per-file outcomes equal.
- **Fig 2i, 41-sample set** (Main cell 64): mean 0.3022821951603981, SD 0.20458640825422972,
  median 0.2924448589433356; all 41 values.
- **Fig 2i as published** (`790_nm_on.joblib`, Flow cells 9–10): counts 5, 3, 5, 2, 4, 5, 4, 3, 3,
  3, 1, 1, 2, 0, 1; n = 42; mean 0.30387387251080605. The 42nd entry is `C2_nimbus_062521_rnd_1`
  ([KI-027](../KNOWN_ISSUES.md#ki-027--fig-2i-shows-42-overlaps-the-validation-set-has-41)).
- **Fig 2e–h** (Main cells 58, 60–63): all four R²/MAE pairs, the literature-only aspect-ratio line
  (0.8467857157808215 / 0.2916798815761461), and all 41 truths and predictions.
- **Fig 3i–l** (Main cells 39–50): 97 objects passed, in order; 64 plotted values; the counts of all
  four histograms.
- **Fig 4j** (Edge cells 17, 20, 21): the 16 variable-cut-off means and counts and the 16 overall
  means, SDs and medians.
- **Fig 4k**: 0.32099212865731974 (blue cut-off) and 0.10137620305214798 (red cut-off).
  **Fig 4l**: 0.3224443819329339 (one fit) and 0.060063774449122795 (several fits).
- **SI S1–S3**: Long Rod overlap 0.6009883460041656 (`040424_validation` run, S1) and
  0.6009887948970287 (PAPER FILES); S3: B8 0.2662255803395093, C2 0.3489090651879442.
- **TEM truths**: all 92 stored results with TEM data (particles, rounded truths, stored
  `true_pop_matrix`, stored TEM-histogram overlaps). v1 rounds without v0's text round trip; it
  equals that round trip on all 612 TEM statistics and on about 406,000 random values.
- **Fig 3a–d** (Application 1): stored and recomputed tables equal in all 866 numeric columns; Main
  cell 84's predictions to every printed digit for 95 of 95 wells (43 predicted); Main cell 106's
  42 points; the `tricontourf` inputs are sha256-identical to v0's (the same 26 of 42 points kept by
  the triangulation).
- **High-throughput plates**: `Nirvana_data_processed_033021.csv` and its `_amts` table equal v1's
  1300 nm processing rounded to 9 decimals in every cell (maximum raw difference 4.8e-10, because
  the CSVs were re-saved by a spreadsheet program,
  [KI-064](../KNOWN_ISSUES.md#ki-064--fig-3ad-inputs-an-unrecorded-fitting-run-and-a-pickled-table));
  v1's output is sha256-identical to the v0 replay.
- **SI S6, S9**: identical (S6's `stock_solution_run` equals the stored
  `Nirvana_data_processed.csv` bit for bit; S9's 17 mean lines and 16 SD bands). SI S5 is not
  compared: by the author's decision v1 draws other samples than v0
  ([KI-097](../KNOWN_ISSUES.md#ki-097--si-s5-compares-two-different-recorded-synthesis-conditions-likely-a-robot-glitch)).

These comparisons are tests of the verification suite (`verification/tests/`). Their golden values
are committed as small JSON and CSV files, each with a note of the notebook cell or run it came
from.

## T2: v0 and v1 in the same environment

`verification/run_equivalence.py` runs v0 and v1 side by side on the locked modern stack and
compares everything with exact equality: same types, dtypes and shapes, `np.array_equal`, same
strings and sentinels, same saved file names and contents. v0 is taken from the `v0.0.0` tag and
patched only where it cannot run on the modern stack, in one reviewed file
(`verification/v0_modern.patch`, 4 hunks): `.values` → `.to_numpy(copy=True)` (pandas
copy-on-write) and three `np.trapz` → `np.trapezoid` (removed in numpy 2.4; the function bodies
differ only in whitespace). Runtime shims that do not touch v0's source are listed in
[`verification/README.md`](../verification/README.md).

- **40 of 40 cases bit-identical**: 3,861 arrays (17.1 million values), 178,000 scalars and 31
  saved files. The cases cover every route: 650 nm stable, 650 nm with the 5-parameter fallback,
  both stages uncertain, both "all fits hit bounds" cases of the stability test (A3-08),
  incomplete spectra; the 790 nm procedure including peaks at exactly 790 and 795 nm; skipped
  spectra; Long Rod at smoothing (51, 3) and (101, 3); four high-throughput spectra at (101, 3);
  Application 1 at [13, 3] and (5, 3); folder names containing dots; 830 and 850 nm cut-offs; four
  red-cut-off runs; the `store_fits` trajectories of Main cells 22, 24 and 30 (Fig 4g/h); and
  Fig 1's `sim`. Two of the cases are T3 misses (see below), so the misses are not refactor errors.
- **Preprocessing sweep**: 1,834 of 1,834 constructor set-ups identical (41.1 million values): every
  literature CSV at smoothing 5, 13, 51 and 101 and at the 800–850 nm blue edges, every unlabelled
  literature CSV and every high-throughput validation spectrum. 43 set-ups raise an error in both
  v0 and v1.

**Independent check.** The orchestrating reviewer re-ran 5 cases (`long_rod`, `chang_3_yellow`,
`app1_a1`, `red_chang_3_red`, `fig1_sim`) on its own: all bit-identical (53 s with 4 workers).
It then planted a 1e-15 relative perturbation in a copy of v1's population density; the harness
reported "DIFFERENCES FOUND" in both cases run, so it is not comparing v1 with itself.

## T3: v1 re-fits against the stored paper results

`verification/run_t3.py` re-fits each stored result with v1 from the input arrays stored inside it
(`inputted_spectrum`, `wavelengths`; re-parsing the CSVs would add the 1-ulp parser difference),
with the smoothing parameters stored in it, and compares.

- **241 stored results.** Routing and stability verdicts match for 241 of 241 (64 stable with the
  relative-SD model, 8 stable after the fallback, 27 uncertain at both stages, 32 "Failed Fit"
  statuses).
- **Smoothed fit targets.** Each fresh fit is also checked on its input: the smoothed spectrum it
  fitted is on the same wavelength grid as the stored one and within 2.1e-14 of it (median 2.1e-15,
  for all 268 fits in the 241 results; criterion 5e-14). None is bit-identical, and neither is the
  paper-era environment's (up to 3.6e-14 from the stored targets): the last digits of the
  Savitzky–Golay output depend on the machine (CPU, compiler, BLAS), not only on the library
  versions, so no software change can reproduce the stored targets exactly.
  `verification/tests/core/test_smoothed_targets.py` checks all 268 targets in about a second.
- **Moments within 1e-3 relative for 237 of 241** (maximum among the passes 9.6e-4, median 4.2e-6);
  χ² within 4e-7. By set: PAPER FILES 121 of 121, red cut-off 72 of 75, Application 1 43 of 44,
  unlabelled literature 1 of 1.
- **Start points.** A different start point wins in 125 of 236 fitted pairs. In 123 of them the two
  winning solutions have the same χ² within 1e-6, so the switch is a tie between start points. The
  other two are `Chang_2018_Figure_3_Green` (3.4e-6, practically a tie) and Application 1 well F5,
  where the re-fit wins a different, shallower minimum (5.2 % higher χ²; see below).
- **Per-start values** (slow tests, Main cells 22, 24, 30 and 35): the same accept/reject decision
  for all 36 start points, accepted start points within 3.8e-4, best fits within 1.4e-4, χ² within
  1.2e-7.

**The four misses.** Three red-cut-off fits, `Gallagher_2020_Figure_S11a_Green` (6.2 %),
`Zhang_2021_Figure_S2_Red` (3.6 %) and `Chang_2018_Figure_3_Green` (1.1e-3), and Application 1 well
F5 (15 %). Their inputs match the stored ones to within 2.1e-14 (see above), but for these fits even
such last-digit differences in the Savitzky–Golay output are enough to change the result:

- `Chang_2018_Figure_3_Green` is a near-tie: a different start point wins, and the two winners' χ²
  agree within 3.4e-6.
- F5 and `Zhang_2021_Figure_S2_Red` land in a different local minimum. The 5-parameter model samples
  the population at whole-nanometre diameters; when the fitted diameter SD is about one grid step
  or less, each neighbouring diameter row gives its own minimum, separated by high ridges
  ([KI-096](../KNOWN_ISSUES.md#ki-096--narrow-diameter-spreads-give-several-chi-square-minima-one-grid-step-apart)).
  For F5 the stored, published fit is the deeper minimum (χ²red 3.308 against 3.481) and the usual
  outcome (24 of 31 re-fits from the stored input with relative noise up to 1e-6). For
  `Zhang_2021_Figure_S2_Red` the re-fit is the deeper one (0.363 against 0.424) but rarely reached
  (2 of 31).
- `Gallagher_2020_Figure_S11a_Green` is missed by 2.7 % even by v0 in the paper-era environment.

Evidence that the cause is the platform, not the port:

- The optimiser is not the cause: a vendored copy of scipy 1.7.3's `least_squares` gives the same
  answer as scipy 1.18.
- v0 in the paper-era environment lands F5 (to 4e-6) and `Zhang_2021_Figure_S2_Red` (2e-8) in the
  published minima, although its smoothed targets are not bit-identical to the stored ones either.
- Fitting the stored smoothed window instead of re-smoothing (`run_t3.py --stored-target`), three of
  the four pass, at 2e-8 to 4e-5.
- T2 covers F5 and `Zhang_2021_Figure_S2_Red`: v0 and v1 agree bit for bit on the modern stack.

**Which published numbers can move.** None of the three red-cut-off fits is in the Fig 4k bar
(`Zhang_2021` spectra are excluded by name, the other two as incomplete), so the bar does not move.
Application 1 well F5 is the only miss that reaches a published figure: a re-fit can move its
Fig 3a–b length mean from 33.9 to 39.1 nm and its length SD from 5.5 to 6.4 nm (one contour band in
a narrow wedge at the top-left corner of the panels), with v0 as well as with v1
([KI-019](../KNOWN_ISSUES.md#ki-019--last-digit-dependence-on-summation-order-and-library-versions)).
The published figures are drawn from the stored results, so they do not change.

## T4: Application 2 (Table S2 and Fig 3e–h)

v0 seeded neither the row shuffle nor the random forests and gradient boosting
([KI-039](../KNOWN_ISSUES.md#ki-039--table-s2-unseeded-shuffle-and-unseeded-tree-ensembles),
[KI-040](../KNOWN_ISSUES.md#ki-040--fig-3eh-the-seed-set-in-the-notebook-does-not-seed-the-shuffle)).

- **Row order.** The 73-row order that the Table S2 models were fitted on was recovered from the
  training data kept inside the authors' fitted estimators (`ML_models.joblib`, read in the
  paper-era environment because it does not load on scikit-learn ≥ 1.5). It matches the head and
  tail printed by App2-code cell 5, and v1's dataset in that order equals the X and y stored in the
  estimators bit for bit.
- **Deterministic models**, v1 (scikit-learn 1.9) against the stored per-split CV scores
  (scikit-learn 1.0.2), maximum relative difference: Gaussian process 1.2e-16 (with v0's fixed
  `C(1) * RBF(1)` kernel passed explicitly, because scikit-learn changed the default), K-neighbours
  5.6e-16, kernel ridge 1.6e-7, elastic net 1.6e-4 (solver tolerance), Bayesian ridge 8.5e-4
  (platform-sensitive even in 1.0.2), SVR 1.7e-3 (all 6 best grid points agree to 8e-16). All 30
  published Table S2 entries of elastic net, Bayesian ridge, kernel ridge, K-neighbours and SVR are
  reproduced to 0.1 %; the Gaussian process matches the notebook.
- **Random forest and gradient boosting** (10 seeds): the published random-forest value lies within
  0.83 SD of the seed mean for all 6 outputs. The published gradient-boosting values lie at or below
  the seed mean (z from −0.6 to −2.4, consistent with picking the best of noisy grid points); the
  largest gap is the AR SD, 14.15 published versus 14.35 ± 0.08.
- **Fig 3e–h.** The 19-sample test split was recovered from the published panels and agrees with the
  ten shuffled rows v0 printed. Every marker was digitised (x residual ≤ 0.5 px; 68–71 of 73 markers
  per panel determined; `verification/legacy_extraction/digitize_fig3eh.py`). Scoring the 20 grid
  settings over 200 seeds identifies min_samples_leaf 1 in every panel and max_features 0.1 (f, h)
  and 1.0 (g) at 8–14 standard errors; 0.1 and 0.3 tie for e. With the seeds in
  `FIG3EH_PUBLISHED_SETTINGS`, v1's markers lie 3.3, 3.0, 3.0 and 3.1 px RMS from the published ones
  (a typical seed gives 4.4–5.0 px); the verification test requires < 3.5 px. Test R² is 0.04, 0.41,
  0.64 and 0.26 for v1 and 0.02, 0.37, 0.65 and 0.30 for the published panels (digitised).

## What is not verified

- **Bit-identity with the 2021 runs.** No re-fit is bit-identical to the stored results, for v0 or
  v1 (see the baseline). T2 shows v1 = v0 in one environment; it does not cover other platforms.
- **Platforms.** The checks with data, and the T2 and T3 harnesses, ran on macOS arm64 with
  Python 3.13. CI runs the unit tests on Linux (Python 3.12–3.14) and macOS (3.13) on every push;
  the verification suite runs only when started by hand (below). Windows was not tested.
- **Coverage of T2.** Fitting is compared on 40 cases chosen to cover every route and branch, not
  on every spectrum; preprocessing is compared on all 1,834 inputs.
- **CSV parsing.** v1 reads CSVs with pandas 3's parser, which differs from the stored inputs by up
  to 1 ulp; a fit from the CSV differs from a fit from the stored arrays by about 3e-8
  ([KI-092](../KNOWN_ISSUES.md#ki-092--current-pandas-parses-the-spectrum-csvs-1-ulp-differently)).
- **Runs that cannot be regenerated.** The edge-cut-off fits for 700–780 nm, the PAPER FILES run and
  `790_nm_on.joblib` have no generating code; v1 reproduces the figures from the stored files
  (T1), not the fits behind them ([KI-060](../KNOWN_ISSUES.md#ki-060--fig-2-validation-results-paper-files-unrecorded-run-hand-curated)–[KI-063](../KNOWN_ISSUES.md#ki-063--fig-4k-red-cutoff-inputs-generator-never-called-folder-edited)).
- **Figures without code or data.** Fig 1b and the dotted curves of Fig 1d are redrawn
  approximately from the profiles file (the original `DF_Full_1_20_2021.joblib` is missing); SI S4
  is rebuilt from the TEM sizes of Long Rod with no v0 code behind it (confirmed by the author);
  SI S7 is rebuilt as a three-case analysis of H2_nimbus_052621 with the H12 growth solution of the
  07/07/2021 plate, the valid sphere profiles and its TEM spheres, and its panel is the
  TEM-informed case (its pre-release fitting code was never version-controlled; the digitised
  published sample and growth-solution curves agree within RMS 0.0064 and 0.0011). The tests fit
  the rods-only and TEM-informed cases; the 54-start a priori case (about 10 minutes) is run only
  by the notebook, and the tests evaluate its model once at the recorded best fit; SI S8 is
  drawn from the authors' SCUFF-EM spectra of a 24 x 56.988 nm rod with spherical and flat tips,
  shipped with the package (the digitised published curves agree within RMS 0.0081e-14 m²)
  ([KI-071](../KNOWN_ISSUES.md#ki-071--figures-that-cannot-be-regenerated-from-the-repository)).
- **Random models.** Table S2's random-forest and gradient-boosting entries are reproduced
  statistically only, and Fig 3e–h is matched to the digitised published markers (3.0–3.3 px RMS)
  rather than reproduced bit for bit (T4).
- **SI S2 rows 1–2** were identified from their colour-bar scales and blob extents as
  `B3_Post_Clean` and `A12_Post_Clean`; the author considers this right ("I think so"), but no code
  records them.
- **Visual match of the figures.** The figure notebooks are compared with the published panels by
  eye, in side-by-side sheets for the author; that is a separate review from the numerical tiers.
- **Paper-era environment.** The reference environment and v0's own baseline run are not part of
  this repository; the scripts in `verification/legacy_extraction/` document how they were used.

## Re-running the checks

Commands run from the repository root. Everything except the unit tests needs the dataset
([docs/data.md](data.md)), found through `AUNR_SMA_DATA` or `./data`:

```bash
uv run scripts/download_data.py --output /path/to/aunr-sma-data
export AUNR_SMA_DATA=/path/to/aunr-sma-data
```

The repository separates two kinds of tests:

- **`tests/`: unit tests.** Small synthetic inputs, no dataset. `uv run pytest` runs them, and CI
  runs them on every push.
- **`verification/`: the reproduction suite.** The golden tests of T1, T4 and the fast T2/T3
  regressions (`verification/tests/`), which need the dataset, and the T2 and T3 harnesses. It is a
  one-off proof that v1.0.0 reproduces v0 and the paper, not a check for every push: it pins v1.0.0
  to v0's behaviour, including the logged bugs. A later version that deliberately changes results,
  for example by fixing a bug listed in [KNOWN_ISSUES.md](../KNOWN_ISSUES.md), is expected to make
  it fail; such a change must be recorded in [CHANGELOG.md](../CHANGELOG.md) and KNOWN_ISSUES.md
  together with the golden values it changes.

```bash
uv run pytest                     # unit tests (what CI runs on every push)
uv run pytest verification        # reproduction suite; needs the dataset, fails if it is missing
uv run pytest verification -m "not slow"   # the same without the tests that run fits
```

On GitHub the suite runs through the "Verify v1 reproduction" workflow, which is started by hand
(Actions → Verify v1 reproduction → Run workflow). It downloads and verifies the dataset with
`scripts/download_data.py`, runs `uv run pytest verification` and the T2 harness on all 40 cases,
and uploads the T2 report as a run artifact. The Fig 4j test reads the edge-cut-off aggregates from
`Edge_cutoff_data/edge_cutoff_data/` in the dataset, where the download script extracts them.

**T2** needs the `v0.0.0` tag in the local clone (`git fetch --tags`). The full run takes tens of
minutes with 4 processes; `--cases` runs a subset, as in the independent check above.

```bash
uv run python verification/run_equivalence.py --out reports/t2 --workers 4 --sweep
uv run python verification/run_equivalence.py --out reports/t2-spot --workers 4 \
    --cases long_rod,chang_3_yellow,app1_a1,red_chang_3_red,fig1_sim
```

**T3** (241 re-fits, about half an hour with 4 processes):

```bash
uv run python verification/run_t3.py --out reports/t3 --sets cases,paper,red,app1 --workers 4
uv run python verification/run_t3.py --out reports/t3-target --stored-target \
    --only-failed reports/t3/t3_report.json
```

Each run writes a Markdown and a JSON report into `--out` and exits non-zero on failure. The case
list, the comparison rules and the patch are described in
[`verification/README.md`](../verification/README.md).

The workflow runs T2 (without the preprocessing sweep). T3 is not part of it: it takes about half
an hour and is run by hand when the fitting code changes.

**T4 extraction and the v0 workflow replay** ran in the paper-era environment:
`verification/legacy_extraction/extract_application2.py` wrote the Application 2 reference data
(row order, CV results, Table S2), and `replay_v0_workflows.py` wrote the sha256 digests of v0's
workflow outputs. Both results are committed with the verification suite. The scripts need Python
3.7 with the package versions listed above and are not needed to run the suite.
