# How v1 was checked against v0

v1 (`aunr_sma`) rewrites the manuscript code, tag
[v0.0.0](https://github.com/smglsn12/AuNR-SMA/tree/v0.0.0), as an installable package on a current
software stack, and must give the same results and the same paper figures. This page summarizes the
checks, their results, the residual differences and how to rerun them; the harness scripts and
[`verification/README.md`](../verification/README.md) hold the details.

## Summary

| Tier | Compares | Criterion | Result |
|---|---|---|---|
| T1 | Numbers v1 computes from the stored results (figures, overlaps, tables) vs the outputs recorded in v0's notebooks | equal to ≤ 1e-12 relative; same counts and sample sets | every value equal (difference 0) |
| T2 | v1 vs v0, both run in the same environment | bit-identical arrays, scalars, decisions and saved files | 40 of 40 cases identical; 1,834 of 1,834 preprocessing inputs identical |
| T3 | v1 re-fits of all 968 stored fits behind published numbers (made on a 2021 stack) | same routing and stability verdicts; fitted moments within 1e-2 relative | 960 of 968 pass (954 within 1e-3); 8 knife-edge misses, explained below |
| T4 | Application 2 (Table S2, Fig 3e–h), which v0 never seeded | deterministic models exact with the recovered row order; random forests and gradient boosting statistically | deterministic models reproduced; RF/GB statistically; Fig 3e–h matched to the published markers (3.0–3.3 px RMS) |

T2 shows that the refactor changed nothing, T1 that the figure numbers come out as v0's notebooks
printed them, and T3 that a fresh fit on the current stack lands where the paper's fits did,
except for eight knife-edge fits whose outcome depends on the machine. Bit-identity is required only where it is achievable
([Baseline](#baseline-v0-against-itself)).

## Environments

- **v1 checks:** macOS arm64, Python 3.13.9, numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, numba 0.68.1,
  matplotlib 3.11.2, scikit-learn 1.9.1 (the versions in `uv.lock`).
- **Paper-era reference environment** (for the baseline and to read the scikit-learn 1.0 model
  file): CPython 3.7.9, numpy 1.21.5, pandas 1.3.5, scipy 1.7.3, numba 0.53.1, scikit-learn 1.0.2,
  joblib 1.1.0, matplotlib 3.5.1. The v0 notebooks printed the same numpy, pandas, numba, matplotlib
  and joblib versions on Windows; their scipy and scikit-learn versions were not recorded
  ([KI-072](known_issues.md#ki-072--software-environment-of-the-published-runs)).
- **Dataset:** the complete Google Drive folder (1,745 files, 4.34 GB), checked against the SHA-256
  manifest `data_manifest.csv`.

## Baseline: v0 against itself

Unmodified v0, re-run in the paper-era environment on 190 stored spectra (234 compared outputs),
reproduced every decision (skip or fit, procedure, fit type, accepted or "all fits hit bounds") but
not the exact numbers: the size statistics differ by a median of 3e-6 and at most 9.0e-4 relative,
and the two stored v0 runs of the same spectra (`PAPER FILES` and `040424_validation`) differ by up
to 7.6e-4. The smoothed input differs by about 1e-14 between platforms, and `curve_fit`'s
finite-difference Jacobian amplifies this into differences of up to about 1e-3 in the fitted
moments. Therefore, bit-identity is required only for computations on stored results (T1) and for
v0 and v1 in the same environment (T2). Re-fits against the 2021 results (T3) are held to 1e-2
relative: differences up to about 1e-3 are this platform noise, and differences between 1e-3 and
1e-2 come from another, equally good start point.

## T1: numbers computed from stored results

v1 recomputed the following from the stored result files and matched v0's recorded notebook output
(or v0's code replayed on the same files) with difference 0:

- **Fig 2:** the 41-sample selection (12 incomplete, 4 too close to the threshold, 10 too thin), all
  R²/MAE pairs, the 41 truths and predictions, and Fig 2i both as the 41-sample set (mean overlap
  0.3023) and as published (n = 42,
  [KI-027](known_issues.md#ki-027--fig-2i-shows-42-overlaps-the-validation-set-has-41)).
- **Fig 3:** for Fig 3a–d, the stored and recomputed prediction tables (all 866 numeric columns), the
  42 plotted points and identical triangulation inputs; for Fig 3i–l, the 97 objects passed and the
  64 plotted values.
- **Fig 4j–l and SI S1–S3:** all bar values and overlaps (e.g. Long Rod 0.6009887948970287).
- **TEM truths** for all 92 stored results with TEM data, and the **high-throughput plate
  processing**, which equals the stored CSVs to their 9 saved decimals
  ([KI-064](known_issues.md#ki-064--fig-3ad-inputs-an-unrecorded-fitting-run-and-a-pickled-table)).
- **SI S6 and S9** (the S6 processing equals the stored `Nirvana_data_processed.csv` bit for bit).
  SI S5 is not compared, because v1 draws it from other samples than v0
  ([KI-097](known_issues.md#ki-097--si-s5-compares-two-different-recorded-synthesis-conditions-likely-a-robot-glitch)).

The golden values are committed with the tests in `verification/tests/`, each with a note of the
notebook cell or run it came from.

## T2: v0 and v1 in the same environment

`verification/run_equivalence.py` runs v0 and v1 side by side on the locked modern stack and
requires exact equality of types, dtypes, shapes, arrays, strings, sentinels and saved files. v0 is
the `v0.0.0` tag, patched only where it cannot run on the modern stack
(`verification/v0_modern.patch`, 4 hunks: pandas copy-on-write and the removed `np.trapz`).

- **40 of 40 cases bit-identical** (3,861 arrays, 178,000 scalars, 31 saved files). The cases cover
  every route: both procedures and their fallbacks, uncertain and "all fits hit bounds" outcomes,
  incomplete and skipped spectra, peaks at exactly 790 and 795 nm, several smoothing windows,
  Application 1, dotted folder names, edge and red cutoffs, the Fig 4g/h trajectories and Fig 1's
  `sim`. Two of the cases are T3 misses, so those misses are not refactor errors.
- **Preprocessing sweep:** 1,834 of 1,834 constructor set-ups identical (every literature,
  unlabeled-literature and high-throughput input at the smoothing windows and blue edges used).
- **Sensitivity:** a 1e-15 relative perturbation planted in a copy of v1 is reported as a
  difference, so the harness is not comparing v1 with itself.

## T3: v1 re-fits against the stored paper results

`verification/run_t3.py --sets all` re-fits, with the current code, every stored fit behind a
published number: 968 fits in all. These are the Fig 2 validation fits (103), the Fig 4k
red-cutoff fits (73), the Application 1 fits (40, Fig 3a–h and Table S2), the literature fits of
Fig 3i–l (147), the 47 members of `790_nm_on.joblib` (Fig 2i as published, the Fig 4k blue bar,
the Fig 4l "One Fit" bar and SI S3), the members of the 16 Fig 4j aggregates (533), each at its
own cutoff, and the T2 cases (25). Each spectrum is re-fitted from the input arrays and smoothing
parameters stored inside its result, because re-parsing the CSVs would add a 1-ulp parser
difference. A re-fit passes when its routing and stability verdicts match, its best-fit moments
agree within 1e-2 relative, and its smoothed fit target agrees within 1e-12. The figures are
drawn from the stored fits, and T1 shows that they reproduce v0's numbers exactly, so a re-fit
that passes cannot move a published number by more than the same tolerance.

The full run takes 51 minutes with 8 processes on a 12-core laptop:

- **Verdicts:** 966 of 968 match (all routes; stable, uncertain and "Failed Fit" outcomes alike).
- **Moments:** 954 of 968 agree within 1e-3: 489 from the same start point, 464 from another
  start point with χ² within 1e-6 (a tie between equally good start points) and 1 other. Six more
  agree within 1e-2; their mean sizes differ by at most 0.3%.
- **Smoothed fit targets:** within 5e-14 of the stored ones for all 968, but never bit-identical,
  here or in the paper-era environment: the last digits of the Savitzky–Golay output depend on
  the machine, not only on the library versions (up to 6.9e-14 on GitHub's Linux runners).

Eight re-fits miss the criteria. Each sits on a knife-edge between two nearly equal solutions:

| Re-fit | Figure | Difference |
|---|---|---|
| Application 1 well F5 | Fig 3a–h, Table S2 | 15% (length mean 33.9 → 39.1 nm): a neighboring, shallower minimum (χ²red 3.481 against 3.308); the stored fit is the usual outcome (24 of 31 re-fits with added noise) |
| `Gallagher_2020_Figure_S11a_Green` | Fig 4k (not in the bar) | 6.2% in a spread; missed by 2.7% even by v0 in the paper-era environment |
| `Zhang_2021_Figure_S2_Red` | Fig 4k (not in the bar) | 3.6%: a neighboring minimum one diameter-grid step away ([KI-096](known_issues.md#ki-096--narrow-diameter-spreads-give-several-chi-square-minima-one-grid-step-apart)) |
| `Rafael_del_Cano_2019_Figure_8B_6` | Fig 3i–l | 1.9% in a spread; the means differ by less than 0.5% |
| `Liu_2017_Figure_5_Orange`, cutoff 720 nm | Fig 4j | 11%: length and diameter both grow, the AR is unchanged |
| `Xingchen_Figure3_black`, cutoff 780 nm | Fig 4j | 10%: length and diameter both grow, the AR is unchanged |
| `C2_nimbus_062521_rnd_1`, cutoff 700 nm | Fig 4j | its one accepted start point now ends on the 6 nm diameter bound, so the result becomes "Failed Fit" |
| `Gallagher_2020_Figure_S7a_Blue`, cutoff 730 nm | Fig 4j | the reverse: a start point now clears the bounds, so the "Failed Fit" becomes a fit |

The cause is the platform, not the port. v0 and v1 agree bit for bit on F5 and
`Zhang_2021_Figure_S2_Red` (T2), and v0 in the paper-era environment reproduces both. A vendored
copy of scipy 1.7.3's `least_squares` gives the same answer as scipy 1.18. Fitting the stored
smoothed targets instead of re-smoothing (`run_t3.py --stored-target`) made three of the four
misses of the earlier 241-fit run pass. The two size-scale moves keep the aspect ratio: the
spectrum fixes the AR tightly but the absolute size only loosely, and a fit window that starts at 720–780 nm leaves
several nearly equal minima along that direction. The two acceptance flips come from the bound
rule, which rounds each parameter to two decimals and rejects it if it equals a bound
([KI-019](known_issues.md#ki-019--last-digit-dependence-on-summation-order-and-library-versions)).
`run_t3.py` lists these eight as known misses: it reports them, and exits with an error only for
any other miss.

Their effect on the published figures, with the re-fits in place of the stored fits:

- **Fig 2, Fig 2i, SI S1–S3, Fig 4b–h, Fig 4k and Fig 4l:** unchanged (no miss enters them).
- **Fig 3a–b:** F5 moves one contour band in a narrow wedge, with v0 as well as with v1.
- **Fig 3i–l:** no visible change.
- **Fig 4j:** four points move. The mean overlap of the variable-cutoff fits is 0.108 → 0.110 at
  700 nm (48 → 47 fits), 0.168 → 0.168 at 720 nm, 0.183 → 0.178 at 730 nm (38 → 39 fits) and
  0.239 → 0.253 at 780 nm. The 790 nm point (0.284) is unchanged, so the curve keeps its shape
  and the step at 790 nm that the paper's choice of cutoff rests on.

The published figures are drawn from the stored results, so they do not change. A fresh fit
reproduces them, except for these knife-edge cases, whose outcome can differ between machines.

## T4: Application 2 (Table S2 and Fig 3e–h)

v0 seeded neither the row shuffle nor the random forests and gradient boosting
([KI-039](known_issues.md#ki-039--table-s2-unseeded-shuffle-and-unseeded-tree-ensembles),
[KI-040](known_issues.md#ki-040--fig-3eh-the-seed-set-in-the-notebook-does-not-seed-the-shuffle)).

- **Row order:** recovered from the training data inside the fitted estimators in
  `ML_models.joblib` (read in the paper-era environment); v1's dataset in that order equals the
  stored X and y bit for bit.
- **Deterministic models:** v1 (scikit-learn 1.9) reproduces the stored per-split CV scores
  (scikit-learn 1.0.2) to between 1.2e-16 (Gaussian process, with v0's fixed `C(1) * RBF(1)` kernel)
  and 1.7e-3 (SVR) relative, and all 30 published Table S2 entries of elastic net, Bayesian ridge,
  kernel ridge, K-neighbors and SVR to 0.1 %.
- **Random forest and gradient boosting** (10 seeds): the published random-forest values lie within
  0.83 SD of the seed mean; the gradient-boosting values lie at or below it (z from −0.6 to −2.4),
  as expected from picking the best of noisy grid points.
- **Fig 3e–h:** the 19-sample test split was recovered from the published panels, and the grid
  settings were identified by scoring 200 seeds against every digitized marker
  (`verification/legacy_extraction/digitize_fig3eh.py`). With `FIG3EH_PUBLISHED_SETTINGS`, v1's
  markers lie 3.0–3.3 px RMS from the published ones (a typical seed gives 4.4–5.0 px; the test
  requires < 3.5 px). Test R² is 0.04, 0.41, 0.64 and 0.26 for v1 and 0.02, 0.37, 0.65 and 0.30 for
  the published panels.

## Residual differences and limits

- **Bit-identity with the 2021 runs.** No re-fit is bit-identical to the stored results, for v0 or
  v1; T2 shows v1 = v0 in one environment only.
- **Platforms.** The checks with data ran on macOS arm64. CI runs the unit tests on Linux
  (Python 3.12–3.14) and macOS (3.13) on every push; Windows was not tested.
- **Coverage of T2.** Fitting is compared on 40 cases chosen to cover every route and branch;
  preprocessing on all 1,834 inputs.
- **CSV parsing.** pandas 3 reads the CSVs up to 1 ulp differently from the stored inputs; a fit from
  the CSV differs from one from the stored arrays by about 3e-8
  ([KI-092](known_issues.md#ki-092--current-pandas-parses-the-spectrum-csvs-1-ulp-differently)).
- **Runs that cannot be regenerated.** The edge-cutoff fits for 700–780 nm, the PAPER FILES run and
  `790_nm_on.joblib` have no generating code; v1 reproduces the figures from the stored files (T1),
  not the fits behind them ([KI-060](known_issues.md#ki-060--fig-2-validation-results-paper-files-unrecorded-run-hand-curated)–[KI-063](known_issues.md#ki-063--fig-4k-red-cutoff-inputs-generator-never-called-folder-edited)).
- **Figures without code or data**
  ([KI-071](known_issues.md#ki-071--figures-that-cannot-be-regenerated-from-the-repository)).
  Fig 1b and the dotted curves of Fig 1d are redrawn approximately (`DF_Full_1_20_2021.joblib` is
  missing). SI S2 rows 1–2 (identified as `B3_Post_Clean` and `A12_Post_Clean`), S4, S7 and S8 are
  rebuilt: S7 as a three-case analysis whose panel is the TEM-informed case, S8 from our SCUFF-EM
  spectra (within RMS 0.0081e-14 m² of the published curves). The tests fit two of the three S7
  cases; only the notebook runs the 54-start a priori case (about 10 minutes).
- **Random models.** Table S2's random-forest and gradient-boosting entries are reproduced
  statistically, and Fig 3e–h is matched to the digitized markers rather than bit for bit (T4).
- **Visual match.** The figure notebooks were compared with the published panels by eye, separately
  from the numerical tiers.
- **Paper-era environment.** It is not part of this repository; the scripts in
  `verification/legacy_extraction/` document how it was used.

## Re-running the checks

Commands run from the repository root. Everything except the unit tests needs the dataset
([docs/data.md](data.md)), found through `AUNR_SMA_DATA` or `./data`:

```bash
uv run scripts/download_data.py --output /path/to/aunr-sma-data
export AUNR_SMA_DATA=/path/to/aunr-sma-data
```

The repository separates two kinds of tests. **`tests/`** holds unit tests on small synthetic
inputs; CI runs them on every push. **`verification/`** is the reproduction suite (the golden tests
of T1 and T4, fast T2/T3 regressions, and the T2 and T3 harnesses). It is a one-off proof that
v1.0.0 reproduces v0 and the paper, including the logged bugs, so a later version that deliberately
changes results, for example by fixing a bug in [known_issues.md](known_issues.md), is expected
to make it fail; such a change must be recorded in [CHANGELOG.md](../CHANGELOG.md) and
known_issues.md together with the golden values it changes.

```bash
uv run pytest                     # unit tests (what CI runs on every push)
uv run pytest verification        # reproduction suite; needs the dataset, fails if it is missing
uv run pytest verification -m "not slow"   # the same without the tests that run fits
```

On GitHub the "Verify v1 reproduction" workflow downloads and verifies the dataset files these
checks read, runs `uv run pytest verification` and the T2 harness on all 40 cases (without the
preprocessing sweep), and uploads the T2 report. The files are listed in
`verification/required_data.txt` (785 of 1,745 files, 3.2 GB of 4.3 GB) and fetched with
`uv run scripts/download_data.py --files verification/required_data.txt`; a check that reads a
file not on the list fails there with a missing-file error, and the file must then be added. It runs once for every `feat` or `fix` pull request, when the pull request
is marked ready for review ([CONTRIBUTING.md](../CONTRIBUTING.md)), and can also be started by
hand (Actions → Verify v1 reproduction → Run workflow); the release pull request, titled
`chore: release vX.Y.Z`, does not run it. T3 is run by hand before each release
([releasing.md](releasing.md)) and whenever the fitting code changes.

**T2** needs the `v0.0.0` tag in the local clone (`git fetch --tags`); the full run takes tens of
minutes with 4 processes, and `--cases` runs a subset:

```bash
uv run python verification/run_equivalence.py --out reports/t2 --workers 4 --sweep
uv run python verification/run_equivalence.py --out reports/t2-spot --workers 4 \
    --cases long_rod,chang_3_yellow,app1_a1,red_chang_3_red,fig1_sim
```

**T3** (968 re-fits, about 50 minutes with 8 processes; `--sets` also takes a subset such as
`paper,red,app1`). `<out>/progress.log` gets one line per finished fit:

```bash
uv run python verification/run_t3.py --out reports/t3 --sets all --workers 8
uv run python verification/run_t3.py --out reports/t3-target --stored-target \
    --only-failed reports/t3/t3_report.json
```

Each run writes a Markdown and a JSON report into `--out` and exits non-zero on failure.

**T4 reference data** were extracted once in the paper-era environment by
`verification/legacy_extraction/extract_application2.py` (row order, CV results, Table S2), and
`replay_v0_workflows.py` recorded digests of v0's workflow outputs. Both results are committed with
the suite; running the suite does not need Python 3.7.
