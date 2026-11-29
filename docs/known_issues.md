# Known issues in the v0 manuscript code

This file lists the bugs, quirks, reproducibility hazards and paper/code differences found when we audited the
manuscript code (tag `v0.0.0`) for the v1 refactor. The code accompanies:

> S. P. Gleason *et al.*, "Automated Gold Nanorod Spectral Morphology Analysis Pipeline", *ACS Nano* **2024**, 18,
> 34646–34655. <https://doi.org/10.1021/acsnano.4c09753>

**Policy.** v0 produced the published numbers and figures, including everything described here. v1 gives the same
results, so it deliberately keeps every behavior that shapes a published number instead of fixing it. v1 changes only
what cannot change a result (file paths, plotting side effects, library API changes) and drops code that no paper
figure used. Changing a behavior listed in §1 changes the method: expect numbers that differ from the paper. The one
exception is SI S5, which v1 draws from other samples than the published figure (KI-097, status `changed`). Figures
that cannot be regenerated from the repository are rebuilt as described in KI-071.

## How to read this file

- **IDs** (`KI-001`, …) are stable: new findings get new IDs, and IDs are never reused or renumbered.
- **v0 ref**: `file:line` at tag `v0.0.0`, or notebook + cell (0-based position in the list of cells, not the
  execution count).
- **v1 status**: `preserved` (v1 reproduces the behavior deliberately); `removed-dead-code` (no notebook that made a
  paper figure reaches the code, so v1 drops it; it stays in `v0.0.0`); `not-reproducible` (cannot be regenerated from
  the repository and the dataset); `documented-only` (nothing to port: paper wording, provenance, notebook state);
  `fixed-no-result-change` (a portability or robustness fix that cannot change any number); `changed` (v1 deliberately
  departs from the published result, as the entry describes).
- **Audit refs**: the internal audit findings (A1-… to A7-…) and the findings made while building v1 (WP-CORE-…,
  WP-ANALYSIS-…, WP-WORKFLOWS-…, WP-VERIFY-…) merged into the entry; the appendix maps every ID to its entry.
- **Evidence.** Numbers name their source: an audit ("A5"), the reference re-run (v0, unmodified, in a recreated
  paper-era environment with Python 3.7, NumPy 1.21.5, pandas 1.3.5, SciPy 1.7.3 and scikit-learn 1.0.2), or a
  verification tier (T1–T4, [docs/verification.md](verification.md)). Claims that could not be checked are marked
  **unverified**.

Short names used below:

| Short name | File at tag `v0.0.0` |
|---|---|
| `AAA.py` | `AuNR_Automated_Analysis.py` |
| `IOC.py` | `Input_Object_Creation.py` |
| Main | `AuNR_SMA_Use_and_analysis.ipynb` |
| Fig1 | `Figure 1 and overlap examples.ipynb` |
| Edge | `Edge_cutoff_threshold_selection.ipynb` |
| Flow | `flowchart_overlap_bar_plots.ipynb` |
| App2-code, App2-fig | `Application_2_code.ipynb`, `Application_2_Fig.ipynb` |
| NaBH4-1, NaBH4-2 | `NaBH4_in_diglyme_experiments.ipynb`, `NaBH4_in_diglyme_experiments_2.ipynb` |
| HT-val | `high_throughput_validation_data_processing.ipynb` |
| HT-raw | `raw_data_analysis_unlabeled_HT_run.ipynb` |

Terms:

- **650 nm procedure**: used when the spectrum's baseline lies between the two plasmon peaks. The fit window starts at
  650 nm; the 4-parameter "relative SD" model is fitted first, and the 5-parameter model if the first is uncertain.
- **790 nm procedure**: used when the baseline is reached on the red edge. The fit window starts at 790 nm (or at the
  tested cutoff in the edge-cutoff study), and the 5-parameter model is fitted.
- **Restart**: one of the nine fits from different initial guesses that each procedure runs.
- **PAPER FILES**: the dataset folder `PAPER FILES 790 nm on processed/`, which holds the validation results behind
  Fig 2. **41-sample set**: the validation spectra of Fig 2e–h. Folder names refer to the project dataset on Google
  Drive (see `README.md`).

## Index

<!-- INDEX -->
**§1 Behaviours that shape published results**

| ID | Title | v1 status |
|---|---|---|
| KI-001 | The 795 nm peak gate is applied after fitting, differently per figure | `preserved` / `fixed-no-result-change` |
| KI-002 | Fig 3a–d (Application 1) applies no completeness or 795 nm check | `preserved` |
| KI-003 | Completeness (FWHM on the red edge) is tested only after fitting | `preserved` / `fixed-no-result-change` |
| KI-004 | The baseline switch looks only blue of the peak and rounds with NumPy | `preserved` |
| KI-005 | Screening is stricter than "longitudinal lower than transverse" | `preserved` |
| KI-006 | The first data row of most spectrum CSVs is read as a column header | `preserved` |
| KI-007 | Sample names stop at the first "." in the path; results overwrite each other | `preserved` / `fixed-no-result-change` |
| KI-008 | Initial guesses and bounds | `preserved` |
| KI-009 | Optimiser: implicit SciPy defaults; over 200 evaluations counts as failure | `preserved` |
| KI-010 | Reported statistics come from the last model evaluation, not the optimum | `preserved` |
| KI-011 | The "best" restart is an arg-min over χ² values that are often tied | `preserved` |
| KI-012 | The bound-hit test cannot see rel-SD = 0.025 and skips the correlation | `preserved` |
| KI-013 | The 4- and 5-parameter models normalise the simulated spectrum differently | `preserved` |
| KI-014 | Simulated spectra: full-range normalisation, fit-window baseline | `preserved` |
| KI-015 | Re-baselining overwrites the spectrum; stage 2 reuses it | `preserved` |
| KI-016 | "One stable fit": mean lengths within 1 nm of a moving reference | `preserved` |
| KI-017 | When every restart fails, the stability test runs on the failed restarts | `preserved` |
| KI-018 | Size statistics: trapezoid normalisation, plain sums, AR binning by equality | `preserved` |
| KI-019 | Last-digit dependence on summation order and library versions | `preserved` |
| KI-020 | Result objects store some fields under the wrong names | `preserved` |
| KI-021 | Fit results are positional lists with sentinel strings | `preserved` |
| KI-022 | Two overlap metrics; the stored tables hold the one the paper did not use | `preserved` |
| KI-023 | Details of the paper's overlap metric | `preserved` / `fixed-no-result-change` |
| KI-024 | TEM truths are rounded to 0.1 nm by NumPy via a text round trip | `preserved` |
| KI-025 | TEM particle selection has no size filter | `preserved` / `fixed-no-result-change` |
| KI-026 | TEM files are matched to spectra by substring | `preserved` |
| KI-027 | Fig 2i shows 42 overlaps; the validation set has 41 | `preserved` |
| KI-028 | One spectrum appears twice in the 41-sample validation set | `preserved` |
| KI-029 | Fig 2e–h: R² and MAE from rounded predictions; HT vs literature by name | `preserved` |
| KI-030 | Fig 2b–d: the curves are normal densities from the predicted moments | `preserved` |
| KI-031 | Fig 3a–d: contours use one arbitrary replicate per condition | `preserved` |
| KI-032 | Fig 3a–d: well A4 is removed by hand | `preserved` |
| KI-033 | Fig 3j: standard deviations of 10 nm or more lose their decimals | `preserved` |
| KI-034 | Fig 3i–l: rounded text values and a name-based exclusion | `preserved` |
| KI-035 | Fig 4g/h: trajectories include finite-difference probes; indices shift | `preserved` |
| KI-036 | Fig 4j: bars use only the variable-cutoff (790 nm procedure) spectra | `preserved` |
| KI-037 | Fig 4k: the two bars differ in procedure, not only in cutoff | `preserved` |
| KI-038 | Fig 1c/1d: hard-coded markers; the drawn fit uses another baseline | `preserved` |
| KI-039 | Table S2: unseeded shuffle and unseeded tree ensembles | `preserved` / `not-reproducible` |
| KI-040 | Fig 3e–h: the seed set in the notebook does not seed the shuffle | `not-reproducible` |
| KI-041 | Gradient Boosting's alpha grid is a no-op; best-of-grid scores are noisy | `preserved` |
| KI-042 | Preprocessing of the high-throughput plate spectra (Application 1 inputs) | `preserved` |

**§2 Paper text vs code**

| ID | Title | v1 status |
|---|---|---|
| KI-043 | "795 nm" in the paper is the peak threshold; the fit window starts at 790 nm | `documented-only` |
| KI-044 | Initial-guess SDs: 10–20 % in the SI, 5/10/20 % in the code | `documented-only` |
| KI-045 | The failure rule uses bounds and criteria the paper does not mention | `documented-only` |
| KI-046 | "Zero stable fits → 5-parameter model" is not always applied | `documented-only` |
| KI-047 | Baseline classification and simulated baseline are described differently | `documented-only` |
| KI-048 | The screening filters are described differently | `documented-only` |
| KI-049 | Smoothing windows differ from the SI; the Application 1 fits used window 13 | `documented-only` |
| KI-050 | "Six of 48 HT spectra could not be processed" vs the code | `documented-only` |
| KI-051 | Application 2 sample counts: 31 + 42 in the SI, 30 + 43 in the code | `documented-only` |
| KI-052 | "Test R² ≈ 0.7" (Fig 3e–h) is not computed in any saved cell | `documented-only` |
| KI-053 | Algorithms named in the text vs Tables S1 and S2 | `documented-only` |
| KI-054 | The Fig 3e–h model is not the Table S1/S2 setup | `documented-only` |
| KI-055 | Table S2 scores are best-of-grid cross-validation scores without nested CV | `documented-only` |
| KI-056 | Fig 1c markers and Fig 1d legend give different sizes for the same rods | `documented-only` |
| KI-057 | Figure captions vs what the panels compute | `documented-only` |
| KI-058 | Figure files carry draft numbering | `documented-only` |
| KI-059 | Wrong or inconsistent labels in published panels | `documented-only` |

**§3 Provenance gaps**

| ID | Title | v1 status |
|---|---|---|
| KI-060 | Fig 2 validation results (PAPER FILES): unrecorded run, hand-curated | `documented-only` |
| KI-061 | `790_nm_on.joblib` has no generating code | `documented-only` |
| KI-062 | Fig 4j inputs: missing fits, folders and sessions | `documented-only` |
| KI-063 | Fig 4k red-cutoff inputs: generator never called, folder edited | `documented-only` |
| KI-064 | Fig 3a–d inputs: an unrecorded fitting run and a pickled table | `documented-only` |
| KI-065 | Fig 3i–l inputs: the result folder was sorted by hand | `documented-only` |
| KI-066 | Truth tables and exclusion lists were curated by hand | `documented-only` |
| KI-067 | Missing files | `documented-only` |
| KI-068 | Notebook outputs come from several sessions and unsaved cells | `documented-only` |
| KI-069 | SI S1e–g and S2 were drawn by an older version of the library | `documented-only` |
| KI-070 | Panels edited after export | `documented-only` |
| KI-071 | Figures that cannot be regenerated from the repository | `not-reproducible` |
| KI-072 | Software environment of the published runs | `documented-only` |
| KI-073 | Result files are named without a run identifier and overwrite each other | `preserved` / `fixed-no-result-change` |

**§4 Robustness and portability**

| ID | Title | v1 status |
|---|---|---|
| KI-074 | Hard-coded Windows paths | `fixed-no-result-change` |
| KI-075 | Files written into the working directory | `fixed-no-result-change` |
| KI-076 | Plotting side effects in library code | `fixed-no-result-change` |
| KI-077 | Files picked by position in unsorted file listings | `fixed-no-result-change` |
| KI-078 | Constructor inputs that crash or misbehave | `fixed-no-result-change` |
| KI-079 | `== None` comparisons on values that may be arrays | `fixed-no-result-change` |
| KI-080 | `sim()` overlays are misaligned for spectra that do not start at 401 nm | `preserved` / `removed-dead-code` |
| KI-081 | Silent exception handling | `preserved` / `documented-only` |
| KI-082 | Fragile text handling of truths in `tabulate_results` | `fixed-no-result-change` |
| KI-083 | Aggregation code assumes unique names and relies on string tags | `documented-only` |
| KI-084 | Rows and columns aligned by position | `documented-only` |
| KI-085 | API changes in current Python, NumPy, pandas, SciPy and matplotlib | `fixed-no-result-change` |
| KI-086 | Stored result files reference v0 module paths and old library internals | `fixed-no-result-change` |
| KI-087 | Performance | `fixed-no-result-change` |

**§5 Dead code removed in v1**

| ID | Title | v1 status |
|---|---|---|
| KI-088 | Unused fit variants and `full_fit` branches | `removed-dead-code` |
| KI-089 | Unused helpers and options in `Absorption_decon` | `removed-dead-code` |
| KI-090 | Unused parts of `Deconvolution_Output`, `TEM_sizes` and `Input_Object` | `removed-dead-code` |
| KI-091 | Dead notebook cells and helpers | `removed-dead-code` |

**§6 Found while building v1**

| ID | Title | v1 status |
|---|---|---|
| KI-092 | Current pandas parses the spectrum CSVs 1 ulp differently | `not-reproducible` |
| KI-093 | Some digitised spectra are not on a 1 nm grid and are interpolated | `preserved` |
| KI-094 | `run_fit_on_all` without an output folder fails after fitting | `fixed-no-result-change` |
| KI-095 | The edge-cutoff archive uses Deflate64, which Python cannot read | `fixed-no-result-change` |
| KI-096 | Narrow diameter spreads give several chi-square minima one grid step apart | `preserved` |
| KI-097 | SI S5 compares two different recorded synthesis conditions (likely a robot glitch) | `changed` |
| KI-098 | The sphere profiles hold empty and negative cells; their "diameter" is the long axis | `documented-only` |
| KI-099 | Application 2's TEM labels use only the rods inside the simulated size range | `preserved` |
<!-- /INDEX -->

---

## 1. Behaviours that shape published results (preserved in v1)

### KI-001 — The 795 nm peak gate is applied after fitting, differently per figure

- **v0 ref:** Main cell 4 (`run_fit_on_all`: skip if `longitudinal_peak_wavelength < red_edge_cuttoff`, i.e. < 790);
  post-hoc gates as in the table.
- **What happens:** By design, a spectrum is analyzed only if its longitudinal peak lies above 795 nm and is fitted
  from 790 nm on, leaving at least 5 nm between cutoff and peak. However, `run_fit_on_all` skips only peaks below 790
  nm, and each analysis notebook applies the 795 nm gate afterwards, written differently:

  | Figure | Post-hoc peak gate |
  |---|---|
  | Fig 2e–h and the 41-sample overlap statistics; Fig 4b, d, e examples (Main cell 55) | `>= 795` |
  | Fig 3i–l (Main cell 39); Fig 4j (Edge cell 16); Fig 4l "Multiple Fits" (Flow cell 6) | `> 795` |
  | Fig 4k "Red Cutoff" bar (Flow cell 18) | `> 790` |
  | Fig 3a–d (Main cells 79–106) | none (KI-002) |
  | Published Fig 2i, Fig 4k "Blue Cutoff", Fig 4l "One Fit", SI S3 | unknown: code not in the repo (KI-061) |

  The two stages locate the peak differently but agree whenever it is the global maximum, which screening requires
  (KI-005).
- **Effect on published results:** None found. Of the six Fig 2 spectra with peaks of 790–795 nm, four are the paper's
  "four … too high in energy" and the other two drop out for other reasons, so `>=` and `>` give the same 41 samples
  (A1). The `> 790` gate of Fig 4k admits only failed fits with no overlap (A6).
- **v1 status:** `preserved` / `fixed-no-result-change`. The figures keep v0's post-hoc gates, with the threshold
  (`config.PEAK_THRESHOLD_NM`) and its inclusivity set per figure. For new spectra, `analyze_spectrum` and `run_batch`
  apply the gate before fitting by default (`paper_filters=True`): a spectrum whose peak, located as in the analysis
  notebooks, is not above 795 nm is rejected with the peak wavelength as the reason, and nothing is saved. The peak is
  computed from the same input arrays the fit stores, so the decision equals the post-hoc `> 795` gate; for the 89
  spectra of `All Spectra Corrected 11_23/` fitted in the `040424_validation` run, it equals the stored fit's peak in
  all 89 (v1 check). `paper_filters=False` reproduces v0 (and v1.0.0) exactly; the verification suite and the
  v0-vs-v1 harness use it.
- **Audit refs:** A1-01, A3-01, A3-02, A3-03, A4-31, A5-04, A6-08, A6-09

### KI-002 — Fig 3a–d (Application 1) applies no completeness or 795 nm check

- **v0 ref:** Main cells 79–84 (`visualize_predictions`), 90, 102–106.
- **What happens:** The Fig 3a–d path takes every non-failed fit in `Nimbus_033021_fits/` and applies neither the
  completeness test (KI-003) nor a 795 nm gate.
- **Effect on published results:** None: all 44 Application 1 fits pass both post-hoc tests of Main cell 55 (lowest
  peak 800 nm).
- **v1 status:** `preserved` (no post-hoc gate in the Application 1 workflow).
- **Audit refs:** A3-05, A5-03, A7-42

### KI-003 — Completeness (FWHM on the red edge) is tested only after fitting

- **v0 ref:** Main cells 39 and 55, Edge cells 8 and 16, Flow cells 3, 6 and 18 (`smoothed_spectrum[-1] < 0.5`);
  `AAA.py:5740`.
- **What happens:** Spectra that end before half maximum are fitted and saved, then dropped by the analysis notebooks.
  The test uses the smoothed spectrum truncated to the fit window and re-normalized to it (not re-normalized in the
  red-cutoff runs), so "half maximum" is relative to the window.
- **Effect on published results:** Defines the incomplete spectra (12 literature spectra in the Fig 2 set, matching
  the paper).
- **v1 status:** `preserved` / `fixed-no-result-change`. The figures apply the test post hoc, with the same array and
  threshold. For new spectra, `analyze_spectrum` and `run_batch` apply it by default (`paper_filters=True`) right after
  the fit and before saving. A spectrum that fails is rejected with the measured value as the reason, and nothing is
  saved; in the 650 nm procedure the test follows the first stage, since the second stage refits the same window. `paper_filters=False` reproduces v0 (and v1.0.0) exactly.
- **Audit refs:** A3-04

### KI-004 — The baseline switch looks only blue of the peak and rounds with NumPy

- **v0 ref:** `AAA.py:424–471` (`find_longitudinal_threshold`); Main cell 4 (`blue_threshold <= 0.02` → 650 nm
  procedure).
- **What happens:** The SI compares a minimum on the red edge with one between the peaks, but the code never looks at
  the red side: the 650 nm procedure is chosen when the minimum blue of the peak, offset by 0.01 and rounded to two
  decimals, is at most 0.02 (about 1.5 % of the peak height). `round` acts on `np.float64`, which rounds 0.015 and
  0.025 to 0.02 where Python floats give 0.01 and 0.03.
- **Effect on published results:** Decides the procedure for every spectrum. A1's re-implementation matched the stored
  route for all 216 validation spectra; none falls where NumPy and Python rounding differ.
- **v1 status:** `preserved` (NumPy float64 operands kept).
- **Audit refs:** A1-13, A3-06

### KI-005 — Screening is stricter than "longitudinal lower than transverse"

- **v0 ref:** `AAA.py:538–637` (`guess_AR`), `279–283` (`bad_spectrum`), `191–235, 701–755`.
- **What happens:** A spectrum is rejected unless the longitudinal peak found by `guess_AR` has intensity exactly 1.0
  in the smoothed spectrum normalized over the *full recorded range* (UV below 401 nm included), so it must be the
  global maximum, not merely higher than the transverse peak. The peak may be the last point of an incomplete
  spectrum. Its AR guess, (λ_peak − 420)/95, seeds the diameter guesses (KI-008).
- **Effect on published results:** Defines which spectra are screened out and the initial guesses; incomplete spectra
  that pass are removed later (KI-003).
- **v1 status:** `preserved`.
- **Audit refs:** A1-07, A1-12

### KI-006 — The first data row of most spectrum CSVs is read as a column header

- **v0 ref:** `AAA.py:189` (`pd.read_csv(self.filepath)`).
- **What happens:** `read_csv` infers a header row, so the first data point of 251 of the 255 CSVs in
  `All Spectra Corrected 11_23/` is silently dropped (only 4 files have a real header).
- **Effect on published results:** The stored inputs and fits reflect the dropped row. Routes do not depend on it (A1:
  0 of 216 change); the effect on fitted values is expected to be negligible, because the blue end is cut off anyway
  (**unverified**).
- **v1 status:** `preserved`.
- **Audit refs:** A1-02

### KI-007 — Sample names stop at the first "." in the path; results overwrite each other

- **v0 ref:** `AAA.py:194–201`; output names in Main cell 4.
- **What happens:** The sample name, used to join truths and TEM files and to name the saved result, ends at the first
  "." anywhere in the file path, so a "." in a folder name silently gives a wrong name (e.g. "Li et al" for every
  spectrum in `Li et al. Seedless synthesis …`), and results with the same name overwrite each other.
- **Effect on published results:** Fig 3i–l. The 501 spectra of Main cell 12 map to only 304 distinct names, and only
  the last-written result per name survives; the other spectra of those groups are missing from the figure. Fig 2 is
  not affected.
- **v1 status:** `preserved` (the stored results and Fig 3i–l depend on v0's names). v1 applies the rule below an
  input root (`root`), so a "." in a parent folder no longer breaks names, and `run_batch` warns about inputs that
  share a name; a name never wraps around the start of the path (`fixed-no-result-change`).
- **Audit refs:** A1-03, WP-CORE-02, WP-CORE-03

### KI-008 — Initial guesses and bounds

- **v0 ref:** `AAA.py:4999–5008`, `5078–5087` (guesses), `5150`, `5167–5168` (bounds), `5175`, `5207–5216`.
- **What happens:** Nine restarts per fit.
  - 5-parameter model, `[L, σL, D, σD, ρ]`: L ∈ {50, 100, 150} nm, σL = {5, 10, 20} % of L, D =
    `round(L / AR_guess, 2)` (NumPy rounding), σD = D × {0.1, 0.1, 0.2} (unrounded), ρ = 0.4. Bounds
    `([12, 1, 6, 0.5, 0.2], [180, 50, 50, 20, 0.8])`.
  - 4-parameter model, `[L, D, rel, ρ]` with σL = rel·L and σD = rel·D: rel ∈ {0.05, 0.1, 0.2}. Bounds
    `([12, 6, 0.025, 0.2], [180, 45, 0.4, 0.8])`.
  - A guess outside the bounds is recorded as `[x0, 'X0 outside of bounds']` with χ² 10000 and is not fitted. The
    default `bounds` in the method signatures and `low_ar`/`high_ar` are not used.
- **Effect on published results:** Defines the starting points. The SI states 10–20 % (KI-044).
- **v1 status:** `preserved`.
- **Audit refs:** A1-35, A2-09, A2-10, A3-16

### KI-009 — Optimiser: implicit SciPy defaults; over 200 evaluations counts as failure

- **v0 ref:** `AAA.py:1515–1533`, `1918–1935` (`curve_fit`, `except RuntimeError`), `5669–5670`.
- **What happens:** `curve_fit(model, wavelengths, spectrum, sigma=0.01, maxfev=200, bounds=…, p0=x0)` runs TRF with a
  finite-difference Jacobian and default tolerances. A restart not converged after 200 model evaluations becomes the
  string `'runtime error'` and is rejected like a bound hit; other errors stop the batch.
- **Effect on published results:** Defines which restarts survive, and the evaluation count depends on SciPy's TRF
  implementation (A2: final parameters up to 8e-5 relative apart between SciPy 1.10.1 and 1.18.1). The reference
  re-run saw no accept/reject flip in 230 re-fits.
- **v1 status:** `preserved` (same arguments, passed explicitly; same sentinel string).
- **Audit refs:** A2-03, A2-06, A3-14, A3-15, A3-40

### KI-010 — Reported statistics come from the last model evaluation, not the optimum

- **v0 ref:** `AAA.py:1477, 1501, 1524` (5-parameter), `1886, 1910, 1927` (4-parameter).
- **What happens:** The model function stores the population and χ² on every call, so the stored population, the χ²
  used to pick the best restart and the size statistics come from the *last* evaluation, usually a finite-difference
  probe (correlation perturbed by about 1.5e-8 relative).
- **Effect on published results:** About 1e-8 relative on every reported statistic (reference re-run).
- **v1 status:** `preserved` (v1 records the last-evaluated population and χ²).
- **Audit refs:** A1-31, A2-02, A3-13

### KI-011 — The "best" restart is an arg-min over χ² values that are often tied

- **v0 ref:** `AAA.py:5689–5692`.
- **What happens:** Most restarts converge to the same minimum with χ² equal to about 1e-7 relative, and the arg-min
  takes the first smallest value, so tiny numerical differences select another restart.
- **Effect on published results:** About 1e-4 relative (0.04 nm in Main cell 24). In the reference re-run the selected
  restart changed in about half of the spectra, with the winning values agreeing to about 1e-6.
- **v1 status:** `preserved` (same rule). Comparisons with stored results accept a tied restart.
- **Audit refs:** A3-12

### KI-012 — The bound-hit test cannot see rel-SD = 0.025 and skips the correlation

- **v0 ref:** `AAA.py:5655–5662` (test), `5150` (4-parameter bounds).
- **What happens:** A restart is rejected if `round(p, 2)` equals a bound for any parameter except the correlation, or
  if χ²red > 200. Rounding to two decimals never equals the relative-SD lower bound 0.025, so restarts pinned there
  are accepted, as are restarts with the correlation at 0.2 or 0.8.
- **Effect on published results:** None on Fig 2, 3a–d, 3i–l, 4j or 4k–l: one accepted best fit sits at rel = 0.025
  (Gallagher_2020_Figure_S11a_Green), and that spectrum is dropped from Fig 2 as incomplete. A correlation at a bound
  is common (52 of the 64 fits in Fig 3i–l).
- **v1 status:** `preserved`.
- **Audit refs:** A2-08, A3-10, A3-11

### KI-013 — The 4- and 5-parameter models normalise the simulated spectrum differently

- **v0 ref:** `AAA.py:1480–1481` (5-parameter) vs `1889–1890` (4-parameter).
- **What happens:** The 4-parameter model rescales the simulated spectrum to a maximum of 1 *inside the fit window*;
  the 5-parameter model keeps the normalization over the full 401–1699 nm simulation (KI-014), so its window maximum
  is below 1 whenever the simulated global maximum lies outside the window. The SI does not describe this.
- **Effect on published results:** Behind every 5-parameter result (650 nm stage 2 and all 790 nm fits); harmonizing
  the models would change results by an unknown amount.
- **v1 status:** `preserved`.
- **Audit refs:** A2-01, A3-38

### KI-014 — Simulated spectra: full-range normalisation, fit-window baseline

- **v0 ref:** `AAA.py:1109–1116` (`create_spectrum_bivariate_longitudinal`).
- **What happens:** The simulated spectrum is normalized over 401–1699 nm. With `simulation_baseline=True` (650 nm
  procedure), the minimum over the *fit window* is subtracted, where the SI subtracts "the minimum of the region
  between the transverse and longitudinal" peaks; the two differ when the simulated red tail falls below the
  inter-peak minimum.
- **Effect on published results:** It is the v0 model; every fit depends on it.
- **v1 status:** `preserved`.
- **Audit refs:** A1-20, A2-29, A3-39

### KI-015 — Re-baselining overwrites the spectrum; stage 2 reuses it

- **v0 ref:** `AAA.py:1445–1447`, `1848–1850`; Main cell 4.
- **What happens:** With `rebaseline_spectrum=True`, each fit min-max normalizes the smoothed spectrum in place, so
  stage 2 of the 650 nm procedure receives the re-baselined spectrum. The operation is idempotent; only when no
  initial guess lies inside the bounds is the stored spectrum left as it was.
- **Effect on published results:** None, unless no guess is inside the bounds.
- **v1 status:** `preserved` (stage 2 receives the identical array).
- **Audit refs:** A2-05, A3-31

### KI-016 — "One stable fit": mean lengths within 1 nm of a moving reference

- **v0 ref:** Main cell 4 (both stability loops).
- **What happens:** The stability test compares only the mean lengths of the accepted restarts, in order, against a
  moving reference with a 1 nm tolerance. Other parameters and χ² are ignored, so any restart with χ²red ≤ 200 counts.
- **Effect on published results:** Decides which spectra get a 4-parameter result, a 5-parameter result or none (the
  paper's 17 "too uncertain"). The Fig 4g "multiple stable fits" example owes its second fit to a restart with χ²red
  16.07 (best: 0.81) and mean length 159.9 nm (best: 89.1 nm).
- **v1 status:** `preserved`.
- **Audit refs:** A3-07, A3-11, A5-24

### KI-017 — When every restart fails, the stability test runs on the failed restarts

- **v0 ref:** `AAA.py:5689–5706` (return shapes); Main cell 4 (`fit_results[...][0][1]`).
- **What happens:** When every restart is rejected, the notebook still reads element [1] of the result as the accepted
  restarts, so it tests the *rejected* ones. If those agree within 1 nm, the failed 4-parameter result is saved as
  final and the 5-parameter re-fit that the SI prescribes never runs; if the first is `'runtime error'`, the batch
  stops with `TypeError`.
- **Effect on published results:** Decides which spectra count as "uncertain" or as failures at the bounds (paper: 17
  and 3); e.g. Tong_2017_Figure_S4_Green is missing from Fig 3i–l instead of being re-fitted.
- **v1 status:** `preserved` (including the result layouts). Where v0 stopped with `TypeError`, v1 raises
  `aunr_sma.pipeline.StabilityCheckError`, a `TypeError` subclass; this did not occur in the paper data.
- **Audit refs:** A3-08, A5-02, WP-CORE-05

### KI-018 — Size statistics: trapezoid normalisation, plain sums, AR binning by equality

- **v0 ref:** `AAA.py:5792–5848` (`calc_size_distributions_from_population`), `AAA.py:27–46` (`compute_ar_dist`).
- **What happens:** The marginals are normalized with `np.trapz`, but the means and SDs are plain sums Σ p·x, so the
  weights sum to 1 only when the edge bins are empty. The AR distribution sums the cells whose `round(L/D, 2)` exactly
  equals each value of `np.arange(1.5, 10.01, 0.01)`; 17 of the 851 bins never match, so the curve is spiky while its
  moments are accurate (within 0.006, A1).
- **Effect on published results:** These are the reported numbers; thin rods near D = 5 nm put mass into the edge bin.
- **v1 status:** `preserved`.
- **Audit refs:** A1-22, A3-20, A3-22

### KI-019 — Last-digit dependence on summation order and library versions

- **v0 ref:** `AAA.py:58–63` (`calculate_spectrum`), `712` (`savgol_filter`), `828–881` (`multivariate_normal`),
  `6543–6553` (overlap sums).
- **What happens:** The model spectrum is accumulated in a fixed sequential loop (vectorized equivalents differ by
  about 1e-14 relative, A1), and the finite-difference Jacobian turns such differences, and last-digit differences
  between SciPy, BLAS and platform versions, into different optimization paths. The SciPy version of the published
  runs was not recorded (KI-072).
- **Effect on published results:** Re-fits cannot be bit-identical across environments. Re-fitting all 968 stored
  fits on the current stack (T3 in [docs/verification.md](verification.md)) reproduces 960 within 1e-2; the other
  eight are knife-edge fits, moved by the platform, not the port. Two reach published figures: Application 1 well
  F5 (Fig 3a–b; KI-096) and four points of the Fig 4j cutoff study (up to 0.014 in mean overlap; the 790 nm point
  is unchanged). The published figures use the stored results.
- **v1 status:** `preserved` (loops and operation order kept; v1 is checked bit-for-bit against v0 run in the same
  environment).
- **Audit refs:** A1-32, A1-33, A4-38, WP-CORE-08

### KI-020 — Result objects store some fields under the wrong names

- **v0 ref:** `AAA.py:5740–5749` (call) vs `AAA.py:5929–5934` (signature).
- **What happens:** `fit_frontend` passes its arguments to `Deconvolution_Output` by position, shifted by one:
  `extracted_longitudinal` holds the fit-window wavelengths, and `longitudinal_wavelengths` and
  `longitudinal_threshold` hold None. Every stored result file carries these names.
- **Effect on published results:** None; readers of the stored files need the mapping.
- **v1 status:** `preserved` (the stored layout and v0 attribute names are kept).
- **Audit refs:** A3-18, A4-16, A6-28

### KI-021 — Fit results are positional lists with sentinel strings

- **v0 ref:** `AAA.py:5520–5522`, `5682–5706` (`full_fit` returns); Main cell 81.
- **What happens:** A result is `{fit_type: [R]}` with R = `[best, fits, bad_fits, bounds]` on success and a 3- or
  4-element list starting with `'Failed Fit, all fits hit bounds'` otherwise, so element [1] changes meaning (KI-017);
  failures are marked by sentinel strings. The 790 nm procedure saves failed fits as ordinary result files (33 of the
  97 unlabeled-literature objects that pass Main cell 39's filters).
- **Effect on published results:** None by itself; consumers must read the shapes exactly. Fig 3i–l counts 97 − 33 =
  64 spectra.
- **v1 status:** `preserved` (the stored layout is frozen; v1 adds a typed view).
- **Audit refs:** A2-06, A3-09

### KI-022 — Two overlap metrics; the stored tables hold the one the paper did not use

- **v0 ref:** `AAA.py:6689–6767` (`tabulate_results`), `6175` (`calculate_overlap`), `6500` (`calc_overlap_from_lit`).
- **What happens:** `tabulate_results` uses by default `calculate_overlap`, whose truth is the raw 2-D TEM histogram;
  every published overlap (Fig 2i, Fig 4j–l, SI S1e–g, S2, S3) uses `calc_overlap_from_lit`, whose truth is a normal
  distribution built from the true means and SDs (KI-023). The `output_table` saved in each result file was made with
  the default.
- **Effect on published results:** None on the figures, but the stored tables disagree with the paper (A11_Post_Clean:
  0.253 stored, 0.297 in Fig 2i; A4).
- **v1 status:** `preserved`. The figures use `aunr_sma.analysis.overlap.overlap_with_projected_normal`, and
  `overlap_with_tem_histogram` reproduces the stored TEM-histogram overlaps exactly (T1).
- **Audit refs:** A4-01

### KI-023 — Details of the paper's overlap metric

- **v0 ref:** `AAA.py:6500–6613` (`calc_overlap_from_lit`); `IOC.py:499–563` (`visualize_overlaps`).
- **What happens:** The overlap is Σ min(prediction, truth) over the integer grid L = 10–500 nm, D = 5–50 nm, where
  the truth is a normal distribution with the true means and SDs and **zero correlation**, and both are normalized to
  sum 1. A cell where the two values are exactly equal adds 0, and mismatched matrix shapes return 0 without an error.
- **Effect on published results:** This defines the published metric. Because the correlation is dropped, even a
  perfect prediction of a correlated population cannot score 1 (the TEM populations are correlated, SI S2), and two
  identical populations score 0; the paper does not say so. Ties and shape mismatches do not occur in the paper data.
- **v1 status:** `preserved` (grid, zero correlation, sequential sums and the tie rule). A shape mismatch raises
  `ValueError` instead of returning 0 (`fixed-no-result-change`).
- **Audit refs:** A4-02, A4-03, A4-04, A4-05, A4-30, A4-37, A6-20, WP-ANALYSIS-02, WP-ANALYSIS-05

### KI-024 — TEM truths are rounded to 0.1 nm by NumPy via a text round trip

- **v0 ref:** `AAA.py:6695–6717` (header text); parsing in Main cells 39 and 55, Edge cells 7, 8 and 16, Flow cells 3,
  6 and 18.
- **What happens:** For samples with a TEM file, `tabulate_results` writes the TEM statistics as text rounded to 0.1
  nm with NumPy (0.35 → 0.4, where Python's `round` gives 0.3), and the analysis notebooks parse this text back into
  the truths. Literature samples without a TEM file keep the unrounded values of `Size DF Corrections 11_23.csv`.
- **Effect on published results:** The truths in Fig 2e–h and the projected normals behind Fig 2i, 4j–l and S2.
- **v1 status:** `preserved`: v1 computes the same numbers directly (`aunr_sma.io.tem.round_like_table_header`), equal
  to v0's text round trip on all 612 TEM statistics; all 92 stored results with TEM data give identical truths (T1).
- **Audit refs:** A4-11, A4-12, A5-18, A6-21, WP-ANALYSIS-06

### KI-025 — TEM particle selection has no size filter

- **v0 ref:** `AAA.py:6100–6173` (`process_tems`).
- **What happens:** From a TEM `.mat` file, class-2 particles are kept (class 1 if the class-2 mean AR is below 1.5),
  or every particle, spheres included, for files with `majlen`/`minlen`. No size limits are applied, so particles off
  the 1 nm grid count in the true mean and SD but fall outside the 2-D histogram shown in SI S2.
- **Effect on published results:** Defines the HT truths in Fig 2e–i. These describe the whole sample, including
  aggregates and particles outside the simulated size range; Application 2 restricts the same TEM data to that range
  (KI-099).
- **v1 status:** `preserved` (class selection, no size filter). A file with both layouts raises `ValueError`
  (`fixed-no-result-change`; none exists).
- **Audit refs:** A4-10, WP-ANALYSIS-01

### KI-026 — TEM files are matched to spectra by substring

- **v0 ref:** Main cell 4 (`if output_object.name in tem`); Edge cells 3 and 7.
- **What happens:** Every TEM path that contains the sample name is attached in turn, so the last match wins:
  B3_Post_Clean, in the 41-sample set, gets `B3_Post_Clean_Sonic_0720.mat` (no exact file exists), and 27 of the 96
  unlabeled HT wells match unrelated files (A5).
- **Effect on published results:** B3_Post_Clean's truth comes from the `Sonic_0720` TEM set; whether that was
  intended is not recorded. The wrong TEM data on Application 1 objects reach no figure.
- **v1 status:** `preserved` (same substring rule, in sorted order).
- **Audit refs:** A4-34, A5-15

### KI-027 — Fig 2i shows 42 overlaps; the validation set has 41

- **v0 ref:** Main cell 64 (41 overlaps); Flow cells 7, 9 and 10 (`790_nm_on.joblib`, 42 overlaps).
- **What happens:** The paper presents Fig 2i as the overlaps of the 41 validation samples (Main cell 64), but the
  published bars (5, 3, 5, 2, 4, 5, 4, 3, 3, 3, 1, 1, 2, 0, 1 = 42) match the histogram of `790_nm_on.joblib` in Flow
  cells 9–10 (A6). The extra entry is `C2_nimbus_062521_rnd_1`, whose truth comes from only 11 TEM particles.
- **Effect on published results:** Fig 2i includes one sample outside the validation set; the mean line (0.30387 vs
  0.30228) looks the same. The statistics quoted in the text come from the 41.
- **v1 status:** `preserved` (both are reproducible: the published panel from `790_nm_on.joblib`, n = 42, and the
  41-sample histogram; T1).
- **Audit refs:** A6-05, WP-ANALYSIS-04

### KI-028 — One spectrum appears twice in the 41-sample validation set

- **v0 ref:** PAPER FILES; Main cells 55 and 58.
- **What happens:**
  `Katherinne_Requejo_2017_FigureS6A_Red_same_spectrum_as_Katherinne_Requejo_2017_Figure_1A_Orange_3` and
  `Katherinne_Requejo_2017_Figure_1A_Orange_3` are two extractions of the same published spectrum, with identical
  truths, fitted separately (predicted mean lengths 44.3 and 45.2 nm).
- **Effect on published results:** n = 41 counts this spectrum twice, in Fig 2e–i, R², MAE and the mean overlap (small
  effect).
- **v1 status:** `preserved`.
- **Audit refs:** A5-05

### KI-029 — Fig 2e–h: R² and MAE from rounded predictions; HT vs literature by name

- **v0 ref:** `IOC.py:209, 251` (rounding), `221, 263` (split), `314–497` (`r_squared`).
- **What happens:** R² and MAE are computed from predictions rounded to 0.1 (μL: R² 0.5509, MAE 9.03 nm; σL: −1.0113,
  5.50 nm; μAR: 0.2700, 0.636; σAR: −0.0593, 0.181), while the plotted points are unrounded. A sample is colored "high
  throughput" if its name contains `Clean` or `nimbus`, so Long Rod counts as literature.
- **Effect on published results:** The quoted statistics come from rounded predictions; colors follow the name rule.
- **v1 status:** `preserved`.
- **Audit refs:** A4-25, A4-26, A4-29

### KI-030 — Fig 2b–d: the curves are normal densities from the predicted moments

- **v0 ref:** `AAA.py:6374–6410` (`plot_distributions`, `plot_all_distributions`).
- **What happens:** Over each TEM histogram the code draws a normal curve with the predicted mean and SD, not the
  model's marginal distribution (for AR not exactly normal). The AR axis label reads "Aspect Ratio (nm)" (SI S1d).
- **Effect on published results:** The shape of the curves in Fig 2b–d and SI S1b–d.
- **v1 status:** `preserved`.
- **Audit refs:** A4-20

### KI-031 — Fig 3a–d: contours use one arbitrary replicate per condition

- **v0 ref:** Main cell 104 (`plt.tricontourf`).
- **What happens:** The 42 plotted wells occupy only 26 distinct (HQ/NaBH4, AgNO3) positions, some holding replicates
  with very different values (e.g. mean lengths 82.7, 46.3 and 41.2 nm at one position). The Delaunay triangulation
  keeps one point per position, chosen by row order and qhull version, so each contour shows one replicate rather than
  their mean.
- **Effect on published results:** The contour shapes in Fig 3a–d.
- **v1 status:** `preserved` (same row order; the triangulation is checked against the reference images).
- **Audit refs:** A5-07

### KI-032 — Fig 3a–d: well A4 is removed by hand

- **v0 ref:** Main cell 102 (`spectra_and_amounts.drop(6)`).
- **What happens:** Well A4 (HQ/NaBH4 = 5.0) is dropped by hand as "so far from all the others". Of the 44 Application
  1 fits, F2 failed and A4 is dropped, leaving 42 plotted wells.
- **Effect on published results:** The published Fig 3a–d is the 42-well version. The paper attributes all six missing
  samples to uncertainty or peak position (KI-050). Application 2 keeps A4 (KI-051).
- **v1 status:** `preserved` (the exclusion is data, not code).
- **Audit refs:** A5-06

### KI-033 — Fig 3j: standard deviations of 10 nm or more lose their decimals

- **v0 ref:** Main cell 42 (`float(i.split('(')[1][0:3])`).
- **What happens:** Predicted SDs are parsed from text like `46.0(7.0)` by keeping three characters after "(", so SDs
  of 10 nm or more lose their decimals (`30.3)` becomes 30.0); this affects 10 of the 64 σL values.
- **Effect on published results:** Fig 3j: the values 30.3 and 30.5 nm fall into the last bin [27.5, 30] instead of
  outside the plotted range. A5 matched the published panel only with the truncation.
- **v1 status:** `preserved`.
- **Audit refs:** A5-01

### KI-034 — Fig 3i–l: rounded text values and a name-based exclusion

- **v0 ref:** Main cells 39 and 42.
- **What happens:** The plotted values are parsed from the text table saved at fit time (rounded to 0.1). Spectra
  whose path contains `Zhang_2021` are excluded by name (2 spectra; not documented).
- **Effect on published results:** Values near bin edges can change bin (marginal); the count of 64 depends on the
  name exclusion.
- **v1 status:** `preserved`.
- **Audit refs:** A5-12, A5-13

### KI-035 — Fig 4g/h: trajectories include finite-difference probes; indices shift

- **v0 ref:** `AAA.py:1502–1503` (`store_fits`); Main cells 24–34.
- **What happens:** The panels plot mean length against model evaluation for positions 1, 4 and 7 in the list of
  *accepted* restarts, which point to other initial guesses when a restart is rejected. Every model call is recorded,
  including the finite-difference probes (the regular spikes), so a trajectory depends on SciPy internals.
- **Effect on published results:** Fig 4g/h can be reproduced in content (same restarts, end values within tolerance)
  but not pixel for pixel under another SciPy.
- **v1 status:** `preserved` (every model call recorded; same positions plotted).
- **Audit refs:** A2-04, A3-32, A5-16

### KI-036 — Fig 4j: bars use only the variable-cutoff (790 nm procedure) spectra

- **v0 ref:** `IOC.py:523–536` (`overlaps_variable`); Edge cells 16–22.
- **What happens:** For each cutoff c (700–850 nm), the bar height is the mean overlap of only the spectra fitted with
  the variable cutoff (not those of the 650 nm procedure), and the color is their number. The x axis shows c, while
  the SI names the bars by the peak threshold c + 5. At c = 790: 21 spectra, mean overlap 0.2845, against 0.3023 for
  all 41 (A6).
- **Effect on published results:** The "accuracy" in Fig 4j is that of the variable-cutoff subset; the caption does
  not say so.
- **v1 status:** `preserved`.
- **Audit refs:** A4-32, A6-12

### KI-037 — Fig 4k: the two bars differ in procedure, not only in cutoff

- **v0 ref:** Edge cell 3 (`run_fit_on_all_red_cutoff`); Flow cells 10 and 17–23.
- **What happens:** "Blue Cutoff" is the mean overlap of the 20 spectra the 650 nm procedure fitted with certainty
  (0.3210). "Red Cutoff" covers 26 spectra whose baseline lies between the peaks, fitted instead from 790 nm with the
  5-parameter model and no re-baselining (0.1014), including spectra the 650 nm procedure discarded as uncertain.
- **Effect on published results:** How Fig 4k should be read.
- **v1 status:** `preserved`.
- **Audit refs:** A3-35, A6-11

### KI-038 — Fig 1c/1d: hard-coded markers; the drawn fit uses another baseline

- **v0 ref:** `AAA.py:1149–1406` (`sim`), `1173–1182` (markers), `1238–1245` (baseline); Fig1 cells 9 and 12.
- **What happens:** `sim()` draws Fig 1c's three markers, at (L, D) = (100, 21), (115, 21), (130, 21) nm, and its
  guide line from values hard-coded in the library. Fig 1d's "Fitted Spectrum" subtracts the minimum over 401–1299 nm,
  not over the fit window used in the fit.
- **Effect on published results:** Fig 1d's fitted curve differs slightly from the curve the fit compared with the
  data (cosmetic). Marker labels: KI-056.
- **v1 status:** `preserved`.
- **Audit refs:** A1-16, A1-27, A6-04

### KI-039 — Table S2: unseeded shuffle and unseeded tree ensembles

- **v0 ref:** App2-code cells 5 (`all_db.sample(frac=1.0)`), 9 (`GridSearchCV`), 12–18.
- **What happens:** The 73-row dataset is shuffled without a seed before an unshuffled 5-fold `GridSearchCV`, so every
  Table S2 value depends on an unrecorded permutation; Random Forest and Gradient Boosting are also unseeded. The
  permutation can be recovered from the estimators stored in `ML_models.joblib`, whose `best_score_` values equal all
  42 published entries (A7).
- **Effect on published results:** Re-running the notebook gives different Table S2 values.
- **v1 status:** `preserved` for Elastic Net, Bayesian Ridge, Kernel Ridge, SVR, K-neighbors and the Gaussian process:
  with the recovered row order (`aunr_sma.workflows.application2.TABLE_S2_ROW_ORDER`) v1 reproduces the stored
  per-split CV scores (relative differences 1.2e-16 to 1.7e-3) and the published entries to 0.1 % (T4 in
  [docs/verification.md](verification.md)); `not-reproducible` bit-for-bit for Random Forest and Gradient
  Boosting (reproduced statistically with fixed seeds).
- **Audit refs:** A7-01, A7-05, A7-13, WP-WORKFLOWS-05

### KI-040 — Fig 3e–h: the seed set in the notebook does not seed the shuffle

- **v0 ref:** App2-fig cells 6 (`random.seed(17)`), 7 (`all_db.sample(frac=1.0)`), 10–12.
- **What happens:** `random.seed(17)` seeds Python's `random` module, which pandas does not use, so the shuffle before
  `train_test_split(…, random_state=34)` is unseeded, as are the Random Forest and the grid search that chose each
  panel's settings. The permutation is not stored.
- **Effect on published results:** Fig 3e–h cannot be regenerated bit for bit.
- **v1 status:** `not-reproducible` bit for bit; matched instead. v1 restores the published 19-sample test split
  (`FIG3EH_TEST_SAMPLES`) and fits each panel with `FIG3EH_PUBLISHED_SETTINGS` (min_samples_leaf 1; max_features 0.3,
  0.1, 1.0 and 0.1; fixed seeds), chosen by matching every digitized marker
  (`verification/legacy_extraction/digitize_fig3eh.py`); v1's markers lie 3.0–3.3 px RMS from the published ones.
  `fig3eh_data(settings=None)` reruns v0's grid search.
- **Audit refs:** A7-02

### KI-041 — Gradient Boosting's alpha grid is a no-op; best-of-grid scores are noisy

- **v0 ref:** App2-code cell 8 (`param_dic['GBR']['alpha']`); cell 16 output (`cv_results_`).
- **What happens:** `alpha` only affects the `huber` and `quantile` losses, so with the default loss the "optimized"
  alpha (Table S1) is noise. Because the ensembles are unseeded, CV scores of grid points that differ only in alpha
  vary by 0.4–1.3 percentage points (A7), and `best_score_` takes the maximum of such noisy values.
- **Effect on published results:** The Random Forest and Gradient Boosting entries of Table S2 carry about ±1
  percentage point of noise and an optimistic bias.
- **v1 status:** `preserved` (same grids).
- **Audit refs:** A7-03, A7-04

### KI-042 — Preprocessing of the high-throughput plate spectra (Application 1 inputs)

- **v0 ref:** HT-raw cells 19, 21, 23 and 26; NaBH4-1 cell 10; NaBH4-2 cell 6.
- **What happens:** NIRVANA spectra are stitched at the 1000/1001 nm detector change with a step estimated from four
  points; a second step near 1150–1200 nm is not corrected (A7). The stored Application 1 fits use the 450–1300 nm
  processing window, not the 450–1149 nm version also in the notebook outputs.
- **Effect on published results:** Defines the Application 1 inputs (Fig 3a–d and the Application 2 labels). The
  uncorrected step lies inside the fitted window (size of its effect **unverified**).
- **v1 status:** `preserved` (including a plate-reader offset that cancels exactly, so floating-point values match the
  stored files).
- **Audit refs:** A7-20, A7-21, A7-23

---

## 2. Paper text vs code

All entries in this section have v1 status `documented-only`: v1 follows the code, and these entries tell readers of
the paper where the code differs from the description.

### KI-043 — "795 nm" in the paper is the peak threshold; the fit window starts at 790 nm

- **Paper:** "the spectrum is fit from 795 nm onward" (Methods); "longitudinal peak is bluer than 795 nm" (SI); Fig 4
  caption.
- **Code:** By design, the fit window starts at 790 nm (650 nm in the 650 nm procedure) and the peak must lie above
  795 nm, leaving at least 5 nm between cutoff and peak; in the edge-cutoff study a cutoff c pairs with a peak
  threshold c + 5 (KI-036). The only deviation is that the 795 nm test runs after fitting, differently per figure
  (KI-001). For new spectra, v1 applies it before fitting by default.
- **v0 ref:** Main cells 4 and 55; Edge cell 16.
- **v1 status:** `documented-only`.
- **Audit refs:** A7-42

### KI-044 — Initial-guess SDs: 10–20 % in the SI, 5/10/20 % in the code

- **Code:** σL guesses are 5, 10 and 20 % of the guessed length, and the relative SD guesses 0.05, 0.1 and 0.2
  (KI-008).
- **v0 ref:** `AAA.py:4999–5008`, `5078–5087`.
- **v1 status:** `documented-only`.
- **Audit refs:** A2-07, A3-17

### KI-045 — The failure rule uses bounds and criteria the paper does not mention

- **Paper:** "If the fit hits one of the imposed bounds … the fit is labeled as a failed fit"; the SDs are capped and
  "some degree of correlation" is assumed.
- **Code:** The correlation is bounded to [0.2, 0.8] and left out of the bound test; the relative-SD lower bound
  cannot be detected (KI-012). A restart also fails if χ²red > 200 or if it needs more than 200 model evaluations
  (KI-009).
- **v0 ref:** `AAA.py:5150`, `5167–5168`, `5655–5662`.
- **v1 status:** `documented-only`.
- **Audit refs:** A2-08

### KI-046 — "Zero stable fits → 5-parameter model" is not always applied

- **Code:** When every 4-parameter restart fails, the 5-parameter re-fit can be skipped and the failure saved as final
  (KI-017). The "multiple stable fits" case is implemented.
- **v0 ref:** Main cell 4.
- **v1 status:** `documented-only`.
- **Audit refs:** A5-02

### KI-047 — Baseline classification and simulated baseline are described differently

- **Paper (SI):** the baseline is "on the red edge" if the minimum point is on the red edge; otherwise "the minimum of
  the region between the transverse and longitudinal [peaks] in the simulated spectrum is subtracted".
- **Code:** the switch never looks at the red side (KI-004); the simulated baseline is the minimum over the whole fit
  window (KI-014); the two models also normalize differently (KI-013).
- **v0 ref:** `AAA.py:424–471`, `1109–1116`, `1480`, `1890`.
- **v1 status:** `documented-only`.
- **Audit refs:** A2-29, A3-06, A3-39

### KI-048 — The screening filters are described differently

- **Paper (SI):** spectra are removed when the longitudinal peak is lower than the transverse peak, or when less than
  the FWHM is recorded on the red edge.
- **Code:** the longitudinal peak must be the global maximum of the whole recorded spectrum (KI-005), and completeness
  is tested only after fitting (KI-003).
- **v0 ref:** `AAA.py:279–283`; Main cell 55.
- **v1 status:** `documented-only`.
- **Audit refs:** A1-07, A3-04

### KI-049 — Smoothing windows differ from the SI; the Application 1 fits used window 13

- **Paper (SI):** Savitzky–Golay window 5 for NIRVANA spectra, 51 for literature spectra, 101 for "our manually taken
  spectra"; polynomial order 3.
- **Code:**
  - Application 1 (Fig 3a–d, Application 2 labels): all 44 stored fits record window 13, the class default, while Main
    cell 10, the only cell that fits this run, passes 5; the stored fits come from an unrecorded run (KI-064).
  - HT validation spectra: window 101. Whether these post-cleaning spectra were measured on the NIRVANA or by hand is
    **unverified**.
  - Long Rod: window 51; whether it counts as "manually taken" is **unverified**.
- **v0 ref:** `AAA.py:93` (default `smoothing_parameters=(13,3)`); Main cells 10, 14 and 17.
- **v1 status:** `documented-only` (v1 re-fits use the parameters stored in each result object).
- **Audit refs:** A3-34, A5-08

### KI-050 — "Six of 48 HT spectra could not be processed" vs the code

- **Code:** 44 fits were saved; one failed (F2) and one (A4) was removed by hand (KI-032), leaving 42. Why the
  remaining four of the 48 have no saved fit is not recorded.
- **v0 ref:** Main cells 10, 79–84, 102.
- **v1 status:** `documented-only`.
- **Audit refs:** A5-06

### KI-051 — Application 2 sample counts: 31 + 42 in the SI, 30 + 43 in the code

- **Code:** 30 labeled rows plus 43 wells with Application 1 predictions = 73 rows (the total agrees). The 43 include
  A4, which Fig 3a–d dropped (KI-032), and exclude F2 (failed fit).
- **v0 ref:** App2-code cells 1–4.
- **v1 status:** `documented-only`.
- **Audit refs:** A7-07

### KI-052 — "Test R² ≈ 0.7" (Fig 3e–h) is not computed in any saved cell

- **Code:** App2-fig imports `r2_score` but never calls it, and the cells between the visible ones are not saved.
- **Published panels:** digitized, they give test R² of 0.02, 0.37, 0.65 and 0.30 (length mean, length SD, AR mean, AR
  SD); only panel g comes close to 0.7. v1 with the published settings (KI-040) gives 0.04, 0.41, 0.64 and 0.26.
- **v0 ref:** App2-fig cells 9–12.
- **v1 status:** `documented-only`.
- **Audit refs:** A7-10, WP-WORKFLOWS-03

### KI-053 — Algorithms named in the text vs Tables S1 and S2

- **Code:** A Gaussian-process regressor is also fitted (CV MAPE about 95 %) but appears in neither table nor text.
  K-neighbors is in Table S2 but missing from the lists of algorithms used. The main text says random forests
  "outperformed … for most of this data set", but in Table S2 Random Forest is best only for σL (A7). Gradient
  Boosting's tuned `alpha` has no effect (KI-041).
- **v0 ref:** App2-code cells 7–8, 18.
- **v1 status:** `documented-only`.
- **Audit refs:** A7-04, A7-06

### KI-054 — The Fig 3e–h model is not the Table S1/S2 setup

- **Code:** Fig 3e–h uses only a Random Forest with its own grid (`min_samples_leaf` {1, 2, 3, 5, 8}, `max_features`
  {0.1, 0.3, 0.6, 1.0}), negative-MSE scoring and a 75/25 train/test split, which the paper does not describe. The
  published panels need max_features 0.1 (KI-040), outside Table S1's grid, so the Fig 3e–h model cannot come from the
  Table S1 search.
- **v0 ref:** App2-fig cells 10–11.
- **v1 status:** `documented-only` (v1 uses this grid and the recovered settings of KI-040 for Fig 3e–h).
- **Audit refs:** A7-11

### KI-055 — Table S2 scores are best-of-grid cross-validation scores without nested CV

- **Code:** Each Table S2 value is the best grid point's 5-fold CV score on all 73 samples, which is optimistic, and
  replicate syntheses can fall into training and validation folds at once. `H2O` is exactly 500 minus the other
  reagents, and `Au` is nearly constant.
- **v0 ref:** App2-code cell 9.
- **v1 status:** `documented-only`.
- **Audit refs:** A7-12

### KI-056 — Fig 1c markers and Fig 1d legend give different sizes for the same rods

- **Code:** Fig 1c marks lengths 100, 115 and 130 nm at D = 21 nm (hard-coded, KI-038). Fig 1d labels the same
  simulation rows 110 × 21, 121 × 21 and 132 × 21 nm, while Fig1 cell 14 names them 100, 115 and 130 × 21 nm. The
  table that maps rows to sizes is missing (KI-067), so which labels are right is **unverified**.
- **v0 ref:** `AAA.py:1173–1175`; Fig1 cells 12 and 14.
- **v1 status:** `documented-only`.
- **Audit refs:** A6-04

### KI-057 — Figure captions vs what the panels compute

- Fig 2: the caption's "41 validation samples" holds for (e–h); the published (i) has 42 entries (KI-027).
- Fig 4 caption, "(g,h) the two fitting procedures": the panels show one versus several stable fits, and both use the
  5-parameter model (KI-035).
- Fig 4j: the x axis shows the cutoff c, while the SI names the bars by c + 5; the bars are the variable-cutoff subset
  only (KI-036).
- Fig 4 caption: the overlap in (j–l) is said to be against "the measured AuNR population using TEM"; for literature
  samples the truth is the reported mean and SD, and in every case it is a zero-correlation normal (KI-023).
- **v1 status:** `documented-only`.
- **Audit refs:** none

### KI-058 — Figure files carry draft numbering

- **Code:** `Fig_1_*`/`fig_1_*` = Fig 1; `Fig_4_*` = Fig 2; `Fig_5_*` = Fig 3 (i–l); `Fig_3_*` = Fig 4; `ML_*` = Fig
  3e–h; `overlap_illustration_*` = SI S1 and S2.
- **v0 ref:** `savefig` calls in `AAA.py`, `IOC.py` and the notebooks.
- **v1 status:** `documented-only` (v1 names outputs by published panel).
- **Audit refs:** A5-20, A6-29

### KI-059 — Wrong or inconsistent labels in published panels

- SI S1d: x label "Aspect Ratio (nm)" (AR has no unit; KI-030). SI S6: y label "Wavelength" (NaBH4-1 cell 14; cropped
  in the published figure).
- Concentration conversion factors for the same reagent differ between notebooks, and "mM" is attached to the NaBH4
  ratio; SI S9's factors match the SI text.
- **v1 status:** `documented-only`.
- **Audit refs:** A7-19, A7-27, A7-32

---

## 3. Provenance gaps

These entries describe results in the dataset that no code in the repository produced, hand-curated folders, notebook
state and figures that cannot be regenerated. Where the generating run is missing, v1 treats the stored results as the
reference.

### KI-060 — Fig 2 validation results (PAPER FILES): unrecorded run, hand-curated

- **What happens:** Fig 2e–i and Fig 4b, d, e read `PAPER FILES 790 nm on processed/790 nm on with true vals/` (67
  files), which no cell writes; the files were renamed and sorted by hand or by code not in the repository. The folder
  is not a copy of `040424_validation/`, which Main cells 14 and 17 write: 147 of 148 fit results differ, by up to
  about 2e-4 relative (reference re-run). Fig 1c/1d and SI S1 use the `040424_validation` Long Rod fit, Fig 2 the
  PAPER FILES one.
- **v0 ref:** Main cell 52; Fig1 cell 4.
- **v1 status:** `documented-only` (the stored folder is the reference set).
- **Audit refs:** A3-36, A5-08, A6-24

### KI-061 — `790_nm_on.joblib` has no generating code

- **What happens:** This 47-object aggregate (the 41-sample set plus six other spectra, A6) feeds the published Fig 2i
  (KI-027), Fig 4k "Blue Cutoff", Fig 4l "One Fit" and SI S3. No cell writes it; a commented line in Flow cell 6
  suggests an earlier version of Edge cell 16's code.
- **v0 ref:** Edge cell 10; Flow cells 6–7.
- **v1 status:** `documented-only`.
- **Audit refs:** A3-36, A6-06

### KI-062 — Fig 4j inputs: missing fits, folders and sessions

- **What happens:** No cell made the fits for cutoffs 700–780 nm, and only the 16 aggregates `705_nm_on.joblib` …
  `855_nm_on.joblib` survive, in `Edge_cutoff_data/edge_cutoff_data.zip`, from an unrecorded session. The c = 790 set
  was curated differently from its neighbors (A6): it holds the 41 Fig 2 spectra against 50 at 780 nm and 46 at 800
  nm, and five spectra present at 800 nm are absent at 790 nm although the 800 nm gate is stricter.
- **v0 ref:** Main cells 19–20; Edge cells 9, 16–18.
- **v1 status:** `documented-only` (Fig 4j is redrawn from the stored aggregates).
- **Audit refs:** A3-36, A6-07, A6-13, A6-14, A6-15, A6-17

### KI-063 — Fig 4k red-cutoff inputs: generator never called, folder edited

- **What happens:** `run_fit_on_all_red_cutoff` (Edge cell 3) is defined but called nowhere, and its raw output folder
  is not in the dataset. The processed folder was edited by hand between runs (29 objects passing in Flow cell 18, 26
  later in Edge cell 8), and `790_nm_on_red_cutoff.joblib`, which Edge cell 8 writes, is not in the dataset.
- **v0 ref:** Edge cells 3, 7 and 8; Flow cells 17–18.
- **v1 status:** `documented-only`.
- **Audit refs:** A3-36, A6-10

### KI-064 — Fig 3a–d inputs: an unrecorded fitting run and a pickled table

- **What happens:**
  - The plot reads a pickled DataFrame, `Spectra_amts_predicted_sizes.joblib`, whose dump cell is commented out; the
    in-notebook recomputation gives the same mean lengths for 43 of 43 wells (A5).
  - The fits it summarizes (`Nimbus_033021_fits/`) are written by no cell: Main cell 10 writes another folder with
    smoothing window 5, whereas every stored fit records window 13 (KI-049).
  - The input CSVs `Nirvana_data_processed_033021*.csv` come from no visible cell; they equal HT-raw's 450–1300 nm
    output (KI-042) rounded to 9 decimals by a spreadsheet program.
- **v0 ref:** Main cells 10, 15, 17, 79–91; HT-raw cells 21–31.
- **v1 status:** `documented-only` (v1 re-fits use the parameters stored in each result object;
  `aunr_sma.workflows.plates.unlabeled_ht_run` reproduces the processing, and the stored CSVs remain the inputs).
- **Audit refs:** A3-36, A5-08, A5-09, A7-21, A7-22, A7-40, WP-WORKFLOWS-01

### KI-065 — Fig 3i–l inputs: the result folder was sorted by hand

- **What happens:** The `fit_uncertian/` subfolder of `unlabeled_spectra_fits/` (Main cell 12) was filled by moving
  files by hand (A5). Name collisions also removed results (KI-007).
- **v0 ref:** Main cells 12, 37–39.
- **v1 status:** `documented-only`.
- **Audit refs:** none

### KI-066 — Truth tables and exclusion lists were curated by hand

- **What happens:** `Size DF Corrections 11_23.csv` (true sizes of the literature samples) has no generating code.
  `Nimbus_070721_labeled_HT_Run.csv` (Application 2's labeled rows) has hand-edited names, seven rows from other runs,
  and "Predicted …" columns for TEM-labeled samples (A7). The TEM sizes in those columns use only the rods inside the
  simulated size range (KI-099). Exclusions by name (`Zhang_2021`; "Crazy synthesis conditions") are hard-coded.
- **v1 status:** `documented-only` (these files and lists are inputs to v1).
- **Audit refs:** A6-23, A7-17

### KI-067 — Missing files

- `AuNR Simulations/DF_Full_1_20_2021.joblib`, the single-particle simulation table behind Fig 1b and the dotted
  curves in Fig 1d, is not in the dataset; v1 redraws these approximately from the profiles file (KI-071).
- The raw and processed edge-cutoff and red-cutoff folders are missing (KI-062, KI-063); so is a demo folder that no
  figure needs.
- `Fact_no_blanks.csv` (HT-val cell 6, SI S9) has no producer; S9 averages come from it while the subtracted baseline
  comes from `Fact.csv`, so a double baseline subtraction is possible (**unverified**).
- `diff` (NaBH4-1 cells 9–10) is never defined, so SI S6 cannot be regenerated from the raw files in v0; the stored
  `Nirvana_data_processed.csv` can be used instead.
- **v1 status:** `documented-only`.
- **Audit refs:** A6-03, A6-17, A7-18, A7-26, A7-31

### KI-068 — Notebook outputs come from several sessions and unsaved cells

- Main ran in at least three interleaved sessions with `%autoreload 2`, uses a variable no cell defines, and carries
  stale numeric comments from earlier runs (about 1e-5 relative). Edge, Flow, App2-code, App2-fig, HT-raw and NaBH4-1
  have errored cells, variables used before definition, unsaved executions or repeated execution counts.
- **Consequence:** running a notebook top to bottom does not reproduce its saved outputs. v1 replaces the notebooks
  with library functions that take explicit inputs, called by two figure notebooks that run top to bottom.
- **v1 status:** `documented-only`.
- **Audit refs:** A5-10, A5-25, A6-13, A6-14, A6-16, A7-08, A7-09, A7-18, A7-19, A7-37

### KI-069 — SI S1e–g and S2 were drawn by an older version of the library

- **What happens:** Fig1 cell 13 calls `calc_overlap_from_lit` with an argument the committed method does not accept,
  so the file was edited after the cell ran. The committed axis limits (10–80 × 5–20 nm) suit SI S3 (published over
  10–75 nm), not S1e–g and S2, which use about 10–200 × 5–40 nm. The computed values are unchanged.
- **v0 ref:** `AAA.py:6500`, `6619–6682`; Fig1 cell 13; Edge cell 8.
- **v1 status:** `documented-only`. v1 keeps both axis ranges (`S1_S2_LIMITS`, `S3_LIMITS` in
  `aunr_sma.analysis.figure_data`) and draws S3 over the published 10–75 × 5–20 nm (`plot_si_s3`).
- **Audit refs:** A4-06, A6-01, A6-02, A6-18

### KI-070 — Panels edited after export

- Fig 4e shows a horizontal dashed baseline where Main cell 76 draws a vertical line; Fig 4f is Main cell 75's panel
  with a hand-drawn baseline; Fig 1b was assembled by hand.
- Titles, axis labels, ticks and legends were edited after export in Fig 1c, 1d, 2a–d, 3e–h, 3i–l and SI S1 and S3; SI
  S1 was also rescaled, retyped and converted to CMYK.
- **v1 status:** `documented-only`. v1 draws Fig 2a–d, Fig 3e–h, Fig 3i–l, SI S1 and SI S3 with the published labels,
  ticks, titles and layout (`fig2.style_*_as_published`, `fig3.style_ml_parity_as_published`,
  `fig3.style_unlabeled_histogram_as_published`, `si.plot_si_s1`, `si.plot_si_s3`); the data are unchanged. Drawings
  added at assembly and the typeface are not reproduced.
- **Audit refs:** A5-19

### KI-071 — Figures that cannot be regenerated from the repository

- **SI S7** (rods + spheres + growth solution): made with a pre-release version of the fitting procedure that was
  later overwritten and never version-controlled; the closest surviving code cannot run its growth-solution path
  (A2-20). v1 rebuilds S7 as a three-case analysis of why a sample with spheres and unreacted growth solution defeats
  a fit of its whole spectrum (`si_extra.si_s7_cases`).
  - **Inputs** (identified from the published panel): sample H2_nimbus_052621 (RMS 0.006 against the published
    spectrum); growth solution H12 of the 07/07/2021 plate, smoothed with Savitzky–Golay (251, 1) because its raw
    spectrum is dominated by detector noise; the TEM rods and spheres of `H2_nimbus_052621.mat`; the sphere profiles,
    with their isolated invalid cells filled from their neighbors and the other invalid cells discarded (KI-098).
  - **Method:** the paper's rod model plus v0's sphere and growth-solution terms, scored with the paper's overlap
    against the TEM rods. (1) Rods only: overlap 0.0007. (2) A priori, with rods, spheres and both amounts fitted from
    54 starts: the best spectral fit (RMS 0.0086) has rods of 73.7 × 21.0 nm (overlap 0.0008). (3) TEM-informed, with
    the sphere amount fixed by the TEM spheres at 0.509: sphere-class particles with an aspect ratio of 1.45 or more
    (179) are counted as rods, the 1398 spheres on usable simulated cells (long axis 20.6 nm) are weighted by their
    simulated absorption, and the 1271 smaller spheres (long axis 12.5 nm) whose simulations are unphysical are
    discarded; rods 28.2 × 7.4 nm, growth solution 0.300, fit RMS 0.018, overlap 0.19.
  - **Panel = TEM-informed case** (`si_extra.si_s7_recreation`, `plot_si_s7`); it differs from the published panel
    mainly in the growth-solution amount (0.300 against 0.177).
  - **Verification:** the tests fit cases 1 and 3 and evaluate case 2 at its recorded best fit; only the notebook runs
    the 54-start sweep (about 10 minutes).
- **SI S8** (hemispherical vs flat tips): no generating code or data in v0; v1 takes the spectra from our SCUFF-EM
  simulations, where one of 4,565 simulated rods (D 24 nm, L 56.988 nm) matches the published curves (RMS about 0.6 %
  of the peaks; the next-best sizes fit 3–4 times worse). The two spectra ship with the package
  (`aunr_sma/resources/si_s8_tip_geometry.csv`, provenance in its header; drawn by `si_extra.si_s8_tip_geometry`,
  `plot_si_s8`; test `test_si_s8_matches_published`).
- **SI S4** (experimental vs simulated-from-TEM spectrum): no generating code in v0. v1 rebuilds it from Long Rod's
  TEM size histogram and the simulated single-particle spectra (within about 0.003 of the digitized published curves).
- **SI S2, rows 1–2**: no generating code (row 3 is Fig1 cell 13). The rows show B3_Post_Clean and A12_Post_Clean, the
  only TEM data that match both published color-bar scales and the blob extents;
  `aunr_sma.analysis.figure_data.si_s2_projection_examples` rebuilds S2.
- **Fig 1b and the dotted curves of Fig 1d**: the simulation table is missing (KI-067); v1 redraws them from the
  profiles file at the sizes whose peak positions match v0's panels.
- **Fig 4i**: no recorded code made it; it matches Long Rod's predicted population as drawn by v0's
  `calculate_overlap`, and v1 draws it that way.
- **Fig 1a** is a drawing.
- **v1 status:** `not-reproducible` (Fig 1b/1d are redrawn approximately; the other items are rebuilt as described
  above).
- **Audit refs:** A2-20, A6-03

### KI-072 — Software environment of the published runs

- **What happens:** The notebooks printed Python 3.7.11, NumPy 1.21.5, pandas 1.3.5, numba 0.53.1, matplotlib 3.5.1
  and joblib 1.1.0 (Windows, Anaconda); the SciPy and scikit-learn versions were not recorded (scikit-learn was 1.0.x,
  judging from its estimators). The PAPER FILES inputs were parsed with pandas' legacy float parser, not pandas
  1.3.5's default (KI-092). Stored integer arrays are `int32` (Windows default).
- **v1 status:** `documented-only`.
- **Audit refs:** A1-34, A7-15

### KI-073 — Result files are named without a run identifier and overwrite each other

- **What happens:** Results are saved as `<folder><prefix><name><suffix>.joblib`, so two runs into the same folder
  overwrite each other silently, and figure PDFs are written to the working directory under fixed names.
- **v1 status:** `preserved` for result files (`aunr_sma.pipeline` keeps v0's file names in the `output_dir` it is
  given; `run_batch` warns about shared names, KI-007). `fixed-no-result-change` for figures: library code writes no
  files.
- **Audit refs:** A3-33, A4-07

---

## 4. Robustness and portability problems

None of these changes a published number. Unless the entry says otherwise, v1 fixes them (`fixed-no-result-change`).

### KI-074 — Hard-coded Windows paths

- **Problem:** Data and profiles load from hard-coded Windows paths (`C:/Users/smgls/PycharmProjects/…`), several
  folder names differ from the dataset, and other files are read relative to the working directory.
- **v0 ref:** `AAA.py:126–130`; Main cells 2, 10–20, 35, 37, 52, 70, 72, 79; HT-val cell 3.
- **v1 status:** `fixed-no-result-change` (one configurable data directory).
- **Audit refs:** A1-17, A5-21, A7-29

### KI-075 — Files written into the working directory

- **Problem:** Library and notebook code write PDFs, result files and CSVs into the current directory; HT-val cell 4
  overwrites the dataset's `Fact.csv` if run in the data folder.
- **v0 ref:** `AAA.py:1183`, `6283`, `6392`, `6633–6681`; `IOC.py:443`, `553`; HT-val cell 4; HT-raw cell 30.
- **v1 status:** `fixed-no-result-change` (explicit output paths; library code writes nothing by itself).
- **Audit refs:** A1-16, A4-07, A5-20, A6-25, A7-30, A7-34

### KI-076 — Plotting side effects in library code

- **Problem:** Every `Absorption_decon(...)` draws and shows two figures, even with `show_sim=False`; `process_tems`
  draws its histograms into whatever figure is current; plotting methods change global `rcParams`;
  `contourf(…, cm='viridis')` passes an invalid keyword.
- **v0 ref:** `AAA.py:395–396`, `724–732`, `6137–6166`, `6181–6235`, `6271`, `6282`, `6632–6680`; `contourf` at
  `1190`, `1459`, `1864`.
- **v1 status:** `fixed-no-result-change` (`np.histogram2d` gives identical values; plots only when asked).
- **Audit refs:** A1-16, A1-29, A4-08, A4-09, A4-19, A4-36, A5-17, A6-19

### KI-077 — Files picked by position in unsorted file listings

- **Problem:** Example spectra and files are chosen by index into unsorted `glob` results, whose order depends on the
  file system.
- **Effect:** An alphabetical sort reproduces every pick that was logged (A3, A5).
- **v0 ref:** Main cells 22, 24, 30, 53, 70, 72.
- **v1 status:** `fixed-no-result-change` (sorted listings; examples selected by name).
- **Audit refs:** A3-32, A5-14

### KI-078 — Constructor inputs that crash or misbehave

- **Problem:**
  - Wavelengths are rounded in place, which changes the caller's array and fails on read-only arrays; rounding
    precedes the 1 nm spacing check, so sub-nanometer data give duplicate points.
  - Spectra reaching 1699 nm, a longitudinal peak height of exactly 0.2, or a `blue_edge_location` that is not an
    exact wavelength in the data raise errors.
  - `fit_frontend` on a spectrum that failed screening raises `TypeError` (`50 / 'NA'`).
- **Effect:** No paper input triggers these.
- **v0 ref:** `AAA.py:210–229`, `305–372`, `412`, `474–493`, `579–620`, `682–699`.
- **v1 status:** `fixed-no-result-change` (v1 copies the input and raises clear errors; `fit_frontend` on a rejected
  spectrum raises `ValueError`).
- **Audit refs:** A1-05, A1-06, A1-10, A1-11, A1-14, A1-15, A1-19, WP-CORE-04

### KI-079 — `== None` comparisons on values that may be arrays

- **Problem:** Tests such as `long_dims == None` raise "truth value is ambiguous" on arrays; they work in v0 only
  because the values are lists, strings or None.
- **v0 ref:** `AAA.py:155–180`, `5958–5965`, `5997`, `6362`, `6724–6743`; `IOC.py:204`, `246`.
- **v1 status:** `fixed-no-result-change`.
- **Audit refs:** A1-15, A1-18, A4-14

### KI-080 — `sim()` overlays are misaligned for spectra that do not start at 401 nm

- **Problem:** `sim()` indexes the raw spectrum and the smoothing residual with simulation-grid positions, so its
  "unsmoothed" overlays and residual plots are shifted for spectra not starting at 401 nm. Fig 1 is unaffected (Long
  Rod starts at 401 nm).
- **v0 ref:** `AAA.py:485–487`, `1153–1158`, `1251–1320`.
- **v1 status:** `preserved` for the computation (`AbsorptionDeconvolution.simulate` returns the residual with v0's
  indexing); `removed-dead-code` for the overlay plots and the AR/sphere branches of `sim()` (plots are drawn by
  `aunr_sma.plotting`).
- **Audit refs:** A1-09, A1-28

### KI-081 — Silent exception handling

- The post-hoc filters wrap the diameter test in `except TypeError: pass`, so samples without truths drop out
  silently. This decides set membership and is `preserved`.
- Bare `except` clauses in notebook cells hide parse failures and leave plate grids empty or messages stale (Edge
  cells 7 and 9, NaBH4-2 cell 10, Main cells 71, 73 and 102, KI-032). These are notebook-only (`documented-only`).
- **v0 ref:** Main cells 39, 55, 71, 73, 102; Edge cells 7–9, 16; Flow cells 3, 18; NaBH4-2 cell 10.
- **v1 status:** `preserved` (analysis filters) / `documented-only` (sorting and plotting cells).
- **Audit refs:** A3-37, A5-23, A6-22, A6-23, A7-25

### KI-082 — Fragile text handling of truths in `tabulate_results`

- **Problem:** `tabulate_results` rebuilds `true_values` from its own header text with a character filter, so a "nan"
  in a later field or an exponent breaks the parse, and the projected-normal overlap with `true_values=None` raises.
- **v0 ref:** `AAA.py:5965–5986`, `6695–6758`.
- **v1 status:** `fixed-no-result-change` (v1 computes truths numerically, with identical values, KI-024; without TEM
  data or truths it returns NaNs, as v0's `nan(nan)` header did, and an empty truth list raises `ValueError` where v0
  raised `IndexError`).
- **Audit refs:** A4-12, A4-13, A4-15

### KI-083 — Aggregation code assumes unique names and relies on string tags

- **Problem:** The aggregation code would misalign rows if two objects shared a name, and it assigns objects to
  subsets by string tags (`'650' in fit_description`, `'rel_std'` in the first `fit_results` key or anywhere in the
  file path).
- **Effect:** None in the paper sets (no duplicate names; one key per object; no folder name contains `rel_std`).
- **v0 ref:** `IOC.py:197–310`, `IOC.py:513–536`; Main cell 81.
- **v1 status:** `documented-only`. The Application 1 workflow tests the file name only, and raises on two predictions
  for the same sample.
- **Audit refs:** A3-05, A4-25, A4-27, A4-30, WP-WORKFLOWS-04

### KI-084 — Rows and columns aligned by position

- **Problem:** The HT preprocessing assumes NIRVANA row *n* is the same well as plate-reader row *n*; this was checked
  for the 04/01/2021 file (A7) but not for the 05/12 file behind SI S6 (**unverified**). TEM CSV files are read by
  column position (only the Murphy TEM files, not in the validation set).
- **v0 ref:** HT-raw cells 21–23; NaBH4-1 cells 10–11; NaBH4-2 cell 6; `AAA.py:6147–6158`.
- **v1 status:** `documented-only`.
- **Audit refs:** A4-35, A7-22, A7-38

### KI-085 — API changes in current Python, NumPy, pandas, SciPy and matplotlib

| v0 code | Problem on the current stack | v1 replacement (same values) |
|---|---|---|
| `'\/'` (`AAA.py:197`, `6779`) | SyntaxWarning on Python 3.12 | `'\\/'` |
| `np.trapz` (`AAA.py:5801–5835`) | removed in NumPy 2 | `np.trapezoid` |
| `@jit` kernels | numba ≥ 0.59 is nopython-only | `@njit`, same loops |
| `.values` + in-place write (`AAA.py:189–211`) | read-only under pandas copy-on-write | explicit copy |
| `df.loc[model][i]` (`IOC.py:338, 464–476`) | `KeyError` on pandas 3 | `.loc[model].iloc[i]` |
| `DataFrame.append` (HT-raw 21, NaBH4-1 10, NaBH4-2 6) | removed in pandas 2 | build rows, then one frame |
| `replace('NA', np.nan)` on object columns | downcasting warning / change | `.infer_objects()` |
| `np.asarray(summary_stats)` (Edge 18) | ragged array: `ValueError` on NumPy ≥ 1.24 | per-element lists |
| `plt.colorbar(sm)` (Edge 22) | needs an Axes on matplotlib ≥ 3.8 | `fig.colorbar(sm, ax=ax)` |
| `tick.label.set_fontsize` (HT-val 8, SI S9) | removed in matplotlib 3.8 | `tick_params(labelsize=…)` |
| `contourf(cm=…)` | invalid keyword | dropped (KI-076) |
| `import plotly.express` (`IOC.py:20`) | unused, forces a dependency | removed |
| `open(...)` in `get_plate` | default encoding differs by OS | explicit encoding |
| Arial font in App2-fig | missing font changes the look | documented |
| `GaussianProcessRegressor()` (App2-code 7) | default kernel now optimized: every score changes | v0's fixed `C(1) * RBF(1)` |
| `pd.merge`, non-unique index (HT-raw 23) | pandas ≥ 2 no longer sorts the rows by well | explicit stable sort |

v1 matches the stored values in the last two cases (T4 and T1 in [docs/verification.md](verification.md)).
pandas' pre-1.3 float parser, used for the stored inputs, has no replacement in pandas 3 (KI-092).

- **v1 status:** `fixed-no-result-change`.
- **Audit refs:** A1-04, A1-05, A4-24, A4-28, A4-30, A7-16, A7-24, A7-36, A7-41

### KI-086 — Stored result files reference v0 module paths and old library internals

- **Problem:** The stored results are pickles of v0 classes (`AuNR_Automated_Analysis.Deconvolution_Output`,
  `Input_Object_Creation.test_spectra_fit`) holding pandas 1.3 DataFrames, and `ML_models.joblib` holds scikit-learn
  1.0 estimators that do not load on current scikit-learn (reference re-run).
- **v1 status:** `fixed-no-result-change` for the result files and DataFrames: `aunr_sma.legacy.load` maps
  `Deconvolution_Output` to `aunr_sma.results.DeconvolutionOutput` and `test_spectra_fit` to
  `aunr_sma.legacy.LegacyTestSpectraFit`, and every array loads bit-identically. `ML_models.joblib` was read once in
  the paper-era environment by `verification/legacy_extraction/extract_application2.py`, which recovered the row order
  (`aunr_sma.workflows.application2.TABLE_S2_ROW_ORDER`) and the stored CV results; v1 never unpickles scikit-learn
  objects (KI-039).
- **Audit refs:** A4-33, A7-14

### KI-087 — Performance

- **Problem:** Every `Absorption_decon(...)` loads four profile files (about 1.1 GB) although the paper uses one, each
  model evaluation rebuilds the full 1299-point spectrum, and `visualize_predictions` reloads all 44 result files for
  each of the 95 wells.
- **v0 ref:** `AAA.py:126–130`, `1444–1477`, `5813–5817`; Main cell 81.
- **v1 status:** `fixed-no-result-change` (profiles loaded once; same arithmetic).
- **Audit refs:** A1-17, A1-28, A2-11, A3-23, A5-22

---

## 5. Dead code removed in v1

No notebook that made a paper figure reaches the code below, so v1 does not port it. It remains in tag `v0.0.0`. Its
bugs are listed for completeness; none affects a published result.

### KI-088 — Unused fit variants and `full_fit` branches

- **What is removed:** 14 of the 16 `fit_*` variants in `AAA.py:1535–3860` (skew-normal, rods + spheres, AR-matrix,
  length–AR and sphere fits), the seven variants in `AAA.py:3864–4899`, `fit_bootstrap`, the `fit_type='all'` branch
  of `fit_frontend`, and four sphere and AR-matrix branches of `full_fit`. Only `fit_len_dia_correlation` and
  `fit_len_dia_correlation_rel_std` are on the paper path.
- **Why dead:** every saved `fit_frontend` call in the notebooks uses `'len_dia_correlation'` or
  `'len_dia_correlation_rel_std'`; nothing calls `full_fit`, `fit_bootstrap` or a variant directly.
- **Notable bugs they contain:** the growth-solution path of `fit_jakob_sphere_method` cannot run (`self.h12` is never
  set; SI S7 is rebuilt as described in KI-071); several branches pass arguments to the wrong parameter or lack
  required inputs; AR-matrix fits crash on NumPy ≥ 1.25; the skew-normal variance formula is wrong; `fit_bootstrap` is
  unseeded.
- **v1 status:** `removed-dead-code`.
- **Audit refs:** A2-12, A2-13, A2-14, A2-15, A2-16, A2-17, A2-18, A2-19, A2-20, A2-21, A2-22, A2-23, A2-24, A2-25,
  A2-26, A2-27, A2-28, A2-30, A3-19, A3-21, A3-24, A3-25, A3-26, A3-27, A3-28, A3-29, A3-30

### KI-089 — Unused helpers and options in `Absorption_decon`

- **What is removed:** unused helpers of `Absorption_decon` (skew-normal and AR-matrix functions, `set_baseline`,
  `calc_diameter_stdev`), the never-used `red_edge_threshold` and `smooth_spectrum=False` branches, the three unused
  profile loads, unused attributes, and the AR/sphere branches of `sim()`.
- **Notable bugs they contain:** `smooth_spectrum=False` leaves the smoothed spectrum unset; `create_ar_matrix` rounds
  `self.ars` in place; `multivariate_skewnorm` uses variance² as a scale.
- **v1 status:** `removed-dead-code`.
- **Audit refs:** A1-08, A1-18, A1-21, A1-23, A1-24, A1-25, A1-26, A1-30

### KI-090 — Unused parts of `Deconvolution_Output`, `TEM_sizes` and `Input_Object`

- **What is removed:** the unused methods of `Deconvolution_Output` (e.g. `compare_to_true_vals`, which uses an
  attribute that never exists, and `generate_true_predicted_distributions`, which always raises), the AR and sphere
  branches of `calculate_overlap`, the whole `TEM_sizes` and `Input_Object` classes, 14 unused imports in `IOC.py` and
  the `'catagory'` branch of `r_squared`. (`add_true_vals` is kept: the notebooks call it to attach true sizes.)
- **v1 status:** `removed-dead-code`.
- **Audit refs:** A4-17, A4-18, A4-19, A4-21, A4-22, A4-23, A4-24, A4-29

### KI-091 — Dead notebook cells and helpers

- **What is removed:** exploratory or broken notebook cells whose output reaches no paper item (for example Main cells
  65–68 and 94–101, most of HT-raw, App2-code cells 21–36) and the helper functions copied into four notebooks
  (`scale`, `smooth`, `scat_subtract` and others).
- **Notable problems they contain:** Main cell 65 swaps prediction and truth; hard-coded error bars in Main cells
  68/99 disagree with the current results; HT-raw holds saved errors and mislabeled wells.
- **v1 status:** `removed-dead-code`.
- **Audit refs:** A5-10, A5-11, A6-26, A6-27, A7-28, A7-33, A7-34, A7-35, A7-36, A7-39

## 6. Found while building v1

These were found while building v1 and checking it against v0 (build findings WP-CORE-…, WP-ANALYSIS-…, WP-WORKFLOWS-…
and WP-VERIFY-…; the checks are described in [docs/verification.md](verification.md)). Findings that extend an
earlier entry were merged into it instead (KI-007, KI-017, KI-019, KI-023, KI-024, KI-025, KI-027, KI-039, KI-052,
KI-064, KI-078, KI-083); the appendix maps every build finding to its entry.

### KI-092 — Current pandas parses the spectrum CSVs 1 ulp differently

- **v0 ref:** `AAA.py:189` (`pd.read_csv(self.filepath)`); HT-raw (`Nimbus_033021_full.csv`).
- **What happens:** The inputs stored in the paper's result files equal `pd.read_csv(..., float_precision='legacy')`
  bit for bit (reference re-run). pandas 3 has no legacy parser, so v1 reads the same CSVs with values that differ by
  up to 1 ulp.
- **Effect on published results:** None; the figures are drawn from the stored results. A re-fit from the CSV differs
  from one from the stored arrays by about 3e-8 relative. Extends KI-072.
- **v1 status:** `not-reproducible` (the legacy parser is not available). To reproduce a stored fit exactly, fit the
  arrays stored in the result object, as the T3 check does.
- **Audit refs:** WP-CORE-01, WP-WORKFLOWS-02

### KI-093 — Some digitised spectra are not on a 1 nm grid and are interpolated

- **v0 ref:** `AAA.py:210–229` (rounding, then `interp1d` when the spacing is not 1 nm).
- **What happens:** If the rounded wavelengths are not on a 1 nm grid, the spectrum is linearly interpolated onto one,
  with only a printed warning. 40 CSVs (mostly `Zhang_2021`) take this branch; their wavelength columns are not
  monotonic, so the fit sees an interpolation through re-ordered points.
- **Effect on published results:** None found: none of these spectra is among the fits used in Fig 2, 3i–l or 4k–l
  (the "Requejo, et al" results of Fig 3i–l come from other spectra, KI-007), and Fig 4j leaves out `Zhang_2021` by
  name.
- **v1 status:** `preserved` (same interpolation; v1 logs a warning).
- **Audit refs:** WP-CORE-06

### KI-094 — `run_fit_on_all` without an output folder fails after fitting

- **v0 ref:** Main cell 4 (`output_filepath = None` default).
- **What happens:** The save step concatenates `None` with a string, so a call without an output folder raises
  `TypeError` after the fits have run, and the result is lost.
- **Effect on published results:** None; every saved call passes a folder.
- **v1 status:** `fixed-no-result-change` (`analyze_spectrum` and `run_fit_on_all` return the result and save nothing
  when no folder is given).
- **Audit refs:** WP-CORE-07

### KI-095 — The edge-cutoff archive uses Deflate64, which Python cannot read

- **v0 ref:** dataset file `Edge_cutoff_data/edge_cutoff_data.zip` (Edge cells 16–22 read the extracted files).
- **What happens:** The 16 aggregates in the archive (6.2 GB) are compressed with Deflate64, which Python's `zipfile`
  cannot decompress; Info-ZIP `unzip` and 7-Zip can.
- **Effect on published results:** None; it only affects how the Fig 4j inputs are obtained.
- **v1 status:** `fixed-no-result-change`. `scripts/download_data.py` extracts the archive with `unzip` or 7-Zip into
  `Edge_cutoff_data/edge_cutoff_data/`, where `fig4j_edge_cutoff()` reads it.
- **Audit refs:** WP-ANALYSIS-03

### KI-096 — Narrow diameter spreads give several chi-square minima one grid step apart

- **v0 ref:** `AAA.py:828–881` (population sampled at integer diameters), `1409–1533` (5-parameter fit), `5689–5692`
  (best start by lowest χ²).
- **What happens:** The 5-parameter model evaluates the population at whole-nanometer diameters. When the fitted
  diameter SD is about one grid step or less, each neighboring diameter gives its own local minimum with a similar χ²,
  and which one the nine starts reach depends on last-digit input differences (KI-009, KI-019) that no machine
  reproduces exactly. In 31 re-fits from each stored target with added noise:
  - **Application 1 well F5:** minima at D ≈ 6.3 nm (χ²red 3.308, the stored, published fit) and 7.3 nm (3.481); the
    stored minimum wins 24 of 31 re-fits.
  - **Zhang_2021_Figure_S2_Red (red cutoff):** minima one diameter step apart from 27.4 to 30.4 nm (ρ at its unchecked
    bound, KI-012); the stored fit wins 29 of 31 re-fits although another minimum is lower.
- **Effect on published results:** Fig 3a–b at well F5 only: a re-fit can move its length mean 33.9 → 39.1 nm and
  length SD 5.5 → 6.4 nm, one contour band in a narrow wedge of panels a and b (about 3 % of the contoured area).
  Zhang_2021 appears in no figure. Other narrow fits may behave the same way.
- **v1 status:** `preserved`.
- **Audit refs:** WP-VERIFY-01

### KI-097 — SI S5 compares two different recorded synthesis conditions (likely a robot glitch)

- **v0 ref:** `NaBH4_in_diglyme_experiments_2.ipynb` cells 11–12; dataset folder `NaBH4_in_diglyme_experiments_2/`.
- **What happens:** The published S5 plots 06/24/2021 well D12 (fresh NaBH4 stock) against 06/25/2021 well F5 (one day
  old), whose recorded synthesis conditions differ. The two spectra are virtually identical, which likely reflects a
  robotic error (the wells did not receive what the plate map records), so the recorded reagent amounts for these runs
  cannot be relied on. The conclusion (NaBH4 in diglyme is stable for at least 24 h) is consistent with our manual
  experiments.
- **Effect on published results:** SI S5 only.
- **v1 status:** `changed`. v1 draws S5 (`nabh4.si_s5_data`) from two manual syntheses of one recipe, `020420b` (fresh
  NaBH4 in diglyme) and `021120c` (a fresh dilution of a 7-day-old stock), from
  `Lab_Experiments_And_Visualization/all_data_071621.csv`, min-max normalized over 450–1050 nm.
- **Audit refs:** WP-VERIFY-02

### KI-098 — The sphere profiles hold empty and negative cells; their "diameter" is the long axis

- **v0 ref:** `AAA.py` L130 (`self.sphere_profiles` from `sphere_profiles_091321.joblib`), L3057–3071
  (`fit_jakob_sphere_method`), L3370–3479 (`fit_spheres_distributions`).
- **What happens:** Of the 637 spectra in the 7 × 91 grid of spheroids (aspect ratio 1.0–1.6, diameter 10–100 nm),
  124 are not usable over 401–1300 nm: 82 hold only zeros and 42 have negative absorption (`si_extra.valid_sphere_cells`
  passes 513). The failures concentrate below a long axis of 16–18 nm and worsen with decreasing size. Compared with
  the smallest valid spectrum scaled to the particle's volume, cells at 15–17 nm are within 5–15% of the expected
  plasmon; at 12–15 nm the 400–500 nm region turns negative and the peak falls to 20–85% of the expected value; at
  10–13 nm the whole spectrum is negative, with up to 18 times the expected magnitude. The rod profiles fail in the
  same way only for the smallest rods: 48 of the 10,754 simulated rods, all 10–21 nm long and 5–12 nm in diameter,
  have negative absorption. The failures therefore track the particle's overall size (largest dimension below about
  20 nm) rather than its shape, which likely reflects a numerical limit of the simulations for particles much smaller
  than the wavelength. The grid's "diameter" is the particle's **long** axis: at equal diameter, the integrated
  absorption falls with aspect ratio, as for a volume ∝ D³/AR².
- **Effect on published results:** None. Only v0's dead sphere-fit variants read the sphere profiles (KI-088). The
  broken rod cells carry little weight in realistic populations: for the TEM rods of the 05/26/2021 samples, 4.5% of
  the population falls on them and the spectrum at 790 nm and beyond changes by 0.24% of its peak; the paper's 6 nm
  diameter bound and 790 nm window keep the published fits further from them. v1's SI S7 rebuild (KI-071) fills the
  18 isolated invalid sphere cells (both neighbors at the same aspect ratio valid) with the volume-scaled mean of their
  neighbors and discards the other invalid cells.
- **v1 status:** `documented-only`.
- **Audit refs:** WP-VERIFY-03

### KI-099 — Application 2's TEM labels use only the rods inside the simulated size range

- **v0 ref:** `Application_2_code.ipynb` cell 1 (reads `Nimbus_070721_labeled_HT_Run.csv`); the labels have no
  generating code (KI-066).
- **What happens:** Application 2 trains models from reagent volumes to sizes on two kinds of labels: AuNR-SMA
  predictions for 43 wells of the unlabeled HT run and TEM measurements for 30 validation samples. AuNR-SMA can only
  describe rods inside the simulated size range (length 10–500 nm, diameter 5–50 nm), so the TEM labels were
  computed from the rods inside the same range (length > 10 nm, 5 nm < diameter < 50 nm). This keeps the two kinds
  of labels consistent. The rule reproduces all 30 TEM labels from the TEM files to within 5e-9 (v1 check). It
  leaves out 544 of the 39,193 measured rods (1.4%): 527 below the lower bounds and 17 aggregates 50 nm or wider.
  Per sample, 0.6–3.3% of the rods are left out, except `D1_Post_Clean` (14.5%: 49 small particles and 3
  aggregates).
- **Effect on published results:** Defines the TEM labels behind Tables S1–S2 and Fig 3e–h. The Fig 2 validation
  scores 19 of these samples against every measured rod (KI-025), which describes the whole sample, so the two
  truths differ slightly for the same samples.
- **v1 status:** `preserved` (Application 2 reads the stored labels). `aunr_sma.datasets.validation_set` gives every
  measured rod, as the Fig 2 validation does.
- **Audit refs:** WP-VERIFY-04

---

## Appendix: audit ID → KI entry

Every audit finding (A1-01 … A7-42) and every finding of the v1 build (WP-…) is listed with the entry or entries that
cover it.

<!-- APPENDIX -->
| Audit | KI | Audit | KI | Audit | KI | Audit | KI |
|---|---|---|---|---|---|---|---|
| A1-01 | KI-001 | A3-02 | KI-001 | A4-28 | KI-085 | A7-02 | KI-040 |
| A1-02 | KI-006 | A3-03 | KI-001 | A4-29 | KI-029, KI-090 | A7-03 | KI-041 |
| A1-03 | KI-007 | A3-04 | KI-003, KI-048 | A4-30 | KI-023, KI-083, KI-085 | A7-04 | KI-041, KI-053 |
| A1-04 | KI-085 | A3-05 | KI-002, KI-083 | A4-31 | KI-001 | A7-05 | KI-039 |
| A1-05 | KI-078, KI-085 | A3-06 | KI-004, KI-047 | A4-32 | KI-036 | A7-06 | KI-053 |
| A1-06 | KI-078 | A3-07 | KI-016 | A4-33 | KI-086 | A7-07 | KI-051 |
| A1-07 | KI-005, KI-048 | A3-08 | KI-017 | A4-34 | KI-026 | A7-08 | KI-068 |
| A1-08 | KI-089 | A3-09 | KI-021 | A4-35 | KI-084 | A7-09 | KI-068 |
| A1-09 | KI-080 | A3-10 | KI-012 | A4-36 | KI-076 | A7-10 | KI-052 |
| A1-10 | KI-078 | A3-11 | KI-012, KI-016 | A4-37 | KI-023 | A7-11 | KI-054 |
| A1-11 | KI-078 | A3-12 | KI-011 | A4-38 | KI-019 | A7-12 | KI-055 |
| A1-12 | KI-005 | A3-13 | KI-010 | A5-01 | KI-033 | A7-13 | KI-039 |
| A1-13 | KI-004 | A3-14 | KI-009 | A5-02 | KI-017, KI-046 | A7-14 | KI-086 |
| A1-14 | KI-078 | A3-15 | KI-009 | A5-03 | KI-002 | A7-15 | KI-072 |
| A1-15 | KI-078, KI-079 | A3-16 | KI-008 | A5-04 | KI-001 | A7-16 | KI-085 |
| A1-16 | KI-038, KI-075, KI-076 | A3-17 | KI-044 | A5-05 | KI-028 | A7-17 | KI-066 |
| A1-17 | KI-074, KI-087 | A3-18 | KI-020 | A5-06 | KI-032, KI-050 | A7-18 | KI-067, KI-068 |
| A1-18 | KI-079, KI-089 | A3-19 | KI-088 | A5-07 | KI-031 | A7-19 | KI-059, KI-068 |
| A1-19 | KI-078 | A3-20 | KI-018 | A5-08 | KI-049, KI-060, KI-064 | A7-20 | KI-042 |
| A1-20 | KI-014 | A3-21 | KI-088 | A5-09 | KI-064 | A7-21 | KI-042, KI-064 |
| A1-21 | KI-089 | A3-22 | KI-018 | A5-10 | KI-068, KI-091 | A7-22 | KI-064, KI-084 |
| A1-22 | KI-018 | A3-23 | KI-087 | A5-11 | KI-091 | A7-23 | KI-042 |
| A1-23 | KI-089 | A3-24 | KI-088 | A5-12 | KI-034 | A7-24 | KI-085 |
| A1-24 | KI-089 | A3-25 | KI-088 | A5-13 | KI-034 | A7-25 | KI-081 |
| A1-25 | KI-089 | A3-26 | KI-088 | A5-14 | KI-077 | A7-26 | KI-067 |
| A1-26 | KI-089 | A3-27 | KI-088 | A5-15 | KI-026 | A7-27 | KI-059 |
| A1-27 | KI-038 | A3-28 | KI-088 | A5-16 | KI-035 | A7-28 | KI-091 |
| A1-28 | KI-080, KI-087 | A3-29 | KI-088 | A5-17 | KI-076 | A7-29 | KI-074 |
| A1-29 | KI-076 | A3-30 | KI-088 | A5-18 | KI-024 | A7-30 | KI-075 |
| A1-30 | KI-089 | A3-31 | KI-015 | A5-19 | KI-070 | A7-31 | KI-067 |
| A1-31 | KI-010 | A3-32 | KI-035, KI-077 | A5-20 | KI-058, KI-075 | A7-32 | KI-059 |
| A1-32 | KI-019 | A3-33 | KI-073 | A5-21 | KI-074 | A7-33 | KI-091 |
| A1-33 | KI-019 | A3-34 | KI-049 | A5-22 | KI-087 | A7-34 | KI-075, KI-091 |
| A1-34 | KI-072 | A3-35 | KI-037 | A5-23 | KI-081 | A7-35 | KI-091 |
| A1-35 | KI-008 | A3-36 | KI-060, KI-061, KI-062, KI-063, KI-064 | A5-24 | KI-016 | A7-36 | KI-085, KI-091 |
| A2-01 | KI-013 | A3-37 | KI-081 | A5-25 | KI-068 | A7-37 | KI-068 |
| A2-02 | KI-010 | A3-38 | KI-013 | A6-01 | KI-069 | A7-38 | KI-084 |
| A2-03 | KI-009 | A3-39 | KI-014, KI-047 | A6-02 | KI-069 | A7-39 | KI-091 |
| A2-04 | KI-035 | A3-40 | KI-009 | A6-03 | KI-067, KI-071 | A7-40 | KI-064 |
| A2-05 | KI-015 | A4-01 | KI-022 | A6-04 | KI-038, KI-056 | A7-41 | KI-085 |
| A2-06 | KI-009, KI-021 | A4-02 | KI-023 | A6-05 | KI-027 | A7-42 | KI-002, KI-043 |
| A2-07 | KI-044 | A4-03 | KI-023 | A6-06 | KI-061 | WP-CORE-01 | KI-092 |
| A2-08 | KI-012, KI-045 | A4-04 | KI-023 | A6-07 | KI-062 | WP-CORE-02 | KI-007 |
| A2-09 | KI-008 | A4-05 | KI-023 | A6-08 | KI-001 | WP-CORE-03 | KI-007 |
| A2-10 | KI-008 | A4-06 | KI-069 | A6-09 | KI-001 | WP-CORE-04 | KI-078 |
| A2-11 | KI-087 | A4-07 | KI-073, KI-075 | A6-10 | KI-063 | WP-CORE-05 | KI-017 |
| A2-12 | KI-088 | A4-08 | KI-076 | A6-11 | KI-037 | WP-CORE-06 | KI-093 |
| A2-13 | KI-088 | A4-09 | KI-076 | A6-12 | KI-036 | WP-CORE-07 | KI-094 |
| A2-14 | KI-088 | A4-10 | KI-025 | A6-13 | KI-062, KI-068 | WP-CORE-08 | KI-019 |
| A2-15 | KI-088 | A4-11 | KI-024 | A6-14 | KI-062, KI-068 | WP-ANALYSIS-01 | KI-025 |
| A2-16 | KI-088 | A4-12 | KI-024, KI-082 | A6-15 | KI-062 | WP-ANALYSIS-02 | KI-023 |
| A2-17 | KI-088 | A4-13 | KI-082 | A6-16 | KI-068 | WP-ANALYSIS-03 | KI-095 |
| A2-18 | KI-088 | A4-14 | KI-079 | A6-17 | KI-062, KI-067 | WP-ANALYSIS-04 | KI-027 |
| A2-19 | KI-088 | A4-15 | KI-082 | A6-18 | KI-069 | WP-ANALYSIS-05 | KI-023 |
| A2-20 | KI-071, KI-088 | A4-16 | KI-020 | A6-19 | KI-076 | WP-ANALYSIS-06 | KI-024 |
| A2-21 | KI-088 | A4-17 | KI-090 | A6-20 | KI-023 | WP-WORKFLOWS-01 | KI-064 |
| A2-22 | KI-088 | A4-18 | KI-090 | A6-21 | KI-024 | WP-WORKFLOWS-02 | KI-092 |
| A2-23 | KI-088 | A4-19 | KI-076, KI-090 | A6-22 | KI-081 | WP-WORKFLOWS-03 | KI-052 |
| A2-24 | KI-088 | A4-20 | KI-030 | A6-23 | KI-066, KI-081 | WP-WORKFLOWS-04 | KI-083 |
| A2-25 | KI-088 | A4-21 | KI-090 | A6-24 | KI-060 | WP-WORKFLOWS-05 | KI-039 |
| A2-26 | KI-088 | A4-22 | KI-090 | A6-25 | KI-075 | WP-VERIFY-01 | KI-096 |
| A2-27 | KI-088 | A4-23 | KI-090 | A6-26 | KI-091 | WP-VERIFY-02 | KI-097 |
| A2-28 | KI-088 | A4-24 | KI-085, KI-090 | A6-27 | KI-091 | WP-VERIFY-03 | KI-098 |
| A2-29 | KI-014, KI-047 | A4-25 | KI-029, KI-083 | A6-28 | KI-020 | WP-VERIFY-04 | KI-099 |
| A2-30 | KI-088 | A4-26 | KI-029 | A6-29 | KI-058 |  |  |
| A3-01 | KI-001 | A4-27 | KI-083 | A7-01 | KI-039 |  |  |
<!-- /APPENDIX -->
