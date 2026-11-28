# Known issues in the v0 manuscript code

This file lists the bugs, quirks, reproducibility hazards and paper/code differences found when the manuscript code
(tag `v0.0.0`) was audited for the v1 refactor. The code accompanies:

> S. P. Gleason *et al.*, "Automated Gold Nanorod Spectral Morphology Analysis Pipeline", *ACS Nano* **2024**, 18,
> 34646–34655. <https://doi.org/10.1021/acsnano.4c09753>

**Policy.** The published numbers and figures were produced by v0, including everything described here. v1 must give
the same results, so it keeps every behaviour that shapes a published number, on purpose, and does not fix it. v1
changes only what cannot change a result (file paths, plotting side effects, library API changes), and it drops code
that no paper figure used. If you change a behaviour listed in §1, you are changing the method: expect numbers that
differ from the paper. The one exception, by the author's decision, is SI S5, which v1 draws from other samples than
the published figure (KI-097, status `changed`).

## How to read this file

- **IDs** (`KI-001`, …) are stable. New findings get new IDs; IDs are never reused or renumbered.
- **v0 ref**: `file:line` at tag `v0.0.0`, or notebook + cell. Cell numbers are 0-based positions in the notebook's
  list of cells, not execution counts.
- **v1 status** (the v1.0.0 design):
  - `preserved`: v1 reproduces the behaviour deliberately.
  - `removed-dead-code`: no notebook that made a paper figure reaches this code, so v1 drops it. It stays in `v0.0.0`.
  - `not-reproducible`: the item cannot be regenerated from the repository and the dataset.
  - `documented-only`: nothing to port (paper wording, provenance, notebook state); recorded so readers know.
  - `fixed-no-result-change`: a pure portability or robustness fix that cannot change any number.
  - `changed`: by the author's decision, v1 departs from the published result; the entry says what v1 does instead.
- **Audit refs**: IDs of the internal audit findings (A1-… to A7-…) and of the findings made while building v1
  (WP-CORE-…, WP-ANALYSIS-…, WP-WORKFLOWS-…) merged into the entry. The appendix maps every ID to its entry.
- **Evidence.** Each entry says how it was checked. Numbers that come from an audit's or the reference re-run's own
  measurements name their source ("A5", "reference re-run"). The reference re-run is v0, unmodified, executed in a
  recreated paper-era environment (Python 3.7, NumPy 1.21.5, pandas 1.3.5, SciPy 1.7.3, scikit-learn 1.0.2). Claims
  that could not be checked against the v0 snapshot or the dataset are marked **unverified**. Checks made while
  building v1 name their tier (T1–T4, described in [docs/verification.md](docs/verification.md)).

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
  tested cutoff in the edge-cutoff study) and the 5-parameter model is fitted.
- **Restart**: one of the nine fits from different initial guesses that each procedure runs.
- **PAPER FILES**: the dataset folder `PAPER FILES 790 nm on processed/`, which holds the validation results behind
  Fig 2. **41-sample set**: the validation spectra of Fig 2e–h.
- Folder names refer to the project dataset on Google Drive (see `README.md`).

## Index

<!-- INDEX -->
**§1 Behaviours that shape published results**

| ID | Title | v1 status |
|---|---|---|
| KI-001 | The 795 nm peak gate is applied after fitting, differently per figure | `preserved` |
| KI-002 | Fig 3a–d (Application 1) applies no completeness or 795 nm check | `preserved` |
| KI-003 | Completeness (FWHM on the red edge) is tested only after fitting | `preserved` |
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
<!-- /INDEX -->

---

## 1. Behaviours that shape published results (preserved in v1)

### KI-001 — The 795 nm peak gate is applied after fitting, differently per figure

- **v0 ref:** Main cell 4 (`run_fit_on_all`: skip if `longitudinal_peak_wavelength < red_edge_cuttoff`, i.e. < 790);
  post-hoc gates in Main cell 55 (`>= cutoff+5`), Main cell 39, Edge cell 16 and Flow cell 6 (`> 795`), Flow cell 18
  (`> 790`).
- **What happens:** The design, confirmed by the author, is: analyse a spectrum only if its longitudinal peak lies above
  795 nm, and fit it from 790 nm on (from 650 nm in the 650 nm procedure), so at least 5 nm of data lie between the
  cutoff and the peak. The 790 nm truncation is implemented exactly (inclusive). The 795 nm gate is not applied when
  fitting: `run_fit_on_all` skips only peaks below 790 nm, so spectra with peaks from 790 to 795 nm are fitted and
  saved. The 795 nm gate is applied later, in each analysis notebook, and written differently:

  | Figure | Post-hoc peak gate |
  |---|---|
  | Fig 2e–h and the 41-sample overlap statistics; Fig 4b, d, e examples (Main cell 55) | `>= 795` |
  | Fig 3i–l (Main cell 39); Fig 4j (Edge cell 16); Fig 4l "Multiple Fits" (Flow cell 6) | `> 795` |
  | Fig 4k "Red Cutoff" bar (Flow cell 18) | `> 790` |
  | Fig 3a–d (Main cells 79–106) | none (KI-002) |
  | Published Fig 2i, Fig 4k "Blue Cutoff", Fig 4l "One Fit", SI S3 | unknown: code not in the repo (KI-061) |

  The two stages also measure the peak differently. At fit time it is the first `find_peaks` peak of the normalised,
  smoothed spectrum (≥ 401 nm) found by `guess_AR`. Post hoc it is the arg-max of a Savitzky–Golay re-smoothing of the
  raw, min-subtracted `inputted_spectrum` over the whole recorded range. The two agree whenever the longitudinal peak is
  the global maximum, which screening already requires (KI-005).
- **Effect on published results:** None found. In the Fig 2 set (checked against Main cell 55's output), six fitted
  spectra have peaks of 790–795 nm (A1 re-implementation of the constructor). Four (Chang_2018_Figure_2_Orange 790 nm,
  Tong_2017_Figure_S1_Blue 792, Katherinne_Requejo_2018_Figure_6_Yellow 793, Wei_2021_Figure_4f_Pink 794) are dropped
  as "too close to threshold": these are the paper's "four … too high in energy". The one at exactly 795 nm
  (Katherinne_Requejo_2017_Figure_1B_Orange_2) passes `>=` but is dropped for its diameter, so `>=` and `>` give the
  same 41 samples. The sixth (Lai_2014_Figure_2D_Blue, 794 nm) has no true values. In Fig 4k the `> 790` gate admits
  three extra objects, all failed fits with no overlap, so the bar is unchanged (A6). Fig 3a–d: see KI-002.
- **v1 status:** `preserved`. The fit-time gate (< 790 nm → skip) and the post-hoc gate stay separate steps; the
  threshold (`config.PEAK_THRESHOLD_NM`) and its inclusivity are parameters, set per figure as in the table.
- **Audit refs:** A1-01, A3-01, A3-02, A3-03, A4-31, A5-04, A6-08, A6-09

### KI-002 — Fig 3a–d (Application 1) applies no completeness or 795 nm check

- **v0 ref:** Main cells 79–84 (`visualize_predictions`), 90, 102–106.
- **What happens:** The Fig 3a–d path takes every non-failed fit in `Nimbus_033021_fits/` and applies neither the
  completeness test (KI-003) nor any 795 nm gate. The fits themselves passed only the fit-time gate (peak ≥ 790 nm).
- **Effect on published results:** None. Checked on the stored files: all 44 Application 1 fits pass both post-hoc
  tests exactly as written in Main cell 55 (lowest post-hoc peak 800 nm, well A4; the last point of every fit-window
  spectrum is ≤ 0.27). Applying the Fig 2 filters would not change the plotted wells.
- **v1 status:** `preserved` (the Application 1 workflow applies no post-hoc gate, as in v0).
- **Audit refs:** A3-05, A5-03, A7-42

### KI-003 — Completeness (FWHM on the red edge) is tested only after fitting

- **v0 ref:** Main cells 39 and 55, Edge cells 8 and 16, Flow cells 3, 6 and 18 (`smoothed_spectrum[-1] < 0.5`);
  `smoothed_spectrum` is filled by `fit_frontend` (`AAA.py:5740`).
- **What happens:** Completeness is not part of the fitting procedure. Spectra that end before half maximum are fitted
  and saved, then dropped by the analysis notebooks. The array tested is the smoothed spectrum after truncation to the
  fit window and re-normalisation to that window (minimum 0, maximum 1), so "half maximum" is relative to the window,
  not to the whole spectrum. In the red-cutoff runs (Fig 4k red bar, `rebaseline_spectrum=False`) the same test runs on
  a spectrum that was not re-normalised to the window.
- **Effect on published results:** Defines which spectra count as incomplete (12 literature spectra in the Fig 2 set,
  matching the paper; checked against Main cell 55's output).
- **v1 status:** `preserved` (same array, same threshold, applied post hoc).
- **Audit refs:** A3-04

### KI-004 — The baseline switch looks only blue of the peak and rounds with NumPy

- **v0 ref:** `AAA.py:424–471` (`find_longitudinal_threshold`, sets `blue_threshold`); Main cell 4
  (`blue_threshold <= 0.02` → 650 nm procedure, `>= 0.02` → 790 nm procedure).
- **What happens:** The SI describes the switch as "minimum point on the red edge" versus "between the two peaks".
  The code, on the screening object (`min_longitudinal_threshold=0.001`), sets `blue_threshold = 0.001` if any smoothed
  point at indices 1 … peak is below 0.001, and otherwise `round(min(spectrum[0:peak]) + 0.01, 2)`. The red side is
  never compared with the blue side. In effect, the 650 nm procedure is chosen when the minimum anywhere blue of the
  longitudinal peak (from 401 nm) is below about 1.5 % of the peak height. Details that matter: index 0 is skipped by
  the < 0.001 loop; `round` acts on `np.float64`, which rounds 0.015 to 0.02 and 0.025 to 0.02 where Python floats give
  0.01 and 0.03 (checked); a value of exactly 0.02 satisfies both branches and takes the first (650 nm).
- **Effect on published results:** Decides the procedure for every spectrum. A1 re-implemented the rule and matched
  the stored route for 75 of 75 fitted and 141 of 141 skipped validation spectra. Two spectra lie within 0.0012 of the
  boundary (Zhang_2014_Figure_4_Blue, Zhang_2021_Figure_S1b_Red), and no spectrum falls where NumPy and Python rounding
  differ (A1 measurements). Converting the values to Python floats would make a route flip possible.
- **v1 status:** `preserved` (NumPy float64 operands kept).
- **Audit refs:** A1-13, A3-06

### KI-005 — Screening is stricter than "longitudinal lower than transverse"

- **v0 ref:** `AAA.py:538–637` (`guess_AR`), `AAA.py:279–283` (`bad_spectrum`), `AAA.py:191–235, 701–755`
  (normalisation and smoothing).
- **What happens:** A spectrum is rejected unless the longitudinal peak found by `guess_AR` has intensity exactly 1.0
  in the smoothed spectrum normalised over the *full recorded range*, before points below 401 nm are dropped. The
  longitudinal peak must therefore be the global maximum of everything recorded, including UV absorption below 401 nm,
  not merely higher than the transverse peak. `guess_AR` takes the *first* `find_peaks` peak (height 0.15, distance
  50, width 20) red of the transverse peak. If there is none and the remaining maximum is exactly 1, it uses the global
  maximum even when that is the last recorded point of an incomplete spectrum (e.g. Chang_2018_Figure_3_Pink: 1288 nm,
  AR guess 9.14). The AR guess, (λ_peak − 420)/95, seeds the diameter initial guesses (KI-008).
- **Effect on published results:** Defines which spectra are screened out and the initial guesses. Incomplete spectra
  that pass screening are removed later by KI-003.
- **v1 status:** `preserved`.
- **Audit refs:** A1-07, A1-12

### KI-006 — The first data row of most spectrum CSVs is read as a column header

- **v0 ref:** `AAA.py:189` (`pd.read_csv(self.filepath)`).
- **What happens:** `read_csv` infers a header row. 251 of the 255 CSVs in `All Spectra Corrected 11_23/` start with a
  numeric row (checked), so their first data point is silently dropped (a file starting at 403 nm is analysed from
  404 nm). Only `Long Rod`, `Short_Rod_Wang`, `Xingchen_2` and `Katherinne_Requejo_2018_Figure_6_Red` have a real
  header.
- **Effect on published results:** The stored inputs and fits reflect the dropped row. Routes and peak positions do not
  depend on it (A1 re-ran the screening without the header: 0 of 216 classifications changed). The effect on fitted
  values is expected to be negligible, because the blue end is cut off anyway (**unverified**).
- **v1 status:** `preserved`.
- **Audit refs:** A1-02

### KI-007 — Sample names stop at the first "." in the path; results overwrite each other

- **v0 ref:** `AAA.py:194–201`; output names in Main cell 4 (`joblib.dump(…, out + prefix + name + suffix)`).
- **What happens:** The sample name is built by walking back from the first "." anywhere in the file path to the
  previous "/" or "\\". It is the key used to join true sizes and TEM files and to name the saved result. A "." in a
  folder name, or a second "." in a file name, gives a wrong name, and the failure is silent. In the unlabeled
  literature tree, 10 author folders contain a "." (e.g. `Li et al. Seedless synthesis …`), and the `pineda` folder
  holds file names such as `Rafael_del_Cano_2019_Figure_8B_7.1.csv`. v0 therefore named results "Li et al",
  "Zhang et al", "Catherine J", "Rafael_del_Cano_2019_Figure_8B_7" and so on; these names appear in Main cell 39's
  output. Results with the same name and procedure were saved to the same file, each overwriting the previous one.
- **Effect on published results:** Fig 3i–l. Checked on the dataset as distributed: of the 501 spectra that Main cell
  12 processes, 229 get a wrong name, and 213 of those share one of 16 names, so the 501 inputs map to only 304
  distinct names. Only the last-written result per name and procedure survives. Of the 64 spectra in Fig 3i–l, 9 carry
  such a shared name; the other spectra of those groups are missing from the figure instead of being analysed. The
  validation spectra (Fig 2) are not affected: their paths contain no extra ".". A data folder whose path contains "."
  (e.g. `./data`) would break every name. The overwriting was confirmed on the stored files while building v1: of the
  34 inputs named "Samal et al", the stored result is `Akshaya_Samal_2009_Figure_8B_Yellow`, the last one processed.
  When no separator precedes the first ".", v0's walk back wraps around to the end of the string and returns a garbled
  name; no paper input reaches this case.
- **v1 status:** `preserved` (the stored results and Fig 3i–l depend on v0's names). v1 applies the rule to the path
  below an input root (`root`; by default the file's own folder), so a "." in the user's parent folders no longer breaks
  names, while the dotted folders of the unlabeled literature tree still give v0's names; `run_batch` logs a warning
  listing inputs that share a name. A name never wraps around the start of the path (`fixed-no-result-change`). A run
  that derived names differently could give Fig 3i–l more spectra than the paper.
- **Audit refs:** A1-03, WP-CORE-02, WP-CORE-03

### KI-008 — Initial guesses and bounds

- **v0 ref:** `AAA.py:4999–5008` (4-parameter guesses), `5078–5087` (5-parameter), `5150`, `5167–5168` (bounds),
  `5175` (`check_x0s`), `5207–5216` (`low_ar`, `high_ar`).
- **What happens:** Nine restarts per fit.
  - 5-parameter model, `[L, σL, D, σD, ρ]`: L ∈ {50, 100, 150} nm, σL = {5, 10, 20} % of L,
    D = `round(L / AR_guess, 2)`, σD = D × {0.1, 0.1, 0.2}, ρ = 0.4. Bounds
    `([12, 1, 6, 0.5, 0.2], [180, 50, 50, 20, 0.8])`.
  - 4-parameter model, `[L, D, rel, ρ]` with σL = rel·L and σD = rel·D: rel ∈ {0.05, 0.1, 0.2}. Bounds
    `([12, 6, 0.025, 0.2], [180, 45, 0.4, 0.8])`.
  - `round` acts on `np.float64` (NumPy rounding); a conversion to Python floats could change a guess at a tie. The σD
    guesses are not rounded (e.g. `2.3280000000000003`).
  - A guess outside the bounds is recorded as `[x0, 'X0 outside of bounds']` with χ² 10000 and is not fitted.
  - The default `bounds` in the fit methods' signatures (e.g. `[15, 1, 10, …]`) are never used, and `low_ar`/`high_ar`
    are printed but do not affect these bounds. The fit methods' docstrings describe other parameter layouts.
- **Effect on published results:** Defines the starting points. The SI states 10–20 % (KI-044).
- **v1 status:** `preserved`.
- **Audit refs:** A1-35, A2-09, A2-10, A3-16

### KI-009 — Optimiser: implicit SciPy defaults; over 200 evaluations counts as failure

- **v0 ref:** `AAA.py:1515–1533`, `1918–1935` (`curve_fit`, `except RuntimeError`), `5669–5670`.
- **What happens:** `curve_fit(model, wavelengths, spectrum, sigma=0.01, maxfev=200, bounds=…, p0=x0)`. With bounds
  SciPy uses the TRF method, a 2-point finite-difference Jacobian and ftol = xtol = gtol = 1e-8; `maxfev` counts model
  evaluations excluding the Jacobian probes. A restart that has not converged after 200 evaluations raises
  `RuntimeError`, which becomes the string `'runtime error'` and is treated like a bound hit (rejected). Other errors
  (non-finite residuals, an infeasible guess) are not caught and stop the batch. `sigma=0.01` scales the residuals by
  100; it cancels at the exact minimum but changes termination and the covariance.
- **Effect on published results:** Defines which restarts survive. The iteration count depends on SciPy's TRF
  implementation, so another SciPy version can move a restart across the 200-evaluation limit. A2 measured, on a model
  with bit-identical outputs, that trajectories diverge from the first TRF step between SciPy 1.10.1 and 1.18.1 and
  that final parameters differ by up to 8e-5 relative. The reference re-run of the stored results in a paper-era
  environment saw no accept/reject decision flip in 230 re-fits, although single restarts differed a lot.
- **v1 status:** `preserved` (same arguments, passed explicitly; same sentinel string).
- **Audit refs:** A2-03, A2-06, A3-14, A3-15, A3-40

### KI-010 — Reported statistics come from the last model evaluation, not the optimum

- **v0 ref:** `AAA.py:1477, 1501, 1524` (5-parameter), `1886, 1910, 1927` (4-parameter).
- **What happens:** The model function writes `self.population_matrix` and `self.reduced_chi` on every call. After
  `curve_fit` returns, the stored population, the χ² used to pick the best restart, and the size statistics derived
  from the population are those of the *last* evaluation. That is usually a finite-difference probe: the optimum with
  the last parameter (the correlation) perturbed by about 1.5e-8 relative.
- **Effect on published results:** About 1e-8 relative on every reported statistic (reference re-run: stored
  population vs population at the optimum, Long Rod and B2_Post_Clean). Tiny, but it ties exact values to SciPy
  internals.
- **v1 status:** `preserved` (v1 records the last-evaluated population and χ², as v0 does).
- **Audit refs:** A1-31, A2-02, A3-13

### KI-011 — The "best" restart is an arg-min over χ² values that are often tied

- **v0 ref:** `AAA.py:5689–5692`.
- **What happens:** Most restarts converge to the same minimum with χ² equal to about 1e-7 relative or better. In
  Main cell 22, four restarts agree to 9 digits; in Main cell 24 all nine agree to about 1e-7 while their mean lengths
  span 87.060–87.096 nm. The arg-min takes the first smallest value, so tiny numerical differences select another
  restart.
- **Effect on published results:** About 1e-4 relative (0.04 nm in Main cell 24). In the reference re-run the selected
  restart differed from the stored one in about half of the spectra, with the winning values agreeing to about 1e-6.
- **v1 status:** `preserved` (same rule). Comparisons with stored results accept a different restart if it is tied.
- **Audit refs:** A3-12

### KI-012 — The bound-hit test cannot see rel-SD = 0.025 and skips the correlation

- **v0 ref:** `AAA.py:5655–5662` (test), `5150` (4-parameter bounds).
- **What happens:** A restart is rejected if `round(p, 2)` equals a lower or upper bound for any parameter except the
  last one (the correlation is skipped by design, `len(bounds[0]) - 1`), or if χ²red > 200. Rounding to two decimals
  can never equal the relative-SD lower bound 0.025, so restarts pinned there are accepted. Restarts pinned at a
  correlation of 0.2 or 0.8 are accepted too.
- **Effect on published results:** Checked on PAPER FILES ("with true vals" and "Fit Uncertian") and the Application 1
  fits (597 accepted 4-parameter restarts): one accepted best fit sits at rel = 0.025000,
  Gallagher_2020_Figure_S11a_Green (χ²red 133.9), and that spectrum is dropped from Fig 2 as incomplete. No effect on
  Fig 2, 3a–d or 4k–l. Checked with the complete dataset: none of the 97 unlabeled literature fits that pass Main
  cell 39's filters (Fig 3i–l) and none of the members of the 16 edge-cutoff aggregates (Fig 4j) has a best fit at
  rel = 0.025, so Fig 3i–l and 4j are not affected either. A correlation at a bound is common: 52 of the 64 fits
  plotted in Fig 3i–l, and 34 of the 41 members of the 790 nm aggregate, have a best-fit correlation within 1e-4 of 0.2
  or 0.8.
- **v1 status:** `preserved`.
- **Audit refs:** A2-08, A3-10, A3-11

### KI-013 — The 4- and 5-parameter models normalise the simulated spectrum differently

- **v0 ref:** `AAA.py:1480–1481` (5-parameter) vs `1889–1890` (4-parameter).
- **What happens:** The 4-parameter model rescales the simulated spectrum so that its maximum *inside the fit window*
  is 1. The 5-parameter model does not (the line is commented out): its spectrum keeps the normalisation over the full
  401–1699 nm simulation (KI-014), so its maximum in the window is below 1 whenever the simulated global maximum lies
  outside the window. The measured spectrum is always normalised to 1 inside the window. The SI does not describe this
  difference.
- **Effect on published results:** This is the model behind every 5-parameter result (650 nm stage 2 and all 790 nm
  fits). Harmonising the two models would change results; the size of the change per spectrum is unknown (small when
  the simulated longitudinal peak dominates).
- **v1 status:** `preserved`.
- **Audit refs:** A2-01, A3-38

### KI-014 — Simulated spectra: full-range normalisation, fit-window baseline

- **v0 ref:** `AAA.py:1109–1116` (`create_spectrum_bivariate_longitudinal`).
- **What happens:** The mixture spectrum (single-particle spectra weighted by the population) is divided by its maximum
  over 401–1699 nm. With `simulation_baseline=True` (650 nm procedure), the minimum of the simulated spectrum over the
  *fit window* (650 nm to the red end of the measured spectrum) is subtracted, the result is divided again by its
  full-range maximum, and only then sliced to the window. The SI describes subtracting "the minimum of the region
  between the transverse and longitudinal" peaks. The two differ when the simulated red tail falls below the inter-peak
  minimum, or when that minimum lies below 650 nm.
- **Effect on published results:** It is the v0 model; every fit depends on it.
- **v1 status:** `preserved`.
- **Audit refs:** A1-20, A2-29, A3-39

### KI-015 — Re-baselining overwrites the spectrum; stage 2 reuses it

- **v0 ref:** `AAA.py:1445–1447`, `1848–1850`; Main cell 4.
- **What happens:** With `rebaseline_spectrum=True`, each fit min-subtracts and max-normalises `self.smoothed_intens`
  in place before calling `curve_fit`. The 650 nm procedure runs the 4- and then the 5-parameter fit on the same
  object, so stage 2 receives the already re-baselined spectrum. The operation is exactly idempotent. The exception:
  if no initial guess lies inside the bounds, no fit runs and the stored `smoothed_spectrum` is not re-baselined.
- **Effect on published results:** None, unless no guess is inside the bounds.
- **v1 status:** `preserved` (stage 2 receives the identical array).
- **Audit refs:** A2-05, A3-31

### KI-016 — "One stable fit": mean lengths within 1 nm of a moving reference

- **v0 ref:** Main cell 4 (both stability loops).
- **What happens:** The stability ("unique fit") test compares only the mean length of the accepted restarts, taken
  from the fitted population, in order, with an absolute tolerance of 1 nm. The reference is the first accepted restart
  and is replaced whenever a restart differs by more than 1 nm. Other parameters and χ² are ignored: any restart with
  χ²red ≤ 200 counts, however much worse than the best. An `IndexError` while reading the list also counts as
  uncertain.
- **Effect on published results:** Decides which spectra get a 4-parameter result, a 5-parameter result, or are
  discarded (the paper's 17 "too uncertain"). The Fig 4g "multiple stable fits" example owes its second stable fit to a
  restart with χ²red 16.07 (best: 0.81) and mean length 159.9 nm (best: 89.1 nm) (Main cell 30 output).
- **v1 status:** `preserved`.
- **Audit refs:** A3-07, A3-11, A5-24

### KI-017 — When every restart fails, the stability test runs on the failed restarts

- **v0 ref:** `AAA.py:5689–5706` (return shapes); Main cell 4 (`fit_results[...][0][1]`).
- **What happens:** On success `full_fit` returns `[best, fits, bad_fits, bounds]`; when every restart is rejected it
  returns `['Failed Fit, all fits hit bounds', bad_fits, bounds]`. The notebook always reads element [1] as the list of
  accepted restarts, so after a total failure it tests the *rejected* restarts. If those agree within 1 nm, the spectrum
  is declared certain: the failed 4-parameter result is saved as final, and the 5-parameter re-fit that the SI
  prescribes for "zero stable fits" never runs. If the first rejected entry is the string `'runtime error'`, the test
  subtracts a number from a character and raises `TypeError`, which stops the batch loop.
- **Effect on published results:** Decides which spectra count as "uncertain" and which as failures at the bounds
  (paper: 17 and 3), and which reach stage 2. Example (checked in Main cell 39's output):
  `len_dia_rel_stdTong_2017_Figure_S4_Green650_nm_on.joblib` holds a failed 4-parameter fit saved as final, so this
  spectrum is missing from the 64 spectra of Fig 3i–l instead of being re-fitted.
- **v1 status:** `preserved` (including the 3- and 4-element result layouts). Where v0's batch stopped with
  `TypeError`, v1 raises `aunr_sma.pipeline.StabilityCheckError`, a `TypeError` subclass with a clear message; this
  case did not occur in the paper data.
- **Audit refs:** A3-08, A5-02, WP-CORE-05

### KI-018 — Size statistics: trapezoid normalisation, plain sums, AR binning by equality

- **v0 ref:** `AAA.py:5792–5848` (`calc_size_distributions_from_population`), `AAA.py:27–46` (`compute_ar_dist`).
- **What happens:** The length and diameter marginals are normalised with `np.trapz` (trapezoid rule), but the means
  and SDs are plain sums Σ p·x, so the weights sum to 1 only when the edge bins (L = 10 or 500 nm, D = 5 or 50 nm) are
  empty. The AR distribution adds the population cells whose `round(L/D, 2)` equals each value of
  `np.arange(1.5, 10.01, 0.01)` (exact float comparison). Cells outside 1.5 D ≤ L ≤ 10 D are left out of the AR
  statistics. 17 of the 851 AR bins never match a cell, so the AR curve is spiky, although its moments are accurate
  (within 0.006 of the continuous L/D in A1's tests).
- **Effect on published results:** These are the reported numbers. Thin rods near D = 5 nm put mass into the edge bin;
  the paper's "mean diameter > 6 nm" filter addresses the same region.
- **v1 status:** `preserved`.
- **Audit refs:** A1-22, A3-20, A3-22

### KI-019 — Last-digit dependence on summation order and library versions

- **v0 ref:** `AAA.py:58–63` (`calculate_spectrum`), `AAA.py:712` (`savgol_filter`), `AAA.py:828–881`
  (`multivariate_normal`), `AAA.py:6543–6553` (overlap sums).
- **What happens:** The model spectrum is accumulated in a fixed sequential loop (46 diameters × 491 lengths).
  Vectorised equivalents (`einsum`, `tensordot`) differ by up to about 1e-14 relative (A1), and the finite-difference
  Jacobian in `curve_fit` turns such differences into different optimisation paths. SciPy's Savitzky–Golay
  coefficients and normal pdf can change in the last digit between versions; BLAS/LAPACK differences appear as about
  1e-13 in the smoothed spectrum (reference re-run). The SciPy version of the published runs was not recorded (KI-072).
- **Effect on published results:** Re-fits cannot be bit-identical across environments. Re-fitting the stored
  validation results in a paper-era environment reproduced every route and accept/reject decision, with best-fit size
  statistics mostly within 1e-4 relative (at most about 1e-3) (reference re-run).
  For some fits these last-digit differences are enough to land in another local minimum. Re-fitting 241 stored
  results on the current stack (T3 in [docs/verification.md](docs/verification.md)) kept every route and verdict, but
  four fits moved by more than 1e-3: the red-cutoff fits of Gallagher_2020_Figure_S11a_Green (6.2 %),
  Zhang_2021_Figure_S2_Red (3.6 %) and Chang_2018_Figure_3_Green (1.1e-3), and Application 1 well F5 (15 %). v0 run on
  the current stack gives the same numbers as v1, and v0 in the paper-era environment reproduces F5 and
  Zhang_2021_Figure_S2_Red, so the cause is the platform (1-ulp differences in the Savitzky–Golay output), not the
  port; Gallagher_2020_Figure_S11a_Green is missed by 2.7 % even by v0 in the paper-era environment.
  Chang_2018_Figure_3_Green is a near-tie (the two winners' χ² agree within 3.4e-6); F5 and Zhang_2021_Figure_S2_Red
  land in a different local minimum one diameter-grid step away (KI-096). None of the three red-cutoff fits is in
  the Fig 4k "Red Cutoff" bar (Zhang_2021 spectra are excluded by name, the other two as incomplete), so the bar does
  not move. Application 1 well F5 is the only one that reaches a published figure (Fig 3a–b), and it can shift on any
  re-fit, with v0 as well as v1 (KI-096). The published figures use the stored results.
- **v1 status:** `preserved` (loops and operation order kept; v1 is checked bit-for-bit against v0 run in the same
  environment).
- **Audit refs:** A1-32, A1-33, A4-38, WP-CORE-08

### KI-020 — Result objects store some fields under the wrong names

- **v0 ref:** `AAA.py:5740–5749` (call) vs `AAA.py:5929–5934` (signature).
- **What happens:** `fit_frontend` passes its arguments to `Deconvolution_Output` by position, shifted by one:
  `extracted_longitudinal` receives the fit-window wavelengths, `longitudinal_wavelengths` receives the longitudinal
  threshold (None), and `longitudinal_threshold` is always None. Every stored result file carries these field names.
- **Effect on published results:** None on any number (the analysis does not use these fields), but readers of the
  stored files need the mapping.
- **v1 status:** `preserved` (the stored layout and v0 attribute names are kept).
- **Audit refs:** A3-18, A4-16, A6-28

### KI-021 — Fit results are positional lists with sentinel strings

- **v0 ref:** `AAA.py:5520–5522`, `5682–5706` (`full_fit` returns); Main cell 81.
- **What happens:** A result is `{fit_type: [R]}`. R is `[best, fits, bad_fits, bounds]` on success,
  `['Failed Fit, all fits hit bounds', bad_fits, bounds]` when no restart is accepted, and
  `['Failed Fit, all fits hit bounds', fits, bad_fits, bounds]` when only out-of-bounds guesses remain. Element [1]
  therefore means different things (KI-017). A fit is `[population, kopt, kcov, χ²red, [μL, σL, μD, σD, μAR, σAR], x0]`
  (plus the trace for the 5-parameter model); `fits` can contain `[x0, 'X0 outside of bounds']` and `bad_fits` can
  contain `'runtime error'`. The 790 nm procedure has no stability test and saves failed fits as ordinary result files
  (e.g. well F2 in Application 1; 33 of the 97 unlabeled-literature objects that pass Main cell 39's filters).
  Downstream code detects failures by type checks such as `type(fit[0][0][4]) != str` (Main cell 81), which works
  because character 4 of `'Failed Fit…'` is a string.
- **Effect on published results:** None by itself; consumers must read the shapes exactly. Fig 3i–l counts
  97 − 33 = 64 spectra.
- **v1 status:** `preserved` (the stored layout is frozen; v1 adds a typed view).
- **Audit refs:** A2-06, A3-09

### KI-022 — Two overlap metrics; the stored tables hold the one the paper did not use

- **v0 ref:** `AAA.py:6689–6767` (`tabulate_results`, dispatch at 6725–6732), `AAA.py:6175` (`calculate_overlap`),
  `AAA.py:6500` (`calc_overlap_from_lit`).
- **What happens:** `tabulate_results(overlap_method='TEMs')`, the default, uses `calculate_overlap`, whose truth is
  the raw 2-D histogram of the TEM particles. Any other string (`'lit'`, `'new'`, …) uses `calc_overlap_from_lit`,
  whose truth is a normal distribution built from the true means and SDs (KI-023). Every published overlap (Fig 2i,
  Fig 4j–l, SI S1e–g, S2, S3) uses `calc_overlap_from_lit`. The `output_table` saved inside each result file was made
  with the default at fit time, so it holds TEM-histogram overlaps, or 'NA' where there is no TEM file.
- **Effect on published results:** None on the figures, but the stored tables disagree with the paper (A11_Post_Clean:
  0.253 stored, 0.297 in Fig 2i; A4).
- **v1 status:** `preserved`. Both metrics are ported: the paper figures use
  `aunr_sma.analysis.overlap.overlap_with_projected_normal`, and `overlap_with_tem_histogram` reproduces the
  TEM-histogram overlaps stored in the result files exactly (T1). The stored tables are left as they are.
- **Audit refs:** A4-01

### KI-023 — Details of the paper's overlap metric

- **v0 ref:** `AAA.py:6500–6613` (`calc_overlap_from_lit`); `IOC.py:499–563` (`visualize_overlaps`).
- **What happens:**
  - Prediction: the population matrix, normalised to sum 1.
  - Truth: a bivariate normal with means (μD, μL), SDs (σD, σL) and **zero correlation**, evaluated at integer grid
    points L = 10–500 nm and D = 5–50 nm (hard-coded), then normalised to sum 1. Mass below 5 nm or 10 nm is cut off
    and the rest renormalised.
  - Overlap = Σ min(prediction, truth), with two quirks: a cell where the two values are exactly equal adds 0 instead
    of the value, and if the matrix shapes differ the function returns 0 without an error. Sums run in Python loops.
  - Missing truths: `visualize_overlaps` skips samples whose true σL is NaN but does not check σD (a NaN σD would
    raise); 'NA' overlaps (failed fits) are skipped.
- **Effect on published results:** This defines the published metric. Because the correlation is dropped, even a
  perfect prediction of a correlated population cannot score 1 (the TEM populations are correlated, SI S2 left
  column); the paper does not say so. Because exact ties add 0, two identical populations score 0, not 1. Non-zero
  ties and shape mismatches are not expected in the paper data (all matrices are 46 × 491).
- **v1 status:** `preserved` (grid, zero correlation, sequential sums and the tie rule; identical populations still
  score 0). A shape mismatch raises `ValueError` instead of returning 0 (`fixed-no-result-change`; no paper input has
  one).
- **Audit refs:** A4-02, A4-03, A4-04, A4-05, A4-30, A4-37, A6-20, WP-ANALYSIS-02, WP-ANALYSIS-05

### KI-024 — TEM truths are rounded to 0.1 nm by NumPy via a text round trip

- **v0 ref:** `AAA.py:6695–6717` (header text); parsing in Main cells 39 and 55, Edge cells 7, 8 and 16, Flow cells 3,
  6 and 18.
- **What happens:** For samples with a TEM file (all HT samples and some literature samples such as Long Rod),
  `tabulate_results` writes a header such as `37.5(12.2) 10.2(2.8) 3.8(1.2)` from `round(np.mean(x), 1)` and
  `round(np.std(x), 1)` (population SD). The analysis notebooks parse this text back into `true_values`, replacing the
  values from `Size DF Corrections 11_23.csv` that were attached at fit time. Because `round` acts on `np.float64`,
  ties round half-to-even on the scaled value: 0.35 → 0.4 and 37.45 → 37.4, where Python's `round` gives 0.3 and 37.5
  (checked). Literature samples without a TEM file keep the unrounded size-table values. `tabulate_results` also
  overwrites `true_values` itself when they are None. In Flow cell 6 (Fig 4l "Multiple Fits") the precedence is
  reversed (the size table overrides the header, even for high-throughput names); that set holds only literature
  samples (A6; confirmed while building v1), so the sources agree.
- **Effect on published results:** The truths in Fig 2e–h and the projected normals behind Fig 2i, 4j–l and S2. Any
  other rounding changes these values.
- **v1 status:** `preserved` (v1 computes the same numbers directly, with NumPy rounding, in the dtype of the TEM file;
  `aunr_sma.io.tem.round_like_table_header`). It equals v0's text round trip on all 612 TEM statistics in the dataset
  and on about 406,000 random values, and all 92 stored results with TEM data give identical truths (T1).
- **Audit refs:** A4-11, A4-12, A5-18, A6-21, WP-ANALYSIS-06

### KI-025 — TEM particle selection has no size filter

- **v0 ref:** `AAA.py:6100–6173` (`process_tems`).
- **What happens:** From a TEM `.mat` file: with key `lengths`, particles of class 2 are kept, switching to class 1 if
  the class-2 mean AR is below 1.5 (class 1 is kept even if its mean AR is lower; only a message is printed); with
  keys `majlen`/`minlen`, every particle is kept, spheres included, with AR = L/D; if both keys exist the lists are
  concatenated; if neither, the lists are empty. No size limits are applied (the unused `TEM_sizes` class keeps only
  10 < L < 200 and 5 < D < 50 nm). Particles outside the 1 nm grid count in the true mean and SD but fall outside the
  2-D histogram that SI S2 shows as the measured population.
- **Effect on published results:** Defines the HT truths in Fig 2e–i. The difference from a size-filtered truth is
  unknown. When both keys exist, the `majlen` particles are appended to the `lengths` ones and the aspect ratios are
  duplicated; no file in the dataset has both keys.
- **v1 status:** `preserved` (class selection, no size filter). A file with both layouts raises `ValueError`
  (`fixed-no-result-change`).
- **Audit refs:** A4-10, WP-ANALYSIS-01

### KI-026 — TEM files are matched to spectra by substring

- **v0 ref:** Main cell 4 (`if output_object.name in tem`); Edge cells 3 and 7.
- **What happens:** Every TEM path that contains the sample name is attached in turn, so the last match in file-listing
  order wins. B3_Post_Clean, in the 41-sample set, gets `B3_Post_Clean_Sonic_0720.mat`, because no exact file exists
  (checked in `TEM_Results/`). 27 of the 96 unlabeled HT wells (names like "A1") match several unrelated files such as
  `A11_070721.mat` (A5 count), so those result objects carry other samples' TEM data.
- **Effect on published results:** B3_Post_Clean's truth comes from the `Sonic_0720` TEM set; whether that was intended
  is not recorded. Fig 3a–d reads only fit results, so the wrong TEM data on Application 1 objects reach no figure. All
  20 HT validation names match exactly one file (A5).
- **v1 status:** `preserved` (same substring rule, in sorted order).
- **Audit refs:** A4-34, A5-15

### KI-027 — Fig 2i shows 42 overlaps; the validation set has 41

- **v0 ref:** Main cell 64 (41 overlaps); Flow cells 7, 9 and 10 (`790_nm_on.joblib`, 42 overlaps).
- **What happens:** The paper presents Fig 2i as the overlaps of the 41 validation samples (mean 0.3023, Main cell
  64). The published bar heights (5, 3, 5, 2, 4, 5, 4, 3, 3, 3, 1, 1, 2, 0, 1 = 42) match the histogram drawn from
  `790_nm_on.joblib` in Flow cells 9–10 (42 overlaps, mean 0.3039), not Main cell 64 (A6, measured on the saved
  images). Checked here: re-binning Main cell 64's 41 overlaps into the same 15 bins gives 3 in the 0.33–0.38 bin, and
  the published panel shows 4.
  `790_nm_on.joblib` holds 47 objects: the 41 plus six others, one of which has an overlap (A6). Loading the file
  settles which: `C2_nimbus_062521_rnd_1`, overlap 0.3691326438775308, which falls in the 0.33–0.38 bin. Its truth
  comes from only 11 TEM particles, and PAPER FILES files it under "No true vals".
- **Effect on published results:** Fig 2i includes one sample outside the validation set; the mean line (0.30387 vs
  0.30228) looks the same. The statistics quoted in the text come from the 41.
- **v1 status:** `preserved` (both are reproducible: the published panel from `790_nm_on.joblib`, n = 42, and the
  41-sample histogram; T1).
- **Audit refs:** A6-05, WP-ANALYSIS-04

### KI-028 — One spectrum appears twice in the 41-sample validation set

- **v0 ref:** PAPER FILES; Main cells 55 and 58.
- **What happens:** `Katherinne_Requejo_2017_FigureS6A_Red_same_spectrum_as_Katherinne_Requejo_2017_Figure_1A_Orange_3`
  and `Katherinne_Requejo_2017_Figure_1A_Orange_3` are two extractions of the same published spectrum (as the first
  file name says; they cover 553–1301 nm and 451–1301 nm). They have identical truths `[45.41, 4.59, 6.72, 0.35, 6.77,
  0.73]` and are fitted separately (predicted mean lengths 44.3 and 45.2 nm) (checked in Main cell 58's output).
- **Effect on published results:** n = 41 counts this spectrum twice, in Fig 2e–i, R², MAE and the mean overlap (small
  effect).
- **v1 status:** `preserved`.
- **Audit refs:** A5-05

### KI-029 — Fig 2e–h: R² and MAE from rounded predictions; HT vs literature by name

- **v0 ref:** `IOC.py:209, 251` (rounding), `IOC.py:221, 263` (split), `IOC.py:314–497` (`r_squared`).
- **What happens:** `test_spectra_fit` stores predictions rounded to 0.1 in its tables, and `r_squared` prints R² and
  MAE from those rounded values (μL: R² 0.5509, MAE 9.03 nm; σL: −1.0113, 5.50 nm; μAR: 0.2700, 0.636; σAR: −0.0593,
  0.181). The plotted points use unrounded predictions. A sample is coloured "high throughput" if its name contains
  `Clean` or `nimbus`, so Long Rod and the Dopamine sample count as literature. The key is fixed to
  `'len_dia_correlation'` with a fallback for the 4-parameter key, and both models end up in one table row. Axis limits
  are hard-coded (e.g. μL 20–135 nm). Only σAR drops NaN truths; the other parameters would fail on a NaN.
- **Effect on published results:** The quoted statistics (e.g. MAE 9.0 nm) come from rounded predictions; colours
  follow the name rule.
- **v1 status:** `preserved`.
- **Audit refs:** A4-25, A4-26, A4-29

### KI-030 — Fig 2b–d: the curves are normal densities from the predicted moments

- **v0 ref:** `AAA.py:6374–6410` (`plot_distributions`, `plot_all_distributions`).
- **What happens:** Over each TEM histogram the code draws a normal curve with the predicted mean and SD (taken from the
  last key in `fit_results`), not the model's actual marginal distribution, which for AR is not exactly normal. The AR
  axis label reads "Aspect Ratio (nm)" (visible in SI S1d).
- **Effect on published results:** The shape of the curves in Fig 2b–d and SI S1b–d.
- **v1 status:** `preserved`.
- **Audit refs:** A4-20

### KI-031 — Fig 3a–d: contours use one arbitrary replicate per condition

- **v0 ref:** Main cell 104 (`plt.tricontourf`).
- **What happens:** The 42 plotted wells occupy only 26 distinct (HQ/NaBH4, AgNO3) positions; 11 positions hold
  replicates with very different values, e.g. at AgNO3 50, HQ/NaBH4 1.25 the mean lengths are 82.7, 46.3 and 41.2 nm
  (checked in Main cell 106's output). The Delaunay triangulation keeps one point per position and ignores the others,
  so each contour shows one replicate rather than their mean. Which replicate is kept depends on row order and the
  qhull version. The black dots show all wells.
- **Effect on published results:** The contour shapes in Fig 3a–d.
- **v1 status:** `preserved` (same row order; the triangulation is checked against the reference images).
- **Audit refs:** A5-07

### KI-032 — Fig 3a–d: well A4 is removed by hand

- **v0 ref:** Main cell 102 (`spectra_and_amounts.drop(6)`).
- **What happens:** Row 6 (well A4, HQ/NaBH4 = 5.0) is dropped with the comment "conditions so far from all the
  others". 44 Application 1 fits exist; F2 failed and A4 is dropped, leaving 42 plotted wells. The drop sits in a bare
  `try/except` that reuses `spectra_and_amounts_no_6` if it already exists. Main cell 105 (all 43 wells) wrote the same
  PDF names before.
- **Effect on published results:** The published Fig 3a–d is the 42-well version. The paper attributes all six missing
  samples to uncertainty or peak position (KI-050). Application 2 keeps A4 (KI-051).
- **v1 status:** `preserved` (the exclusion is data, not code).
- **Audit refs:** A5-06

### KI-033 — Fig 3j: standard deviations of 10 nm or more lose their decimals

- **v0 ref:** Main cell 42 (`float(i.split('(')[1][0:3])`).
- **What happens:** Predicted SDs are parsed from text like `46.0(7.0)` by keeping three characters after "(", so
  `30.3)` becomes 30.0 and `13.8)` becomes 13.0. Checked on Main cell 39's output: 10 of the 64 σL values change
  (30.3, 30.5, 20.8, 18.2, 22.4, 20.6, 10.1, 13.8, 16.9 and 16.8 nm). No σD or σAR value reaches 10.
- **Effect on published results:** Fig 3j. The two values 30.3 and 30.5 nm become 30.0 and fall into the last bin
  [27.5, 30]; with exact values they would lie outside the plotted range, so the last bar would be 0 instead of 2.
  A5 rebuilt the histogram and matched the published panel only with the truncation.
- **v1 status:** `preserved`.
- **Audit refs:** A5-01

### KI-034 — Fig 3i–l: rounded text values and a name-based exclusion

- **v0 ref:** Main cells 39 and 42.
- **What happens:** The plotted values are parsed from the `output_table` text saved at fit time (rounded to 0.1),
  not from the full-precision results. Spectra whose path contains `Zhang_2021` are excluded by name (2 spectra; not
  documented). Whether a sample's truth is re-parsed depends on `Clean`, `Rod` or `nimbus` appearing anywhere in the
  path. This path applies the completeness test and `> 795`, but its diameter filter is commented out (unlabeled
  spectra have no truth).
- **Effect on published results:** Values near bin edges can change bin (marginal); the count of 64 depends on the
  name exclusion.
- **v1 status:** `preserved`.
- **Audit refs:** A5-12, A5-13

### KI-035 — Fig 4g/h: trajectories include finite-difference probes; indices shift

- **v0 ref:** `AAA.py:1502–1503` (`store_fits`); Main cells 24–34.
- **What happens:** The panels plot mean length against model evaluation for `fits[1]`, `fits[4]` and `fits[7]`, i.e.
  positions in the list of *accepted* restarts; when a restart is rejected the positions point to other initial
  guesses (Main cell 30: position 7 is guess 9). Every model call is recorded, including the finite-difference Jacobian
  probes (the regular spikes), so the length and shape of a trajectory depend on SciPy's internals. Both examples use
  the 5-parameter model with `store_fits=True`; the 4-parameter model records no trajectory.
- **Effect on published results:** Fig 4g/h can be reproduced in content (same restarts and end values within
  tolerance) but not pixel for pixel under another SciPy.
- **v1 status:** `preserved` (every model call recorded; same positions plotted).
- **Audit refs:** A2-04, A3-32, A5-16

### KI-036 — Fig 4j: bars use only the variable-cutoff (790 nm procedure) spectra

- **v0 ref:** `IOC.py:523–536` (`overlaps_variable`); Edge cells 16–22.
- **What happens:** For each tested cutoff c (700–850 nm), the fit window starts at c and the post-hoc peak gate is
  `> c + 5`. The bar height is the mean overlap of the spectra fitted with the variable cutoff only (those whose
  `fit_description` lacks "650"); the colour is their number. Spectra fitted by the 650 nm procedure count in neither.
  The x axis shows c, while the SI names the bars by c + 5 ("795 … 825 and 835 nm"). At c = 790: 21 spectra, mean
  overlap 0.2845, the third highest bar; the mean over all 41 spectra is 0.3023 (A6, from Edge cells 17–21).
- **Effect on published results:** The "accuracy" in Fig 4j is that of the variable-cutoff subset, not of all fitted
  spectra; the caption does not say so.
- **v1 status:** `preserved`.
- **Audit refs:** A4-32, A6-12

### KI-037 — Fig 4k: the two bars differ in procedure, not only in cutoff

- **v0 ref:** Edge cell 3 (`run_fit_on_all_red_cutoff`); Flow cells 10 and 17–23.
- **What happens:** "Blue Cutoff" is the mean overlap of the 20 spectra that the 650 nm procedure fitted with certainty
  (0.3210). "Red Cutoff" covers 26 spectra whose baseline lies between the peaks, fitted instead from 790 nm with the
  5-parameter model, `simulation_baseline=False` and `rebaseline_spectrum=False` (0.1014). The red set includes spectra
  the 650 nm procedure had discarded as uncertain. Edge cell 8's description text ("location still 650 …") does not
  describe this run.
- **Effect on published results:** How Fig 4k should be read.
- **v1 status:** `preserved`.
- **Audit refs:** A3-35, A6-11

### KI-038 — Fig 1c/1d: hard-coded markers; the drawn fit uses another baseline

- **v0 ref:** `AAA.py:1149–1406` (`sim`), `AAA.py:1173–1182` (markers and guide line), `AAA.py:1238–1245` (baseline);
  Fig1 cells 9 and 12.
- **What happens:** `sim()` draws Fig 1c with three markers at (L, D) = (100, 21), (115, 21), (130, 21) nm and a guide
  line from (62.5, 11.75) to (150, 26.75), all hard-coded in the library. Fig 1d's "Fitted Spectrum" is the stored
  650 nm Long Rod population re-simulated over 401–1299 nm; there `sim()` subtracts the minimum over the first 899
  simulation points (401–1299 nm), not the fit window used in the fit, and normalises.
- **Effect on published results:** Fig 1d's fitted curve differs slightly from the curve the fit compared with the data
  (cosmetic). Marker labels: KI-056.
- **v1 status:** `preserved`.
- **Audit refs:** A1-16, A1-27, A6-04

### KI-039 — Table S2: unseeded shuffle and unseeded tree ensembles

- **v0 ref:** App2-code cells 5 (`all_db.sample(frac=1.0)`), 9 (`GridSearchCV`, default 5-fold), 12–18.
- **What happens:** The 73-row dataset is shuffled with an unseeded `DataFrame.sample`, and `GridSearchCV`'s default
  5-fold split does not shuffle, so the folds, and every Table S2 value, depend on an unrecorded permutation. Random
  Forest and Gradient Boosting have no `random_state`. For K-neighbours, replicate syntheses with identical inputs give
  tied neighbours whose order could depend on the scikit-learn algorithm and version; in practice scikit-learn 1.9
  reproduces the stored K-neighbours scores to 5.6e-16 (T4). The permutation can be recovered from the fitted
  estimators stored in `ML_models.joblib` (e.g. the training rows held by `KNeighborsRegressor`), and all 42 published
  Table S2 values equal the stored `best_score_` values (A7). Bayesian Ridge scores are platform-dependent: even
  scikit-learn 1.0.2 on another platform does not reproduce the stored ones exactly (up to 8.5e-4 relative). In v1 the
  best Diameter Std grid point moves, while the Table S2 value is unchanged at 0.1 %.
- **Effect on published results:** Re-running the notebook gives different Table S2 values.
- **v1 status:** `preserved` for Elastic Net, Bayesian Ridge, Kernel Ridge, SVR, K-neighbours and the Gaussian process:
  v1 uses the recovered row order (`aunr_sma.workflows.application2.TABLE_S2_ROW_ORDER`) and reproduces the stored
  per-split CV scores (relative differences from 1.2e-16 to 1.7e-3), the 30 published Table S2 entries of the first
  five models to 0.1 %, and the notebook's Gaussian-process scores (T4 in [docs/verification.md](docs/verification.md));
  `not-reproducible` bit-for-bit for Random Forest and Gradient Boosting (reproduced statistically with fixed seeds).
- **Audit refs:** A7-01, A7-05, A7-13, WP-WORKFLOWS-05

### KI-040 — Fig 3e–h: the seed set in the notebook does not seed the shuffle

- **v0 ref:** App2-fig cells 6 (`random.seed(17)`), 7 (`all_db.sample(frac=1.0)`), 10–12.
- **What happens:** `random.seed(17)` seeds Python's `random` module, which pandas does not use, so the shuffle is
  unseeded. `train_test_split(…, random_state=34)` is then deterministic on a random order, and the Random Forest has no
  `random_state`. The permutation is not stored anywhere (the notebook shows only the first and last five rows).
- **Effect on published results:** Fig 3e–h cannot be regenerated bit for bit. Each panel's forest was also chosen
  by an unseeded grid search (`min_samples_leaf` × `max_features`), so its settings were not recorded either.
- **v1 status:** `not-reproducible` bit for bit; matched instead. v1 restores the published 19-sample test split
  (`FIG3EH_TEST_SAMPLES`, recovered from the figure and consistent with the ten shuffled rows cell 7 printed) and fits
  each panel's forest with `FIG3EH_PUBLISHED_SETTINGS` (min_samples_leaf 1 in all four panels; max_features 0.3, 0.1,
  1.0 and 0.1; seeds 736, 869, 679 and 927). The settings and seeds were chosen by matching every digitised marker of
  the published panels (`verification/legacy_extraction/digitize_fig3eh.py`); v1's markers lie 3.3, 3.0, 3.0 and
  3.1 px RMS from the published ones (a typical seed gives 4.4–5.0 px). min_samples_leaf 1 is clear in every panel;
  for panel e, max_features 0.1 and 0.3 score equally. `fig3eh_data(settings=None)` reruns v0's grid search.
- **Audit refs:** A7-02

### KI-041 — Gradient Boosting's alpha grid is a no-op; best-of-grid scores are noisy

- **v0 ref:** App2-code cell 8 (`param_dic['GBR']['alpha']`); cell 16 output (`cv_results_`).
- **What happens:** `alpha` only affects the `huber` and `quantile` losses. With the default squared-error loss the four
  alpha values give the same model, so the "optimised" alpha (Table S1, App2-code cell 20) is noise. Because Random
  Forest and Gradient Boosting are unseeded, the stored CV scores of grid points that differ only in alpha vary by up to
  0.4–1.3 percentage points (A7); `best_score_` is the maximum of such noisy values and so is biased upward.
- **Effect on published results:** The Random Forest and Gradient Boosting entries of Table S2 carry about ±1
  percentage point of noise and an optimistic bias.
- **v1 status:** `preserved` (same grids).
- **Audit refs:** A7-03, A7-04

### KI-042 — Preprocessing of the high-throughput plate spectra (Application 1 inputs)

- **v0 ref:** HT-raw cells 19, 21, 23 and 26; NaBH4-1 cell 10; NaBH4-2 cell 6.
- **What happens:** NIRVANA spectra are stitched at the 1000/1001 nm detector change with a step estimated from four
  single points; a second step near 1150–1200 nm is visible but not corrected (A7). Each spectrum is shifted by a
  plate-reader offset and then min-subtracted over the processing window. The offset cancels exactly,
  (x − c) − min(x − c) = x − min(x), so only the window matters. Two processed versions exist in the notebook outputs,
  with windows 450–1149 nm and 450–1300 nm. Checked: the stored Application 1 fits use the 450–1300 nm version (well A2
  at 450 nm = 0.430382; the 1149 nm version gives 0.391147).
- **Effect on published results:** Defines the Application 1 inputs (Fig 3a–d and the Application 2 labels). The
  uncorrected step near 1150–1200 nm lies inside the fitted window (size of its effect **unverified**).
- **v1 status:** `preserved` (including the cancelling offset, so floating-point values match the stored files).
- **Audit refs:** A7-20, A7-21, A7-23

---

## 2. Paper text vs code

All entries in this section have v1 status `documented-only`: v1 follows the code, and this section tells readers of
the paper where the code differs from the description.

### KI-043 — "795 nm" in the paper is the peak threshold; the fit window starts at 790 nm

- **Paper:** "the spectrum is fit from 795 nm onward" (Methods); "longitudinal peak is bluer than 795 nm" (SI); Fig 4
  caption.
- **Code:** The fit window starts at 790 nm (650 nm in the 650 nm procedure), and the peak must lie above 795 nm. This
  is the intended design, confirmed by the author: it guarantees at least 5 nm of data between the cutoff and the peak.
  In the edge-cutoff study a cutoff c pairs with a peak threshold c + 5 (KI-036). What does deviate from the design is
  that the 795 nm test is applied only after fitting, and differently per figure (KI-001). The HT data behind
  Application 2 were fitted from 790 nm, as designed.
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
- **Code:** The correlation is bounded to [0.2, 0.8] (positive, never zero) and left out of the bound test; the
  relative-SD lower bound cannot be detected (KI-012). A restart also fails if χ²red > 200 or if it needs more than 200
  model evaluations (KI-009).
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

- **Paper (SI):** the baseline is "on the red edge" if the minimum point is on the red edge; in the other case "the
  minimum of the region between the transverse and longitudinal [peaks] in the simulated spectrum is subtracted".
- **Code:** the switch compares the minimum blue of the peak with about 1.5 % of the peak height and never looks at
  the red side (KI-004); the simulated baseline is the minimum over the whole fit window, after a normalisation over
  401–1699 nm (KI-014); the 4- and 5-parameter models also differ in their normalisation, which is not described
  (KI-013).
- **v0 ref:** `AAA.py:424–471`, `1109–1116`, `1480`, `1890`.
- **v1 status:** `documented-only`.
- **Audit refs:** A2-29, A3-06, A3-39

### KI-048 — The screening filters are described differently

- **Paper (SI):** spectra are removed when the longitudinal peak is lower than the transverse peak, or when less than
  the FWHM is recorded on the red edge.
- **Code:** the longitudinal peak must be the global maximum of the whole recorded, smoothed spectrum (KI-005), and
  completeness is tested only after fitting, as "last point of the fit-window spectrum < 0.5" (KI-003).
- **v0 ref:** `AAA.py:279–283`; Main cell 55.
- **v1 status:** `documented-only`.
- **Audit refs:** A1-07, A3-04

### KI-049 — Smoothing windows differ from the SI; the Application 1 fits used window 13

- **Paper (SI):** Savitzky–Golay window 5 for NIRVANA spectra, 51 for literature spectra, 101 for "our manually taken
  spectra"; polynomial order 3.
- **Code:**
  - Application 1 (Fig 3a–d, Application 2 labels): all 44 stored fits record smoothing parameters (13, 3), the
    class default (checked by reading `smoothing_parameters` in every file of `Nimbus_033021_fits/`). Main cell 10,
    the only cell that fits this run, passes `[5, 3]`; the stored fits come from another, unrecorded run (KI-064).
  - HT validation spectra (`Nimbus_070721_post_clean_use.csv`): window 101 (Main cell 17; the stored PAPER FILES
    objects agree). The SI's window for high-throughput (NIRVANA) spectra is 5; whether these post-cleaning spectra
    were measured on the NIRVANA or by hand is not recorded (**unverified**).
  - Long Rod: window 51 (stored PAPER FILES object and Fig1 cell 1). Whether it counts as a "manually taken" spectrum
    is **unverified**.
- **v0 ref:** `AAA.py:93` (default `smoothing_parameters=(13,3)`); Main cells 10, 14 and 17.
- **v1 status:** `documented-only` (v1 re-fits use the parameters stored in each result object).
- **Audit refs:** A3-34, A5-08

### KI-050 — "Six of 48 HT spectra could not be processed" vs the code

- **Code:** 44 fits were saved; one failed (F2) and one (A4) was removed by hand because of its synthesis conditions
  (KI-032), leaving 42. Why the remaining four of the 48 have no saved fit is not recorded (the generating cell's
  output was cleared).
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

- **Code:** App2-fig imports `r2_score` but never calls it; the cells between the visible ones (execution counts 28–40)
  are not saved. The claim cannot be checked from the code.
- **Published panels:** digitised from all 19 test markers, they give test R² of 0.02, 0.37, 0.65 and 0.30 (length
  mean, length SD, AR mean, AR SD), so the claim is not supported: only panel g comes close to 0.7. v1 with the
  published settings (KI-040) gives 0.04, 0.41, 0.64 and 0.26. (An earlier, partial digitisation gave −0.22, 0.35,
  0.60 and 0.29.)
- **v0 ref:** App2-fig cells 9–12.
- **v1 status:** `documented-only`.
- **Audit refs:** A7-10, WP-WORKFLOWS-03

### KI-053 — Algorithms named in the text vs Tables S1 and S2

- **Code:** A Gaussian-process regressor is also fitted (CV MAPE about 95 %) but appears in neither table nor text;
  Table S1 omits its grid. K-neighbours is in Table S2 but missing from the lists of algorithms used, in both the main
  text and the SI (the main text mentions it only in the comparison that follows). The main text says random forests
  "outperformed … for most of this data set", but in Table S2 Random Forest is best only for σL (A7).
  Gradient Boosting's tuned `alpha` has no effect (KI-041).
- **v0 ref:** App2-code cells 7–8, 18.
- **v1 status:** `documented-only`.
- **Audit refs:** A7-04, A7-06

### KI-054 — The Fig 3e–h model is not the Table S1/S2 setup

- **Code:** Fig 3e–h uses only a Random Forest with its own grid (`n_estimators` 100, `min_samples_leaf` {1, 2, 3, 5,
  8}, `max_features` {0.1, 0.3, 0.6, 1.0}), negative-MSE scoring and a 75/25 train/test split (seed 34) with 5-fold CV
  on the training part. The paper does not describe this setup. The settings that reproduce the published panels
  (KI-040: min_samples_leaf 1; max_features 0.3, 0.1, 1.0, 0.1) include max_features 0.1, which is outside Table S1's
  Random Forest grid (0.3, 0.6, 1.0), so the published Fig 3e–h model cannot come from the Table S1 search.
- **v0 ref:** App2-fig cells 10–11.
- **v1 status:** `documented-only` (v1 uses this grid and the recovered settings of KI-040 for Fig 3e–h).
- **Audit refs:** A7-11

### KI-055 — Table S2 scores are best-of-grid cross-validation scores without nested CV

- **Code:** Each Table S2 value is the best grid point's 5-fold CV score on all 73 samples, which is optimistic.
  Replicate syntheses (identical inputs) can fall into training and validation folds at once. `H2O` is exactly 500
  minus the sum of the other reagents, and `Au` is constant except for one value.
- **v0 ref:** App2-code cell 9.
- **v1 status:** `documented-only`.
- **Audit refs:** A7-12

### KI-056 — Fig 1c markers and Fig 1d legend give different sizes for the same rods

- **Code:** Fig 1c marks lengths 100, 115 and 130 nm at D = 21 nm (hard-coded, KI-038). Fig 1d plots simulation rows
  7641, 7652 and 7663 and labels them 110 × 21, 121 × 21 and 132 × 21 nm, while Fig1 cell 14 names the same rows
  100, 115 and 130 × 21 nm. The table that maps rows to sizes (`DF_Full_1_20_2021.joblib`) is missing (KI-067), so
  which labels are right is **unverified**.
- **v0 ref:** `AAA.py:1173–1175`; Fig1 cells 12 and 14.
- **v1 status:** `documented-only`.
- **Audit refs:** A6-04

### KI-057 — Figure captions vs what the panels compute

- Fig 2: the caption's "41 validation samples" holds for (e–h); the published (i) has 42 entries (KI-027).
- Fig 4 caption, "(g,h) the two fitting procedures": the panels show one versus several stable fits, as the SI says,
  and both examples use the 5-parameter model (KI-035).
- Fig 4j: the x axis shows the truncation cutoff c, while the SI names the bars by the peak threshold c + 5; the bars
  are the variable-cutoff subset only (KI-036).
- Fig 4 caption: the overlap in (j–l) is said to be against "the measured AuNR population using TEM"; for literature
  samples the truth is the reported mean and SD, and in every case it is a zero-correlation normal (KI-023).
- **v1 status:** `documented-only`.
- **Audit refs:** —

### KI-058 — Figure files carry draft numbering

- **Code:** `Fig_1_*`/`fig_1_*` = Fig 1; `Fig_4_*` = Fig 2 (a–d, e–h, i); `Fig_5_*` = Fig 3 (i–l); `Fig_3_*` = Fig 4
  (g, h, j–l); `ML_*` = Fig 3e–h; `overlap_illustration_*` = SI S1 and S2.
- **v0 ref:** `savefig` calls in `AAA.py`, `IOC.py` and the notebooks.
- **v1 status:** `documented-only` (v1 names outputs by published panel).
- **Audit refs:** A5-20, A6-29

### KI-059 — Wrong or inconsistent labels in published panels

- SI S1d: x label "Aspect Ratio (nm)" (AR has no unit; KI-030).
- SI S5: x label "Energy (nm)" (NaBH4-2 cell 12).
- SI S6: y label "Wavelength" (NaBH4-1 cell 14; cropped in the published figure).
- Concentration conversion factors for the same reagent differ between notebooks (e.g. AgNO3 100/500, 5/500 and
  50/500), and "mM" is attached to the NaBH4 ratio; SI S9's factors match the SI text.
- **v1 status:** `documented-only`.
- **Audit refs:** A7-19, A7-27, A7-32

---

## 3. Provenance gaps

These entries describe results in the dataset that no code in the repository produced, folders curated by hand,
notebook state that no cell creates, and figures that cannot be regenerated. v1 treats the stored results as the
reference wherever the generating run is missing.

### KI-060 — Fig 2 validation results (PAPER FILES): unrecorded run, hand-curated

- **What happens:** Fig 2e–i and Fig 4b, d, e read `PAPER FILES 790 nm on processed/790 nm on with true vals/`
  (67 files). No cell writes this folder. The files were renamed (run prefix and suffix removed) and sorted into "with
  true vals" and "not used/{No true vals, Crazy synthesis conditions, Fit Uncertian}" by hand or by code not in the
  repository; "Crazy synthesis conditions" presumably holds the literature spectra the paper discards for "highly
  irregular synthesis conditions" (**unverified**). The folder is not a copy of `040424_validation/`, which Main cells
  14 and 17 write: the reference re-run found that 147 of 148 compared fit results differ, with the same routes and
  smoothing parameters, inputs that differ by about 1e-16 (consistent with pandas' legacy float parser, i.e. not the
  pandas 1.3.5 printed in the notebook) and size statistics that differ by up to about 2e-4 relative. Fig 1c/1d and
  SI S1 use the `040424_validation` Long Rod fit, while Fig 2 uses the PAPER FILES one (overlap 0.6009883 vs
  0.6009888).
- **v0 ref:** Main cell 52; Fig1 cell 4.
- **v1 status:** `documented-only` (the stored folder is the reference set).
- **Audit refs:** A3-36, A5-08, A6-24

### KI-061 — `790_nm_on.joblib` has no generating code

- **What happens:** This 47-object aggregate (dataset root, 377 MB) is loaded by Edge cell 10 and Flow cells 6–7. It
  feeds the published Fig 2i (KI-027), Fig 4k "Blue Cutoff", Fig 4l "One Fit" and SI S3. No cell writes it: Edge cell
  16 writes `<c+5>_nm_on.joblib` (`795_nm_on.joblib` for c = 790), and a commented line in Flow cell 6
  (`joblib.dump(…, str(cutoff) + '_nm_on.joblib')`) suggests an earlier version of that code. It holds the 41-sample
  set plus six other spectra (A6).
- **v0 ref:** Edge cell 10; Flow cells 6–7.
- **v1 status:** `documented-only`.
- **Audit refs:** A3-36, A6-06

### KI-062 — Fig 4j inputs: missing fits, folders and sessions

- **What happens:** Fits for cutoffs 800–850 nm (Main cell 19) and 790 nm (Main cell 20) were made by notebook cells;
  no cell made the fits for 700–780 nm, and each cutoff may have run with a different library state (`%autoreload` was
  on). The raw `Predictions/<c> nm on/` folders and the processed `<c> nm on processed/` folders for c ≠ 790 are not in
  the dataset; only the 16 aggregates `705_nm_on.joblib` … `855_nm_on.joblib` survive, in
  `Edge_cutoff_data/edge_cutoff_data.zip` (checked). Edge cell 9, which sorts every cutoff, errored in the saved run
  (`cutoffs` not yet defined), and Edge cell 16 appends to `summary_stats` before any cell defines it, so the processed
  folders come from an unrecorded session. The c = 790 folder was curated differently from its neighbours (A6),
  confirmed by loading the aggregates: c = 790 holds 41 spectra (the Fig 2 set), c = 780 holds 50 and c = 800 holds 46,
  and every c = 790 spectrum is in both neighbours. Five spectra present at 800 nm are absent at 790 nm although the
  800 nm peak gate is stricter: C2_nimbus_062521_rnd_1, Katherinne_Requejo_2018_Figure_3B_Purple,
  Mbalaha_2019_Figure_3_LightBlue, Murphy_2011_Abstract_Blue and Tong_2017_Figure5a_Magenta.
- **v0 ref:** Main cells 19–20; Edge cells 9, 16–18.
- **v1 status:** `documented-only` (Fig 4j is redrawn from the stored aggregates).
- **Audit refs:** A3-36, A6-07, A6-13, A6-14, A6-15, A6-17

### KI-063 — Fig 4k red-cutoff inputs: generator never called, folder edited

- **What happens:** `run_fit_on_all_red_cutoff` (Edge cell 3) is defined but called nowhere. The raw folder
  `Predictions/790 nm on red cutoff/` is not in the dataset. The processed folder changed by hand between runs (Flow
  cell 18 found 29 objects passing, Edge cell 8 later 26: three failed fits were moved to "Fit Uncertian"), and its
  "Fit Uncertian" folder holds single objects although the sorting code routes only lists there. Edge cell 8 writes
  `790_nm_on_red_cutoff.joblib`, which is not in the dataset.
- **v0 ref:** Edge cells 3, 7 and 8; Flow cells 17–18.
- **v1 status:** `documented-only`.
- **Audit refs:** A3-36, A6-10

### KI-064 — Fig 3a–d inputs: an unrecorded fitting run and a pickled table

- **What happens:**
  - The plot reads a pickled DataFrame, `Spectra_amts_predicted_sizes.joblib`, whose dump cell (Main cell 91) is
    commented out and ran in an earlier session. The in-notebook recomputation (Main cells 83–84) writes a different
    variable; its mean lengths equal the pickled ones for 43 of 43 wells (A5).
  - The fits it summarises are read from `Predictions/Nimbus_033021/` (dataset: `Nimbus_033021_fits/`). No cell writes
    that folder: Main cell 10 writes `Nimbus_033021_count/` with smoothing `[5, 3]`, whereas every stored fit records
    window 13 (KI-049).
  - By the saved execution counts, Main cell 17 (HT validation fits) ran before cell 15 loaded the validation spectra,
    and cell 10 (Application 1 fits) ran after it, so in that session each cell may have fitted the other data set
    held in `spectra` (A5).
  - The input files `Nirvana_data_processed_033021.csv` and `Nirvana_data_processed_033021_amts.csv` are produced by no
    visible cell (HT-raw cell 26 ran in another session). The stored fits use the 450–1300 nm processing (KI-042).
    While building v1 they were matched to that processing: they equal HT-raw's 450–1300 nm output rounded to 9
    decimals in every cell (largest raw difference 4.8e-10), because they were re-saved by a spreadsheet program, which
    also wrote `rNaBH4` as 0.266666667 and edited some headers. The stored fits and Fig 3a–d use these rounded values.
- **v0 ref:** Main cells 10, 15, 17, 79–91; HT-raw cells 21–31.
- **v1 status:** `documented-only` (v1 re-fits use the parameters stored in each result object;
  `aunr_sma.workflows.plates.unlabeled_ht_run` reproduces the processing, and the stored CSVs remain the inputs).
- **Audit refs:** A3-36, A5-08, A5-09, A7-21, A7-22, A7-40, WP-WORKFLOWS-01

### KI-065 — Fig 3i–l inputs: the result folder was sorted by hand

- **What happens:** Main cell 12 writes `unlabeled_spectra_fits/`. Its `fit_uncertian/` subfolder was filled by
  moving files by hand: when Main cell 38 ran, 2 uncertain-fit lists were still at the top level, and the top level now
  holds exactly the 113 single objects that Main cell 39 loaded (A5). Name collisions also removed results (KI-007).
- **v0 ref:** Main cells 12, 37–39.
- **v1 status:** `documented-only`.
- **Audit refs:** —

### KI-066 — Truth tables and exclusion lists were curated by hand

- **What happens:** `Size DF Corrections 11_23.csv` (true sizes of the literature samples) has no generating code.
  `Nimbus_070721_labeled_HT_Run.csv` (Application 2's labeled rows) has hand-edited names such as
  `H1_Post_Clean_actually_g7` and `B4_Pre_Clean_sonic_0720`, seven rows from other runs, and columns named
  "Predicted …" for TEM-labelled samples; no code shows how it was built (A7). Exclusions by name (`Zhang_2021`; the
  "Crazy synthesis conditions" list in Edge cells 7 and 9) are hard-coded.
- **v1 status:** `documented-only` (these files and lists are inputs to v1).
- **Audit refs:** A6-23, A7-17

### KI-067 — Missing files

- `AuNR Simulations/DF_Full_1_20_2021.joblib` (Fig1 cell 2): the single-particle simulation table behind Fig 1b and the
  dotted curves in Fig 1d. Not in the dataset; v1 redraws these approximately from the profiles file (KI-071).
- `Spectra_to_predict/Wang/` (Main cell 35, a demo): not in the dataset; not needed.
- `Predictions/790 nm on red cutoff/`, `Predictions/<c> nm on/`, `<c> nm on processed/` (c ≠ 790),
  `790_nm_on_red_cutoff.joblib`: see KI-062 and KI-063.
- `Fact_no_blanks.csv` (HT-val cell 6, SI S9) is in the dataset but no code produces it. S9 averages come from it while
  the subtracted baseline comes from `Fact.csv`; a double baseline subtraction is possible (**unverified**).
- The SI S5 inputs `06232021…06252021_AuNR_Nirvana*.csv` (NaBH4-2 cell 8) have no producer in the repository.
- `diff` (NaBH4-1 cells 9–10) is never defined, so SI S6 cannot be regenerated from the raw files; the stored
  `Nirvana_data_processed.csv` in the NaBH4 folder can be used instead.
- **v1 status:** `documented-only`.
- **Audit refs:** A6-03, A6-17, A7-18, A7-26, A7-31

### KI-068 — Notebook outputs come from several sessions and unsaved cells

- Main: at least three interleaved sessions; `%autoreload 2` means the library could change between cells; cell 65
  uses `pred_len`, which no cell defines; cells 60–63 ran about 70 executions after the object they plot (their data
  are identical, A5); stale numeric comments show that earlier runs gave slightly different numbers (about 1e-5
  relative).
- Edge: cell 9 errored; `summary_stats` is used before it is defined; execution counts repeat.
- Flow: cell 15 fails with `NameError` (the variable is defined in cell 22).
- App2-code: `inputs` was reshuffled in unsaved cells, and `fit_all_models` was redefined in an unsaved cell (cell 32
  printed R², not MAPE, and overwrote `all_results`).
- App2-fig and HT-raw: unsaved executions; repeated execution counts.
- NaBH4-1: cell 14 (SI S6) relies on `fig` from cell 7 and on the undefined `diff`.
- **Consequence:** running a notebook top to bottom does not reproduce its saved outputs. v1 replaces the notebooks
  with library functions that take explicit inputs, called by two figure notebooks that run top to bottom.
- **v1 status:** `documented-only`.
- **Audit refs:** A5-10, A5-25, A6-13, A6-14, A6-16, A7-08, A7-09, A7-18, A7-19, A7-37

### KI-069 — SI S1e–g and S2 were drawn by an older version of the library

- **What happens:** Fig1 cell 13 calls `calc_overlap_from_lit(…, show_overlap_plots=True)`, but the committed method
  takes `show_plot`, so the cell raises `TypeError` with the committed code; its recorded warnings carry today's line
  numbers, so the file was edited in place after the cell ran. The committed axis limits (10–80 × 5–20 nm) reproduce
  SI S3's diameter range only (the published S3 spans 10–75 nm in length, hence no 80 nm tick), and not S1e–g and S2,
  which use about 10–200 × 5–40 nm. Edge cell 8's plots come from a version without the
  `if show_plot:` guard. The computed values are unchanged (Long Rod overlap 0.60099 in both).
- **v0 ref:** `AAA.py:6500`, `6619–6682`; Fig1 cell 13; Edge cell 8.
- **v1 status:** `documented-only`. v1 keeps both of v0's axis ranges, `S1_S2_LIMITS` (10–200 × 5–40 nm) and
  `S3_LIMITS` (10–80 × 5–20 nm), in `aunr_sma.analysis.figure_data`, and draws S3 over the published 10–75 × 5–20 nm
  (`plot_si_s3`); the overlap values are the same in all versions.
- **Audit refs:** A4-06, A6-01, A6-02, A6-18

### KI-070 — Panels edited after export

- Fig 4e: the paper shows a horizontal dashed baseline where Main cell 76 draws a vertical line at 790 nm.
- Fig 4f: no generating code; it is Main cell 75's panel with a hand-drawn baseline.
- Fig 1b: assembled by hand from the single-particle panels of Fig1 cells 14–16.
- Titles were edited in Fig 1c, 1d, 2a and SI S1b–d; the labels and legend of Fig 3e–h were restyled.
- Fig 2a–d: titles, y labels and y ticks removed; "Aspect Ratio" without "(nm)"; AR ticks 2.5/7.5/12.5; larger text.
- Fig 3e–h: titles and per-panel legends removed (one shared legend); axis labels "AuNP-SMA Predicted μL (nm)" /
  "ML Predicted μL (nm)" and similar (panel g "ML Predicted AR"); panel h ticks 0.6/1.0/1.4; larger text.
- Fig 3i–l: v0's titles ("len means" etc.) removed; x labels "μLength (nm)", "σLength (nm)", "μAR", "σAR" and y label
  "# Spectra" added; fewer ticks; text the size of Fig 3e–h's; axes about 1.2 times as wide as tall.
- SI S1 was assembled and edited after the code ran: b–d titled Lengths/Diameters/Aspect Ratios and f "True
  Population"; y ticks removed in a–d and y labels in c–d; S1a redrawn over 350–1350 nm with ticks 400/800/1200; the
  12.5 tick removed in d; colour bars labelled at every other level; panels rescaled; text retyped (Myriad Pro);
  colours converted to CMYK.
- SI S3: length axis 10–75 nm (no 80 tick).
- **v1 status:** `documented-only`. At the author's request v1 draws Fig 2a–d, Fig 3e–h, Fig 3i–l, SI S1 and SI S3
  with the published labels, ticks, titles and layout (`fig2.style_*_as_published`, `fig3.style_ml_parity_as_published`,
  `fig3.style_unlabeled_histogram_as_published`, `si.plot_si_s1`, `si.plot_si_s3`); the data are unchanged.
  Drawings added at assembly (Fig 1b brackets, Fig 1c braces, the Fig 4e–f baselines, S1's arrows, Σ images and
  equations, panel letters) and the typeface are not reproduced.
- **Audit refs:** A5-19

### KI-071 — Figures that cannot be regenerated from the repository

- **SI S7** (rods + spheres + growth solution): made with a pre-release version of the fitting procedure that was
  later overwritten and never version-controlled (the author, 2026-11-28). The closest surviving code,
  `fit_jakob_sphere_method`, matches its styling, but its growth-solution path cannot run (`self.h12` is never set,
  and list arithmetic then fails; A2-20). v1 rebuilds S7 as a three-case analysis of why a sample with spheres and
  unreacted growth solution defeats a fit of its whole spectrum (`si_extra.si_s7_cases`; designed with and approved
  by the author, 2026-11-28).
  - **Inputs** (identified from the published panel): sample H2_nimbus_052621 (the only post-clean spectrum matching
    the published sample, RMS 0.006; Savitzky-Golay 101, 3; 401–1300 nm); growth solution H12_0707 (07/07/2021
    plate; the 05/26 run's own H12 is not in the dataset), smoothed with Savitzky-Golay (251, 1) because its raw
    spectrum is dominated by detector noise above about 900 nm and has no sharp features (scaled, it matches the
    published purple curve to RMS 0.0011); TEM `H2_nimbus_052621.mat`, 2358 rods (the overlap's truth,
    33.0(8.7) × 9.6(2.5) nm) and 2848 near-spherical particles; `sphere_profiles_091321.joblib`, whose invalid cells
    are discarded, never repaired (KI-098).
  - **Method:** the paper's rod model (`len_dia_correlation`: its nine start points from the 784 nm peak, its bounds
    and bound-hit rule; maxfev 80000), v0's composite `(rods + f_s·spheres + f_gs·growth) / max`, and the paper's
    overlap with the TEM rods. (1) Rods only (9 starts, all agree): rods 115.1 ± 16.9 × 39.3 ± 8.7 nm, fit RMS
    0.039, overlap 0.0007. (2) A priori: rods, a normal sphere population (v0's seeds and bounds) and both amounts
    all fitted from 54 starts (9 × 2 sphere seeds × 3 amount starts): the best spectral fit (RMS 0.0086, reduced χ²
    0.744; spheres 0.427, growth solution 0.178) but rods of 73.7 × 21.0 nm (overlap 0.0008); 50 starts accepted,
    35 of them at this fit and the rest in a flat valley of near-equal fits (χ² 0.750–0.764, rods 70–90 nm long);
    4 sphere-heavy fits (rods 22 × 6 nm with D on its bound, spheres 0.90) rejected by the bound-hit rule; the
    sphere sizes end at their bounds. (3) TEM-informed: each TEM sphere is binned at its long axis and aspect ratio
    on the simulations; the 1319 on valid cells (long axis 20.7 ± 4.2 nm; discarded: 1218 on invalid cells, 242
    with a long axis below 9.5 nm, 75 with an aspect ratio above 1.6) give a summed sphere peak of 0.491 relative to
    the counted rods' peak, which fixes the sphere amount; rods and growth amount fitted from 18 starts, all agree:
    rods 31.7 ± 3.3 × 8.3 ± 0.8 nm, growth solution 0.298, fit RMS 0.017, overlap 0.31.
  - **Panel = TEM-informed case** (`si_extra.si_s7_recreation`, `plot_si_s7`). Differences from the published
    panel: growth solution 0.298 against 0.177; spheres 0.491 against about 0.50; fitted rod spreads about a third
    of the TEM's (the correlation at its 0.2 bound). Against the digitised published curves: prediction RMS 0.022,
    rods 0.025, spheres 0.032, growth solution 0.056.
  - **Verification:** the tests fit cases 1 and 3 and evaluate case 2's model once at its recorded best fit; the
    full 54-start sweep of case 2 (about 10 minutes) is run only by the notebook.
- **SI S8** (hemispherical vs flat tips): no generating code in v0, and the simulations were not in the dataset. The
  author supplied their SCUFF-EM simulation folders (2026-11-28). Among the 4,565 simulated rods in
  `Simulations/data_wires_high_res.csv`, one size matches the published panel: D 24 nm, L 56.988 nm (aspect ratio
  2.375; rows 2324 `wireSphEnds` and 3861 `wire`, gold "Au-Johnson" in a medium of permittivity 1.8). Against the
  digitised published curves the RMS is 0.0063e-14 (spherical tips) and 0.0081e-14 m² (flat tips), about 0.6 % of
  the peaks; the next-best sizes fit 3–4 times worse. A duplicate of the same rod on another frequency grid (L 57.000
  nm, rows 1014 and 3519) fits almost as well (0.0070e-14, 0.0087e-14), but only the 56.988 nm grid reproduces the
  corners of the published lines below 600 nm. v1 ships these two spectra with the package
  (`aunr_sma/resources/si_s8_tip_geometry.csv`, provenance in its header) and draws S8 from them
  (`si_extra.si_s8_tip_geometry`, `plot_si_s8`), converting frequency to wavelength as 2πc/ω (with c = 3e8 the fit
  is worse: 0.010e-14, 0.014e-14). Verification test: `test_si_s8_matches_published`.
- **SI S4** (experimental vs simulated-from-TEM spectrum): no generating code in v0 (no notebook simulates a spectrum
  from TEM sizes; `TEM_sizes.fit` is a string literal, not code). v1 rebuilds it from Long Rod's TEM size histogram
  and the simulated single-particle spectra, min-max normalised over 401–1699 nm; the digitised published curves sit
  on v1's within about 0.003, and the author confirmed the rebuild.
- **SI S2, rows 1–2**: no generating code (row 3 is Fig1 cell 13). While building v1 they were identified as
  B3_Post_Clean and A12_Post_Clean, the only TEM data that match both published colour-bar scales and the blob extents;
  the author confirmed. `aunr_sma.analysis.figure_data.si_s2_projection_examples` rebuilds S2 from these TEM results
  and the stored populations.
- **Fig 1b and the dotted curves of Fig 1d**: `DF_Full_1_20_2021.joblib` is missing (KI-067). v1 redraws them from
  the profiles file at the sizes whose peak positions match v0's panels (the author accepted this).
- **Fig 4i**: no recorded code made it. The best match by far is Long Rod's predicted population as drawn by v0's
  `calculate_overlap` (`Fig_3_predicted_population.pdf`); the author confirmed, and v1 draws it that way.
- **Fig 1a** is a drawing.
- **v1 status:** `not-reproducible` (the exact Fig 1b/1d curves; S7 rebuilt as a three-case analysis, panel =
  TEM-informed case; S8 rebuilt from the authors' simulations; S2 rows 1–2, S4 and Fig 4i are rebuilt and confirmed
  by the author).
- **Audit refs:** A2-20, A6-03

### KI-072 — Software environment of the published runs

- **What happens:** The notebooks printed Python 3.7.11, NumPy 1.21.5, pandas 1.3.5, numba 0.53.1, matplotlib 3.5.1
  and joblib 1.1.0 (Windows, Anaconda); the `v0.0.0` README lists the same versions and nothing else. The SciPy and
  scikit-learn versions were not recorded. scikit-learn was at least 1.0 (its estimators report
  `loss='squared_error'`), which on Python 3.7 means 1.0.x. The PAPER FILES inputs were parsed with pandas' legacy
  float parser, i.e. not by pandas 1.3.5's default (reference re-run). On Windows NumPy's default integer is 32-bit, so
  stored `lengths`, `diameters` and HT `wavelengths` are `int32` (values identical).
- **v1 status:** `documented-only`.
- **Audit refs:** A1-34, A7-15

### KI-073 — Result files are named without a run identifier and overwrite each other

- **What happens:** Results are saved as `<folder><prefix><name><suffix>.joblib`. Two runs into the same folder
  overwrite each other silently (Main cells 17 and 14 both write `040424_validation/`), and a spectrum whose procedure
  changed between runs leaves stale files under another prefix, which a file-listing analysis would count twice.
  Figure PDFs are written to the working directory under fixed names, so later calls overwrite earlier ones
  (`Fig_4_overlaps.pdf` is rewritten by every `visualize_overlaps` call, 16 times in the Edge notebook; the three S2
  samples overwrite each other).
- **v1 status:** `preserved` for result files: `aunr_sma.pipeline` saves each result under v0's file name in the
  `output_dir` it is given, so same-name results still overwrite each other; `run_batch` logs a warning that lists the
  inputs sharing a name (KI-007). `fixed-no-result-change` for figures: library code writes no files.
- **Audit refs:** A3-33, A4-07

---

## 4. Robustness and portability problems

None of these changes a published number. Unless the entry says otherwise, v1 fixes them (`fixed-no-result-change`).

### KI-074 — Hard-coded Windows paths

- **Problem:** Data and profiles load from `C:/Users/smgls/PycharmProjects/Data_Models_and_Spectra/…`, and several
  folder names differ from the dataset (`Predictions/Nimbus_033021` → `Nimbus_033021_fits`, `NIMBUS Spectra/` → root,
  an extra `unlabeled_spec_from_lit/` level). Other files are read relative to the working directory.
- **v0 ref:** `AAA.py:126–130`; Main cells 2, 10–20, 35, 37, 52, 70, 72, 79; HT-val cell 3.
- **v1 status:** `fixed-no-result-change` (one configurable data directory).
- **Audit refs:** A1-17, A5-21, A7-29

### KI-075 — Files written into the working directory

- **Problem:** Library and notebook code write PDFs (`fig_1_predicted_aunr.pdf` from every `sim()` plot, `Fig_*`,
  `overlap_illustration_*`), result files and CSVs into the current directory. HT-val cell 4 overwrites the dataset's
  `Fact.csv` if run in the data folder; HT-raw cell 30 writes 14 per-well files.
- **v0 ref:** `AAA.py:1183`, `6283`, `6392`, `6633–6681`; `IOC.py:443`, `553`; HT-val cell 4; HT-raw cell 30.
- **v1 status:** `fixed-no-result-change` (explicit output paths; library code writes nothing by itself).
- **Audit refs:** A1-16, A4-07, A5-20, A6-25, A7-30, A7-34

### KI-076 — Plotting side effects in library code

- **Problem:** Every `Absorption_decon(...)` draws and shows two figures, even with `show_sim=False`. `process_tems`
  computes histograms with `plt.hist2d`, drawing into whatever figure is current (a TEM histogram appears under another
  title in Main cell 35). `calculate_overlap` prints and, in its sphere branch, shows an empty figure. Plotting methods
  change the global `rcParams['pdf.fonttype']`. `contourf(…, cm='viridis')` passes an invalid keyword that matplotlib
  ignores with a warning (the default colormap is viridis anyway; newer matplotlib raises).
- **v0 ref:** `AAA.py:395–396`, `724–732`, `6137–6166`, `6181–6235`, `6271`, `6282`, `6632–6680`; `contourf` at
  `1190`, `1459`, `1864`.
- **v1 status:** `fixed-no-result-change` (`np.histogram2d` gives identical values; plots only when asked).
- **Audit refs:** A1-16, A1-29, A4-08, A4-09, A4-19, A4-36, A5-17, A6-19

### KI-077 — Files picked by position in unsorted file listings

- **Problem:** Example spectra and files are chosen by index into `glob` results (`Test_spectra[79]`, `[74]`,
  `[len-79]`, `[6]`, `[0]`, `output_files[12]`), whose order depends on the file system (Windows NTFS for v0).
- **Effect:** An alphabetical sort reproduces every pick that was logged (A3, A5).
- **v0 ref:** Main cells 22, 24, 30, 53, 70, 72.
- **v1 status:** `fixed-no-result-change` (sorted listings; examples selected by name).
- **Audit refs:** A3-32, A5-14

### KI-078 — Constructor inputs that crash or misbehave

- **Problem:**
  - Wavelengths are rounded in place, which changes the caller's array and fails on read-only arrays (pandas
    copy-on-write); rounding happens before the 1 nm spacing check, and sub-nanometre data then give duplicate points.
  - A spectrum reaching 1699 nm or beyond raises `IndexError`.
  - `guess_AR` returns `None` (then `TypeError`) if the longitudinal peak height is exactly 0.2, and it needs 500 or
    600 nm in range.
  - `blue_edge_location` must be an exact wavelength in the data (`list.index`).
  - `find_longitudinal` with a user-supplied threshold can start its extraction at a negative index.
  - Fit attributes exist only for spectra that pass screening; calling a fit on a rejected object fails. `fit_frontend`
    on such an object raises `TypeError` while building the start points (`50 / 'NA'`).
- **Effect:** No paper input triggers these.
- **v0 ref:** `AAA.py:210–229`, `305–372`, `412`, `474–493`, `579–620`, `682–699`.
- **v1 status:** `fixed-no-result-change` (v1 copies the input and raises clear errors; `fit_frontend` on a rejected
  spectrum raises `ValueError`).
- **Audit refs:** A1-05, A1-06, A1-10, A1-11, A1-14, A1-15, A1-19, WP-CORE-04

### KI-079 — `== None` comparisons on values that may be arrays

- **Problem:** Tests such as `long_dims == None` or `self.peak_indicies == None` raise "truth value is ambiguous" when
  the operand is an array. They work in v0 only because the values are lists, strings or None.
- **v0 ref:** `AAA.py:155–180`, `5958–5965`, `5997`, `6362`, `6724–6743`; `IOC.py:204`, `246`.
- **v1 status:** `fixed-no-result-change`.
- **Audit refs:** A1-15, A1-18, A4-14

### KI-080 — `sim()` overlays are misaligned for spectra that do not start at 401 nm

- **Problem:** `set_wavelength_scale` trims only the smoothed spectrum and its wavelengths; the raw spectrum and the
  smoothing residual keep the original grid, but `sim()` indexes them with simulation-grid positions. Its "unsmoothed"
  overlays and residual plots are therefore shifted for spectra not starting at 401 nm. Fig 1 is unaffected (Long Rod
  starts at 401 nm). `sim()` also sums the population in a pure-Python loop only to print it.
- **v0 ref:** `AAA.py:485–487`, `1153–1158`, `1251–1320`.
- **v1 status:** `preserved` for the computation: `AbsorptionDeconvolution.simulate` returns the residual with v0's
  simulation-grid indexing, so it is misaligned in the same cases. `removed-dead-code` for the rest: the overlay plots,
  the printed population sum and the AR/sphere branches of `sim()` are not ported (plots are drawn by
  `aunr_sma.plotting`).
- **Audit refs:** A1-09, A1-28

### KI-081 — Silent exception handling

- The post-hoc filters wrap the diameter test in `except TypeError: pass`, so samples without truths drop out silently
  (only `TypeError` is caught; an empty truth list would raise). This decides set membership and is `preserved`.
- Edge cells 7 and 9 wrap true-value parsing in a bare `except: pass`, so a parse failure sends an object to "No true
  vals"; the name variable is reused across loops. NaBH4-2 cell 10's bare `except` leaves two plate grids empty. Main
  cells 71 and 73 print a stale global `file` in their handlers. Main cell 102 is discussed in KI-032. These are
  notebook-only (`documented-only`).
- **v0 ref:** Main cells 39, 55, 71, 73, 102; Edge cells 7–9, 16; Flow cells 3, 18; NaBH4-2 cell 10.
- **v1 status:** `preserved` (analysis filters) / `documented-only` (sorting and plotting cells).
- **Audit refs:** A3-37, A5-23, A6-22, A6-23, A7-25

### KI-082 — Fragile text handling of truths in `tabulate_results`

- **Problem:** `tabulate_results` rebuilds `true_values` from its own header text with a character filter
  (`char not in 'Predictions'`): a "nan" in a later field becomes "a" and raises, exponents are dropped, and only the
  first field is checked for "nan". With no TEM data and no truths the header is `nan(nan)…` with runtime warnings. The
  overlap is computed before the parse, so the projected-normal metric with `true_values=None` raises. Truths exist as a
  dict (constructor), a list (notebooks) and a text header.
- **v0 ref:** `AAA.py:5965–5986`, `6695–6758`.
- **v1 status:** `fixed-no-result-change` (v1 computes truths numerically, KI-024; identical values on all 92 stored
  results with TEM data and all 612 TEM statistics; without TEM data or truths it returns NaNs, as v0's `nan(nan)`
  header did, and an empty truth list raises `ValueError` where v0 raised `IndexError`).
- **Audit refs:** A4-12, A4-13, A4-15

### KI-083 — Aggregation code assumes unique names and relies on string tags

- **Problem:** `test_spectra_fit` de-duplicates column names but not rows, so two objects with the same name would
  misalign its tables; `visualize_predictions` (Main cell 81) appends one entry per matching file, with the same risk.
  `visualize_overlaps` assigns objects to subsets by `'650' in fit_description` and by `'rel_std'` in the *first*
  `fit_results` key (dictionary order). The key fallback in `test_spectra_fit` wraps 40 lines in `except KeyError`.
  Main cell 81 tests for `'rel_std'` anywhere in the full file path, so a folder name containing it would change the
  fit type read.
- **Effect:** None in the paper sets (no duplicate names; one key per object; no folder name contains `rel_std`).
- **v0 ref:** `IOC.py:197–310`, `IOC.py:513–536`; Main cell 81.
- **v1 status:** `documented-only`. The Application 1 workflow tests the file name only, and raises on two predictions
  for the same sample.
- **Audit refs:** A3-05, A4-25, A4-27, A4-30, WP-WORKFLOWS-04

### KI-084 — Rows and columns aligned by position

- **Problem:** The HT preprocessing assumes NIRVANA row *n* is the same well as plate-reader row *n* and that H12 is
  last (`range(95)`); this was checked for the 04/01/2021 file (A7) but not for the 05/12 and 06/2x files behind SI S5
  and S6 (**unverified**). `amts.iloc[:-1]` drops a trailing empty row, not H12 as intended (harmless after the merge).
  TEM CSV files are read by column position (only the Murphy TEM files, which are not in the validation set).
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
| `GaussianProcessRegressor()` (App2-code 7) | default kernel now optimised: every score changes | v0's fixed `C(1) * RBF(1)` |
| `pd.merge`, non-unique index (HT-raw 23) | pandas ≥ 2 no longer sorts the rows by well | explicit stable sort |

The last two rows were found while building v1; v1 matches the stored values in both cases (T4 and T1 in
[docs/verification.md](docs/verification.md)). pandas' pre-1.3 float parser, used for the stored inputs, has no
replacement in pandas 3 (KI-092).

- **v1 status:** `fixed-no-result-change`.
- **Audit refs:** A1-04, A1-05, A4-24, A4-28, A4-30, A7-16, A7-24, A7-36, A7-41

### KI-086 — Stored result files reference v0 module paths and old library internals

- **Problem:** The result files are pickles of `AuNR_Automated_Analysis.Deconvolution_Output`, the aggregates are
  pickles of `Input_Object_Creation.test_spectra_fit` holding pandas 1.3 DataFrames,
  `Spectra_amts_predicted_sizes.joblib` is a pandas 1.3 DataFrame, and `ML_models.joblib` holds scikit-learn 1.0
  estimators. Renaming the modules breaks loading. With a stand-in class the result files load on NumPy 2.5 /
  pandas 3.1 with every array bit-identical; the pandas 1.3 DataFrame needs a small loader shim; `ML_models.joblib`
  does not load on current scikit-learn (reference re-run).
- **v1 status:** `fixed-no-result-change` for the result files and DataFrames: `aunr_sma.legacy.load` maps
  `Deconvolution_Output` to `aunr_sma.results.DeconvolutionOutput` and `test_spectra_fit` to
  `aunr_sma.legacy.LegacyTestSpectraFit`, and rebuilds pandas 1.3 DataFrames; every array loads bit-identically.
  `ML_models.joblib` was read once in the paper-era environment by
  `verification/legacy_extraction/extract_application2.py`: the recovered row order is the library constant
  `aunr_sma.workflows.application2.TABLE_S2_ROW_ORDER`, and the stored CV results are reference data of the
  verification suite. v1 never unpickles scikit-learn objects (KI-039).
- **Audit refs:** A4-33, A7-14

### KI-087 — Performance

- **Problem:** Every `Absorption_decon(...)` loads four profile files (about 1.1 GB), although the paper uses only one,
  and `run_fit_on_all` builds two objects per spectrum. Each model evaluation builds a new normal distribution and the
  full 1299-point spectrum before slicing it; the size statistics use a Python double loop. `visualize_predictions`
  reloads all 44 result files for each of the 95 wells (4180 loads).
- **v0 ref:** `AAA.py:126–130`, `1444–1477`, `5813–5817`; Main cell 81.
- **v1 status:** `fixed-no-result-change` (profiles loaded once; same arithmetic).
- **Audit refs:** A1-17, A1-28, A2-11, A3-23, A5-22

---

## 5. Dead code removed in v1

No notebook that made a paper figure reaches the code below, so v1 does not port it. It remains in tag `v0.0.0`. Its
bugs are listed for completeness; none affects a published result.

### KI-088 — Unused fit variants and `full_fit` branches

- **What is removed:** 14 of the 16 `fit_*` variants in `AAA.py:1535–3860` (skew-normal, rods + spheres, AR-matrix,
  length–AR and sphere fits), the seven variants in `AAA.py:3864–4899`, `fit_bootstrap` (`AAA.py:5852`), the
  `fit_type='all'` branch of `fit_frontend`, and the `full_fit` branches `guided_ar_len_matrix_spheres`,
  `fit_spheres_temp`, `fit_spheres` and `sphere_first_ar_len_matrix`. Only `fit_len_dia_correlation` and
  `fit_len_dia_correlation_rel_std` are on the paper path.
- **Why dead:** every saved `fit_frontend` call in the notebooks uses `'len_dia_correlation'` or
  `'len_dia_correlation_rel_std'`; nothing calls `full_fit`, `fit_bootstrap` or a variant directly.
- **Notable bugs they contain:**
  - The growth-solution path of `fit_jakob_sphere_method` cannot run (`self.h12` never set; list arithmetic), which is
    why v1 rebuilds SI S7 only approximately (KI-071); its non-h12 plot references an undefined variable.
  - `'fit_spheres'` passes `bounds` into the wrong parameter and returns None; `'fit_spheres_temp'` needs
    `sphere_ratio`, which defaults to None; `'len_dia_correlation_temp'` has no initial guesses or bounds.
  - Sphere fits fill 90 of 91 Gaussian values, use `np.arange(1, 1.6, 0.1)` (7 values, not 6), lack `try/except`
    around `curve_fit` (maxfev 80 000) and always plot; several store raw parameters where callers expect size
    statistics; `fit_len_dia_correlation_spheres` hard-codes rod means 47.2/9.8 nm.
  - AR-matrix fits crash on NumPy ≥ 1.25 (`ndarray != []`), round `self.ars` in place and weight AR twice.
  - The skew-normal variance uses (1 − 2δ/π) instead of (1 − 2δ²/π); the skew population uses magic constants and
    private SciPy helpers.
  - `fit_bootstrap` uses an unseeded RNG, a residual not cut to the fit window, and leaves the spectrum perturbed.
  - `'sphere_first_ar_len_matrix'` runs about 10 000 fits and never sets a best fit.
- **v1 status:** `removed-dead-code`.
- **Audit refs:** A2-12, A2-13, A2-14, A2-15, A2-16, A2-17, A2-18, A2-19, A2-20, A2-21, A2-22, A2-23, A2-24, A2-25,
  A2-26, A2-27, A2-28, A2-30, A3-19, A3-21, A3-24, A3-25, A3-26, A3-27, A3-28, A3-29, A3-30

### KI-089 — Unused helpers and options in `Absorption_decon`

- **What is removed:** `gaussian`, `multivariate_skewnorm`, `lin_scaling`, `bivariate_gaussian_skew_len_dia`,
  `ar_population_*`, `create_ar_matrix`, `ar_matrix_correction`, `set_baseline` (`blue_baseline` is never True), the
  `red_edge_threshold` branch (never passed), the `smooth_spectrum=False` branch, the three unused profile loads,
  unused attributes (`NS_sizes`/`NS_Sizes`, `*_to_hist`, `*_list`, `transverse_peak_intensity`), the AR/sphere branches
  of `sim()`, and `calc_diameter_stdev`, whose value (the SD of AR, despite its name) is only printed.
- **Notable bugs they contain:** `smooth_spectrum=False` leaves `smoothed_intens` unset (`AttributeError`);
  `create_ar_matrix` rounds `self.ars` in place and uses strict inequalities; `ndarray != []` raises on NumPy ≥ 1.25;
  `multivariate_skewnorm` uses variance² as a scale and private SciPy imports at module level; `sim()` raises
  `UnboundLocalError` for other fit types; the constructor docstring documents arguments that do not exist.
- **v1 status:** `removed-dead-code`.
- **Audit refs:** A1-08, A1-18, A1-21, A1-23, A1-24, A1-25, A1-26, A1-30

### KI-090 — Unused parts of `Deconvolution_Output`, `TEM_sizes` and `Input_Object`

- **What is removed:** `compare_to_true_vals` (uses an attribute that never exists),
  `show_best_fits` (`pass`), `get_true_vals`, `generate_true_predicted_distributions` (always raises: 851 vs 86
  points), `plot_true_distributions`, `compare_distributions_to_tem`, the AR and sphere branches of
  `calculate_overlap`; the whole `TEM_sizes` class (its `fit` is a string literal, not code; CSV mode is broken); the
  whole `Input_Object` class; 14 unused imports in `IOC.py`; the `'catagory'` branch of `r_squared`.
  (`add_true_vals` is kept: the notebooks call it to attach true sizes.)
- **v1 status:** `removed-dead-code`.
- **Audit refs:** A4-17, A4-18, A4-19, A4-21, A4-22, A4-23, A4-24, A4-29

### KI-091 — Dead notebook cells and helpers

- **What is removed:** exploratory or broken cells whose output reaches no paper item, for example Main cells 5–6, 9,
  16, 22, 35, 53–54, 56, 65–68, 85–88, 94–101, 105; Fig1 cells 5, 8, 17–20; Edge cells 2, 4, 8, 11–13, 19–21; Flow
  cells 2–5, 13, 15–16, 21, 25; App2-code cells 10–11, 21–36; App2-fig cells 13–14; most of HT-raw (kinetics, peak and
  contour exploration, scatter subtraction); and the helper functions copied into four notebooks (`scale`, `zero`,
  `binning`, `diffs`, `smooth`, `binner`, `scat_subtract`, `scat_subtract_noneg`).
- **Notable problems they contain:** Main cell 65 swaps prediction and truth and depends on an undefined variable;
  hard-coded error bars in Main cells 68/99 disagree with the current results; three saved errors in HT-raw; HT-raw
  cell 30 titles every well with F12's conditions; output files named with the wrong date; plate 06232021 paired with
  the 04142021 input file; `scat_subtract_noneg` can build infeasible bounds (lower > upper), which newer SciPy may
  reject.
- **v1 status:** `removed-dead-code`.
- **Audit refs:** A5-10, A5-11, A6-26, A6-27, A7-28, A7-33, A7-34, A7-35, A7-36, A7-39

## 6. Found while building v1

These were found while v1 was built and checked against v0 (build findings WP-CORE-…, WP-ANALYSIS-… and
WP-WORKFLOWS-…; the checks are described in [docs/verification.md](docs/verification.md)). Findings that extend an
earlier entry were merged into it instead (KI-007, KI-017, KI-019, KI-023, KI-024, KI-025, KI-027, KI-039, KI-052,
KI-064, KI-078, KI-083); the appendix maps every build finding to its entry. IDs continue the numbering, so this
section is ordered by ID, not by theme.

### KI-092 — Current pandas parses the spectrum CSVs 1 ulp differently

- **v0 ref:** `AAA.py:189` (`pd.read_csv(self.filepath)`); HT-raw (`Nimbus_033021_full.csv`).
- **What happens:** The inputs stored in the paper's result files were parsed with pandas' pre-1.3 default float parser
  ("legacy"): the stored `inputted_spectrum` and `wavelengths` equal `pd.read_csv(..., float_precision='legacy')` bit
  for bit, not pandas 1.3.5's default parser (reference re-run). pandas 3 has no legacy parser, so v1 reads the same
  CSVs with values that differ by up to 1 ulp. `Unlabeled_HT_Run_Raw_data/Nimbus_033021_full.csv` was also written
  from legacy-parsed values (differences up to 3.3e-16); it is not on a paper path.
- **Effect on published results:** None; the figures are drawn from the stored results. A re-fit from the CSV differs
  from a re-fit from the stored arrays by about 3e-8 relative. Extends KI-072.
- **v1 status:** `not-reproducible` (the legacy parser is not available). To reproduce a stored fit exactly, fit the
  arrays stored in the result object, as the T3 check does.
- **Audit refs:** WP-CORE-01, WP-WORKFLOWS-02

### KI-093 — Some digitised spectra are not on a 1 nm grid and are interpolated

- **v0 ref:** `AAA.py:210–229` (rounding, then "BIG ISSUE STOPPPPPP" and `interp1d` when the spacing is not 1 nm).
- **What happens:** Wavelengths are rounded to whole nanometres; if the steps are then not all 1 nm, the spectrum is
  linearly interpolated onto a 1 nm grid (with a printed warning only). Checked on the dataset, 40 CSVs take this
  branch: the 12 `Zhang_2021` spectra in `All Spectra Corrected 11_23/`, and in `unlabeled_spec_from_lit/` 10
  `Leonid_Vigderman_2013` spectra, `Katherinne_Requejo_2017_Figure_1A_Orange` and 17 `Zhang_2021` spectra. Their
  wavelength columns are not monotonic (some jump back by more than 100 nm), so the fitted curve is an interpolation
  through re-ordered points.
- **Effect on published results:** None found: none of these spectra is among the fits used in Fig 2, 3i–l or 4k–l
  (checked), and Fig 4j leaves out `Zhang_2021` by name. The two stored "Requejo, et al" results of Fig 3i–l come
  from `Katherinne_Requejo_2017_Figure_2_Green` and `_Figure_2_Red`, not from the interpolated spectrum (KI-007).
- **v1 status:** `preserved` (same interpolation; v1 logs a warning).
- **Audit refs:** WP-CORE-06

### KI-094 — `run_fit_on_all` without an output folder fails after fitting

- **v0 ref:** Main cell 4 (`output_filepath = None` default; `joblib.dump(…, output_filepath + prefix + name + …)`).
- **What happens:** The save step concatenates `None` with a string, so a call without an output folder raises
  `TypeError` after the fits have run, and the result is lost.
- **Effect on published results:** None; every saved call passes a folder.
- **v1 status:** `fixed-no-result-change` (`analyze_spectrum` and `run_fit_on_all` return the result and save nothing
  when no folder is given).
- **Audit refs:** WP-CORE-07

### KI-095 — The edge-cutoff archive uses Deflate64, which Python cannot read

- **v0 ref:** dataset file `Edge_cutoff_data/edge_cutoff_data.zip` (Edge cells 16–22 read the extracted files).
- **What happens:** The 16 aggregates in the archive (6.2 GB) are compressed with Deflate64 (zip method 9). Python's
  `zipfile` lists them but cannot decompress them, and libarchive's `bsdtar` (3.7) rejects the method as well. Info-ZIP
  `unzip` 6.0 and 7-Zip extract them (checked with `unzip`; CRCs verified).
- **Effect on published results:** None; it only affects how the Fig 4j inputs are obtained.
- **v1 status:** `fixed-no-result-change`. `scripts/download_data.py` extracts the archive with `unzip` or 7-Zip into
  `Edge_cutoff_data/edge_cutoff_data/`, skipping files already extracted; `fig4j_edge_cutoff()` reads them from there
  by default and names the extraction command when they are missing.
- **Audit refs:** WP-ANALYSIS-03

### KI-096 — Narrow diameter spreads give several chi-square minima one grid step apart

- **v0 ref:** `AAA.py:828–881` (population sampled at integer diameters), `AAA.py:1409–1533` (5-parameter fit),
  `AAA.py:5689–5692` (best start chosen by lowest χ²).
- **What happens:** The 5-parameter model evaluates the length × diameter population at whole-nanometre diameters
  (5–50 nm). When the fitted diameter SD is about one grid step or less, moving the mean diameter by 1 nm (with the
  length following at roughly constant aspect ratio) gives another local minimum with a similar χ², separated from
  its neighbours by high ridges. Which minimum the nine starting points reach depends on last-digit input differences
  and the SciPy version (KI-009, KI-019). Measured on the stored fit targets (χ² profile over D, and 31 re-fits from
  the stored target with relative noise of 0, 1e-14, 1e-10 and 1e-6):
  - **Application 1 well F5:** minima at D ≈ 6.3 nm (χ²red 3.308, the stored, published fit) and 7.3 nm (3.481).
    The stored, lower minimum wins 24 of 31 re-fits; the others give L 39.1 ± 6.4 nm and D 7.3 ± 0.7 nm instead of
    33.9 ± 5.5 and 6.5 ± 0.7 nm. AR mean and SD differ by at most 0.4 %. ρ sits at its lower bound (0.2) in both.
  - **Zhang_2021_Figure_S2_Red (red cutoff):** minima at D ≈ 27.4, 28.4, 29.4 and 30.4 nm (χ²red 0.52, 0.42, 0.36,
    0.43; σD ≈ 0.53, just above its 0.5 bound; ρ at its 0.8 upper bound, which the bound test does not check, KI-012).
    The stored 28.4 nm fit is the usual outcome (29 of 31 re-fits) although 29.4 nm is lower. Both are far from the
    TEM sizes (36.6 × 7.5 nm).
  The bound-hit test rejects none of these solutions. The smoothed spectrum cannot be reproduced bit for bit on any
  machine: the paper-era environment differs from the stored fit targets by up to 3.6e-14 and v1 by up to 2.1e-14
  (checked for all 268 stored fits), so a fresh fit of such a spectrum can land in either minimum; the stored result
  is the reference.
- **Effect on published results:** Fig 3a–b at well F5 only (the stored, deeper minimum is the published value). A
  re-fit can move its length mean 33.9 → 39.1 nm and length SD 5.5 → 6.4 nm: one contour band in a narrow wedge at
  the top-left corner of panels a and b (about 3 % of the contoured area); panels c and d are unchanged. Zhang_2021 is
  excluded from Fig 4k by name and appears in no figure. Other fits with narrow diameter spreads may have the same
  structure; only these two were examined.
- **v1 status:** `preserved`.
- **Audit refs:** WP-VERIFY-01

### KI-097 — SI S5 compares two different recorded synthesis conditions (likely a robot glitch)

- **v0 ref:** `NaBH4_in_diglyme_experiments_2.ipynb` cell 11 (wells selected by name), cell 12 (plot); dataset
  folder `NaBH4_in_diglyme_experiments_2/` (`Nimbus Input 0624/06252021.csv`, `0624/06252021_AuNR_Nirvana.csv`).
- **What happens:** The caption describes repeat trials of one synthesis condition with a fresh and a one-day-old
  NaBH4 stock. The figure plots 06/24/2021 well D12 (fresh) against 06/25/2021 well F5 (one day old). According to
  both the robot input sheets and the processed tables, these are different conditions: D12 has H2O 25, HQ 100,
  NaBH4 120 + 20 µL; F5 has H2O 185, HQ 40, NaBH4 40 + 0 µL (CTAB 160, Au 50, Ag 25 in both). D12's condition was
  not run on 06/25; F5's condition was run on 06/24 in well E1. The same-condition pair E1 → F5 differs strongly
  (RMS 0.20 on max-normalised spectra; E1 shows no clear longitudinal peak, F5 one near 775 nm), and across all 16
  conditions run on both days the fresh and one-day-old spectra differ by RMS 0.044–0.29 (median 0.13), more than the
  published pair (0.064) in 14 of 16 cases.
- **Checked:** the processing did not swap wells. Each saved well spectrum matches the raw spectrometer well with the
  same label (06/24: 93 of 94, the exception a near-tie; 06/25: 92 of 95 against `06252021_AuNr_nd_fast.txt`, the
  exceptions near-ties); D12, E1 and F5 correlate 0.9997–0.99994 with their own raw wells. The saved 06/25 table was
  built from the `_fast` read; the other 06/25 read (`06252021_AuNr_nd.txt`) does not match it well by well, and
  what it contains is not recorded.
- **Author's explanation (2026-11-28):** most likely a robot glitch, i.e. the wells did not receive what the plate map
  records. (1) Many manual experiments show that diglyme preserves NaBH4 for days. (2) The two published spectra are
  virtually identical up to baseline subtraction and normalisation, which cannot be a coincidence.
- **Supporting checks:** of all 95 wells on 06/25, the spectrum closest to 06/24 D12 is F5 (correlation 0.995), as
  expected if D12 physically held F5's condition. The plate maps on file are self-consistent (for both days the plain
  map merged by v0 and the robot method sheet `Nimbus Input … - Sheet1.csv` agree in every well), so the mismatch is
  not clerical. It is also not a simple layout swap: 06/24 spectra match the same well position on 06/25 or 06/23 in
  only 1 of 94 cases. Which wells were affected, and how, cannot be recovered from the data.
- **Effect on published results:** SI S5. Per the author, its conclusion (NaBH4 in diglyme is stable for at least
  24 h) stands; the recorded reagent amounts for these runs, however, cannot be relied on. No other figure or table
  uses the 06/24 or 06/25 runs.
- **v1 status:** `changed` (the author's decision, 2026-11-28). v1's S5 (`nabh4.si_s5_data`) draws two manual
  syntheses of one recipe instead of the robot wells: `020420b` (02/04/2020, fresh 1.67 mM NaBH4 in diglyme) and
  `021120c` (02/11/2020, a fresh dilution of a 7-day-old diglyme stock), both by the ascorbic-acid route with 100 µL
  of NaBH4, from the authors' lab table `Lab_Experiments_And_Visualization/all_data_071621.csv` (added to the
  dataset for this). Each is min-max normalised over 450–1050 nm, where the recorded spectra end. The v0-replay
  comparison of S5 was removed from the verification suite.
- **Why this pair (checked when choosing):** the lab tables hold 19 fresh-vs-aged diglyme pairs with matching recorded
  conditions. On one metric (RMS of min-max-normalised spectra over 450–1000 nm, the 820–880 nm detector-noise band
  excluded) this pair differs by 0.038, the closest of the 19; the published robot pair gives 0.060 and two fresh
  syntheses made on the same day 0.075–0.077. The other pairs are mixed: the 02/04 vs 02/11 comparison at 50, 200 and
  300 µL gives 0.361 (rod peak lost), 0.049 and 0.100; stock diluted after 2, 8 or 9 days gives 0.052–0.244; the only
  24-hour pairs (1.67 mM solutions kept for a day, 02/05/2020) give 0.18–0.22 and lose or shift the rod peak. All
  February 2020 runs used re-used stir bars, which the lab notes say to regard with caution. With new stir bars, a
  5-day-old solution gives 0.053 (ascorbic acid, 07/2020) and 0.129 (hydroquinone), and a 12-day-old stock run the
  same day as its fresh control 0.067 (hydroquinone, 08/06/2020).
- **Audit refs:** WP-VERIFY-02

### KI-098 — The sphere profiles hold empty and negative cells; their "diameter" is the long axis

- **v0 ref:** `AAA.py` L130 (`self.sphere_profiles` from `sphere_profiles_091321.joblib`), L3057–3071
  (`fit_jakob_sphere_method`), L3370–3479 (`fit_spheres_distributions`); grids `self.sphere_dias` (10–100 nm) and
  `self.sphere_matrix_ars` (1.0–1.6).
- **What happens:** The sphere simulations are a 7 × 91 grid of (aspect ratio 1.0–1.6, diameter 10–100 nm) spectra.
  Over 401–1300 nm, 124 of the 637 cells are not usable. 82 hold only zeros: 45 of the AR 1.5 row (scattered from 10
  nm, and all of 78–100 nm), 23 of the AR 1.6 row (83–100 nm and five below 21 nm) and 14 single cells at the other
  aspect ratios. 42 have negative absorption (15 of them are nowhere positive), all at small sizes: diameters 10–14 nm
  at AR 1.0, 10–15 to 10–17 nm at AR 1.1–1.4 (and 21 nm at AR 1.2), 17 nm at AR 1.5 and 11–19 nm at AR 1.6. v1's
  check (`si_extra.valid_sphere_cells`): maximum positive, minimum not below −0.1 % of it, maximum at 500–700 nm and
  the 401 nm value 15–80 % of the maximum; it passes 513 cells, and every non-empty cell it rejects has negative
  values. The grid's "diameter" is the particle's **long** axis (short axis = diameter / AR): at equal diameter the
  integrated absorption (in photon energy) of AR 1.1, 1.2, 1.3 and 1.4 is 0.87, 0.77, 0.69 and 0.63 of AR 1.0, as for
  a volume ∝ D³/AR² (0.83, 0.69, 0.59, 0.51) with a modest per-volume gain of elongated particles; a short-axis
  diameter would give 1.1–1.4 (volume ∝ D³·AR).
- **Effect on published results:** none. Only v0's sphere-fit variants read these profiles, and they are dead code
  (KI-088). SI S7 was made with a pre-release procedure (KI-071); v1's rebuild treats the invalid cells as zero
  absorption in its a priori case and discards the TEM spheres that land on them (1218 of 2848) in its TEM-informed
  case. No cell is repaired.
- **v1 status:** `documented-only`.
- **Audit refs:** WP-VERIFY-03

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
| A2-29 | KI-014, KI-047 | A4-25 | KI-029, KI-083 | A6-28 | KI-020 |  |  |
| A2-30 | KI-088 | A4-26 | KI-029 | A6-29 | KI-058 |  |  |
| A3-01 | KI-001 | A4-27 | KI-083 | A7-01 | KI-039 |  |  |
<!-- /APPENDIX -->
