# Verification: v1 against v0 and against the paper's stored results

This folder is the paper-reproduction suite: a one-off proof that v1.0.0 gives the same results as
the v0 manuscript code and the published paper (see `docs/verification.md`). It is not part of the
regular test run; later versions that deliberately change results are expected to fail it.

- `tests/` + `fixtures/`: golden-value tests against v0's recorded outputs and the stored results.
  Run them with `uv run pytest verification` (needs the dataset; stops with instructions if it is
  missing; `-m "not slow"` skips the tests that run fits).
- `run_equivalence.py` (T2) and `run_t3.py` (T3): the harnesses described below.
- `legacy_extraction/`: scripts that ran once in the paper-era environment.

The v1 core (`aunr_sma.core`, `aunr_sma.io.spectra`, `aunr_sma.io.profiles`,
`aunr_sma.pipeline`) is a port of the v0.0.0 manuscript code. Two checks show that the
port changed nothing:

| tier | question | script | criterion |
|---|---|---|---|
| T2 | Does v1 compute exactly what v0 computes? | `run_equivalence.py` | bit-identical, in the same environment |
| T3 | Do v1 re-fits reproduce the stored paper results? | `run_t3.py` | same routing and stability verdicts; best-fit moments within 1e-2 relative |

Both need the dataset (`AUNR_SMA_DATA`) and take tens of minutes with 4 processes
(one fit takes 10-40 s and about 1.6 GB of memory).

```bash
export AUNR_SMA_DATA=/path/to/data
uv run python verification/run_equivalence.py --out reports/t2 --workers 4 --sweep
uv run python verification/run_t3.py --out reports/t3 --sets all --workers 8  # before releases
```

Each writes a Markdown and a JSON report into `--out` and exits non-zero on failure.

## T2: v0 and v1 in the same process

`v0_runtime.py` takes `AuNR_Automated_Analysis.py` and the two notebooks that define the
paper's procedure from the git tag (`git archive v0.0.0`), converts the module's CRLF line
endings to LF and applies `v0_modern.patch`. The patch is the only change to v0's source:

| v0 line | change | why |
|---|---|---|
| 190 | `.iloc[:,0].values` -> `.iloc[:,0].to_numpy(copy=True)` | pandas 3 copy-on-write makes `.values` read-only and v0 rounds the array in place |
| 5801, 5802, 5835 | `np.trapz` -> `np.trapezoid` | numpy 2.4 removed `np.trapz`; the function bodies of numpy 1.21.5 `trapz` and 2.5.5 `trapezoid` differ only in whitespace |

The notebook functions are executed from the notebook JSON (AuNR_SMA_Use_and_analysis
cells 3 and 4: `extract_spectra`, `run_fit_on_all`; Edge_cutoff_threshold_selection
cell 3: `run_fit_on_all_red_cutoff`), so the procedure is not re-typed. Runtime shims
that leave v0's source alone:

* matplotlib runs on Agg and `plt.show()` closes all figures (Jupyter's inline behaviour);
* v0's hard-coded `C:/...` profile paths are redirected to the dataset. The paper profile
  file is loaded once per process; the three other profile files v0 loaded are replaced by
  `None`, since no paper code path reads them (any access would raise);
* a stub `tabulate` module is registered when the package is missing (v0 only prints a
  table with it);
* the notebooks' size table and TEM list are empty, so `run_fit_on_all` attaches no true
  sizes or TEM data. `Deconvolution_Output.tabulate_results` still runs on v0's saved
  objects and adds `output_table` and `true_values = []`; these two analysis attributes
  are the only ones excluded from the comparison.

`cases.py` lists the spectra. For every case, the harness compares with exact equality
(`compare.strict_diff`: same types, dtypes, shapes, `np.array_equal`, same strings and
sentinels):

* the preprocessing state of the four constructor setups the procedure uses (first-pass
  classifier, 650 nm window, 790 nm window, full window);
* the returned object of `run_fit_on_all` / `run_fit_on_all_red_cutoff` vs
  `aunr_sma.pipeline.analyze_spectrum` with `paper_filters=False` (v0 applied no filters while
  fitting): every `fit_results` entry (population matrices,
  kopt, kcov, chi-square, size moments, start points, store_fits traces, the
  `'X0 outside of bounds'` / `'runtime error'` / `'Failed Fit…'` sentinels and the 3- or
  4-element layouts), every `DeconvolutionOutput` attribute, the route and stability
  verdicts, the saved file names and the saved files' contents, and which element of
  `fits` the best fit is;
* direct `fit_frontend(..., store_fits=True)` fits (Fig 4g/h) including the state left on
  the object (`population_matrix`, `reduced_chi`, `fits`, `bad_fits`, `best_fit`, ...);
* Fig 1c/1d: `sim()` of the stored Long Rod population, and the parameter branch of
  `sim()` for both models.

`--sweep` adds a preprocessing-only comparison (no fits) of the constructor setups for
every literature CSV (smoothing 5, 13, 51 and 101; with smoothing 51 also the 800-850 nm
blue edges of the cutoff sweep, AuNR_SMA cell 19), every unlabeled-literature CSV and every
HT validation spectrum.

## T3: v1 re-fits vs stored paper results

The stored results were made with scipy <= 1.7 on Windows, so bit-identity is not
expected (the trust-region path depends on the scipy and LAPACK versions; R1 measured
that v0 itself reproduces them only to 9e-4). `run_t3.py` re-fits each stored result from
the input arrays stored inside it (`inputted_spectrum`, `wavelengths`; the paper's CSVs
were parsed with the pre-1.3 pandas parser, which pandas 3 no longer offers) with its
stored smoothing parameters, and requires the same result kind, fit type(s), window and
status, and best-fit moments within 1e-2 relative. `--sets all` re-fits every stored fit
behind a published number (968, about 50 minutes with 8 processes); eight knife-edge fits are
listed as known misses (`KNOWN_MISSES`, explained in docs/verification.md). When a different start point wins,
the stored winner's start point must be within 1e-6 relative chi-square of the new
winner (a near-tie); these seed flips are counted in the report.

Some paper fits are ill-conditioned (several start points converge to different minima
with nearly equal chi-square). For those, the 1-ulp platform differences of the
Savitzky-Golay output (numpy/LAPACK on this machine vs the authors' Windows machine) are
enough to land in another minimum. `--stored-target` separates the two effects: it fits the
smoothed window stored in the result instead of re-smoothing the stored input, so the model
and the optimizer receive exactly the paper run's input. `--only-failed t3_report.json`
re-runs only the failures of an earlier report.

Sets: `cases` (the stored results referenced by `cases.py`), `paper`
(`PAPER FILES 790 nm on processed`), `red` (`790 nm on red cutoff processed`, re-fitted with
the "red cutoff" procedure) and `app1` (`Nimbus_033021_fits`, stored smoothing [13, 3]).

## Golden values for the tests

`make_core_goldens.py` writes `verification/fixtures/core/`: the per-start-point values printed
by AuNR_SMA_Use_and_analysis cells 22, 24, 30 and 35 (read from the notebook in the
v0.0.0 tag), v1's Fig 1d simulation and one end-to-end v1 fit. The last two are covered by
the T2 cases `fig1_sim` and `requejo18_6_blue`, which show v1 equals v0 bit for bit.
