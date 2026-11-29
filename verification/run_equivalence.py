r"""T2 equivalence harness: v0.0.0 code vs aunr_sma v1 in the same environment.

For every case in :mod:`cases` both implementations run in the same process
on the same input, and everything they produce is compared for bit-identity
(:func:`compare.strict_diff`): the returned objects (all ``fit_results``
entries, arrays, sentinels and container shapes, every ``DeconvolutionOutput``
attribute), the files saved by the procedure (names and contents), the
route, the identity of the best fit inside ``fits``, the preprocessing state
of every constructor setup the procedure uses (classifier, 650 nm, cutoff,
full window) and, for direct fits, the fit state left on the object.

``--sweep`` additionally compares the preprocessing state (no fitting) of the
classifier and the three fit-window setups for every literature CSV, every
unlabeled-literature CSV and every HT validation spectrum.

Usage::

    AUNR_SMA_DATA=/path/to/data uv run python verification/run_equivalence.py \\
        --out /tmp/t2 --workers 4 [--cases id1,id2] [--sweep] [--no-fits]

Exit status 0 means every comparison was bit-identical.
"""

import argparse
import contextlib
import io
import json
import os
import platform
import sys
import tempfile
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from cases import CASES, LIT, UNLABELED_ROOT  # noqa: E402
from compare import DiffReport, best_fit_identity, fit_summary, strict_diff  # noqa: E402
from v0_runtime import load_v0, prepare_v0  # noqa: E402

from aunr_sma import legacy  # noqa: E402
from aunr_sma.config import DATA_ENV_VAR, data_dir  # noqa: E402
from aunr_sma.core import AbsorptionDeconvolution  # noqa: E402
from aunr_sma.core.preprocessing import prepare_spectrum  # noqa: E402
from aunr_sma.pipeline import analyze_spectrum  # noqa: E402

#: v0 attribute -> v1 PreparedSpectrum field (preprocessing state).
STATE_MAP = (
    ("name", "name"),
    ("inputted_wavelengths", "input_wavelengths"),
    ("inputted_intens", "input_absorbance"),
    ("intens", "normalized_absorbance"),
    ("err", "smoothing_error"),
    ("wavelengths", "wavelengths"),
    ("smoothed_intens", "smoothed"),
    ("wavelengths_old", "wavelengths_401"),
    ("smoothed_intens_old", "smoothed_401"),
    ("peak_indicies", "peak_indices"),
    ("peak_indicies_old", "peak_indices_401"),
    ("ar_prediction", "ar_prediction"),
    ("bad_spectrum", "bad_spectrum"),
    ("transverse_peak_intensity", "transverse_peak_intensity"),
    ("transverse_peak_wavelength", "transverse_peak_wavelength"),
    ("longitudinal_peak_wavelength", "longitudinal_peak_wavelength"),
    ("blue_threshold", "blue_threshold"),
    ("red_threshold", "red_threshold"),
    ("longitudinal_threshold", "longitudinal_threshold"),
    ("smoothing_params", "smoothing_parameters"),
    ("blue_edge_location", "blue_edge_location"),
    ("min_longitudinal_threshold", "min_longitudinal_threshold"),
)

#: v0 fit state -> v1 facade attribute (direct fits).
FIT_STATE = (
    "population_matrix",
    "reduced_chi",
    "fitted_params",
    "true_distributions",
    "normal_length_distribution",
    "normal_diameter_distribution",
    "normal_ar_distribution",
    "x0",
    "fits",
    "bad_fits",
    "best_fit",
    "bounds",
)

#: Attributes v0's run_fit_on_all adds through Deconvolution_Output.tabulate_results
#: (analysis code, not part of the fit): `output_table`, and `true_values` set to [].
ANALYSIS_ATTRS = ("output_table", "true_values")

V0: Any = None
NOTEBOOK: dict[str, Any] = {}
DATA: Path = Path()


def _init(v0_dir: str, data_root: str) -> None:
    global V0, NOTEBOOK, DATA
    # v0's own warnings (invalid escape sequence, empty-slice means) are noise here.
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    DATA = Path(data_root)
    with contextlib.redirect_stdout(io.StringIO()):
        V0, NOTEBOOK = load_v0(Path(v0_dir), DATA)


def _same_type_copy(value: Any) -> Any:
    return type(value)(value)


def make_inputs(spec: dict[str, str]) -> tuple[Any, Any]:
    """Build the same input for v0 and v1 (separate copies: v0 rounds arrays in place)."""
    if "csv" in spec:
        path = str(DATA / spec["csv"])
        return path, path
    if "ht" in spec:
        table = pd.read_csv(DATA / "Nimbus_070721_post_clean_use.csv")
        rows = table.loc[table["Name"] == spec["ht"]]
        with contextlib.redirect_stdout(io.StringIO()):
            name, wavelengths, absorbance = NOTEBOOK["extract_spectra"](rows)[0]
    else:
        stored = legacy.load(DATA / spec["stored"])
        obj = stored[1] if isinstance(stored, list) else stored
        name, wavelengths, absorbance = obj.name, obj.wavelengths, obj.inputted_spectrum
    return (
        [name, np.array(wavelengths, copy=True), np.array(absorbance, copy=True)],
        [name, np.array(wavelengths, copy=True), np.array(absorbance, copy=True)],
    )


def _v0_object(spectrum: Any, **kwargs: Any) -> Any:
    return V0.Absorption_decon(
        spectrum, smooth_spectrum=True, blue_baseline=False, show_sim=False, **kwargs
    )


def compare_construction(
    spec: dict[str, str], label: str, root: str | None, **kwargs: Any
) -> dict[str, Any]:
    """Build one constructor setup with v0 and v1 and compare the preprocessing state."""
    in0, in1 = make_inputs(spec)
    errors = []
    obj0 = prepared = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            obj0 = _v0_object(in0, **kwargs)
    except Exception as error:  # v0 crashes on some inputs; parity is checked below
        errors.append(f"v0 {type(error).__name__}: {error}")
    try:
        # prepare_spectrum takes v0's keyword names for these settings.
        prepared = prepare_spectrum(in1, root=root, **kwargs)
    except Exception as error:
        errors.append(f"v1 {type(error).__name__}: {error}")
    report = DiffReport()
    if (obj0 is None) != (prepared is None):
        report.mismatches.append(f"{label}: only one side raised: {errors}")
    elif obj0 is not None:
        for v0_attr, v1_field in STATE_MAP:
            strict_diff(
                getattr(obj0, v0_attr, None),
                getattr(prepared, v1_field),
                f"{label}.{v0_attr}",
                report=report,
            )
    return {
        "setup": label,
        "both_raised": obj0 is None and prepared is None,
        "errors": errors,
        **report.as_dict(),
    }


def construction_checks(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Classifier, 650 nm, cutoff and full-window setups for one input."""
    sp = case["smoothing"]
    root = str(DATA / case["root"]) if case.get("root") else None
    # Blue edges: 650 nm, the case's cutoff and any extra cutoffs (800-850 nm sweep, cell 19).
    edges = sorted({650, case.get("cutoff", 790), *case.get("edges", ())})
    setups = [
        ("classifier", {"pick_longitudinal": True, "min_longitudinal_threshold": 0.001}),
        *((f"edge_{e}", {"pick_longitudinal": False, "blue_edge_location": e}) for e in edges),
        ("full_window", {"pick_longitudinal": False}),
    ]
    return [
        compare_construction(
            case["input"], name, root, smoothing_parameters=_same_type_copy(sp), **kwargs
        )
        for name, kwargs in setups
    ]


def _kind(output: Any) -> str:
    if output is None:
        return "skipped"
    if isinstance(output, list):
        return "uncertain-list"
    return "object"


def _fit_results_of(output: Any) -> list[dict[str, Any]]:
    objs = [] if output is None else (output[1:] if isinstance(output, list) else [output])
    return [o.fit_results for o in objs]


def run_pipeline_case(case: dict[str, Any], workdir: Path) -> dict[str, Any]:
    """Compare v0 run_fit_on_all(_red_cutoff) with analyze_spectrum, incl. saved files."""
    in0, in1 = make_inputs(case["input"])
    sp = case["smoothing"]
    out0, out1 = workdir / "v0", workdir / "v1"
    out0.mkdir()
    out1.mkdir()
    root = str(DATA / case["root"]) if case.get("root") else None
    function = "run_fit_on_all" if case["kind"] == "pipeline" else "run_fit_on_all_red_cutoff"
    t0 = time.perf_counter()
    with open(workdir / "v0_stdout.log", "w") as log, contextlib.redirect_stdout(log):
        r0 = NOTEBOOK[function](
            in0,
            str(out0) + "/",
            smoothing_params=_same_type_copy(sp),
            red_edge_cuttoff=case.get("cutoff", 790),
        )
    t_v0 = time.perf_counter() - t0
    t0 = time.perf_counter()
    r1 = analyze_spectrum(
        in1,
        output_dir=out1,
        smoothing_params=_same_type_copy(sp),
        red_edge_cutoff=case.get("cutoff", 790),
        procedure="standard" if case["kind"] == "pipeline" else "red_cutoff",
        root=root,
        paper_filters=False,  # v0 applied no filters while fitting
    )
    t_v1 = time.perf_counter() - t0
    report = strict_diff(r0, r1.output, "output", exclude=ANALYSIS_ATTRS)
    files0, files1 = sorted(os.listdir(out0)), sorted(os.listdir(out1))
    if files0 != files1:
        report.mismatches.append(f"saved files {files0} vs {files1}")
    for name in sorted(set(files0) & set(files1)):
        strict_diff(
            joblib.load(out0 / name),
            joblib.load(out1 / name),
            f"saved[{name}]",
            exclude=ANALYSIS_ATTRS,
            report=report,
        )
    identities = []
    for fr0, fr1 in zip(_fit_results_of(r0), _fit_results_of(r1.output), strict=False):
        for key in fr0:
            pair = (best_fit_identity(fr0[key][0]), best_fit_identity(fr1.get(key, ["x"])[0]))
            identities.append(pair)
            if pair[0] != pair[1]:
                report.mismatches.append(f"best-fit identity {key}: {pair}")
    return {
        "v0_kind": _kind(r0),
        "v1_kind": _kind(r1.output),
        "v1_route": r1.route,
        "v1_uncertain": r1.uncertain,
        "saved_files": files1,
        "best_fit_index": identities,
        "summary": [fit_summary(fr) for fr in _fit_results_of(r1.output)],
        "seconds_v0": round(t_v0, 1),
        "seconds_v1": round(t_v1, 1),
        "comparison": report.as_dict(),
    }


def run_store_fits_case(case: dict[str, Any]) -> dict[str, Any]:
    """Compare a direct 650 nm len_dia_correlation fit with store_fits (Fig 4g/h)."""
    in0, in1 = make_inputs(case["input"])
    sp = case["smoothing"]
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        d0 = _v0_object(
            in0,
            pick_longitudinal=False,
            blue_edge_location=650,
            smoothing_parameters=_same_type_copy(sp),
        )
        o0 = d0.fit_frontend(
            "len_dia_correlation",
            print_params=False,
            show_plot=False,
            simulation_baseline=True,
            show_distributions=False,
            rebaseline_spectrum=True,
            store_fits=True,
        )
    t_v0 = time.perf_counter() - t0
    t0 = time.perf_counter()
    d1 = AbsorptionDeconvolution(
        in1, smoothing_parameters=_same_type_copy(sp), blue_edge_location=650
    )
    o1 = d1.fit_frontend(
        "len_dia_correlation", simulation_baseline=True, rebaseline_spectrum=True, store_fits=True
    )
    t_v1 = time.perf_counter() - t0
    report = strict_diff(o0, o1, "output")
    for attr in FIT_STATE:
        strict_diff(getattr(d0, attr), getattr(d1, attr), f"object.{attr}", report=report)
    strict_diff(d0.smoothed_intens, d1.spectrum.smoothed, "object.smoothed_intens", report=report)
    fr = o1.fit_results["len_dia_correlation"][0]
    traces = [len(fit[6]) for fit in fr[1] if isinstance(fit, list) and len(fit) == 7]
    return {
        "best_fit_index": [
            (best_fit_identity(o0.fit_results["len_dia_correlation"][0]), best_fit_identity(fr))
        ],
        "trace_lengths": traces,
        "summary": [fit_summary(o1.fit_results)],
        "seconds_v0": round(t_v0, 1),
        "seconds_v1": round(t_v1, 1),
        "comparison": report.as_dict(),
    }


def run_sim_case(case: dict[str, Any], workdir: Path) -> dict[str, Any]:
    """Compare v0 sim() with v1 simulate() (Fig 1c/1d and the parameter branch)."""
    in0, in1 = make_inputs(case["input"])
    sp = case["smoothing"]
    stored = legacy.load(DATA / case["population"])
    best = stored.fit_results["len_dia_correlation_rel_std"][0][0]
    population, kopt, from_pop = best[0], best[1], best[4]
    os.chdir(workdir)  # v0's sim() writes fig_1_predicted_aunr.pdf into the cwd
    report = DiffReport()
    with contextlib.redirect_stdout(io.StringIO()):
        d0 = _v0_object(in0, pick_longitudinal=False, smoothing_parameters=_same_type_copy(sp))
        s0 = d0.sim(
            "len_dia_correlation_rel_std",
            population,
            simulation_baseline=True,
            show_plot=True,
            fit_vals_from_pop=from_pop,
        )
    d1 = AbsorptionDeconvolution(in1, smoothing_parameters=_same_type_copy(sp))
    s1 = d1.simulate("len_dia_correlation_rel_std", population, simulation_baseline=True)
    strict_diff(s0, list(s1), "sim(population)", report=report)
    strict_diff(d0.simulated, d1.simulated, "object.simulated", report=report)
    # The parameter branch of sim(), for both models.
    for fit_type, params in (
        ("len_dia_correlation_rel_std", kopt),
        ("len_dia_correlation", np.array([100.0, 12.0, 18.0, 3.0, 0.5])),
    ):
        for baseline in (True, False):
            with contextlib.redirect_stdout(io.StringIO()):
                p0 = d0.sim(fit_type, None, simulation_baseline=baseline, fit_parameters=params)
            p1 = d1.simulate(fit_type, fit_parameters=params, simulation_baseline=baseline)
            label = f"sim({fit_type}, parameters, baseline={baseline})"
            strict_diff(p0, list(p1), label, report=report)
            for attr in ("population_matrix", "reduced_chi", "simulated"):
                strict_diff(getattr(d0, attr), getattr(d1, attr), f"{label}.{attr}", report=report)
    return {"comparison": report.as_dict(), "simulated_points": len(s1.simulated)}


def run_case(case: dict[str, Any]) -> dict[str, Any]:
    """Run one case (construction checks + its kind-specific comparison)."""
    start = time.perf_counter()
    result: dict[str, Any] = {key: case[key] for key in ("id", "kind", "route")}
    result["input"] = case["input"]
    result["smoothing"] = list(case["smoothing"])
    try:
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            result["construction"] = construction_checks(case)
            if case["kind"] in ("pipeline", "red_cutoff"):
                result.update(run_pipeline_case(case, workdir))
            elif case["kind"] == "store_fits":
                result.update(run_store_fits_case(case))
            elif case["kind"] == "sim":
                result.update(run_sim_case(case, workdir))
            os.chdir(HERE)
    except Exception:
        result["error"] = traceback.format_exc()
    result["seconds"] = round(time.perf_counter() - start, 1)
    mismatches = sum(c["n_mismatches"] for c in result.get("construction", []))
    mismatches += result.get("comparison", {}).get("n_mismatches", 0)
    result["identical"] = "error" not in result and mismatches == 0
    return result


def sweep_items() -> list[dict[str, Any]]:
    """List the inputs of the preprocessing-only sweep."""
    items = []
    for path in sorted((DATA / LIT).glob("*.csv")):
        rel = str(path.relative_to(DATA))
        for sp in ([51, 3], [5, 3], [13, 3], [101, 3]):
            item = {"id": f"{path.stem}|{sp}", "input": {"csv": rel}, "smoothing": sp}
            if sp == [51, 3]:
                item["edges"] = (800, 810, 820, 830, 840, 850)  # AuNR_SMA cell 19 cutoffs
            items.append(item)
    for path in sorted((DATA / UNLABELED_ROOT).rglob("*.csv")):
        rel = str(path.relative_to(DATA))
        items.append(
            {"id": rel, "input": {"csv": rel}, "smoothing": [51, 3], "root": UNLABELED_ROOT}
        )
    table = pd.read_csv(DATA / "Nimbus_070721_post_clean_use.csv")
    for name in table["Name"]:
        items.append({"id": f"HT {name}", "input": {"ht": name}, "smoothing": [101, 3]})
    return items


def run_sweep_item(item: dict[str, Any]) -> dict[str, Any]:
    """Compare the four constructor setups for one sweep input."""
    try:
        checks = construction_checks(item)
    except Exception:
        return {"id": item["id"], "error": traceback.format_exc(), "identical": False}
    return {
        "id": item["id"],
        "identical": all(c["identical"] for c in checks),
        "raised": [c["setup"] for c in checks if c["both_raised"]],
        "mismatches": [m for c in checks for m in c["mismatches"]][:10],
        "values_compared": sum(c["array_values_compared"] + c["scalars_compared"] for c in checks),
    }


def _environment() -> dict[str, str]:
    import numba
    import scipy

    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "numba": numba.__version__,
        "joblib": joblib.__version__,
    }


def write_report(  # noqa: D103 - report formatting
    out: Path, results: list[dict[str, Any]], sweep: list[dict[str, Any]], env: dict[str, str]
) -> bool:
    ok = all(r["identical"] for r in results) and all(s["identical"] for s in sweep)
    (out / "t2_report.json").write_text(
        json.dumps({"environment": env, "cases": results, "sweep": sweep}, indent=1, default=str)
    )
    lines = [
        "# T2 equivalence report (v0.0.0 vs aunr_sma v1, same environment)",
        "",
        "Environment: " + ", ".join(f"{k} {v}" for k, v in env.items()),
        "",
        f"**Overall: {'ALL BIT-IDENTICAL' if ok else 'DIFFERENCES FOUND'}**",
        "",
    ]
    if results:
        lines += [
            "| case | kind | smoothing | route (paper) | v1 route | kind v0/v1 | arrays | "
            "values | scalars | mismatches | v0 s | v1 s |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in results:
            comp = r.get("comparison", {})
            cons = r.get("construction", [])
            arrays = comp.get("arrays_compared", 0) + sum(c["arrays_compared"] for c in cons)
            values = comp.get("array_values_compared", 0) + sum(
                c["array_values_compared"] for c in cons
            )
            scalars = comp.get("scalars_compared", 0) + sum(c["scalars_compared"] for c in cons)
            status = (
                "ERROR"
                if "error" in r
                else str(comp.get("n_mismatches", 0) + sum(c["n_mismatches"] for c in cons))
            )
            lines.append(
                f"| {r['id']} | {r['kind']} | {r['smoothing']} | {r['route']} | "
                f"{r.get('v1_route', '')} | {r.get('v0_kind', '')}/{r.get('v1_kind', '')} | "
                f"{arrays} | {values} | {scalars} | {status} | {r.get('seconds_v0', '')} | "
                f"{r.get('seconds_v1', '')} |"
            )
        lines.append("")
        for r in results:
            if not r["identical"]:
                lines += [f"## {r['id']}", "```", r.get("error", "")]
                lines += r.get("comparison", {}).get("mismatches", [])
                for c in r.get("construction", []):
                    lines += c["mismatches"]
                lines += ["```", ""]
    if sweep:
        n_ok = sum(s["identical"] for s in sweep)
        values = sum(s.get("values_compared", 0) for s in sweep)
        raised = sum(len(s.get("raised", [])) for s in sweep)
        lines += [
            "## Preprocessing sweep",
            "",
            f"{n_ok}/{len(sweep)} inputs identical over the classifier, 650 nm, 790 nm and "
            f"full-window setups; {values} values compared; {raised} setups raised in both "
            "v0 and v1 (e.g. blue edge not in the spectrum, bad spectra beyond 1699 nm).",
            "",
        ]
        for s in sweep:
            if not s["identical"]:
                lines += [f"- {s['id']}: {s.get('mismatches') or s.get('error', '')[-300:]}"]
    (out / "t2_report.md").write_text("\n".join(lines) + "\n")
    return ok


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path, help="report directory")
    parser.add_argument("--workers", type=int, default=4, help="processes (fits need ~1.6 GB)")
    parser.add_argument("--cases", default="", help="comma-separated case ids (default: all)")
    parser.add_argument("--sweep", action="store_true", help="also run the preprocessing sweep")
    parser.add_argument("--no-fits", action="store_true", help="skip the fitted cases")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data_root = data_dir()
    # Workers run each case in a temporary working directory, so hand them the absolute path.
    os.environ[DATA_ENV_VAR] = str(data_root)
    v0_dir = Path(tempfile.mkdtemp(prefix="aunr_v0_"))
    prepare_v0(v0_dir)
    _init(str(v0_dir), str(data_root))
    env = _environment()
    wanted = {c for c in args.cases.split(",") if c}
    cases = [] if args.no_fits else [c for c in CASES if not wanted or c["id"] in wanted]
    results: list[dict[str, Any]] = []
    sweep: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        args.workers, initializer=_init, initargs=(str(v0_dir), str(data_root))
    ) as pool:
        for result in pool.map(run_case, cases):
            print(
                f"{result['id']:28s} identical={result['identical']} {result['seconds']}s",
                flush=True,
            )
            results.append(result)
        if args.sweep:
            items = sweep_items()
            for item in pool.map(run_sweep_item, items, chunksize=8):
                sweep.append(item)
            print(f"sweep: {sum(s['identical'] for s in sweep)}/{len(sweep)} identical", flush=True)
    ok = write_report(args.out, results, sweep, env)
    print("ALL BIT-IDENTICAL" if ok else "DIFFERENCES FOUND", "->", args.out / "t2_report.md")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
