r"""T3 check: aunr_sma v1 re-fits vs the stored paper results.

The stored results were computed with scipy <= 1.7, so bit-identity is not
expected; the acceptance criteria (BUILD_BRIEF, T3) are:

* identical routing and stability verdicts: same result kind (object,
  ``['Better Spectrum Please', ...]`` list or nothing), same fit type(s), same
  window (blue edge) and same status (fit found / v0's 'Failed Fit' layout);
* best-fit size moments within 1e-3 relative;
* the smoothed spectrum each re-fit used within ``TARGET_TOLERANCE`` of the stored one
  (bit-identity is impossible: its last digits depend on the machine);
* when a different start point wins, the flip is recorded; it counts as a tie
  when the two runs' winning chi-square values agree within ``--tie`` (a flip
  between start points of equal quality), otherwise the re-fit found a
  different minimum (see known issue KI-096). Ties do not affect pass/fail.

Each spectrum is re-fitted from the arrays stored in the result
(``[name, wavelengths, inputted_spectrum]``) with the stored smoothing
parameters, because the paper's CSVs were parsed by an older pandas parser
(WP-CORE-01). The comparison follows the reference-environment harness
(``reference_env/compare_v0.py``).

Usage::

    AUNR_SMA_DATA=/path/to/data uv run python verification/run_t3.py --out /tmp/t3 \\
        [--sets cases,paper,red,app1] [--workers 4]
"""

import argparse
import json
import os
import statistics
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from cases import CASES, PAPER, RED  # noqa: E402
from compare import fit_summary, rel_diff  # noqa: E402

from aunr_sma import legacy, pipeline  # noqa: E402
from aunr_sma.config import DATA_ENV_VAR, data_dir  # noqa: E402
from aunr_sma.core import AbsorptionDeconvolution  # noqa: E402
from aunr_sma.pipeline import analyze_spectrum  # noqa: E402

TOLERANCE = 1e-3
#: Largest accepted |re-fit target - stored target|: the smoothed spectrum each fit used
#: (normalised to 1). The paper-era environment itself differs from the stored targets by up to
#: 3.6e-14 (machine-dependent last digits), so bit-identity is not expected.
TARGET_TOLERANCE = 5e-14


def _objects(result: Any) -> list[Any]:
    if result is None:
        return []
    return list(result[1:]) if isinstance(result, list) else [result]


def _kind(result: Any) -> str:
    if result is None:
        return "skipped"
    return "uncertain-list" if isinstance(result, list) else "object"


def _seed_flip(stored: dict[str, Any], new_fits: list[Any], new_best: dict[str, Any]) -> float:
    """Relative chi-square gap between the new winner and the stored winner's start in the new run.

    A diagnostic only: both can sit in the same (possibly shallower) minimum, so a small
    gap does not mean the two runs' answers are equally good; ``chi_rel`` decides that.
    """
    for fit in new_fits:
        if len(fit) >= 6 and [float(x) for x in fit[5]] == stored["x0"]:
            return abs(float(fit[3]) - new_best["reduced_chi"]) / new_best["reduced_chi"]
    return float("inf")  # the stored winner's start point was rejected in the new run


def compare_pair(stored_obj: Any, new_obj: Any, tie: float) -> dict[str, Any]:
    """Compare one stored result object with its re-fit."""
    s_sum, n_sum = fit_summary(stored_obj.fit_results), fit_summary(new_obj.fit_results)
    out: dict[str, Any] = {
        "fit_type": list(stored_obj.fit_results),
        "same_fit_type": list(stored_obj.fit_results) == list(new_obj.fit_results),
        "same_blue_edge": stored_obj.blue_edge_location == new_obj.blue_edge_location,
    }
    key = next(iter(stored_obj.fit_results))
    s, n = s_sum[key], n_sum.get(key, {})
    out["stored_status"], out["new_status"] = s["status"], n.get("status")
    out["same_status"] = s["status"] == n.get("status") and s.get("layout") == n.get("layout")
    if s["status"] == "ok" and n.get("status") == "ok":
        out["moments_max_rel"] = rel_diff(s["true_distributions"], n["true_distributions"])
        out["kopt_max_rel"] = rel_diff(s["kopt"], n["kopt"])
        out["chi_rel"] = rel_diff([s["reduced_chi"]], [n["reduced_chi"]])
        out["same_best_x0"] = s["x0"] == n["x0"]
        if not out["same_best_x0"]:
            new_fits = new_obj.fit_results[key][0][1]
            out["seed_flip_chi_gap"] = _seed_flip(s, new_fits, n)
            # A tie means both runs' winners are equally good, not merely that the stored
            # winner's start point lands next to the new winner in the new run.
            out["seed_flip_is_tie"] = out["chi_rel"] <= tie
        out["stored_moments"] = s["true_distributions"]
        out["new_moments"] = n["true_distributions"]
    # The smoothed spectrum each fit actually used (after any in-place rebaselining).
    stored_target = np.asarray(stored_obj.smoothed_spectrum, dtype=float)
    new_target = np.asarray(new_obj.smoothed_spectrum, dtype=float)
    out["target_max_abs"] = (
        float(np.max(np.abs(new_target - stored_target)))
        if new_target.shape == stored_target.shape
        else float("inf")
    )
    out["counts"] = [(s.get("n_fits"), s.get("n_bad")), (n.get("n_fits"), n.get("n_bad"))]
    return out


def _use_stored_target(target: np.ndarray) -> None:
    """Make the pipeline fit ``target`` (the stored smoothed window) instead of its own smoothing.

    Isolates the effect of platform-level (ulp) differences in the Savitzky-Golay output: with
    the stored target, the model and the optimizer get exactly the input the paper run had.
    """

    class StoredTarget(AbsorptionDeconvolution):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if len(self.spectrum.smoothed) == len(target):
                self.spectrum.smoothed = np.array(target, copy=True)

    pipeline.AbsorptionDeconvolution = StoredTarget


def run_one(job: tuple[str, str, float, bool]) -> dict[str, Any]:
    """Re-fit one stored result with v1 and compare."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    relpath, procedure, tie, stored_target = job
    start = time.perf_counter()
    record: dict[str, Any] = {"stored": relpath, "procedure": procedure}
    try:
        stored = legacy.load(data_dir() / relpath)
        first = _objects(stored)[0]
        if stored_target:
            _use_stored_target(first.smoothed_spectrum)
        spectrum = [
            first.name,
            np.array(first.wavelengths, copy=True),
            np.array(first.inputted_spectrum, copy=True),
        ]
        smoothing = first.smoothing_parameters
        record["name"], record["smoothing"] = first.name, list(smoothing)
        result = analyze_spectrum(
            spectrum,
            smoothing_params=type(smoothing)(smoothing),
            procedure=procedure,
            paper_filters=False,  # the stored fits were made without the paper filters
        )
        record["stored_kind"], record["new_kind"] = _kind(stored), _kind(result.output)
        record["route"], record["uncertain"] = result.route, result.uncertain
        pairs = [
            compare_pair(s, n, tie)
            for s, n in zip(_objects(stored), _objects(result.output), strict=False)
        ]
        record["pairs"] = pairs
        same_verdicts = record["stored_kind"] == record["new_kind"] and all(
            p["same_fit_type"] and p["same_blue_edge"] and p["same_status"] for p in pairs
        )
        within = all(p.get("moments_max_rel", 0.0) <= TOLERANCE for p in pairs)
        record["targets_match"] = all(
            p.get("target_max_abs", 0.0) <= TARGET_TOLERANCE for p in pairs
        )
        ties = all(p.get("seed_flip_is_tie", True) for p in pairs)
        record["same_verdicts"], record["within_tolerance"] = same_verdicts, within
        record["flips_are_ties"] = ties
        record["pass"] = same_verdicts and within and record["targets_match"]
    except Exception:
        record["error"] = traceback.format_exc()
        record["pass"] = False
    record["seconds"] = round(time.perf_counter() - start, 1)
    return record


def collect(sets: list[str]) -> list[tuple[str, str]]:
    """List the stored results to re-fit, with the procedure that produced them."""
    root = data_dir()
    jobs: dict[str, str] = {}
    if "cases" in sets:
        for case in CASES:
            if case.get("stored"):
                procedure = "red_cutoff" if case["kind"] == "red_cutoff" else "standard"
                jobs[case["stored"]] = procedure
    globs = {
        "paper": (PAPER, "standard"),
        "red": (RED, "red_cutoff"),
        "app1": ("Nimbus_033021_fits", "standard"),
    }
    for name, (folder, procedure) in globs.items():
        if name in sets:
            for path in sorted((root / folder).rglob("*.joblib")):
                jobs.setdefault(str(path.relative_to(root)), procedure)
    return sorted(jobs.items())


def write_report(out: Path, records: list[dict[str, Any]], tie: float) -> bool:  # noqa: D103
    ok = all(r["pass"] for r in records)
    (out / "t3_report.json").write_text(json.dumps(records, indent=1, default=str))
    rels = [
        p["moments_max_rel"] for r in records for p in r.get("pairs", []) if "moments_max_rel" in p
    ]
    flips = [p for r in records for p in r.get("pairs", []) if "seed_flip_chi_gap" in p]
    targets = [
        p["target_max_abs"] for r in records for p in r.get("pairs", []) if "target_max_abs" in p
    ]
    lines = [
        "# T3 report: aunr_sma v1 re-fits vs stored paper results",
        "",
        f"**{sum(r['pass'] for r in records)}/{len(records)} stored results pass** "
        f"(same kind/fit type/window/status; smoothed fit target within {TARGET_TOLERANCE:g}; "
        f"best-fit moments within {TOLERANCE:g} relative).",
        "",
        "- Same routing and stability verdicts: "
        f"{sum(r.get('same_verdicts', False) for r in records)}/{len(records)}",
        f"- Fitted pairs compared: {len(rels)}; moments max rel: median "
        f"{statistics.median(rels) if rels else float('nan'):.2g}, max "
        f"{max(rels) if rels else float('nan'):.2g}",
        f"- Smoothed fit targets vs stored: max |diff| "
        f"{max(targets) if targets else float('nan'):.2g} (median "
        f"{statistics.median(targets) if targets else float('nan'):.2g}); within "
        f"{TARGET_TOLERANCE:g}: {sum(t <= TARGET_TOLERANCE for t in targets)}/{len(targets)}",
        f"- Seed flips (different winning start point): {len(flips)} of {len(rels)}; "
        f"ties (the two winners' chi-square within {tie:g}): "
        f"{sum(p['seed_flip_is_tie'] for p in flips)}; largest winner chi-square difference "
        f"among flips: {max((p['chi_rel'] for p in flips), default=0.0):.2g}",
        "",
        "| stored result | procedure | smoothing | kind stored/new | fit types | status | "
        "moments max rel | kopt max rel | chi rel | best x0 | pass |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        pairs = r.get("pairs", [])
        types = "; ".join(p["fit_type"][0].replace("len_dia_correlation", "ldc") for p in pairs)
        status = "; ".join(f"{p['stored_status'][:6]}/{str(p['new_status'])[:6]}" for p in pairs)

        def fmt(key: str, pairs: list[dict[str, Any]] = pairs) -> str:
            return "; ".join(f"{p[key]:.1e}" if key in p else "-" for p in pairs)

        x0 = "; ".join(
            "same"
            if p.get("same_best_x0")
            else (
                (
                    "flip, tie"
                    if p["seed_flip_is_tie"]
                    else f"flip, other minimum ({p['chi_rel']:.1e})"
                )
                if "seed_flip_is_tie" in p
                else "-"
            )
            for p in pairs
        )
        lines.append(
            f"| {r['stored']} | {r['procedure']} | {r.get('smoothing', '')} | "
            f"{r.get('stored_kind', '')}/{r.get('new_kind', '')} | {types} | {status} | "
            f"{fmt('moments_max_rel')} | {fmt('kopt_max_rel')} | {fmt('chi_rel')} | {x0} | "
            f"{'yes' if r['pass'] else 'NO'} |"
        )
    for r in records:
        if "error" in r:
            lines += ["", f"## {r['stored']}", "```", r["error"], "```"]
    (out / "t3_report.md").write_text("\n".join(lines) + "\n")
    return ok


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sets", default="cases", help="cases,paper,red,app1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tie", type=float, default=1e-6, help="relative chi-square tie")
    parser.add_argument(
        "--stored-target",
        action="store_true",
        help="fit the stored smoothed window instead of re-smoothing the stored input",
    )
    parser.add_argument("--only-failed", type=Path, help="t3_report.json: re-run its failures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # Resolve the dataset once so that worker processes find it whatever their working directory.
    os.environ[DATA_ENV_VAR] = str(data_dir())
    selected = collect(args.sets.split(","))
    if args.only_failed:
        failed = {r["stored"] for r in json.loads(args.only_failed.read_text()) if not r["pass"]}
        selected = [(path, procedure) for path, procedure in selected if path in failed]
    jobs = [(path, procedure, args.tie, args.stored_target) for path, procedure in selected]
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(run_one, jobs):
            print(
                f"{record['stored'][-70:]:70s} pass={record['pass']} {record['seconds']}s",
                flush=True,
            )
            records.append(record)
    ok = write_report(args.out, records, args.tie)
    print("T3 PASS" if ok else "T3 FAILURES", "->", args.out / "t3_report.md")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
