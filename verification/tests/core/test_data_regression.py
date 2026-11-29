"""Regression tests against the paper dataset and golden values.

Golden files (``verification/fixtures/core``) are written by
``verification/make_core_goldens.py``; see the ``_source`` field of each.
Fits take 10-40 s each and are marked ``slow``.
"""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aunr_sma import legacy
from aunr_sma.analysis.validation import is_complete
from aunr_sma.core import AbsorptionDeconvolution
from aunr_sma.core.deconvolution import rebaseline
from aunr_sma.pipeline import analyze_spectrum, classify_spectrum

LIT = "All Spectra Corrected 11_23"
STORED_RUN = "040424_validation"
ROUTE_SUFFIX = {"constrained_650": "650", "variable_cutoff": "790"}
T3_TOLERANCE = 1e-3


def _rel(a: Any, b: Any) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / np.abs(a)))


def _stored_routes(data_root: Path) -> dict[str, str]:
    """Sample name -> '650'/'790' from the file names of the 040424 re-run of the paper."""
    routes = {}
    for path in (data_root / STORED_RUN).rglob("*.joblib"):
        match = re.match(
            r"^(len_dia_rel_std|len_dia_correlation|fit_uncertian)(.*?)(650|790)_nm_on$", path.stem
        )
        if match:
            routes[match.group(2)] = match.group(3)
    return routes


def test_route_replication_literature(data_root: Path) -> None:
    # A1 replication: 75/75 fitted + 141/141 skipped over the 216 CSVs it saw; the full
    # 255-CSV folder gives 89 + 166.
    stored = _stored_routes(data_root)
    fitted = skipped = 0
    mismatches = []
    for csv in sorted((data_root / LIT).glob("*.csv")):
        classification = classify_spectrum(csv, [51, 3])
        expected = stored.get(classification.spectrum.name)
        predicted = ROUTE_SUFFIX.get(classification.route)
        if predicted != expected:
            mismatches.append((csv.name, classification.route, expected))
        elif predicted:
            fitted += 1
        else:
            skipped += 1
    assert mismatches == []
    assert (fitted, skipped) == (89, 166)


def test_route_replication_ht_validation(data_root: Path) -> None:
    # AuNR_SMA cell 17: HT spectra, smoothing (101, 3); columns a400..a1375 (cell 3).
    stored = _stored_routes(data_root)
    # The 040424 file for this spectrum was re-saved under a sorter name (A3 §1D).
    stored["H1_Post_Clean_actually_g7"] = stored.pop("H1_Post_Clean", "790")
    table = pd.read_csv(data_root / "Nimbus_070721_post_clean_use.csv")
    columns = [c for c in table.columns if c.startswith("a") and int(c[1:]) < 1376]
    wavelengths = np.asarray([int(c[1:]) for c in columns])
    mismatches = []
    for _, row in table.iterrows():
        spectrum = [row["Name"], wavelengths.copy(), np.asarray(row[columns], dtype=float)]
        route = classify_spectrum(spectrum, [101, 3]).route
        if ROUTE_SUFFIX.get(route) != stored.get(row["Name"]):
            mismatches.append((row["Name"], route, stored.get(row["Name"])))
    assert mismatches == []


@pytest.mark.parametrize(
    ("name", "edge"),
    [("Katherinne_Requejo_2018_Figure_6_Blue", 790), ("Chang_2018_Figure_3_Blue", 650)],
)
def test_preprocessing_matches_the_stored_inputs(data_root: Path, name: str, edge: int) -> None:
    stored_file = next((data_root / STORED_RUN).rglob(f"*{name}{edge}_nm_on.joblib"))
    stored = legacy.load(stored_file)
    decon = AbsorptionDeconvolution(
        data_root / LIT / f"{name}.csv", smoothing_parameters=[51, 3], blue_edge_location=edge
    )
    prepared = decon.spectrum
    assert np.array_equal(prepared.input_wavelengths, stored.wavelengths)
    assert np.array_equal(prepared.wavelengths, stored.extracted_longitudinal)
    # CSV parsing differs from the paper-era parser by at most 1 ulp (WP-CORE-01).
    assert np.allclose(prepared.input_absorbance, stored.inputted_spectrum, rtol=0, atol=1e-15)
    # The last digits of the smoothing depend on the machine (see test_smoothed_targets).
    assert np.allclose(rebaseline(prepared.smoothed), stored.smoothed_spectrum, rtol=0, atol=1e-12)


def test_fig1_simulation_golden(data_root: Path, fixtures_dir: Path) -> None:
    golden = json.loads((fixtures_dir / "core" / "fig1_simulation.json").read_text())
    stored = legacy.load(
        data_root
        / STORED_RUN
        / "790 nm on with true vals"
        / "len_dia_rel_stdLong Rod650_nm_on.joblib"
    )
    population = stored.fit_results["len_dia_correlation_rel_std"][0][0][0]
    decon = AbsorptionDeconvolution(data_root / "Long Rod.csv", smoothing_parameters=[51, 3])
    simulation = decon.simulate("len_dia_correlation_rel_std", population, simulation_baseline=True)
    assert decon.spectrum.peak_indices[:2] == golden["peak_indices"]
    assert np.allclose(simulation.simulated, golden["simulated"], rtol=1e-12, atol=0)
    assert np.allclose(
        simulation.residual_smoothed, golden["residual_smoothed"], rtol=0, atol=1e-12
    )


def _per_start(full_fit_output: list, accepted_flags: list[bool]) -> list[Any]:
    """Re-order fits/bad_fits back into start-point order using the golden verdicts."""
    fits = [f for f in full_fit_output[1] if not (isinstance(f, list) and len(f) == 2)]
    bad = list(full_fit_output[2])
    return [fits.pop(0) if ok else bad.pop(0) for ok in accepted_flags]


@pytest.mark.slow
@pytest.mark.parametrize("cell", ["cell22", "cell24", "cell30", "cell35"])
def test_notebook_restart_goldens(data_root: Path, fixtures_dir: Path, cell: str) -> None:
    """Every start point of AuNR_SMA cells 22/24/30/35 within T3 tolerance (A2 §2.6)."""
    golden = json.loads((fixtures_dir / "core" / "notebook_restarts.json").read_text())[cell]
    decon = AbsorptionDeconvolution(
        data_root / LIT / f"{golden['spectrum']}.csv",
        smoothing_parameters=golden["smoothing"],
        blue_edge_location=golden["blue_edge_location"],
    )
    output = decon.fit_frontend(
        golden["fit_type"], simulation_baseline=True, rebaseline_spectrum=True
    )
    full = output.fit_results[golden["fit_type"]][0]
    assert [[float(v) for v in x0] for x0 in decon.x0] == golden["x0s"]
    flags = [r["accepted"] for r in golden["restarts"]]
    # Same accept/reject verdict for every start point (bad_fits and fits sizes).
    assert len(full[1]) == sum(flags) and len(full[2]) == len(flags) - sum(flags)
    for fit, expected in zip(_per_start(full, flags), golden["restarts"], strict=True):
        if expected["accepted"]:
            assert _rel(expected["true_distributions"], fit[4]) < T3_TOLERANCE
            assert _rel([expected["reduced_chi"]], [fit[3]]) < T3_TOLERANCE
    assert _rel(golden["best"], full[0][4]) < T3_TOLERANCE


@pytest.mark.slow
def test_end_to_end_against_v1_golden(data_root: Path, fixtures_dir: Path) -> None:
    """Full procedure on one spectrum vs committed numbers (T2-verified equal to v0)."""
    golden = json.loads((fixtures_dir / "core" / "e2e_requejo18_6_blue.json").read_text())
    result = analyze_spectrum(
        data_root / LIT / "Katherinne_Requejo_2018_Figure_6_Blue.csv",
        smoothing_params=[51, 3],
        paper_filters=False,
    )
    output = result.output
    assert result.route == golden["route"] and output.name == golden["name"]
    assert list(output.fit_results) == golden["fit_types"]
    assert output.blue_edge_location == golden["blue_edge_location"]
    full = output.fit_results["len_dia_correlation"][0]
    assert len(full[1]) == len(golden["fits"]) and len(full[2]) == len(golden["bad_fits"])
    best = golden["fits"][golden["best_index"]]
    # Bit-identical on the reference platform; other BLAS/CPU builds differ slightly (1.3e-6 on
    # GitHub's Linux runners), so the best fit gets the same tolerance as every start point.
    assert _rel(best["true_distributions"], full[0][4]) < 1e-4
    assert _rel(best["kopt"], full[0][1]) < 1e-4
    for fit, expected in zip(full[1], golden["fits"], strict=True):
        assert [float(v) for v in fit[5]] == expected["x0"]
        assert _rel(expected["true_distributions"], fit[4]) < 1e-4
    # Up to ~1e-12 per point across machines (see test_smoothed_targets).
    assert abs(float(np.sum(output.smoothed_spectrum)) - golden["smoothed_spectrum_sum"]) < 1e-9


@pytest.mark.slow
def test_paper_filters_drop_a_spectrum_the_paper_drops(data_root: Path, tmp_path: Path) -> None:
    """Chang 2018 Fig 3 Pink ends at its peak: kept as in v1.0.0 with the filters off,
    rejected and not saved by default (the paper drops it as incomplete, KI-003)."""
    csv = data_root / LIT / "Chang_2018_Figure_3_Pink.csv"
    name = "len_dia_rel_stdChang_2018_Figure_3_Pink650_nm_on.joblib"
    stored = legacy.load(data_root / STORED_RUN / "790 nm on with true vals" / name)
    assert not is_complete(stored)
    unfiltered_dir, filtered_dir = tmp_path / "unfiltered", tmp_path / "filtered"
    unfiltered_dir.mkdir()
    filtered_dir.mkdir()

    unfiltered = analyze_spectrum(
        csv, smoothing_params=[51, 3], output_dir=unfiltered_dir, paper_filters=False
    )
    assert (unfiltered.route, unfiltered.uncertain, unfiltered.rejected) == (
        "constrained_650",
        [False],
        None,
    )
    assert unfiltered.saved_path == unfiltered_dir / name
    # The v1.0.0 README printed this summary; the stored fit of the paper run agrees.
    assert unfiltered.output.prediction_summary() == "144.2(26.5) 17.4(3.2) 8.0(1.2)"
    assert _rel(stored.predicted_sizes(), unfiltered.output.predicted_sizes()) < T3_TOLERANCE

    filtered = analyze_spectrum(csv, smoothing_params=[51, 3], output_dir=filtered_dir)
    assert filtered.route == "constrained_650" and filtered.output is None
    assert filtered.rejected == (
        "red edge at 1.00 of the maximum, not below 0.5 (incomplete spectrum)"
    )
    assert filtered.saved_path is None and list(filtered_dir.iterdir()) == []
