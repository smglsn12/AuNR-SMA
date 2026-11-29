"""Write the golden values of ``verification/tests/core`` into ``verification/fixtures/core/``.

* ``notebook_restarts.json``: every start point's printed size moments,
  reduced chi-square and accept/reject verdict from
  ``AuNR_SMA_Use_and_analysis.ipynb`` cells 22, 24, 30 and 35, read from the
  notebook stored in the v0.0.0 tag (outputs of the paper-era run).
* ``fig1_simulation.json``: v1's Fig 1d simulated spectrum of the stored Long
  Rod population. The T2 case ``fig1_sim`` shows v1 equals v0 bit for bit.
* ``e2e_requejo18_6_blue.json``: v1's full procedure on
  ``Katherinne_Requejo_2018_Figure_6_Blue.csv``. The T2 case
  ``requejo18_6_blue`` shows v1 equals v0 bit for bit.

Usage::

    AUNR_SMA_DATA=/path/to/data uv run python verification/make_core_goldens.py
"""

import ast
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from aunr_sma import legacy
from aunr_sma.config import data_dir
from aunr_sma.core import AbsorptionDeconvolution
from aunr_sma.pipeline import analyze_spectrum

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "verification" / "fixtures" / "core"
LIT = "All Spectra Corrected 11_23"
FIG1_POPULATION = (
    "040424_validation/790 nm on with true vals/len_dia_rel_stdLong Rod650_nm_on.joblib"
)

#: cell -> (spectrum, smoothing, keyword arguments of the fit that printed it)
NOTEBOOK_CELLS = {
    22: ("Xingchen_Figure4_blue", [51, 3], "direct fit_frontend, store_fits=True"),
    24: ("Katherinne_Requejo_2018_Figure_6_Red", [51, 3], "direct fit_frontend, store_fits=True"),
    30: ("Katherinne_Requejo_2018_Figure_3B_Blue", [51, 3], "direct fit_frontend, store_fits=True"),
    35: ("Long Rod", [101, 3], "run_fit_on_all (Wang folder copy of Long Rod.csv)"),
}


def _parse_restarts(text: str) -> dict[str, Any]:
    """Per start point: moments, chi-square, accepted (v0 prints 'hit bound = False')."""
    lines = text.splitlines()
    fit_type = next(line for line in lines if line.startswith("len_dia_correlation"))
    x0s = next(ast.literal_eval(line) for line in lines if line.startswith("(["))
    restarts, best = [], None
    for i, line in enumerate(lines):
        if line == "Calculating true distributions from population matrix":
            restarts.append(
                {
                    "true_distributions": ast.literal_eval(lines[i + 1]),
                    "reduced_chi": float(lines[i + 2].split("=")[1]),
                    "accepted": lines[i + 3].startswith("hit bound = False"),
                }
            )
        elif line == "Error - curve_fit failed":
            restarts.append({"runtime_error": True, "accepted": False})
        elif line == "true parameters of best fit":
            best = ast.literal_eval(lines[i + 1])
    return {
        "fit_type": fit_type,
        "x0s": [list(x0) for x0 in x0s],
        "restarts": restarts,
        "best": best,
    }


def notebook_restarts() -> dict[str, Any]:
    """Golden start-point results from the notebook stored in the v0.0.0 tag."""
    notebook = json.loads(
        subprocess.run(
            ["git", "-C", str(REPO), "show", "v0.0.0:AuNR_SMA_Use_and_analysis.ipynb"],
            capture_output=True,
            check=True,
        ).stdout
    )
    golden: dict[str, Any] = {
        "_source": "AuNR_SMA_Use_and_analysis.ipynb (tag v0.0.0) stdout of cells 22, 24, 30, 35; "
        "paper-era run (scipy <= 1.7), compare at T3 tolerance",
    }
    for cell, (spectrum, smoothing, how) in NOTEBOOK_CELLS.items():
        outputs = notebook["cells"][cell]["outputs"]
        text = "".join("".join(o.get("text", [])) for o in outputs if o["output_type"] == "stream")
        golden[f"cell{cell}"] = {
            "spectrum": spectrum,
            "smoothing": smoothing,
            "blue_edge_location": 650,
            "how": how,
            **_parse_restarts(text),
        }
    return golden


def _floats(values: Any) -> list[float]:
    return [float(v) for v in values]


def fig1_simulation() -> dict[str, Any]:
    """v1's Fig 1d simulated spectrum of the stored Long Rod population."""
    stored = legacy.load(data_dir() / FIG1_POPULATION)
    population = stored.fit_results["len_dia_correlation_rel_std"][0][0][0]
    decon = AbsorptionDeconvolution(data_dir() / "Long Rod.csv", smoothing_parameters=[51, 3])
    simulation = decon.simulate("len_dia_correlation_rel_std", population, simulation_baseline=True)
    return {
        "_source": f"v1 simulate() of the population in {FIG1_POPULATION}; "
        "T2 case fig1_sim: identical to v0 sim()",
        "peak_indices": [int(i) for i in decon.spectrum.peak_indices[:2]],
        "simulated": _floats(simulation.simulated),
        "residual_smoothed": _floats(simulation.residual_smoothed),
    }


def _fit_entry(fit: Any) -> Any:
    if isinstance(fit, str):
        return fit
    if len(fit) == 2:
        return {"x0": _floats(fit[0]), "sentinel": fit[1]}
    return {
        "x0": _floats(fit[5]),
        "kopt": _floats(fit[1]),
        "reduced_chi": float(fit[3]),
        "true_distributions": _floats(fit[4]),
        "population_sum": float(np.sum(fit[0])),
    }


def e2e_golden() -> dict[str, Any]:
    """v1's full procedure on one literature spectrum (790 nm route)."""
    result = analyze_spectrum(
        data_dir() / LIT / "Katherinne_Requejo_2018_Figure_6_Blue.csv",
        smoothing_params=[51, 3],
        paper_filters=False,
    )
    output = result.output
    full = output.fit_results["len_dia_correlation"][0]
    return {
        "_source": "v1 analyze_spectrum on Katherinne_Requejo_2018_Figure_6_Blue.csv, "
        "smoothing [51, 3]; T2 case requejo18_6_blue: identical to v0 "
        f"run_fit_on_all (python {platform.python_version()}, numpy "
        f"{np.__version__}, scipy {scipy.__version__}, {platform.machine()})",
        "route": result.route,
        "name": output.name,
        "fit_types": list(output.fit_results),
        "blue_edge_location": output.blue_edge_location,
        "best_index": next(i for i, f in enumerate(full[1]) if f is full[0]),
        "fits": [_fit_entry(f) for f in full[1]],
        "bad_fits": [_fit_entry(f) for f in full[2]],
        "smoothed_spectrum_sum": float(np.sum(output.smoothed_spectrum)),
        "fit_window": [
            float(output.extracted_longitudinal[0]),
            float(output.extracted_longitudinal[-1]),
        ],
    }


def main() -> None:
    """Write the three fixture files."""
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for name, build in (
        ("notebook_restarts.json", notebook_restarts),
        ("fig1_simulation.json", fig1_simulation),
        ("e2e_requejo18_6_blue.json", e2e_golden),
    ):
        (FIXTURES / name).write_text(json.dumps(build(), indent=1) + "\n")
        print("wrote", FIXTURES / name)


if __name__ == "__main__":
    main()
