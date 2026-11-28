"""Paper reproduction: Fig 2i and Fig 4j-l drawn from the dataset.

Builds the panels with :mod:`aunr_sma.analysis.figure_data` and :mod:`aunr_sma.plotting`
and checks the drawn bars against the values the v0 notebooks recorded (the golden
files of the analysis tests, ``verification/fixtures/analysis``). Needs the dataset
(``AUNR_SMA_DATA``) with the per-cutoff aggregates extracted to
``Edge_cutoff_data/edge_cutoff_data/``.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from aunr_sma.analysis import figure_data as fd
from aunr_sma.config import data_dir
from aunr_sma.plotting import fig2, fig4

GOLDEN = Path(__file__).resolve().parents[2] / "fixtures" / "analysis"


def _golden(name: str) -> dict:
    return json.loads((GOLDEN / name).read_text())


def test_fig2i_and_fig4j_to_l_from_dataset() -> None:
    """Draw Fig 2i and Fig 4j-l from the dataset; the bars carry the recorded v0 values."""
    root = data_dir()
    golden = _golden("fig2i_published_fig4kl.json")
    aggregate = fd.load_aggregate_790(root)

    # Fig 2i: the published bar heights (42 entries of 790_nm_on.joblib).
    ax = fig2.plot_overlap_histogram(fd.fig2i_overlaps("published", root, aggregate=aggregate))
    assert [p.get_height() for p in ax.patches] == golden["fig2i_published"]["counts"]

    # Fig 4k: blue vs red cutoff (flowchart cells 11 and 20).
    bars = fd.fig4k_cutoff_type(root, aggregate=aggregate)
    ax = fig4.plot_overlap_bars([bars["blue"], bars["red"]], ["Blue", "Red"], "Overlap Method")
    expected = [golden["fig4k"]["blue"], golden["fig4k"]["red"]]
    assert [p.get_height() for p in ax.patches] == pytest.approx(expected, rel=1e-12)

    # Fig 4l: one vs several stable fits (flowchart cells 12 and 14).
    bars = fd.fig4l_fit_uncertainty(root, aggregate=aggregate)
    ax = fig4.plot_overlap_bars([bars["one_fit"], bars["multiple_fits"]], ["1", "n"], "Less")
    expected = [golden["fig4l"]["one_fit"], golden["fig4l"]["multiple_fits"]]
    assert [p.get_height() for p in ax.patches] == pytest.approx(expected, rel=1e-12)

    # Fig 4j: 16 bars at the tested cutoffs, coloured by the number of fits (Edge cells 17-22).
    edge_dir = root / "Edge_cutoff_data" / "edge_cutoff_data"
    assert (edge_dir / "705_nm_on.joblib").exists(), f"extract edge_cutoff_data.zip into {edge_dir}"
    golden_4j = _golden("fig4j_edge_cutoff.json")
    ax, colorbar = fig4.plot_edge_cutoff(fd.fig4j_edge_cutoff(edge_dir))
    assert [p.get_x() + p.get_width() / 2 for p in ax.patches] == golden_4j["cutoffs"]
    heights = [p.get_height() for p in ax.patches]
    assert heights == pytest.approx(golden_4j["mean_variable"], rel=1e-12)
    assert colorbar.mappable.norm.vmax == max(golden_4j["n_variable"])
    plt.close("all")
