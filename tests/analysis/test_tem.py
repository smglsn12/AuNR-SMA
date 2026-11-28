import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aunr_sma.io.tem import (
    TEMSizes,
    match_tem_file,
    particles_from_mat,
    particles_from_table,
    round_like_table_header,
    size_table_truth,
    truth_statistics,
    v0_file_order,
)


def _string_round_trip(value):
    # v0: str(round(np.mean(x), 1)) in the table header, float() in the notebook.
    return float(str(round(value, 1)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_round_like_table_header_equals_v0_string_round_trip(dtype) -> None:
    rng = np.random.default_rng(3)
    values = np.concatenate([rng.random(20000) * 300, np.arange(3000) / 20]).astype(dtype)
    for value in values:
        assert round_like_table_header(value) == _string_round_trip(value)


def test_round_like_table_header_uses_numpy_rounding() -> None:
    assert round_like_table_header(np.float64(0.35)) == 0.4  # Python's round gives 0.3
    assert round_like_table_header(np.float64(37.45)) == 37.4
    assert round_like_table_header(np.float32(115.8)) == 115.8  # not the float32 value
    assert np.isnan(round_like_table_header(np.float64("nan")))


def _table(rows):
    return {"lengths": np.array(rows, dtype=float)}


def test_mat_selects_class_two_particles() -> None:
    sizes = particles_from_mat(_table([[40, 10, 4, 2], [5, 5, 1, 1], [50, 10, 5, 2]]))
    assert sizes.lengths.tolist() == [40, 50]
    assert sizes.aspect_ratios.tolist() == [4, 5]


def test_mat_falls_back_to_class_one_for_short_rods(caplog) -> None:
    rows = [[11, 10, 1.1, 2], [30, 10, 3.0, 1], [9, 10, 0.9, 1]]
    with caplog.at_level(logging.WARNING):
        sizes = particles_from_mat(_table(rows))
    assert sizes.lengths.tolist() == [30, 9]
    assert "Really short rods" not in caplog.text  # class-1 mean AR (1.95) is higher


def test_mat_majlen_layout_keeps_dtype_and_every_particle() -> None:
    lengths = np.array([[100.0, 5.0]], dtype=np.float32)
    diameters = np.array([[20.0, 5.0]], dtype=np.float32)
    sizes = particles_from_mat({"majlen": lengths, "minlen": diameters})
    assert sizes.lengths.dtype == np.float32
    assert sizes.aspect_ratios.tolist() == [5.0, 1.0]  # spheres are kept (A4-10b)


def test_mat_with_both_layouts_is_rejected() -> None:
    with pytest.raises(ValueError, match="both"):
        particles_from_mat({"lengths": np.zeros((1, 4)), "majlen": np.zeros((1, 1))})


def test_mat_without_known_layout_is_empty() -> None:
    sizes = particles_from_mat({"__header__": b""})
    assert len(sizes) == 0
    assert all(np.isnan(truth_statistics(sizes)))


def test_csv_columns_are_used_by_position() -> None:
    frame = pd.DataFrame({"a": [40.0, 50.0], "b": [10.0, 12.0], "c": [4.0, 4.2], "d": [0, 0]})
    sizes = particles_from_table(frame)
    assert sizes.diameters.tolist() == [10.0, 12.0]


def test_truth_statistics_rounds_mean_and_population_sd() -> None:
    sizes = TEMSizes(np.array([40.0, 45.0]), np.array([10.0, 11.0]), np.array([4.0, 4.1]))
    assert truth_statistics(sizes) == [42.5, 2.5, 10.5, 0.5, 4.0, 0.0]


def test_from_lists_matches_stored_scalars() -> None:
    sizes = TEMSizes.from_lists([np.float32(1.5)], [np.float32(0.5)], [np.float32(3.0)])
    assert sizes.lengths.dtype == np.float32
    assert TEMSizes.from_lists([], [], []).lengths.dtype == np.float64


def test_v0_file_order_is_case_insensitive() -> None:
    names = ["C4_Post_Clean.mat", "C4_nimbus_052621.mat", "B3.mat"]
    assert [p.name for p in v0_file_order(names)] == [
        "B3.mat",
        "C4_nimbus_052621.mat",
        "C4_Post_Clean.mat",
    ]


def test_match_tem_file_last_substring_match_wins(caplog) -> None:
    paths = [Path("A1_070721.mat"), Path("A11_Post_Clean.mat"), Path("B3.mat")]
    with caplog.at_level(logging.WARNING):
        assert match_tem_file("A1", paths) == Path("A11_Post_Clean.mat")
    assert "matches 2 TEM files" in caplog.text
    assert match_tem_file("B3_Post_Clean", paths) is None


def test_size_table_truth_first_matching_row() -> None:
    table = pd.DataFrame(
        {
            "Name": ["x", "y"],
            "L": [40.0, 50.0],
            "sL": [4.0, np.nan],
            "D": [10.0, 12.0],
            "sD": [1.0, 1.0],
            "AR": [4.0, 4.2],
            "sAR": [0.4, 0.5],
        }
    )
    truth = size_table_truth(table, "y")
    assert truth[0] == 50.0 and np.isnan(truth[1])
    assert size_table_truth(table, "z") is None
