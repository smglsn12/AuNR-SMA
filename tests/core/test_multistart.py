"""Start points, bounds and v0's full_fit selection/sentinel logic."""

import numpy as np
import pytest

from aunr_sma.core.multistart import (
    FAILED_FIT,
    X0_OUTSIDE_BOUNDS,
    check_x0s,
    create_bounds,
    create_x0s,
    full_fit,
    hit_bound,
)

# AuNR_SMA_Use_and_analysis cell 24 printed these start points (peak 1032 nm).
CELL24_AR = np.float64((1032 - 420) / 95)
CELL24_X0S = [
    [50, 2.5, 7.76, 0.776, 0.4],
    [50, 5, 7.76, 0.776, 0.4],
    [50, 10, 7.76, 1.552, 0.4],
    [100, 5, 15.52, 1.552, 0.4],
    [100, 10, 15.52, 1.552, 0.4],
    [100, 20, 15.52, 3.104, 0.4],
    [150, 7.5, 23.28, 2.3280000000000003, 0.4],
    [150, 15, 23.28, 2.3280000000000003, 0.4],
    [150, 30, 23.28, 4.656000000000001, 0.4],
]


def test_len_dia_correlation_start_points_match_notebook_cell_24() -> None:
    x0s = create_x0s("len_dia_correlation", CELL24_AR)
    assert [[float(v) for v in x0] for x0 in x0s] == CELL24_X0S
    # numpy rounding of np.float64 (A1-35): the values stay numpy scalars.
    assert isinstance(x0s[0][2], np.float64)


def test_rel_std_start_points_match_notebook_cell_35() -> None:
    # Cell 35 (Long Rod, peak 1058 nm) printed diameters 7.45 / 14.89 / 22.34.
    x0s = create_x0s("len_dia_correlation_rel_std", np.float64((1058 - 420) / 95))
    assert [x0[1] for x0 in x0s[::3]] == [7.45, 14.89, 22.34]
    assert [x0[2] for x0 in x0s[:3]] == [0.05, 0.1, 0.2]
    assert all(x0[3] == 0.4 for x0 in x0s)


def test_bounds_are_the_create_bounds_values() -> None:
    assert create_bounds("len_dia_correlation") == ([12, 1, 6, 0.5, 0.2], [180, 50, 50, 20, 0.8])
    assert create_bounds("len_dia_correlation_rel_std") == (
        [12, 6, 0.025, 0.2],
        [180, 45, 0.4, 0.8],
    )
    with pytest.raises(ValueError):
        create_bounds("ar_len_matrix")


def test_check_x0s_is_inclusive() -> None:
    bounds = create_bounds("len_dia_correlation_rel_std")
    assert not check_x0s([12, 6, 0.025, 0.2], bounds)
    assert check_x0s([50, 5.99, 0.05, 0.4], bounds)


def _fit(kopt: list[float], chi: float, x0: list[float]) -> list:
    return [np.zeros((2, 2)), np.array(kopt), None, chi, [float(kopt[0])] * 6, x0]


def test_hit_bound_rules() -> None:
    bounds = create_bounds("len_dia_correlation_rel_std")
    assert hit_bound("runtime error", bounds)
    assert hit_bound(_fit([12.001, 20, 0.1, 0.5], 1.0, []), bounds)  # rounds onto 12
    assert hit_bound(_fit([100, 20, 0.1, 0.5], 201.0, []), bounds)  # chi-square > 200
    # The correlation (last parameter) is never checked (A2-08).
    assert not hit_bound(_fit([100, 20, 0.1, 0.8], 1.0, []), bounds)
    # round(x, 2) never equals the 0.025 rel_std bound (A3-10).
    assert not hit_bound(_fit([100, 20, np.float64(0.025), 0.5], 1.0, []), bounds)


def test_full_fit_success_layout_and_first_minimum_wins() -> None:
    bounds = create_bounds("len_dia_correlation_rel_std")
    x0s = ([50, 5.5, 0.05, 0.4], [100, 11.0, 0.1, 0.4], [150, 16.5, 0.2, 0.4])
    chis = {50: 2.0, 100: 1.0, 150: 1.0}
    result = full_fit(lambda x0: _fit([x0[0], 20, 0.1, 0.5], chis[x0[0]], x0), x0s, bounds)
    best, fits, bad_fits, returned_bounds = result
    assert len(fits) == 3 and bad_fits == []
    assert fits[0] == [x0s[0], X0_OUTSIDE_BOUNDS]  # out-of-bounds start kept in `fits`
    assert best is fits[1] and best[5] is x0s[1]  # first of the tied minima
    assert returned_bounds is bounds


def test_full_fit_all_rejected_returns_three_elements() -> None:
    bounds = create_bounds("len_dia_correlation")
    x0s = ([100, 10, 15.0, 1.5, 0.4], [150, 15, 22.0, 2.2, 0.4])
    result = full_fit(lambda x0: "runtime error", x0s, bounds)
    assert result == [FAILED_FIT, ["runtime error", "runtime error"], bounds]


def test_full_fit_only_out_of_bounds_returns_four_elements() -> None:
    bounds = create_bounds("len_dia_correlation")
    x0s = ([50, 2.5, 5.5, 0.55, 0.4], [100, 5, 15.0, 1.5, 0.4])
    result = full_fit(lambda x0: _fit([180, 5, 15, 1, 0.4], 1.0, x0), x0s, bounds)
    assert result[0] == FAILED_FIT and len(result) == 4
    assert result[1] == [[x0s[0], X0_OUTSIDE_BOUNDS]]
    assert len(result[2]) == 1
