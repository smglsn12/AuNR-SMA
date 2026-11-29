"""Spectrum CSV reading (A1-02) and v0 sample names (A1-03 / KI-007)."""

import logging
from pathlib import Path

import numpy as np
import pytest

from aunr_sma.io.spectra import find_name_collisions, read_spectrum_csv, sample_name


def test_header_is_inferred_so_the_first_row_is_dropped(tmp_path: Path) -> None:
    csv = tmp_path / "s.csv"
    csv.write_text("400.0,0.5\n401.0,0.4\n402.0,0.7\n")
    wavelengths, absorbance = read_spectrum_csv(csv)
    assert wavelengths.tolist() == [401.0, 402.0]  # v0 quirk A1-02
    assert np.allclose(absorbance, [0.0, 0.3])  # minus the column minimum
    wavelengths[0] = 1.0  # writable copy (v0 rounds it in place)


def test_name_is_the_file_name_up_to_the_first_dot() -> None:
    assert sample_name("/data/All Spectra Corrected 11_23/Long Rod.csv") == "Long Rod"
    assert sample_name("C:\\data\\B2_Post_Clean.csv") == "B2_Post_Clean"
    # A second dot in the file name cuts the name (KI-007).
    assert sample_name("/data/x/Rafael_del_Cano_2019_Figure_8B_7.1.csv") == (
        "Rafael_del_Cano_2019_Figure_8B_7"
    )
    assert sample_name("Long Rod.csv") == "Long Rod"  # v0 garbled this (WP-CORE-03)


def test_dotted_directory_below_the_root_gives_v0_names_and_collisions(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "unlabeled_spec_from_lit"
    folder = root / "Li et al. Seedless synthesis" / "No Size Information"
    paths = [folder / "Li_2016_Figure_2_Red.csv", folder / "Li_2016_Figure_2_Blue.csv"]
    assert {sample_name(p, root) for p in paths} == {"Li et al"}
    with caplog.at_level(logging.WARNING):
        collisions = find_name_collisions([*paths, root / "other" / "Tong.csv"], root)
    assert collisions == {"Li et al": [str(p) for p in paths]}
    assert "Li et al" in caplog.text and "KI-007" in caplog.text


def test_dotted_parent_outside_the_root_has_no_effect() -> None:
    root = "/Users/j.smith/data/All Spectra Corrected 11_23"
    assert sample_name(f"{root}/Long Rod.csv", root) == "Long Rod"
    assert sample_name(f"{root}/Long Rod.csv") == "Long Rod"
    assert find_name_collisions([f"{root}/a.csv", f"{root}/b.csv"], root) == {}
