"""The dataset loaders: the validation tables, on a toy dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from aunr_sma import datasets
from aunr_sma.workflows.application2 import LABELED_CSV

# Columns: length, diameter, aspect ratio, class. The 8 nm rod and the 200 x 60 nm
# aggregate lie outside the simulated size range but are rods; the class-1 particle is not.
TEM_TABLE = np.array(
    [
        [40.0, 10.0, 4.0, 2],
        [60.0, 20.0, 3.0, 2],
        [8.0, 6.0, 8 / 6, 2],
        [200.0, 60.0, 200 / 60, 2],
        [30.0, 30.0, 1.0, 1],
    ]
)


@pytest.fixture
def toy_root(tmp_path: Path) -> Path:
    """Two validation samples: reagents, a three-point spectrum and a TEM table each."""
    (tmp_path / "TEM_Results").mkdir()
    (tmp_path / LABELED_CSV).parent.mkdir(parents=True)
    rows = []
    for name, well, ag in [("A1_Post_Clean", "A1", 25.0), ("B2_nimbus_051221", "B2", 50.0)]:
        rows.append(
            {
                "Name": name,
                "NIMBUS Name": well,
                **dict.fromkeys(datasets.REAGENTS, 10.0),
                "Ag": ag,
                "Name from sizes": f"{name}_tem",
                "400": 0.1,
                "401": 0.2,
                "402": 0.3,
            }
        )
        savemat(tmp_path / "TEM_Results" / f"{name}_tem.mat", {"lengths": TEM_TABLE})
    pd.DataFrame(rows).to_csv(tmp_path / LABELED_CSV, index=False)
    return tmp_path


def test_validation_set_uses_every_measured_rod(toy_root: Path) -> None:
    table = datasets.validation_set(toy_root)
    assert table.index.tolist() == ["A1_Post_Clean", "B2_nimbus_051221"]
    assert table["well"].tolist() == ["A1", "B2"] and table["Ag"].tolist() == [25.0, 50.0]
    assert table["tem_file"].iloc[0] == "TEM_Results/A1_Post_Clean_tem.mat"
    # The four class-2 rods, including the two outside the simulated size range.
    assert table["n_particles"].tolist() == [4, 4]
    rods = TEM_TABLE[:4, :3]
    expected = [f(rods[:, i]) for i in range(3) for f in (np.mean, np.std)]
    assert table.loc["A1_Post_Clean", list(datasets.SIZE_COLUMNS)].tolist() == expected
    assert list(table.columns) == [
        "well",
        "tem_file",
        *datasets.REAGENTS,
        "n_particles",
        *datasets.SIZE_COLUMNS,
    ]


def test_validation_set_spectra_have_integer_wavelengths(toy_root: Path) -> None:
    table = datasets.validation_set(toy_root, spectra=True)
    assert table.columns[-3:].tolist() == [400, 401, 402]
    assert table.loc["A1_Post_Clean", 402] == 0.3


def test_validation_particles_list_every_rod(toy_root: Path) -> None:
    particles = datasets.validation_particles(toy_root)
    assert list(particles.columns) == [
        "sample",
        "tem_file",
        "length_nm",
        "diameter_nm",
        "aspect_ratio",
    ]
    assert len(particles) == 8
    assert particles["length_nm"].tolist() == [40.0, 60.0, 8.0, 200.0] * 2
