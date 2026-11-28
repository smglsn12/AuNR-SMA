import numpy as np
import pandas as pd

from aunr_sma.workflows import nabh4


def test_si_s6_offsets_accumulate_like_v0():
    wavelengths = np.arange(450.0, 1150.0)
    table = pd.DataFrame(0.0, index=["A1", "C1", "E1", "G1", "B1"], columns=wavelengths)
    traces = nabh4.si_s6_data(table)
    assert [t.label for t in traces] == ["A1", "C1", "E1", "G1"]
    # num += 0.2 three times gives 0.6000000000000001, as in v0
    assert [t.values[0] for t in traces] == [0, 0.2, 0.4, 0.2 + 0.2 + 0.2]
    assert np.array_equal(traces[0].wavelengths, wavelengths)


def test_si_s5_normalisation(tmp_path):
    # A lab table with the two S5 samples, a distractor row, and columns outside 450-1050 nm
    columns = [f"a{w}" for w in range(400, 1200)]
    names = [sample for _, sample in nabh4.SI_S5_SAMPLES] + ["Z9"]
    frame = pd.DataFrame(
        [np.linspace(0.2, 0.9, 800), np.linspace(0.5, 0.1, 800), np.ones(800)], columns=columns
    )
    frame.insert(0, "Name", names)
    (tmp_path / nabh4.LAB_EXPERIMENTS_DIR).mkdir()
    frame.to_csv(tmp_path / nabh4.LAB_EXPERIMENTS_DIR / "all_data_071621.csv", index=False)
    fresh, aged = nabh4.si_s5_data(tmp_path)
    for trace in (fresh, aged):
        assert trace.values.min() == 0.0 and trace.values.max() == 1.0
        assert trace.wavelengths[0] == 450 and trace.wavelengths[-1] == 1050
    assert fresh.values[-1] == 1.0 and aged.values[0] == 1.0  # rising and falling inputs
    assert aged.label == "7 Day Old NaBH4 Stock In Diglyme"
