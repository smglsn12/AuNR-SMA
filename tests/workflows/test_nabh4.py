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
    columns = [str(w) for w in range(450, 1150)]
    for file_name, well in (
        ("06242021_AuNR_Nirvana.csv", "D12"),
        ("06252021_AuNR_Nirvana.csv", "F5"),
    ):
        frame = pd.DataFrame([np.linspace(0.2, 0.9, 700), np.ones(700)], columns=columns)
        frame.insert(0, "Unnamed: 0", [well, "Z9"])
        (tmp_path / nabh4.NABH4_STOCK_AGE_DIR).mkdir(exist_ok=True)
        frame.to_csv(tmp_path / nabh4.NABH4_STOCK_AGE_DIR / file_name, index=False)
    fresh, aged = nabh4.si_s5_data(tmp_path)
    assert fresh.values.min() == 0.0 and fresh.values.max() == 1.0
    assert aged.label == "1 Day Old NaBH4 In Diglyme"
