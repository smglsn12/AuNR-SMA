import numpy as np
import pandas as pd
import pytest

from aunr_sma.workflows import ht_validation


def _inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    wavelengths = range(450, 1301)
    fact = pd.DataFrame([[0.01] * 851, [0.5] * 851], columns=[f"a{w}" for w in wavelengths])
    fact.insert(0, "Unnamed: 0", ["H12", "A1"])
    spectra = np.vstack([np.full(851, v) for v in (1.0, 3.0, 2.0)])
    no_blanks = pd.DataFrame(spectra, columns=[str(w) for w in wavelengths])
    no_blanks.insert(0, "CTAB", [100, 100, 50])
    no_blanks.insert(1, "HQ", [10, 10, 10])
    return fact, no_blanks


def test_si_s9_groups_subtract_blank_and_label_in_mm():
    ctab, hq = ht_validation.si_s9_data(*_inputs())
    assert list(ctab.volumes) == [50, 100]
    assert ctab.labels == ["CTAB : 10.0", "CTAB : 20.0"]
    assert np.allclose(ctab.mean[1], 2.0 - 0.01)
    assert np.allclose(ctab.std[1], np.sqrt(2.0))  # ddof = 1
    assert np.isnan(ctab.std[0]).all()  # a single spectrum has no band
    assert hq.labels == ["HQ : 1.2"]


@pytest.mark.data
def test_si_s9_equals_v0_plotted_arrays(data_root, replay_digests, fingerprint):
    panels = ht_validation.si_s9_data(*ht_validation.si_s9_inputs(data_root))
    for a, panel in enumerate(panels):
        band = 0
        for j, label in enumerate(panel.labels):
            assert label == replay_digests[f"si_s9/ax{a}/line{j}/label"]
            assert fingerprint(panel.mean[j]) == replay_digests[f"si_s9/ax{a}/line{j}/y"]
            if np.isnan(panel.std[j]).all():
                continue  # v0 drew no band (HQ 90 uL has one spectrum)
            lower, upper = panel.mean[j] - panel.std[j], panel.mean[j] + panel.std[j]
            assert fingerprint(lower) == replay_digests[f"si_s9/ax{a}/band{band}/y1"]
            assert fingerprint(upper) == replay_digests[f"si_s9/ax{a}/band{band}/y2"]
            band += 1
