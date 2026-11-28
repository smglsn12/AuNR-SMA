import numpy as np

from aunr_sma.workflows import ht_validation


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
