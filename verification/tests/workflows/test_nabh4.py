import numpy as np

from aunr_sma.workflows import nabh4


def test_stock_solution_run_reproduces_stored_csv(data_root, read_csv_exact):
    # The reconstructed detector step (A7-18) reproduces the authors' file bit for bit.
    table = nabh4.stock_solution_run(data_root)
    _, names, stored = read_csv_exact(data_root / nabh4.NABH4_DIR / "Nirvana_data_processed.csv")
    assert names == list(table.index)
    assert np.array_equal(table.to_numpy(float), stored)


def test_si_s5_s6_equal_v0_plotted_arrays(data_root, replay_digests, fingerprint):
    for i, trace in enumerate(nabh4.si_s6_data(nabh4.stock_solution_run(data_root))):
        assert trace.label == replay_digests[f"si_s6_high/ax0/line{i}/label"]
        assert fingerprint(trace.values) == replay_digests[f"si_s6_high/ax0/line{i}/y"]
        assert fingerprint(trace.wavelengths) == replay_digests[f"si_s6_high/ax0/line{i}/x"]
    for i, trace in enumerate(nabh4.si_s5_data(data_root)):
        assert trace.label == replay_digests[f"si_s5/ax0/line{i}/label"]
        assert fingerprint(trace.values) == replay_digests[f"si_s5/ax0/line{i}/y"]
        assert fingerprint(trace.wavelengths) == replay_digests[f"si_s5/ax0/line{i}/x"]
