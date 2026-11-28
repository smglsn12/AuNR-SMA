"""Paper workflows outside the core fitting procedure.

- :mod:`~aunr_sma.workflows.plates`: high-throughput plate processing (the Application 1
  input spectra).
- :mod:`~aunr_sma.workflows.application1`: Figure 3a-d contour data from the stored fits.
- :mod:`~aunr_sma.workflows.application2`: machine-learning models of Application 2
  (Tables S1/S2, Figure 3e-h data).
- :mod:`~aunr_sma.workflows.nabh4`: NaBH4-in-diglyme experiments (SI Figures S5, S6).
- :mod:`~aunr_sma.workflows.ht_validation`: validation-run reagent slices (SI Figure S9).

All functions return data; plotting lives in :mod:`aunr_sma.plotting`.
"""
