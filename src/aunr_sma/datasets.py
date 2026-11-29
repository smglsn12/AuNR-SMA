"""The paper's three datasets as tables for reuse.

1. **Simulations.** SCUFF-EM absorption spectra of single gold nanorods
   (:func:`simulated_rods`), the basis set of every fit, and of near-spherical gold
   particles (:func:`simulated_spheres`).
2. **Validation set.** Absorption spectra and TEM-measured sizes of 32 samples
   (:func:`validation_set`): 30 from our high-throughput (HT) validation syntheses, with their
   synthesis conditions, and two of our manual syntheses, ``Long Rod`` and ``Short_Rod_Wang``,
   whose synthesis conditions are not in the dataset. :func:`validation_particles` gives the
   per-particle TEM measurements behind the sizes.
3. **Unlabeled high-throughput run.** Synthesis conditions, absorption spectra and
   AuNR-SMA predicted sizes of the 95 wells of the 03/31/2021 plate (:func:`ht_run`).

Every loader reads the downloaded dataset (:func:`aunr_sma.config.data_dir`). Sizes are
in nm, reagent amounts in uL, and size statistics are the mean and population standard
deviation (``ddof=0``) of the particles.

Examples
--------
.. code-block:: python

    from aunr_sma import datasets

    validation = datasets.validation_set()  # 32 samples: reagents (HT only) and TEM sizes
    wells = datasets.ht_run()  # 95 wells: reagents and AuNR-SMA sizes
    rods = datasets.simulated_rods()  # one simulated spectrum per (diameter, length)
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from aunr_sma.analysis.si_extra import valid_sphere_cells
from aunr_sma.config import data_dir
from aunr_sma.core.grids import SIMULATION_WAVELENGTHS, default_diameters, default_lengths
from aunr_sma.io.profiles import (
    SPHERE_ASPECT_RATIOS,
    SPHERE_DIAMETERS,
    load_profiles,
    load_sphere_profiles,
    profiles_path,
    sphere_profiles_path,
)
from aunr_sma.io.tem import read_tem_file
from aunr_sma.workflows.application1 import PREDICTION_COLUMNS, predicted_sizes_table
from aunr_sma.workflows.application2 import INPUT_COLUMNS, LABELED_CSV

__all__ = [
    "REAGENTS",
    "SIZE_COLUMNS",
    "ht_run",
    "simulated_rods",
    "simulated_spheres",
    "validation_particles",
    "validation_set",
]

#: Reagent volumes (uL) of each synthesis: water, CTAB, HAuCl4, AgNO3, hydroquinone, and
#: the first and second NaBH4 additions. Every well holds 500 uL in total.
REAGENTS: tuple[str, ...] = INPUT_COLUMNS
#: Size statistics of a sample, in nm (length and diameter) or dimensionless (AR).
SIZE_COLUMNS: tuple[str, ...] = (
    "length_mean_nm",
    "length_sd_nm",
    "diameter_mean_nm",
    "diameter_sd_nm",
    "ar_mean",
    "ar_sd",
)
#: Wavelengths (nm) over which a sphere simulation must be physically plausible to be
#: kept by :func:`simulated_spheres` (KI-098).
_SPHERE_CHECK_POINTS = 900  # 401-1300 nm
_TEM_DIR = "TEM_Results"
#: Our manual validation syntheses that have a raw TEM file. Each has its spectrum in
#: ``_MANUAL_SPECTRA_DIR`` and its TEM file in ``_TEM_DIR``, both under the sample name; their
#: synthesis conditions are not in the dataset.
_MANUAL_SAMPLES: tuple[str, ...] = ("Long Rod", "Short_Rod_Wang")
_MANUAL_SPECTRA_DIR = "All Spectra Corrected 11_23"


def _wavelength_columns(frame: pd.DataFrame) -> list[str]:
    """Spectrum columns of a dataset table, whose labels are wavelengths in nm."""
    return [column for column in frame.columns if str(column).isdigit()]


def _spectra(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the spectrum columns, relabeled with integer wavelengths (nm)."""
    columns = _wavelength_columns(frame)
    spectra = frame[columns].astype(float)
    spectra.columns = pd.Index([int(column) for column in columns], name="wavelength_nm")
    return spectra


def simulated_rods(
    root: str | os.PathLike[str] | None = None, simulated_only: bool = True
) -> pd.DataFrame:
    """Load the simulated absorption spectra of single gold nanorods.

    The grid holds diameters of 5-50 nm and lengths of 10-500 nm in 1 nm steps, from 401
    to 1699 nm. Each spectrum is the orientation-averaged absorption cross section (m^2)
    of a rod with hemispherical ends in water (permittivity 1.8), computed with SCUFF-EM
    and the Johnson and Christy optical constants of gold. Only the 10,754 rods with an
    aspect ratio above 1.5 and up to 10 were simulated; the other cells of the grid hold
    zeros. 48 of the smallest rods (5-12 nm wide, 10-21 nm long) contain negative
    absorption (KI-098). Every fit expresses a sample's spectrum as a weighted sum of
    these spectra.

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).
    simulated_only : bool, default True
        Keep only the simulated rods; False returns the full grid of 22,586 cells.

    Returns
    -------
    pandas.DataFrame
        Rows indexed by ``(diameter_nm, length_nm)``; 1,299 columns of absorption cross
        section (m^2), labeled by wavelength (nm).

    Examples
    --------
    .. code-block:: python

        rods = simulated_rods()
        spectrum = rods.loc[(20, 80)]  # a 20 nm x 80 nm rod
        print(spectrum.idxmax())  # 836 (nm)
    """
    profiles = load_profiles(profiles_path(root))
    index = pd.MultiIndex.from_product(
        [default_diameters(), default_lengths()], names=["diameter_nm", "length_nm"]
    )
    columns = pd.Index(SIMULATION_WAVELENGTHS.astype(int), name="wavelength_nm")
    rods = pd.DataFrame(profiles.reshape(len(index), -1), index=index, columns=columns)
    if simulated_only:
        # Cells that were never simulated hold zeros at every wavelength.
        rods = rods[np.abs(profiles).max(axis=2).ravel() > 0]
    return rods


def simulated_spheres(
    root: str | os.PathLike[str] | None = None, usable_only: bool = True
) -> pd.DataFrame:
    """Load the simulated absorption spectra of single near-spherical gold particles.

    One orientation-averaged absorption spectrum per particle of aspect ratio 1.0-1.6
    (0.1 steps) and long axis 10-100 nm (1 nm steps), from 401 to 1699 nm, simulated
    in the same way as the rods (:func:`simulated_rods`). Some simulations failed:
    over 401-1300 nm, 124 of the 637 hold zeros or negative absorption, mostly particles
    with a long axis below about 18 nm (KI-098). They are left out by default.

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).
    usable_only : bool, default True
        Keep only the simulations that are physically plausible over 401-1300 nm (see
        :func:`aunr_sma.analysis.si_extra.valid_sphere_cells`): 513 of 637.

    Returns
    -------
    pandas.DataFrame
        Rows indexed by ``(aspect_ratio, long_axis_nm)``; 1,299 columns of absorption cross
        section (m^2), labeled by wavelength (nm).

    Examples
    --------
    .. code-block:: python

        spheres = simulated_spheres()
        print(len(spheres))  # 513
    """
    profiles = load_sphere_profiles(sphere_profiles_path(root))
    index = pd.MultiIndex.from_product(
        [np.round(SPHERE_ASPECT_RATIOS, 1), SPHERE_DIAMETERS],
        names=["aspect_ratio", "long_axis_nm"],
    )
    columns = pd.Index(SIMULATION_WAVELENGTHS.astype(int), name="wavelength_nm")
    spheres = pd.DataFrame(profiles.reshape(len(index), -1), index=index, columns=columns)
    if usable_only:
        spheres = spheres[valid_sphere_cells(profiles, _SPHERE_CHECK_POINTS).ravel()]
    return spheres


def _labeled_runs(root: str | os.PathLike[str] | None) -> pd.DataFrame:
    """Read the 30 HT validation samples as stored.

    Parameters
    ----------
    root : str or os.PathLike or None
        Dataset root (None: :func:`aunr_sma.config.data_dir`).

    Returns
    -------
    pandas.DataFrame
        ``Nimbus_070721_labeled_HT_Run.csv``: names, wells, reagents, TEM file, spectra.

    Examples
    --------
    .. code-block:: python

        runs = _labeled_runs(None)
        print(runs["Name"].head())
    """
    return pd.read_csv(data_dir(root) / LABELED_CSV)


def _tem_names(runs: pd.DataFrame) -> list[tuple[str, str]]:
    """List the sample name and TEM file stem of every validation sample.

    Parameters
    ----------
    runs : pandas.DataFrame
        The HT samples (:func:`_labeled_runs`).

    Returns
    -------
    list of tuple of str
        ``(sample, TEM file stem)``: the HT samples in file order, then our manual
        samples, whose TEM files carry the sample name.

    Examples
    --------
    .. code-block:: python

        print(_tem_names(_labeled_runs(None))[-1])  # ('Short_Rod_Wang', 'Short_Rod_Wang')
    """
    ht = list(zip(runs["Name"], runs["Name from sizes"], strict=True))
    return ht + [(name, name) for name in _MANUAL_SAMPLES]


def _manual_spectrum(root: str | os.PathLike[str] | None, name: str) -> pd.Series:
    """Read the spectrum of one of our manual samples as stored.

    Parameters
    ----------
    root : str or os.PathLike or None
        Dataset root (None: :func:`aunr_sma.config.data_dir`).
    name : str
        Sample name, e.g. ``'Long Rod'``.

    Returns
    -------
    pandas.Series
        Absorbance indexed by integer wavelength (nm), over the range of the file.

    Examples
    --------
    .. code-block:: python

        spectrum = _manual_spectrum(None, "Long Rod")
        print(spectrum.index[0], spectrum.index[-1])  # 401 1299
    """
    frame = pd.read_csv(data_dir(root) / _MANUAL_SPECTRA_DIR / f"{name}.csv")
    # Column 0 holds the wavelength (nm), column 1 the absorbance, under a header row.
    wavelengths = pd.Index(frame.iloc[:, 0].to_numpy(dtype=int), name="wavelength_nm")
    return pd.Series(frame.iloc[:, 1].to_numpy(dtype=float), index=wavelengths, name=name)


def validation_particles(root: str | os.PathLike[str] | None = None) -> pd.DataFrame:
    """Per-particle TEM sizes of the 32 validation samples.

    Every rod of each sample's TEM analysis, selected by
    :func:`aunr_sma.io.tem.read_tem_file`: the class-2 particles of a classified table
    (class 1 when the class-2 mean aspect ratio is below 1.5), or every particle of a
    ``majlen``/``minlen`` file, the layout of our manual samples ``Long Rod`` and
    ``Short_Rod_Wang``, whose files list rods only. No size limit is applied, so
    aggregates and particles outside the simulated size range are included, as in the
    paper's Fig. 2 validation (KI-025).

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).

    Returns
    -------
    pandas.DataFrame
        One row per rod: ``sample``, ``tem_file``, ``length_nm``, ``diameter_nm`` and
        ``aspect_ratio``. Samples are in :func:`validation_set` order.

    Examples
    --------
    .. code-block:: python

        particles = validation_particles()
        print(particles.groupby("sample")["length_nm"].describe().head())
    """
    folder = data_dir(root) / _TEM_DIR
    tables = []
    for name, tem_name in _tem_names(_labeled_runs(root)):
        sizes = read_tem_file(folder / f"{tem_name}.mat")
        tables.append(
            pd.DataFrame(
                {
                    "sample": name,
                    "tem_file": f"{_TEM_DIR}/{tem_name}.mat",
                    "length_nm": np.asarray(sizes.lengths, dtype=np.float64),
                    "diameter_nm": np.asarray(sizes.diameters, dtype=np.float64),
                    "aspect_ratio": np.asarray(sizes.aspect_ratios, dtype=np.float64),
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


def _size_statistics(particles: pd.DataFrame) -> pd.Series:
    """Mean and population SD of length, diameter and AR, in :data:`SIZE_COLUMNS` order."""
    values = []
    for column in ("length_nm", "diameter_nm", "aspect_ratio"):
        data = particles[column].to_numpy()
        values.extend([data.mean(), data.std()])
    return pd.Series(values, index=list(SIZE_COLUMNS))


def validation_set(
    root: str | os.PathLike[str] | None = None, spectra: bool = False
) -> pd.DataFrame:
    """Synthesis conditions, spectra and TEM-measured sizes of the 32 validation samples.

    30 samples come from our high-throughput (HT) validation syntheses, with their well
    and reagent volumes. Two come from our manual syntheses, ``Long Rod`` and
    ``Short_Rod_Wang``: their synthesis conditions are not in the dataset, so their
    ``well`` and reagent volumes are missing (NaN). ``Long Rod`` is in the paper's Fig. 2
    validation; ``Short_Rod_Wang``, whose longitudinal peak lies at about 695 nm, fails its
    795 nm threshold, as do some of the HT samples.

    Sizes are the mean and SD of every rod measured by TEM (:func:`validation_particles`),
    which describe the whole sample and equal the truths of the paper's Fig. 2 validation
    before v0's rounding to 0.1. The paper's Application 2 models were trained on the 30
    HT samples with sizes from the rods inside the simulated size range only, to match
    the AuNR-SMA predictions they were combined with (KI-099).

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).
    spectra : bool, default False
        Also return each sample's absorption spectrum on the 400-1300 nm grid of the HT
        spectra, one column per wavelength. The manual samples' spectra are read from
        ``All Spectra Corrected 11_23/``: values outside 400-1300 nm are left out, and
        wavelengths a spectrum does not cover are NaN (``Long Rod`` covers 401-1299 nm).

    Returns
    -------
    pandas.DataFrame
        32 rows indexed by sample name (the names of the paper's files), the 30 HT samples
        first in file order: ``well``, ``tem_file``, the :data:`REAGENTS` volumes (uL),
        ``n_particles`` (rods measured) and the :data:`SIZE_COLUMNS`; then the spectrum if
        requested.

    Examples
    --------
    .. code-block:: python

        validation = validation_set()
        print(validation[["Ag", "HQ", "length_mean_nm", "ar_mean"]].head())
        ht = validation.dropna(subset=list(REAGENTS))  # the 30 samples with reagent volumes
    """
    runs = _labeled_runs(root)
    by_sample = validation_particles(root).groupby("sample", sort=False)
    sizes = by_sample.apply(_size_statistics, include_groups=False)
    tem_names = _tem_names(runs)
    table = pd.DataFrame(
        {
            # Our manual syntheses were not made in a plate well.
            "well": [*runs["NIMBUS Name"], *[None] * len(_MANUAL_SAMPLES)],
            "tem_file": [f"{_TEM_DIR}/{tem_name}.mat" for _, tem_name in tem_names],
        },
        index=pd.Index([name for name, _ in tem_names], name="sample"),
    )
    # Reagent volumes of the HT samples; NaN for our manual samples.
    reagents = runs.set_index("Name")[list(REAGENTS)].reindex(table.index)
    table[list(REAGENTS)] = reagents.to_numpy(dtype=float)
    table["n_particles"] = by_sample.size()
    table = table.join(sizes)
    if spectra:
        ht_spectra = _spectra(runs)
        manual = [_manual_spectrum(root, name) for name in _MANUAL_SAMPLES]
        # Keep the HT wavelength grid: NaN where a manual spectrum has no value.
        manual_spectra = pd.DataFrame(manual).reindex(columns=ht_spectra.columns)
        all_spectra = pd.concat([ht_spectra, manual_spectra], ignore_index=True)
        table = table.join(all_spectra.set_axis(table.index))
    return table


def ht_run(root: str | os.PathLike[str] | None = None, spectra: bool = False) -> pd.DataFrame:
    """Synthesis conditions and AuNR-SMA predicted sizes of the unlabeled HT run.

    The 95 wells of our 03/31/2021 plate vary the seven reagent volumes and have no
    size measurement. Their sizes are the AuNR-SMA predictions of the paper (stored fits
    in ``Nimbus_033021_fits/``): 43 wells have one, and the rest are NaN (no fit, or no
    single stable fit).

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).
    spectra : bool, default False
        Also return each well's processed absorption spectrum (450-1300 nm), one column
        per wavelength.

    Returns
    -------
    pandas.DataFrame
        95 rows indexed by well: the :data:`REAGENTS` volumes (uL) and the
        :data:`SIZE_COLUMNS` predicted by AuNR-SMA; then the spectrum if requested.

    Examples
    --------
    .. code-block:: python

        wells = ht_run()
        predicted = wells.dropna(subset=["length_mean_nm"])
        print(len(predicted))  # 43
    """
    source = predicted_sizes_table(root)
    table = pd.DataFrame(index=pd.Index(source["Name"], name="well"))
    table[list(REAGENTS)] = source[list(REAGENTS)].to_numpy(dtype=float)
    table[list(SIZE_COLUMNS)] = source[list(PREDICTION_COLUMNS)].to_numpy(dtype=float)
    if spectra:
        table = table.join(_spectra(source).set_axis(table.index))
    return table
