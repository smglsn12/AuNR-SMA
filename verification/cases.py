"""Spectra used by the T2 (v0 vs v1) and T3 (v1 vs stored paper results) checks.

Each case names its input, smoothing, procedure, the route v0 took for the
paper (from the stored results) and the stored result used by T3. Paths are
relative to the dataset root (``AUNR_SMA_DATA``).

Input kinds:

* ``csv``: a spectrum CSV, read by v0 and v1 themselves;
* ``ht``: one row of ``Nimbus_070721_post_clean_use.csv`` turned into
  ``[name, wavelengths, absorbance]`` by the notebook's own ``extract_spectra``
  (AuNR_SMA_Use_and_analysis cell 3), as v0 did for the HT validation set;
* ``stored``: ``[name, wavelengths, inputted_spectrum]`` taken from a stored
  result (the Application 1 HT spectra are only available this way).

Kinds of check: ``pipeline`` (v0 ``run_fit_on_all`` vs :func:`aunr_sma.pipeline.analyze_spectrum`),
``red_cutoff`` (v0 ``run_fit_on_all_red_cutoff``), ``store_fits`` (direct
``fit_frontend('len_dia_correlation', store_fits=True)`` at 650 nm, Fig 4g/h)
and ``sim`` (Fig 1c/1d simulation of the stored Long Rod population).
"""

LIT = "All Spectra Corrected 11_23"
PAPER = "PAPER FILES 790 nm on processed"
PAPER_OK = f"{PAPER}/790 nm on with true vals"
PAPER_UNCERTAIN = f"{PAPER}/790 nm on not used/Fit Uncertian"
RED = "790 nm on red cutoff processed"
UNLABELED_ROOT = "unlabeled_spec_from_lit/unlabeled_spec_from_lit"
SAMAL = (
    f"{UNLABELED_ROOT}/Samal et al. Investigation of the role of NaBH4 in the chemical/"
    "No Size Information"
)


def _lit(case_id: str, name: str, route: str, stored: str | None, **extra: object) -> dict:
    return {
        "id": case_id,
        "kind": "pipeline",
        "input": {"csv": f"{LIT}/{name}.csv"},
        "smoothing": [51, 3],
        "route": route,
        "stored": stored,
        **extra,
    }


def _ht(case_id: str, name: str, route: str, stored: str) -> dict:
    return {
        "id": case_id,
        "kind": "pipeline",
        "input": {"ht": name},
        "smoothing": [101, 3],
        "route": route,
        "stored": stored,
    }


CASES: list[dict] = [
    # --- literature validation spectra, smoothing (51, 3) (AuNR_SMA cell 14/20) ---
    _lit("long_rod", "Long Rod", "650 rel_std stable", f"{PAPER_OK}/Long Rod.joblib"),
    _lit(
        "chang_3_blue",
        "Chang_2018_Figure_3_Blue",
        "650 rel_std stable",
        f"{PAPER_OK}/Chang_2018_Figure_3_Blue.joblib",
    ),
    _lit(
        "chang_3_pink",
        "Chang_2018_Figure_3_Pink",
        "650 rel_std stable; incomplete spectrum (peak at the last point)",
        f"{PAPER_OK}/Chang_2018_Figure_3_Pink.joblib",
    ),
    _lit(
        "chang_3_red",
        "Chang_2018_Figure_3_Red",
        "650 rel_std uncertain -> len_dia stable",
        f"{PAPER_OK}/Chang_2018_Figure_3_Red.joblib",
    ),
    _lit(
        "chang_3_yellow",
        "Chang_2018_Figure_3_Yellow",
        "650 -> len_dia: all starts hit bounds, rejected fits agree -> saved (A3-08)",
        f"{PAPER_OK}/Chang_2018_Figure_3_Yellow.joblib",
    ),
    _lit(
        "gallagher_s11a_pink",
        "Gallagher_2020_Figure_S11a_Pink",
        "650 -> len_dia: all starts hit bounds, saved (A3-08)",
        f"{PAPER_OK}/Gallagher_2020_Figure_S11a_Pink.joblib",
    ),
    _lit(
        "gallagher_s11a_green",
        "Gallagher_2020_Figure_S11a_Green",
        "650 rel_std stable, 8 of 9 starts rejected",
        f"{PAPER_OK}/Gallagher_2020_Figure_S11a_Green.joblib",
    ),
    _lit(
        "lai_3d_blue",
        "Lai_2014_Figure_3D_Blue",
        "650 both uncertain (Better Spectrum Please); stage 2 all bounds",
        f"{PAPER_UNCERTAIN}/Lai_2014_Figure_3D_Blue.joblib",
    ),
    _lit(
        "xingchen_4_pink",
        "Xingchen_Figure4_pink",
        "650 both uncertain; both stages 4-element 'Failed Fit'",
        f"{PAPER_UNCERTAIN}/Xingchen_Figure4_pink.joblib",
    ),
    _lit(
        "requejo18_3b_blue",
        "Katherinne_Requejo_2018_Figure_3B_Blue",
        "650 both uncertain (Fig 4g example spectrum)",
        f"{PAPER_UNCERTAIN}/Katherinne_Requejo_2018_Figure_3B_Blue.joblib",
    ),
    _lit(
        "requejo18_6_red",
        "Katherinne_Requejo_2018_Figure_6_Red",
        "650 rel_std uncertain -> len_dia stable (Fig 4h example spectrum)",
        f"{PAPER_OK}/Katherinne_Requejo_2018_Figure_6_Red.joblib",
    ),
    _lit(
        "requejo18_6_blue",
        "Katherinne_Requejo_2018_Figure_6_Blue",
        "790 len_dia",
        f"{PAPER_OK}/Katherinne_Requejo_2018_Figure_6_Blue.joblib",
    ),
    _lit(
        "chang_2_orange",
        "Chang_2018_Figure_2_Orange",
        "790 (peak exactly 790 nm); all starts hit bounds",
        f"{PAPER_OK}/Chang_2018_Figure_2_Orange.joblib",
    ),
    _lit(
        "requejo17_1b_orange2",
        "Katherinne_Requejo_2017_Figure_1B_Orange_2",
        "790 (peak 795 nm), 8 of 9 starts rejected",
        f"{PAPER_OK}/Katherinne_Requejo_2017_Figure_1B_Orange_2.joblib",
    ),
    _lit("chang_2_blue", "Chang_2018_Figure_2_Blue", "skipped: peak 605 nm < 790", None),
    _lit("chang_2_red", "Chang_2018_Figure_2_Red", "skipped: peak 767 nm < 790", None),
    _lit("gallagher_s2a_purple", "Gallagher_2020_Figure_S2a_Purple", "skipped: bad spectrum", None),
    _lit(
        "long_rod_101",
        "Long Rod",
        "650 rel_std stable (cell 35 settings)",
        None,
        smoothing=[101, 3],
    ),
    # --- HT validation spectra, smoothing (101, 3) (AuNR_SMA cell 17) ---
    _ht("ht_b2", "B2_Post_Clean", "790 len_dia", f"{PAPER_OK}/B2_Post_Clean.joblib"),
    _ht("ht_a11", "A11_Post_Clean", "650 rel_std stable", f"{PAPER_OK}/A11_Post_Clean.joblib"),
    _ht(
        "ht_g4",
        "G4_Post_Clean",
        "790 len_dia, 3 of 9 starts rejected",
        f"{PAPER_OK}/G4_Post_Clean.joblib",
    ),
    _ht("ht_d1_nimbus", "D1_nimbus_051221", "790 len_dia", f"{PAPER_OK}/D1_nimbus_051221.joblib"),
    # --- Application 1 HT spectra: stored arrays, stored smoothing [13, 3] (KI-049/KI-064) ---
    {
        "id": "app1_a1",
        "kind": "pipeline",
        "smoothing": [13, 3],
        "input": {"stored": "Nimbus_033021_fits/len_dia_correlationA1650_nm_on.joblib"},
        "route": "650 rel_std uncertain -> len_dia stable",
        "stored": "Nimbus_033021_fits/len_dia_correlationA1650_nm_on.joblib",
    },
    {
        "id": "app1_a7",
        "kind": "pipeline",
        "smoothing": [13, 3],
        "input": {"stored": "Nimbus_033021_fits/len_dia_rel_stdA7650_nm_on.joblib"},
        "route": "650 rel_std stable",
        "stored": "Nimbus_033021_fits/len_dia_rel_stdA7650_nm_on.joblib",
    },
    {
        "id": "app1_a2",
        "kind": "pipeline",
        "smoothing": [13, 3],
        "input": {"stored": "Nimbus_033021_fits/len_dia_correlationA2790_nm_on.joblib"},
        "route": "790 len_dia",
        "stored": "Nimbus_033021_fits/len_dia_correlationA2790_nm_on.joblib",
    },
    {
        "id": "app1_f2",
        "kind": "pipeline",
        "smoothing": [13, 3],
        "input": {"stored": "Nimbus_033021_fits/len_dia_correlationF2790_nm_on.joblib"},
        "route": "790, all starts hit bounds",
        "stored": "Nimbus_033021_fits/len_dia_correlationF2790_nm_on.joblib",
    },
    # AuNR_SMA cell 10 passes smoothing [5, 3] (the stored fits used [13, 3]); T2 only.
    {
        "id": "app1_a2_sg5",
        "kind": "pipeline",
        "smoothing": [5, 3],
        "input": {"stored": "Nimbus_033021_fits/len_dia_correlationA2790_nm_on.joblib"},
        "route": "cell 10 smoothing (5, 3)",
        "stored": None,
    },
    # --- unlabeled literature tree: dotted folder name -> v0 name "Samal et al" (KI-007) ---
    {
        "id": "samal_6a_black",
        "kind": "pipeline",
        "smoothing": [51, 3],
        "input": {"csv": f"{SAMAL}/Akshaya_Samal_2009_Figure_6A_Black.csv"},
        "root": UNLABELED_ROOT,
        "route": "sample name 'Samal et al' (dotted folder)",
        "stored": None,
    },
    {
        "id": "samal_8b_yellow",
        "kind": "pipeline",
        "smoothing": [51, 3],
        "input": {"csv": f"{SAMAL}/Akshaya_Samal_2009_Figure_8B_Yellow.csv"},
        "root": UNLABELED_ROOT,
        "route": "790, all starts hit bounds; saved as 'Samal et al' (overwrote its folder mates)",
        "stored": "unlabeled_spectra_fits/len_dia_correlationSamal et al790_nm_on.joblib",
    },
    # --- edge-cutoff sweep (AuNR_SMA cell 19: cutoffs 800-850 nm, file names "<c>_nm_on") ---
    {
        "id": "cutoff_830_requejo18_6_blue",
        "kind": "pipeline",
        "smoothing": [51, 3],
        "cutoff": 830,
        "input": {"csv": f"{LIT}/Katherinne_Requejo_2018_Figure_6_Blue.csv"},
        "route": "830 nm cutoff run (cell 19)",
        "stored": None,
    },
    {
        "id": "cutoff_850_chang_3_red",
        "kind": "pipeline",
        "smoothing": [51, 3],
        "cutoff": 850,
        "input": {"csv": f"{LIT}/Chang_2018_Figure_3_Red.csv"},
        "route": "850 nm cutoff run (cell 19)",
        "stored": None,
    },
    # --- "red cutoff" variant (Edge_cutoff cell 3; Fig 4k "Red Cutoff") ---
    {
        "id": "red_long_rod",
        "kind": "red_cutoff",
        "smoothing": [51, 3],
        "input": {"csv": f"{LIT}/Long Rod.csv"},
        "route": "red cutoff fit (650-route spectrum)",
        "stored": f"{RED}/790 nm on red cutoff with true vals/Long Rod.joblib",
    },
    {
        "id": "red_chang_3_red",
        "kind": "red_cutoff",
        "smoothing": [51, 3],
        "input": {"csv": f"{LIT}/Chang_2018_Figure_3_Red.csv"},
        "route": "red cutoff fit",
        "stored": f"{RED}/790 nm on red cutoff with true vals/Chang_2018_Figure_3_Red.joblib",
    },
    {
        "id": "red_requejo18_6_blue",
        "kind": "red_cutoff",
        "smoothing": [51, 3],
        "input": {"csv": f"{LIT}/Katherinne_Requejo_2018_Figure_6_Blue.csv"},
        "route": "red cutoff: 790-route spectrum -> None",
        "stored": None,
    },
    # --- T3 divergences: v1 misses the stored values on the modern stack although v0 in the
    #     paper-era env reproduces them; these show v0 on the modern stack misses them identically.
    {
        "id": "t3div_red_zhang_s2_red",
        "kind": "red_cutoff",
        "smoothing": [51, 3],
        "input": {
            "stored": f"{RED}/790 nm on red cutoff with true vals/Zhang_2021_Figure_S2_Red.joblib"
        },
        "route": "red cutoff fit; modern scipy finds another minimum (T3 divergence)",
        "stored": None,
    },
    {
        "id": "t3div_app1_f5",
        "kind": "pipeline",
        "smoothing": [13, 3],
        "input": {"stored": "Nimbus_033021_fits/len_dia_correlationF5790_nm_on.joblib"},
        "route": "790; modern scipy finds another minimum (T3 divergence)",
        "stored": None,
    },
    # --- direct fit_frontend with store_fits (AuNR_SMA cells 22, 24, 30; Fig 4g/h) ---
    {
        "id": "trace_cell24",
        "kind": "store_fits",
        "smoothing": (51, 3),
        "input": {"csv": f"{LIT}/Katherinne_Requejo_2018_Figure_6_Red.csv"},
        "route": "cell 24 (Fig 4h trajectories)",
        "stored": None,
    },
    {
        "id": "trace_cell22",
        "kind": "store_fits",
        "smoothing": [51, 3],
        "input": {"csv": f"{LIT}/Xingchen_Figure4_blue.csv"},
        "route": "cell 22",
        "stored": None,
    },
    {
        "id": "trace_cell30",
        "kind": "store_fits",
        "smoothing": (51, 3),
        "input": {"csv": f"{LIT}/Katherinne_Requejo_2018_Figure_3B_Blue.csv"},
        "route": "cell 30 (Fig 4g trajectories)",
        "stored": None,
    },
    # --- Fig 1c/1d: simulate the stored Long Rod population (Figure 1 notebook cells 1, 9) ---
    {
        "id": "fig1_sim",
        "kind": "sim",
        "smoothing": [51, 3],
        "input": {"csv": "Long Rod.csv"},
        "population": "040424_validation/790 nm on with true vals/"
        "len_dia_rel_stdLong Rod650_nm_on.joblib",
        "route": "Fig 1c/1d simulation",
        "stored": None,
    },
]
