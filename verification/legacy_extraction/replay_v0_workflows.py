"""Replay the v0 workflow notebook cells in the paper-era environment and record their data.

One-off verification script for :mod:`aunr_sma.workflows`. It executes the *unmodified*
cell sources of the v0 notebooks (tag ``v0.0.0``) in a Python 3.7 / pandas 1.3.5 /
numpy 1.21.5 / matplotlib 3.5.1 environment, redirecting the notebooks' bare file
names to the dataset (reads) and to an output folder (writes), and records:

- the processed tables (``Nirvana2_scmerge``) of the unlabeled HT run (450-1300 nm and
  the 450-1149 nm variant) and of the NaBH4 stock-solution run, each parsed with the
  pandas 1.3 default float parser and with ``float_precision='legacy'`` (the default of
  pandas < 1.3, which the 2021 notebooks used);
- every line and fill-between band of the SI Figure S5, S6 and S9 cells;
- the (x, y, z) arrays passed to ``tricontourf`` by the Figure 3a-d cells, the
  triangulation qhull built from them, and the recompute route's prediction columns.

Run it with the paper-era interpreter (see ``reference_env/README.md``)::

    reference_env/.venv/bin/python -I verification/legacy_extraction/replay_v0_workflows.py \
        --v0 <dir with the v0 notebooks> --data <dataset root> --out <output dir>

Outputs: ``<out>/replay.npz`` (plain numpy arrays, loadable without pickle in any
environment; layout in :func:`flatten`), ``<out>/digests.json`` (sha256 fingerprints of
every float array; copied to ``verification/fixtures/workflows/legacy_replay_digests.json``)
and
``<out>/environment.json`` (package versions).
"""

from __future__ import annotations

import argparse
import builtins
import glob as glob_module
import hashlib
import json
import os
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.collections
import matplotlib.figure
import matplotlib.pyplot as plt
import matplotlib.tri
import numpy as np
import pandas as pd

WIN_ROOT = "C:/Users/smgls/PycharmProjects/Data_Models_and_Spectra/"
NOTEBOOK_FOLDERS = {
    "raw_data_analysis_unlabeled_HT_run": "Unlabeled_HT_Run_Raw_data",
    "NaBH4_in_diglyme_experiments": "NaBH4_in_diglyme_experiments",
    "NaBH4_in_diglyme_experiments_2": "NaBH4_in_diglyme_experiments_2",
    "high_throughput_validation_data_processing": "Validation_HT_Run_data",
    "AuNR_SMA_Use_and_analysis": "",
}
ABSOLUTE_MAP = {
    WIN_ROOT + "Nimbus_070721_pre_clean.csv": "Validation_HT_Run_data/Nimbus_070721_pre_clean.csv",
    WIN_ROOT + "Predictions/Nimbus_033021/*.joblib": "Nimbus_033021_fits/*.joblib",
}


class Redirect:
    """Map the notebooks' file names onto the dataset (reads) and an output folder (writes)."""

    def __init__(self, data: str, out: str) -> None:
        self.data = data
        self.out = out
        self.folder = ""

    def read(self, name: object) -> object:
        """Return the dataset path for a bare or hard-coded file name read by a cell."""
        if not isinstance(name, str):
            return name
        if name in ABSOLUTE_MAP:
            return os.path.join(self.data, ABSOLUTE_MAP[name])
        if os.path.isabs(name):
            return name
        written = os.path.join(self.out, "cwd", self.folder, name)
        if os.path.exists(written):
            return written
        for base in (os.path.join(self.data, self.folder), self.data):
            candidate = os.path.join(base, name)
            if os.path.exists(candidate):
                return candidate
        return name

    def write(self, name: object) -> object:
        """Return the output path for a bare file name written by a cell."""
        if not isinstance(name, str) or os.path.isabs(name):
            return name
        path = os.path.join(self.out, "cwd", self.folder, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path


def install(redirect: Redirect, state: dict) -> None:
    """Patch the I/O entry points used by the cells, and capture figures on ``plt.show``."""
    orig_read_csv = pd.read_csv

    def read_csv(path, *args, **kwargs):
        if state.get("legacy_parser"):
            kwargs.setdefault("float_precision", "legacy")
        return orig_read_csv(redirect.read(path), *args, **kwargs)

    pd.read_csv = read_csv
    orig_to_csv = pd.DataFrame.to_csv
    pd.DataFrame.to_csv = lambda self, path=None, *a, **k: orig_to_csv(
        self, redirect.write(path), *a, **k
    )
    orig_load, orig_dump = joblib.load, joblib.dump
    joblib.load = lambda path, *a, **k: orig_load(redirect.read(path), *a, **k)
    joblib.dump = lambda value, path, *a, **k: orig_dump(value, redirect.write(path), *a, **k)
    orig_glob = glob_module.glob
    glob_module.glob = lambda pattern, *a, **k: orig_glob(redirect.read(pattern), *a, **k)
    orig_open = builtins.open

    def open_(file, mode="r", *args, **kwargs):
        if isinstance(file, str) and not os.path.isabs(file):
            file = redirect.write(file) if any(c in mode for c in "wax+") else redirect.read(file)
        return orig_open(file, mode, *args, **kwargs)

    builtins.open = open_
    orig_savefig = matplotlib.figure.Figure.savefig
    matplotlib.figure.Figure.savefig = lambda self, fname, *a, **k: orig_savefig(
        self, redirect.write(fname), *a, **k
    )

    def show(*args, **kwargs):
        state["figures"].append(capture_open_figures())
        plt.close("all")

    plt.show = show
    orig_tricontourf = plt.tricontourf

    def tricontourf(*args, **kwargs):
        x, y, z = (np.asarray(a, dtype=float) for a in args[:3])
        triangulation = matplotlib.tri.Triangulation(x, y)
        used = np.zeros(len(x), dtype=bool)
        used[np.unique(triangulation.triangles)] = True
        state["tricontourf"].append(
            {
                "x": x,
                "y": y,
                "z": z,
                "levels": np.asarray(args[3], dtype=float),
                "triangles": triangulation.triangles.copy(),
                "used": used,
            }
        )
        return orig_tricontourf(*args, **kwargs)

    plt.tricontourf = tricontourf


def capture_open_figures() -> list:
    """Return the data of every line and fill-between band in the open figures."""
    figures = []
    for number in plt.get_fignums():
        fig = plt.figure(number)
        axes = []
        for ax in fig.axes:
            lines = [
                {
                    "label": line.get_label(),
                    "x": np.asarray(line.get_xdata(), dtype=float),
                    "y": np.asarray(line.get_ydata(), dtype=float),
                }
                for line in ax.get_lines()
            ]
            bands = [
                np.asarray(collection.get_paths()[0].vertices, dtype=float)
                for collection in ax.collections
                if isinstance(collection, matplotlib.collections.PolyCollection)
                and len(collection.get_paths()) == 1
            ]
            axes.append({"title": ax.get_title(), "lines": lines, "bands": bands})
        figures.append(axes)
    return figures


def cells(v0_dir: str, notebook: str) -> list[str]:
    """Return the code-cell sources of a v0 notebook, IPython magics removed."""
    with open(os.path.join(v0_dir, notebook + ".ipynb"), encoding="utf-8") as handle:
        nb = json.load(handle)
    sources = []
    for cell in nb["cells"]:
        source = "".join(cell["source"])
        sources.append(
            "\n".join(
                line for line in source.split("\n") if not line.lstrip().startswith(("%", "!"))
            )
        )
    return sources


def run(
    redirect: Redirect,
    state: dict,
    v0_dir: str,
    notebook: str,
    order: list,
    namespace: dict | None = None,
) -> dict:
    """Execute cells of ``notebook`` in ``order``; items are indices or replacement sources."""
    redirect.folder = NOTEBOOK_FOLDERS[notebook]
    sources = cells(v0_dir, notebook)
    namespace = {"__name__": "__main__"} if namespace is None else namespace
    for item in order:
        source = sources[item] if isinstance(item, int) else item
        exec(
            compile(source, f"<{notebook}:{item if isinstance(item, int) else 'patch'}>", "exec"),
            namespace,
        )
    return namespace


def main() -> None:
    """Replay the workflow cells and write ``replay.npz``, ``digests.json`` and versions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v0", required=True, help="folder with the v0 notebooks and modules")
    parser.add_argument("--data", required=True, help="dataset root")
    parser.add_argument("--out", required=True, help="output folder")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, args.v0)  # stored fits unpickle into AuNR_Automated_Analysis classes
    redirect = Redirect(args.data, args.out)
    state = {"figures": [], "tricontourf": [], "legacy_parser": False}
    install(redirect, state)
    record = {}

    raw = "raw_data_analysis_unlabeled_HT_run"
    raw_cells = cells(args.v0, raw)
    # The 450-1149 nm variant of cell 21 (the version shown by cells 28-32 and written to
    # Nimbus_033021_full.csv): same source with the window end 951 -> 800.
    cell21_1149 = raw_cells[21].replace("951", "800")
    nabh4 = "NaBH4_in_diglyme_experiments"
    for parser_name in ("high", "legacy"):
        state["legacy_parser"] = parser_name == "legacy"
        ns = run(redirect, state, args.v0, raw, [0, 2, 15, 19, 21, 23])
        record[f"raw_ht_1300_{parser_name}"] = ns["Nirvana2_scmerge"].copy()
        record[f"raw_ht_diff_{parser_name}"] = np.asarray(ns["diff"], dtype=float)
        run(redirect, state, args.v0, raw, [cell21_1149, 23], ns)
        record[f"raw_ht_1149_{parser_name}"] = ns["Nirvana2_scmerge"].copy()
        # NaBH4 stock-solution run: `diff` is never defined in that notebook (A7-18); the
        # raw HT cell 19 formula is executed in its place.
        state["figures"] = []
        ns = run(redirect, state, args.v0, nabh4, [0, 2, 5, 6, 7, 8, raw_cells[19], 10, 11, 12, 14])
        record[f"nabh4_table_{parser_name}"] = ns["Nirvana2_scmerge"].copy()
        record[f"nabh4_diff_{parser_name}"] = np.asarray(ns["diff"], dtype=float)
        record[f"si_s6_{parser_name}"] = state["figures"][-1][-1]
    state["legacy_parser"] = False

    state["figures"] = []
    run(redirect, state, args.v0, "NaBH4_in_diglyme_experiments_2", [0, 8, 9, 10, 11, 12])
    record["si_s5"] = state["figures"][-1][-1]

    state["figures"] = []
    run(
        redirect,
        state,
        args.v0,
        "high_throughput_validation_data_processing",
        [0, 2, 3, 4, 5, 6, 7, 8],
    )
    record["si_s9"] = state["figures"][-1][-1]

    # Figure 3a-d: the recompute route (cells 81-84) and the plotted route (90-106).
    main_nb = "AuNR_SMA_Use_and_analysis"
    preamble = (
        "import numpy as np\nimport joblib\nimport glob\nimport pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
    )
    ns = run(redirect, state, args.v0, main_nb, [preamble, 79, 81, 83, 84])
    record["fig3_recomputed"] = ns["spectra_and_amts"].copy()
    record["fig3_file_order"] = [os.path.basename(f) for f in ns["output_files_unlabeled"]]
    state["tricontourf"] = []
    run(redirect, state, args.v0, main_nb, [90, 102, 104, 106], ns)
    record["fig3_stored_table"] = ns["spectra_and_amounts"].copy()
    record["fig3_tricontourf"] = state["tricontourf"]

    flat = flatten(record)
    np.savez(os.path.join(args.out, "replay.npz"), **flat)
    with open(os.path.join(args.out, "digests.json"), "w") as handle:
        json.dump(digests(flat), handle, indent=1, sort_keys=True)
    versions = {m.__name__: m.__version__ for m in (np, pd, matplotlib, joblib)}
    versions["python"] = sys.version
    with open(os.path.join(args.out, "environment.json"), "w") as handle:
        json.dump(versions, handle, indent=1)


def flatten(record: dict) -> dict:
    """Flatten the record into named numpy arrays (no pickled objects).

    DataFrames become ``<key>/values`` (numeric columns as float64), ``<key>/index`` and
    ``<key>/columns`` (strings); figures become ``<key>/ax<i>/line<j>/x|y|label`` and
    ``<key>/ax<i>/band<j>``; tricontourf calls become ``<key>/<i>/x|y|z|levels|used``.
    """
    out = {}
    for key, value in record.items():
        if isinstance(value, pd.DataFrame):
            numeric = value.select_dtypes(include=[np.number])
            out[key + "/values"] = numeric.to_numpy(dtype=float)
            out[key + "/columns"] = np.array([str(c) for c in numeric.columns])
            out[key + "/index"] = np.array([str(i) for i in value.index])
            for column in value.columns.difference(numeric.columns):
                out[key + "/object/" + str(column)] = np.array([str(v) for v in value[column]])
        elif isinstance(value, np.ndarray):
            out[key] = value
        elif key.startswith("si_"):
            for i, ax in enumerate(value):
                out[f"{key}/ax{i}/title"] = np.array(ax["title"])
                for j, line in enumerate(ax["lines"]):
                    for name in ("x", "y"):
                        out[f"{key}/ax{i}/line{j}/{name}"] = line[name]
                    out[f"{key}/ax{i}/line{j}/label"] = np.array(line["label"])
                for j, band in enumerate(ax["bands"]):
                    out[f"{key}/ax{i}/band{j}"] = band
                    # fill_between(x, y1, y2) polygon (matplotlib 3.5): vertex 0 = (x0, y2[0]),
                    # 1..n = (x, y1), n+1 = (x[-1], y2[-1]), n+2..2n+1 = reversed (x, y2), close.
                    n = (len(band) - 3) // 2
                    assert np.all(np.diff(band[1 : n + 1, 0]) > 0)
                    assert np.all(np.diff(band[n + 2 : 2 * n + 2, 0]) < 0)
                    out[f"{key}/ax{i}/band{j}/y1"] = band[1 : n + 1, 1]
                    out[f"{key}/ax{i}/band{j}/y2"] = band[n + 2 : 2 * n + 2, 1][::-1]
        elif key == "fig3_tricontourf":
            for i, call in enumerate(value):
                for name, array in call.items():
                    out[f"{key}/{i}/{name}"] = array
        elif key == "fig3_file_order":
            out[key] = np.array(value)
    return out


def digests(flat: dict) -> dict:
    """Fingerprint every float array (sha256 of float64 little-endian bytes, plus shape).

    String arrays (row names, labels) are stored as lists. These small digests are the
    committed test fixtures: v1 must produce arrays with identical fingerprints.
    """
    out = {}
    for key, array in flat.items():
        # column lists, object columns and raw polygons are summarised elsewhere
        if key.endswith("/columns") or "/object/" in key or key.split("/")[-1].startswith("band"):
            continue
        if array.dtype.kind == "f":
            data = np.ascontiguousarray(array, dtype="<f8")
            out[key] = {
                "sha256": hashlib.sha256(data.tobytes()).hexdigest(),
                "shape": list(array.shape),
            }
        elif array.dtype.kind == "b":
            out[key] = [int(i) for i in np.flatnonzero(array)]
        elif array.dtype.kind == "U":
            out[key] = array.tolist()
    return out


if __name__ == "__main__":
    main()
