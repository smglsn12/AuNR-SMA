"""Run the v0.0.0 code on the modern stack, for the T2 equivalence harness.

``prepare_v0(dest)`` takes ``AuNR_Automated_Analysis.py`` and the two notebooks
that define the paper's procedure from the git tag (``git archive v0.0.0``),
converts the module's CRLF line endings to LF and applies ``v0_modern.patch``.
``load_v0(dest)`` imports the patched module and executes the notebooks' own
function definitions (``extract_spectra``, ``run_fit_on_all``,
``run_fit_on_all_red_cutoff``), so the procedure is never re-typed.

Runtime shims (none of them changes what v0 computes):

* matplotlib uses the Agg backend and ``plt.show()`` closes all figures, as in
  Jupyter's inline backend (v0 draws figures in every constructor);
* v0's hard-coded Windows profile paths are redirected to the dataset. The
  paper profile file is loaded once per process (v0 never writes to it); the
  three other profile files v0 loaded are replaced by ``None`` because no
  paper code path reads them (A1 §2.3) - any access would raise;
* if the ``tabulate`` package (used only to print a table) is not installed,
  a stub module returning ``""`` is registered;
* v0's notebook functions get an empty size table and TEM list, so no true
  values or TEM data are attached (that is analysis code, not the fit).
"""

import io
import json
import subprocess
import sys
import tarfile
import types
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
V0_TAG = "v0.0.0"
V0_FILES = (
    "AuNR_Automated_Analysis.py",
    "AuNR_SMA_Use_and_analysis.ipynb",
    "Edge_cutoff_threshold_selection.ipynb",
)
PATCH = HERE / "v0_modern.patch"
WIN_PROFILES = (
    "C:/Users/smgls/PycharmProjects/Data_Models_and_Spectra/"
    "Au NR Profiles (for size prediction model)/"
)
PAPER_PROFILE = "AuNR_Profiles_1_23_21.joblib"

# (notebook, cell index) of the notebook functions the harness executes.
NOTEBOOK_CELLS = (
    ("AuNR_SMA_Use_and_analysis.ipynb", 3),  # extract_spectra
    ("AuNR_SMA_Use_and_analysis.ipynb", 4),  # run_fit_on_all
    ("Edge_cutoff_threshold_selection.ipynb", 3),  # run_fit_on_all_red_cutoff
)


def prepare_v0(dest: Path, repo: Path = REPO, tag: str = V0_TAG) -> Path:
    """Extract v0 from the git tag into ``dest`` and apply the modern-stack patch.

    Parameters
    ----------
    dest : pathlib.Path
        Empty directory to write into.
    repo : pathlib.Path
        Git repository holding the tag.
    tag : str
        Tag to archive.

    Returns
    -------
    pathlib.Path
        ``dest``.

    Examples
    --------
    .. code-block:: python

        prepare_v0(Path(tempfile.mkdtemp()))
    """
    archive = subprocess.run(
        ["git", "-C", str(repo), "archive", tag, *V0_FILES], capture_output=True, check=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter="data")
    module = dest / "AuNR_Automated_Analysis.py"
    # The tagged file has CRLF line endings; Python reads LF identically, and the patch is LF.
    module.write_bytes(module.read_bytes().replace(b"\r\n", b"\n"))
    subprocess.run(["git", "apply", "-p1", str(PATCH)], cwd=dest, check=True)
    return dest


class _ProfileRedirect:
    """Stand-in for the ``joblib`` module inside v0 (only ``load``/``dump`` are used)."""

    def __init__(self, data_root: Path) -> None:
        self.data_root = data_root
        self._paper_profiles: np.ndarray | None = None
        self.dump = joblib.dump

    def load(self, filename: str, *args: Any, **kwargs: Any) -> Any:
        if isinstance(filename, str) and filename.startswith(WIN_PROFILES):
            name = filename[len(WIN_PROFILES) :]
            if name != PAPER_PROFILE:
                return None  # never read on the paper path (A1 §2.3)
            if self._paper_profiles is None:
                path = self.data_root / "Au NR Profiles (for size prediction model)" / name
                # The project's own profile file (a plain float64 array pickle).
                self._paper_profiles = joblib.load(path)
            return self._paper_profiles
        return joblib.load(filename, *args, **kwargs)


def _install_shims() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.show = lambda *args, **kwargs: plt.close("all")
    try:
        import tabulate  # noqa: F401
    except ImportError:
        stub = types.ModuleType("tabulate")
        stub.tabulate = lambda *args, **kwargs: ""
        sys.modules["tabulate"] = stub


def _cell_source(notebook: Path, index: int) -> str:
    cells = json.loads(notebook.read_text())["cells"]
    source = "".join(cells[index]["source"])
    # IPython magics are not Python.
    return "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("%"))


def load_v0(dest: Path, data_root: Path) -> tuple[types.ModuleType, dict[str, Any]]:
    """Import the patched v0 module and run the notebook function definitions.

    Parameters
    ----------
    dest : pathlib.Path
        Directory prepared by :func:`prepare_v0`.
    data_root : pathlib.Path
        Dataset root.

    Returns
    -------
    module : types.ModuleType
        The v0 ``AuNR_Automated_Analysis`` module.
    namespace : dict
        Notebook namespace with ``extract_spectra``, ``run_fit_on_all`` and
        ``run_fit_on_all_red_cutoff``.

    Examples
    --------
    .. code-block:: python

        v0, notebook = load_v0(dest, data_dir())
        output = notebook["run_fit_on_all"](csv, out + "/", smoothing_params=[51, 3])
    """
    _install_shims()
    if str(dest) not in sys.path:
        sys.path.insert(0, str(dest))
    import AuNR_Automated_Analysis as v0  # type: ignore[import-not-found]

    v0.joblib = _ProfileRedirect(data_root)
    namespace: dict[str, Any] = {
        "__name__": "v0_notebook",
        "Absorption_decon": v0.Absorption_decon,
        "np": np,
        "pd": pd,
        "joblib": joblib,
        "size_df": pd.DataFrame({"Name": []}),
        "tem_results": [],
    }
    for notebook, index in NOTEBOOK_CELLS:
        code = compile(_cell_source(dest / notebook, index), f"{notebook}#cell{index}", "exec")
        exec(code, namespace)
    return v0, namespace
