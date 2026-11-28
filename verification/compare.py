"""Comparators for the verification harnesses.

:func:`strict_diff` (T2) requires bit-identical outputs: same container types
and lengths, same dict keys in the same order, identical array dtypes and
shapes with ``np.array_equal`` (NaN == NaN), identical scalar *types* and
values, equal strings and ``None``. It walks result objects through their
``__dict__`` (``DeconvolutionOutput`` and v0's ``Deconvolution_Output``).

:func:`fit_summary` and :func:`rel_diff` (T3) reuse the reference-environment
comparison logic (``$SP/reference_env/compare_v0.py``): status per fit type,
best-fit moments, kopt and chi-square, and whether the same start point won.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class DiffReport:
    """Mismatches found by :func:`strict_diff` and how much was compared."""

    mismatches: list[str] = field(default_factory=list)
    arrays: int = 0
    array_values: int = 0
    scalars: int = 0
    strings: int = 0

    def merge(self, other: "DiffReport") -> None:
        """Add another report's findings and counts to this one."""
        self.mismatches += other.mismatches
        self.arrays += other.arrays
        self.array_values += other.array_values
        self.scalars += other.scalars
        self.strings += other.strings

    def as_dict(self) -> dict[str, Any]:
        """Summarise for the JSON report (first 50 mismatches)."""
        return {
            "identical": not self.mismatches,
            "mismatches": self.mismatches[:50],
            "n_mismatches": len(self.mismatches),
            "arrays_compared": self.arrays,
            "array_values_compared": self.array_values,
            "scalars_compared": self.scalars,
            "strings_compared": self.strings,
        }


_SCALARS = (bool, int, float, complex, np.generic)


def _scalar_equal(a: Any, b: Any) -> bool:
    if a == b:
        return True
    try:
        return bool(np.isnan(a) and np.isnan(b))
    except TypeError:
        return False


def strict_diff(
    a: Any, b: Any, path: str = "", exclude: Iterable[str] = (), report: DiffReport | None = None
) -> DiffReport:
    """Compare two nested results for bit-identity.

    Parameters
    ----------
    a, b
        v0 and v1 values.
    path : str
        Location prefix for messages.
    exclude : iterable of str
        Attribute names skipped when comparing objects' ``__dict__``.
    report : DiffReport, optional
        Report to append to.

    Returns
    -------
    DiffReport
        Mismatches and comparison counts.
    """
    report = report if report is not None else DiffReport()
    exclude = tuple(exclude)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
            report.mismatches.append(f"{path}: type {type(a).__name__} vs {type(b).__name__}")
        elif a.dtype != b.dtype or a.shape != b.shape:
            report.mismatches.append(f"{path}: {a.dtype}{a.shape} vs {b.dtype}{b.shape}")
        else:
            report.arrays += 1
            report.array_values += a.size
            equal_nan = a.dtype.kind in "fc"
            if not np.array_equal(a, b, equal_nan=equal_nan):
                delta = np.nanmax(np.abs(a.astype(float) - b.astype(float)))
                report.mismatches.append(f"{path}: arrays differ (max abs {delta:.3g})")
        return report
    if isinstance(a, str) or isinstance(b, str):
        report.strings += 1
        if a != b:
            report.mismatches.append(f"{path}: {a!r:.60} vs {b!r:.60}")
        return report
    if a is None or b is None:
        if a is not b:
            report.mismatches.append(f"{path}: {a!r:.60} vs {b!r:.60}")
        return report
    if isinstance(a, _SCALARS) or isinstance(b, _SCALARS):
        report.scalars += 1
        if type(a) is not type(b):
            report.mismatches.append(f"{path}: type {type(a).__name__} vs {type(b).__name__}")
        elif not _scalar_equal(a, b):
            report.mismatches.append(f"{path}: {a!r} vs {b!r}")
        return report
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            report.mismatches.append(f"{path}: keys {list(a)} vs {list(b)}")
        for key in a:
            if key in b:
                strict_diff(a[key], b[key], f"{path}[{key!r}]", exclude, report)
        return report
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        if type(a) is not type(b):
            report.mismatches.append(f"{path}: type {type(a).__name__} vs {type(b).__name__}")
        if len(a) != len(b):
            report.mismatches.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b, strict=False)):
            strict_diff(x, y, f"{path}[{i}]", exclude, report)
        return report
    if hasattr(a, "__dict__") and hasattr(b, "__dict__"):
        va = {k: v for k, v in vars(a).items() if k not in exclude}
        vb = {k: v for k, v in vars(b).items() if k not in exclude}
        if sorted(va) != sorted(vb):
            only_a = sorted(set(va) - set(vb))
            only_b = sorted(set(vb) - set(va))
            report.mismatches.append(f"{path}: attributes only v0 {only_a}, only v1 {only_b}")
        for key in sorted(set(va) & set(vb)):
            strict_diff(va[key], vb[key], f"{path}.{key}", exclude, report)
        return report
    if type(a) is not type(b) or a != b:
        report.mismatches.append(f"{path}: {a!r:.60} vs {b!r:.60}")
    return report


def best_fit_identity(full_fit_output: Any) -> int | None:
    """Index of the best fit inside ``fits`` (identity, as pickled by v0), or None."""
    if isinstance(full_fit_output, str) or isinstance(full_fit_output[0], str):
        return None
    best, fits = full_fit_output[0], full_fit_output[1]
    for i, fit in enumerate(fits):
        if fit is best:
            return i
    return -1


def fit_summary(fit_results: dict[str, list[Any]]) -> dict[str, Any]:
    """Per fit type: status, best-fit numbers and counts (reference-env logic)."""
    summary = {}
    for key, value in fit_results.items():
        res = value[0]
        if isinstance(res, str):
            summary[key] = {"status": res}
        elif isinstance(res[0], str):
            summary[key] = {
                "status": res[0],
                "layout": len(res),
                "n_fits": len(res[1]) if len(res) == 4 else 0,
                "n_bad": len(res[2]) if len(res) == 4 else len(res[1]),
            }
        else:
            best = res[0]
            summary[key] = {
                "status": "ok",
                "kopt": [float(x) for x in best[1]],
                "reduced_chi": float(best[3]),
                "true_distributions": [float(x) for x in best[4]],
                "x0": [float(x) for x in best[5]],
                "n_fits": len(res[1]),
                "n_bad": len(res[2]),
            }
    return summary


def rel_diff(a: Iterable[float], b: Iterable[float]) -> float:
    """Largest relative difference ``|a - b| / |a|`` (absolute where a == 0)."""
    worst = 0.0
    for x, y in zip(a, b, strict=True):
        worst = max(worst, abs(x - y) / abs(x) if x else abs(y))
    return worst
