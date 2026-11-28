"""Digitise every marker of the published Figure 3e-h panels.

One-off script, run in the v1 environment. The published Fig 3e-h panels are the v0
outputs of ``Application_2_Fig.ipynb`` cell 12 (tag ``v0.0.0``; outputs 1, 3, 9 and 11:
length mean, length SD, AR mean, AR SD; the paper restyled only the labels). They are
72-dpi PNGs, so every marker is the same 7 x 7 px Agg template drawn at the pixel nearest
to its data position (checked on an Agg render), blue (training, C0) markers first, orange
(test, C1) markers over them, then the black lines and the legend.

Method (analysis by synthesis):

1. Every pixel is decomposed into weights of white, C0, C1 and black. Lines are drawn over
   the markers, so the black weight is divided out; pixels more than 60 % covered by lines,
   the spines and the legend box are masked.
2. x calibration: complete isolated markers are matched to the nearest true value of their
   colour's samples (training or test, :data:`FIG3EH_TEST_SAMPLES`) and the column offset
   is fitted; the scale is fixed by the axes width (0.775 x 432 px) and the limits, which
   are the minimum and maximum of the 73 true values (v0 cell 12; forest predictions lie
   inside the training range). Every sample's column is then known.
3. y calibration: the solid y = x line is located column by column (darkness centroid);
   its slope checks the y scale (axes height 0.755 x 288 px) and its intercept gives the
   row of y = lower limit.
4. Every marker's row is fitted by coordinate descent on the composite image (one marker
   moved at a time over all rows, others fixed), alternated with pairwise swaps of nearby
   same-colour markers, until nothing changes.
5. A marker is *assigned* when its position is determined: moving it by more than 3 px
   raises the error by over 5 % of what a lone marker explains. Markers hidden behind
   others are not assigned. Same-colour markers in the same pixel column (``ties``) are
   interchangeable, so a comparison should match them by sorting.

Usage::

    uv run python -I verification/legacy_extraction/digitize_fig3eh.py \
        --v0 <dir with the v0 notebooks> --data <dataset root> --out <output dir>

Output: ``<out>/fig3eh_published_markers.json``, committed to
``verification/fixtures/workflows/application2/``.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import io
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

from aunr_sma.workflows import application2 as app2

#: Published panel -> (output column, output index in v0 cell 12).
PANELS = {
    "e": ("Predicted Length Mean", 1),
    "f": ("Predicted Length Std", 3),
    "g": ("Predicted AR Mean", 9),
    "h": ("Predicted AR Std", 11),
}
C0 = np.array([31, 119, 180]) / 255
C1 = np.array([255, 127, 14]) / 255
# Inline backend of the time: 6 x 4 in at 72 dpi, subplot left/right 0.125/0.9 and
# bottom/top 0.125/0.88.
AXES_WIDTH, AXES_HEIGHT = 0.775 * 432, 0.755 * 288
TRAIN, TEST = 1, 2  # channel of the blue and orange weights


def cell12_pngs(v0_dir: str) -> dict[int, bytes]:
    """PNG outputs of ``Application_2_Fig.ipynb`` cell 12 by output index."""
    with open(os.path.join(v0_dir, "Application_2_Fig.ipynb"), encoding="utf-8") as handle:
        outputs = json.load(handle)["cells"][12]["outputs"]
    return {
        i: base64.b64decode(out["data"]["image/png"])
        for i, out in enumerate(outputs)
        if "image/png" in out.get("data", {})
    }


def decompose(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weights of (white, C0, C1) per pixel and the remaining black weight."""
    basis = np.stack([np.ones(3), C0, C1], axis=1)
    wbo = np.linalg.solve(basis, rgb.reshape(-1, 3).T).T.reshape(rgb.shape)
    return wbo, 1 - wbo.sum(axis=2)


def frame(rgb: np.ndarray) -> tuple[int, int, int, int]:
    """Columns of the left/right spines and rows of the top/bottom spines."""
    dark = rgb.sum(axis=2) < 1.0
    cols = np.argsort(dark.sum(axis=0))[-2:]
    rows = np.argsort(dark.sum(axis=1))[-2:]
    return int(cols.min()), int(cols.max()), int(rows.min()), int(rows.max())


def legend_mask(rgb: np.ndarray, left: int, right: int, top: int, bottom: int) -> np.ndarray:
    """Mask of the legend box (light-grey frame) with a 2 px margin."""
    mean = rgb.mean(axis=2)
    grey = (np.ptp(rgb, axis=2) < 0.02) & (mean > 0.7) & (mean < 0.9)
    grey[: top + 2] = grey[bottom - 1 :] = False
    grey[:, : left + 2] = grey[:, right - 1 :] = False
    rows = np.flatnonzero(grey.sum(axis=1) > 50)
    cols = np.flatnonzero(grey.sum(axis=0) > 25)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[rows.min() - 2 : rows.max() + 3, cols.min() - 2 : cols.max() + 3] = True
    return mask


def complete_markers(wbo: np.ndarray, valid: np.ndarray, channel: int) -> list[np.ndarray]:
    """7 x 7 windows (marker weight) of the isolated complete markers of one colour."""
    core = valid & (wbo[..., channel] > 0.5)
    labels, _ = ndimage.label(core)
    windows = []
    for i, box in enumerate(ndimage.find_objects(labels)):
        r0, c0 = box[0].start, box[1].start
        if box[0].stop - r0 != 7 or box[1].stop - c0 != 7:
            continue
        # One marker on white: a clean 7 x 7 blob with an untouched 1 px ring around it.
        ring = (slice(r0 - 1, r0 + 8), slice(c0 - 1, c0 + 8))
        if not valid[ring].all() or (labels[ring] != 0).sum() != (labels[box] == i + 1).sum():
            continue
        outer = wbo[ring][..., channel].copy()
        outer[1:8, 1:8] = 0
        if np.abs(outer).max() > 0.05:
            continue
        windows.append((r0 + 3, c0 + 3, wbo[box][..., channel]))
    return windows


def stamp(shape: tuple[int, int], positions: list[tuple[int, int]], tmpl: np.ndarray) -> np.ndarray:
    """Alpha of a layer of markers at integer (row, col) centres: 1 - prod(1 - T)."""
    keep = np.ones(shape)
    h = tmpl.shape[0] // 2
    for r, c in positions:
        r0, c0 = r - h, c - h
        rs, cs = max(r0, 0), max(c0, 0)
        re, ce = min(r0 + tmpl.shape[0], shape[0]), min(c0 + tmpl.shape[1], shape[1])
        if rs < re and cs < ce:
            keep[rs:re, cs:ce] *= 1 - tmpl[rs - r0 : re - r0, cs - c0 : ce - c0]
    return 1 - keep


def composite(blue: np.ndarray, orange: np.ndarray) -> np.ndarray:
    """(white, C0, C1) weights of orange markers composited over blue over white."""
    return np.stack([(1 - orange) * (1 - blue), (1 - orange) * blue, orange], axis=2)


def digitise(png: bytes, true: np.ndarray, is_test: np.ndarray) -> dict:
    """Calibrate one panel and fit the row of every marker."""
    rgba = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA")).astype(float) / 255
    # The inline backend's figure background is transparent: composite it on white.
    rgb = rgba[..., :3] * rgba[..., 3:] + (1 - rgba[..., 3:])
    left, right, top, bottom = frame(rgb)
    wbo_raw, black = decompose(rgb)
    interior = np.zeros(black.shape, dtype=bool)
    interior[top + 1 : bottom, left + 1 : right] = True
    valid = interior & ~legend_mask(rgb, left, right, top, bottom) & (black < 0.6)
    wbo = np.where(valid[..., None], wbo_raw / np.clip(1 - black, 1e-3, None)[..., None], 0.0)
    wbo = np.clip(wbo, 0, 1)
    weight = np.where(valid, (1 - black) ** 2, 0.0)
    lo, hi = float(true.min()), float(true.max())
    colour = np.where(is_test, TEST, TRAIN)

    # x calibration on isolated complete markers.
    found = {ch: complete_markers(wbo, valid, ch) for ch in (TRAIN, TEST)}
    # Every complete marker is the same Agg template; the median removes 8-bit noise.
    tmpl = np.clip(np.median([w for _, _, w in found[TRAIN]], axis=0), 0, 1)
    scale_x = AXES_WIDTH / (hi - lo)
    offset_x = float(left)
    for _ in range(3):
        xs, centres = [], []
        for ch, windows in found.items():
            members = np.flatnonzero(colour == ch)
            for _, c, _ in windows:
                x = lo + (c - offset_x) / scale_x
                xs.append(true[members[np.argmin(np.abs(true[members] - x))]] - lo)
                centres.append(c)
        xs, centres = np.array(xs), np.array(centres)
        offset_x = float(np.mean(centres - scale_x * xs))
    x_resid = centres - (offset_x + scale_x * xs)
    cols = np.rint(offset_x + scale_x * (true - lo)).astype(int)

    # y calibration on the solid y = x line. Pixel index c spans display coordinates
    # [c, c + 1): markers sit at round(coordinate), and the darkness centroid of a line
    # sampled at the column centre c + 0.5 lies at index coordinate - 0.5.
    scale_y = scale_x * AXES_HEIGHT / AXES_WIDTH
    line_x, line_row = [], []
    for c in range(left + 3, right - 3):
        x = lo + (c + 0.5 - offset_x) / scale_x
        guess = int(bottom - (x - lo) * scale_y)
        r0, r1 = guess - 4, guess + 5
        if r0 <= top + 1 or r1 >= bottom - 1:
            continue
        profile = np.clip(black[r0:r1, c], 0, 1)
        # Clean columns only: the line alone on white.
        if (wbo_raw[r0:r1, c, 1:] > 0.03).any() or not 1.0 <= profile.sum() <= 2.6:
            continue
        line_x.append(x)
        line_row.append((profile * np.arange(r0, r1)).sum() / profile.sum() + 0.5)
    line_x, line_row = np.array(line_x), np.array(line_row)
    offset_y = float(np.median(line_row + scale_y * (line_x - lo)))
    line_slope = -np.polyfit(line_x, line_row, 1)[0]
    line_resid = line_row - (offset_y - scale_y * (line_x - lo))

    # Fit every marker's row.
    n, h, shape = len(true), tmpl.shape[0] // 2, black.shape
    candidates = np.arange(top + 1 - h, bottom + h)

    def band_errors(i: int, rows: np.ndarray, only: int | None = None) -> np.ndarray:
        """Error over marker i's column band for every candidate row (or none: only=-1)."""
        c = cols[i]
        cs, ce = max(c - h, 0), min(c + h + 1, shape[1])
        near = [j for j in range(n) if j != i and abs(cols[j] - c) <= 2 * h]
        same = stamp(shape, [(rows[j], cols[j]) for j in near if colour[j] == colour[i]], tmpl)
        other = stamp(shape, [(rows[j], cols[j]) for j in near if colour[j] != colour[i]], tmpl)
        same, other = same[:, cs:ce], other[:, cs:ce]
        obs, wt = wbo[:, cs:ce], weight[:, cs:ce]
        trial_rows = [None] if only == -1 else candidates
        errors = np.empty(len(trial_rows))
        for m, r in enumerate(trial_rows):
            layer = (
                same if r is None else 1 - (1 - same) * (1 - stamp(shape, [(r, c)], tmpl)[:, cs:ce])
            )
            pred = composite(layer, other) if colour[i] == TRAIN else composite(other, layer)
            errors[m] = (wt * ((obs - pred) ** 2).sum(axis=2)).sum()
        return errors

    def total_error(rows: np.ndarray) -> float:
        layers = [
            stamp(shape, [(rows[j], cols[j]) for j in range(n) if colour[j] == ch], tmpl)
            for ch in (TRAIN, TEST)
        ]
        return float((weight * ((wbo - composite(*layers)) ** 2).sum(axis=2)).sum())

    # Start: best template match of each marker's own colour along its column.
    rows = np.empty(n, dtype=int)
    for i in range(n):
        evidence = wbo[..., colour[i]] * valid
        scores = []
        for r in candidates:
            alpha = stamp(shape, [(r, cols[i])], tmpl)
            scores.append((alpha * evidence).sum() - 0.5 * (alpha**2 * valid).sum())
        rows[i] = candidates[int(np.argmax(scores))]
    # Coordinate descent (orange first), alternated with swaps of nearby same-colour pairs,
    # which single moves cannot reach.
    for _ in range(5):
        for _ in range(8):
            moved = 0
            for i in np.argsort(colour, kind="stable")[::-1]:
                best = candidates[int(np.argmin(band_errors(i, rows)))]
                moved += int(best != rows[i])
                rows[i] = best
            if not moved:
                break
        swapped, current = 0, total_error(rows)
        for i in range(n):
            for j in range(i + 1, n):
                if colour[i] != colour[j] or not 0 < abs(cols[i] - cols[j]) <= 2 * h:
                    continue
                trial = rows.copy()
                trial[i], trial[j] = rows[j], rows[i]
                error = total_error(trial)
                if error < current - 1e-9:
                    rows, current, swapped = trial, error, swapped + 1
        if not swapped:
            break

    # Which markers are determined.
    lone = 2 * (tmpl**2).sum()  # error explained by a lone, fully visible marker
    markers = []
    for i in range(n):
        errors = band_errors(i, rows)
        near = candidates[errors <= errors.min() + 0.05 * lone]
        markers.append(
            {
                "row": int(rows[i]),
                "col": int(cols[i]),
                "published": float(lo + (offset_y - rows[i]) / scale_y),
                "assigned": bool(near.max() - near.min() <= 3),
                "visible": round(
                    float((band_errors(i, rows, only=-1)[0] - errors.min()) / lone), 3
                ),
            }
        )
    calibration = {
        "axis_limits": [lo, hi],
        "frame_px": {"left": left, "right": right, "top": top, "bottom": bottom},
        "px_per_unit_x": scale_x,
        "px_per_unit_y": scale_y,
        "col_of_lower_limit": offset_x,
        "row_of_lower_limit": offset_y,
        "isolated_markers": len(xs),
        "x_residual_px_rms": float(np.sqrt(np.mean(x_resid**2))),
        "x_residual_px_max": float(np.abs(x_resid).max()),
        "line_columns": len(line_x),
        "line_residual_px_rms": float(np.sqrt(np.mean(line_resid**2))),
        "line_slope_over_y_scale": float(line_slope / scale_y),
    }
    return {"calibration": calibration, "markers": markers}


def main() -> None:
    """Digitise panels e-h and write the fixture."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--v0", required=True, help="folder with the v0 notebooks (v0.0.0)")
    parser.add_argument("--data", required=True, help="dataset root")
    parser.add_argument("--out", required=True, help="output folder")
    args = parser.parse_args()

    dataset = app2.application2_dataset(args.data)
    names = list(dataset["Name"])
    is_test = dataset["Name"].isin(app2.FIG3EH_TEST_SAMPLES).to_numpy()
    pngs = cell12_pngs(args.v0)
    panels = {}
    for letter, (output, index) in PANELS.items():
        result = digitise(pngs[index], dataset[output].to_numpy(float), is_test)
        markers = []
        for name, test, true, marker in zip(
            names, is_test, dataset[output], result["markers"], strict=True
        ):
            split = "test" if test else "train"
            markers.append({"name": name, "split": split, "true": float(true), **marker})
            markers[-1]["published"] = round(marker["published"], 6)
        columns: dict[tuple[str, int], list[str]] = {}
        for m in markers:
            if m["assigned"]:
                columns.setdefault((m["split"], m["col"]), []).append(m["name"])
        panels[letter] = {
            "output": output,
            "source": f"Application_2_Fig.ipynb cell 12 output {index}",
            "png_sha256": hashlib.sha256(pngs[index]).hexdigest(),
            "calibration": result["calibration"],
            "ties": [group for group in columns.values() if len(group) > 1],
            "markers": markers,
        }
        n_assigned = sum(m["assigned"] for m in markers)
        print(letter, output, f"{n_assigned}/{len(markers)} assigned", result["calibration"])
    fixture = {
        "description": "Every marker of the published Fig 3e-h panels (v0 Application_2_Fig "
        "cell 12), digitised by analysis by synthesis; 'published' is the marker's y value "
        "(the forest prediction), 'true' its x value (the SMA value), 'assigned' whether its "
        "position is determined (hidden markers are not), 'ties' same-colour markers in the "
        "same pixel column (interchangeable: compare them sorted). Pixel quantisation: "
        "0.5 px (1 px = 1 / px_per_unit_y in data units).",
        "script": "verification/legacy_extraction/digitize_fig3eh.py",
        "source": "tag v0.0.0, Application_2_Fig.ipynb (72-dpi PNG outputs of cell 12)",
        "date": datetime.date.today().isoformat(),
        "panels": panels,
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "fig3eh_published_markers.json"), "w") as handle:
        handle.write(dumps_one_marker_per_line(fixture))


def dumps_one_marker_per_line(fixture: dict) -> str:
    """JSON text with one line per marker, which keeps the fixture short and readable."""
    blocks = {}
    for letter, panel in fixture["panels"].items():
        rows = ",\n".join(f"    {json.dumps(m)}" for m in panel["markers"])
        blocks[letter] = f"[\n{rows}\n   ]"
        panel["markers"] = f"@markers_{letter}@"
    text = json.dumps(fixture, indent=1)
    for letter, block in blocks.items():
        text = text.replace(f'"@markers_{letter}@"', block)
    return text + "\n"


if __name__ == "__main__":
    main()
