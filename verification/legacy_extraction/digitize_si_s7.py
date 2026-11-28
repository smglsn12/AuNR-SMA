r"""Digitise the five curves of the published SI Figure S7.

One-off script, run in the v1 environment. The input is page 16 of the published SI PDF
(``nn4c09753_si_001.pdf``) rendered at 300 dpi::

    pdftoppm -r 300 -f 16 -l 16 -png nn4c09753_si_001.pdf p16

The panel is a raster image inside the PDF. Method:

1. Calibration: the axes frame (rows 742-2096, columns 564-2184 of the render) and the
   tick marks (x 400..1200 nm, y 1.0..0.0) were located from the long dark lines and the
   short tick runs outside the frame; a straight line through the ticks maps pixels to
   data (residuals below 2 px).
2. Every curve is found by its colour (v0's ``fit_jakob_sphere_method`` colours, as
   rendered: C0, red, dark orange, black, purple) column by column inside the frame,
   with the legend box masked. In each column the colour's pixels are split into
   vertical runs; the largest run is kept (purple: the lowest run of at least 4 px,
   because the red-on-blue antialiasing is purple-ish). The sample keeps all of its runs
   (the dashed black rods are drawn over it). The value is the run's centre.
3. "Prediction" is drawn first and hidden under "Sample" except where the two differ;
   there only a sliver of the blue line shows, so its value is the sliver's outer edge
   minus half a line width (13 px, measured on the red line where flat).
4. The column values are averaged in 5 nm bins (400..1300 nm, +-2.5 nm, at least two
   columns); bins without data are ``null`` (e.g. the prediction where it is hidden and
   the dashes' gaps).

Usage::

    uv run python -I verification/legacy_extraction/digitize_si_s7.py p16-16.png \
        verification/fixtures/analysis/si_s7_published.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image

#: Axes frame of the 300-dpi render (rows top/bottom, columns left/right).
TOP, BOTTOM, LEFT, RIGHT = 742, 2096, 564, 2184
#: Tick centres (px) and their values.
X_TICKS = {635.0: 400, 963.0: 600, 1291.5: 800, 1619.5: 1000, 1947.5: 1200}
Y_TICKS = {801.0: 1.0, 1050.0: 0.8, 1294.5: 0.6, 1539.5: 0.4, 1788.5: 0.2, 2033.5: 0.0}
#: Legend box (white, partly transparent), masked generously.
LEGEND = (770, 1280, 1370, 2160)
#: Rendered RGB of each curve and the colour tolerance (sum of absolute differences).
COLOURS = {
    "prediction": ((31, 119, 180), 90),
    "sample": ((255, 0, 0), 90),
    "spheres": ((255, 136, 0), 90),
    "rods": ((0, 0, 0), 120),
    "growth_solution": ((122, 0, 122), 90),
}
LINE_WIDTH_PX = 13
GRID = np.arange(400, 1301, 5)


def column_values(page: np.ndarray, name: str) -> dict[float, list[float]]:
    """Per-column [top value, bottom value, centre value, pixel count] of one curve."""
    ax, bx = np.polyfit(list(X_TICKS), list(X_TICKS.values()), 1)
    ay, by = np.polyfit(list(Y_TICKS), list(Y_TICKS.values()), 1)
    rgb, tolerance = COLOURS[name]
    mask = np.abs(page - np.array(rgb)).sum(axis=2) < tolerance
    mask[: TOP + 4] = False
    mask[BOTTOM - 3 :] = False
    mask[:, : LEFT + 4] = False
    mask[:, RIGHT - 3 :] = False
    mask[LEGEND[0] : LEGEND[1], LEGEND[2] : LEGEND[3]] = False
    values = {}
    for column in range(LEFT + 4, RIGHT - 3):
        rows = np.nonzero(mask[:, column])[0]
        runs = [r for r in np.split(rows, np.nonzero(np.diff(rows) > 3)[0] + 1) if len(r) >= 2]
        if not runs:
            continue
        if name == "sample":
            rows = np.concatenate(runs)
        elif name == "growth_solution":
            runs = [r for r in runs if len(r) >= 4]
            if not runs:
                continue
            rows = runs[-1]
        else:
            rows = max(runs, key=len)
        values[float(ax * column + bx)] = [
            float(ay * rows.min() + by),
            float(ay * rows.max() + by),
            float(ay * 0.5 * (rows.min() + rows.max()) + by),
            float(len(rows)),
        ]
    return values


def digitise(page: np.ndarray) -> dict[str, list[float | None]]:
    """Binned curves of the five lines."""
    ay = np.polyfit(list(Y_TICKS), list(Y_TICKS.values()), 1)[0]
    half_width = 0.5 * LINE_WIDTH_PX * abs(ay)
    raw = {name: column_values(page, name) for name in COLOURS}
    sample_wl = np.array(list(raw["sample"]))
    sample_centre = np.array([v[2] for v in raw["sample"].values()])
    curves = {}
    for name, columns in raw.items():
        wavelengths = np.array(list(columns))
        top, bottom, centre, count = np.array(list(columns.values())).T
        value = centre
        if name == "prediction":
            red = np.interp(wavelengths, sample_wl, sample_centre)
            value = np.where(centre > red, top - half_width, bottom + half_width)
            # Wholly visible blue (blue end, far from the red line): keep the centre.
            whole = (count >= 12) & (np.abs(centre - red) > 2 * half_width)
            value = np.where(whole, centre, value)
        binned: list[float | None] = []
        for wavelength in GRID:
            near = np.abs(wavelengths - wavelength) <= 2.5
            binned.append(round(float(np.mean(value[near])), 4) if near.sum() >= 2 else None)
        curves[name] = binned
    return curves


def main() -> None:
    """Digitise the page render and write the fixture."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("page_png", help="300-dpi render of SI page 16")
    parser.add_argument("out_json")
    args = parser.parse_args()
    page = np.asarray(Image.open(args.page_png).convert("RGB")).astype(int)
    fixture = {
        "provenance": {
            "source": "Gleason et al., ACS Nano 2024, SI (nn4c09753_si_001.pdf) page 16, Figure "
            "S7, rendered with 'pdftoppm -r 300 -f 16 -l 16 -png'",
            "script": "verification/legacy_extraction/digitize_si_s7.py",
            "frame_px": [TOP, BOTTOM, LEFT, RIGHT],
            "ticks_px": {"x": X_TICKS, "y": Y_TICKS},
            "method": "colour masks per column (legend masked), run centres, 5 nm bins; the "
            "prediction is recovered from the sliver visible beside the sample (outer edge "
            "minus half a line width); null = not visible",
            "uncertainty": "about 0.005 in absorbance (the raster's line width is 0.011); "
            "larger on steep edges, where a 1-2 nm x error dominates",
        },
        "wavelength_nm": GRID.tolist(),
        "curves": digitise(page),
    }
    with open(args.out_json, "w", encoding="utf-8") as handle:
        json.dump(fixture, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
