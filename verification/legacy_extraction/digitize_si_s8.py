r"""Digitise the two curves of the published SI Figure S8.

One-off script, run in the v1 environment. The panel is a raster image (742 x 624 px)
inside the published SI PDF (``nn4c09753_si_001.pdf``, page 17); extract it with::

    pdfimages -f 17 -l 17 -png nn4c09753_si_001.pdf s8

Method:

1. Calibration: the axes frame (rows 40-41 and 549-550, columns 89-90 and 698-699) and
   the tick marks outside it were located from the grey antialiased line pixels. x: the
   frame spans the axis limits, 400-1000 nm (the x ticks agree within 0.7 px; a fit
   through them would shift the red end by 0.6 px). y: a straight line through the
   ticks 0.0..1.6 (units of 1e-14; residuals below 0.003).
2. Each curve is found by its colour (C0 blue "Spherical Tips", red "Flat Tips") column by
   column inside the frame, with the legend box masked. In each column the largest
   vertical run of the colour is kept and its centre is the value.
3. The column values are averaged in 2 nm bins (400..1000 nm, +-1 nm); the raster has
   about one column per nm.

Usage::

    uv run python -I verification/legacy_extraction/digitize_si_s8.py s8-000.png \
        verification/fixtures/analysis/si_s8_published.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image

#: Axes frame of the raster (rows top/bottom, columns left/right; line centres).
TOP, BOTTOM, LEFT, RIGHT = 40.5, 549.5, 89.5, 698.5
#: Tick centres (px) and their values (nm; 1e-14 m^2).
X_TICKS = {89.5: 400, 190.5: 500, 292.5: 600, 395.0: 700, 496.5: 800, 597.5: 900, 698.5: 1000}
Y_TICKS = {
    53.0: 1.6,
    112.5: 1.4,
    171.5: 1.2,
    230.5: 1.0,
    288.5: 0.8,
    347.5: 0.6,
    407.5: 0.4,
    466.5: 0.2,
    525.5: 0.0,
}
#: Legend box (rows, columns), masked generously.
LEGEND = (45, 136, 449, 694)
#: Rendered RGB of each curve and the colour tolerance (sum of absolute differences).
COLOURS = {"spherical_tips": ((31, 119, 180), 110), "flat_tips": ((255, 0, 0), 110)}
GRID = np.arange(400, 1001, 2)


def digitise(image: np.ndarray) -> dict[str, list[float | None]]:
    """Binned values of both curves (1e-14 m^2); ``None`` where a bin has no column."""
    fx = np.polyfit([LEFT, RIGHT], [400, 1000], 1)  # the frame spans the axis limits
    fy = np.polyfit(list(Y_TICKS), list(Y_TICKS.values()), 1)
    first_row, last_row = int(TOP) + 3, int(BOTTOM) - 1
    curves = {}
    for name, (rgb, tolerance) in COLOURS.items():
        match = np.abs(image - np.array(rgb)).sum(axis=2) < tolerance
        match[LEGEND[0] : LEGEND[1], LEGEND[2] : LEGEND[3]] = False
        wavelengths, values = [], []
        for column in range(int(LEFT) + 3, int(RIGHT) - 2):
            rows = np.flatnonzero(match[first_row:last_row, column]) + first_row
            if len(rows) == 0:
                continue
            # Keep the largest vertical run: the curve, not stray antialiasing.
            runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
            wavelengths.append(np.polyval(fx, column))
            values.append(np.polyval(fy, max(runs, key=len).mean()))
        wavelengths, values = np.array(wavelengths), np.array(values)
        binned: list[float | None] = []
        for wavelength in GRID:
            near = np.abs(wavelengths - wavelength) <= 1.0
            binned.append(round(float(values[near].mean()), 4) if near.any() else None)
        curves[name] = binned
    return curves


def main() -> None:
    """Digitise the extracted raster and write the fixture."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raster_png", help="the S8 image extracted from SI page 17")
    parser.add_argument("out_json")
    args = parser.parse_args()
    image = np.asarray(Image.open(args.raster_png).convert("RGB")).astype(int)
    fixture = {
        "provenance": {
            "source": "Gleason et al., ACS Nano 2024, SI (nn4c09753_si_001.pdf) page 17, Figure "
            "S8, embedded raster extracted with 'pdfimages -f 17 -l 17 -png'",
            "script": "verification/legacy_extraction/digitize_si_s8.py",
            "frame_px": [TOP, BOTTOM, LEFT, RIGHT],
            "ticks_px": {"x": X_TICKS, "y": Y_TICKS},
            "method": "colour masks per column (legend masked), largest-run centres, 2 nm bins",
            "units": "1e-14 m^2 (the published y axis, labelled 'Absorbance' with a 1e-14 offset)",
            "uncertainty": "about 0.005e-14 (the line is 2-3 px wide, 1 px = 0.0034e-14); larger "
            "on the steep peak flanks, where a 1 nm x error dominates",
        },
        "wavelength_nm": GRID.tolist(),
        "curves": digitise(image),
    }
    with open(args.out_json, "w") as handle:
        json.dump(fixture, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
