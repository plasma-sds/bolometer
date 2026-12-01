"""Panels of the 4-panel article figures, with one common colour scale per figure.

A figure shows one shot and sector: two synthetic panels (horizontal and vertical
camera) and the two measured ones. vmax is the largest value of the four panels,
vmin is 1e-4 * vmax on the log scale and 0 on the linear one. The synthetic values
come from the chosen responsivity curve (no noise, refl_lowres_masked), the measured
ones are dark-offset subtracted (get_AXUV_signals).

The limits are computed once, written to $AXUV_OUTPUT_DIR/color_limits.json and passed
to axuv/emission_to_measurement.py (--vmin/--vmax, --lin-vmin/--lin-vmax) and to
axuv_measurement/plotting_from_shotfiles.py, which reads the file. Stage 3 draws every
reflection variant of a dataset with the same limits, so the reflections pair (40673,
S16 vertical, refl and norefl) uses the limits of the 40673 S16 figure.

Inputs: Stage 2 emissions, the etendue data files, the shotfiles (SF_BASEPATH for local
copies) and $AXUV_OUTPUT_DIR/threshold_times.json. Run with:

    AXUV_OUTPUT_DIR=<new folder> python publications/plot_article_panels.py \
        --emissions-root <folder with <shot>/<P1|P45>/emissions> --curve worst

--limits-only writes color_limits.json and draws nothing. If drawing fails, color_limits.json
is removed again, so that a later run of plotting_from_shotfiles.py does not pick it up.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from axuv.emission_to_measurement import calculate_time_evolution
from axuv.io import COLOR_LIMITS_FILE, OUTPUT_DIR, load_etendue
from axuv.plotting import shared_color_limits
from axuv.responsivity import CURVES, worst_sensitivity
from axuv_measurement.config import D16, DHC, DHT, DVC, SHOT_CONFIG
from axuv_measurement.io import get_AXUV_signals

REPO = Path(__file__).resolve().parent.parent
VARIANT = "refl_lowres_masked"
# sector -> (folder of the Stage 2 data, cameras)
SECTORS = {"S16": ("P1", (D16, DHT)), "S5": ("P45", (DVC, DHC))}


def synthetic_panels(shot, sector, emissions_root, curve):
    """Brightness of the two synthetic panels, (96 diodes x times), and the Stage 2 folder."""
    folder = emissions_root / str(shot) / SECTORS[sector][0] / "emissions"
    prefix = f"emissions_{VARIANT}_"
    files = sorted(folder.glob(f"{prefix}*.h5"), key=lambda f: float(f.stem.removeprefix(prefix)))
    if not files:
        raise SystemExit(f"No {prefix}*.h5 files in '{folder}'.")
    etendue, _, _ = load_etendue(sector)
    data, _ = calculate_time_evolution(0, 96, [str(f) for f in files], etendue, curve=curve)
    return data, folder


def measured_panels(shot, sector):
    start, duration = SHOT_CONFIG[shot]["starttime"], SHOT_CONFIG[shot]["duration"]
    return [
        get_AXUV_signals(shot=shot, camera=camera, tbeg=start, tend=start + duration, gaussian_sigma=10)[0]
        for camera in SECTORS[sector][1]
    ]


def compute_limits(emissions_root, curve):
    """Limits of every figure, and the Stage 2 folder each comes from."""
    figures, folders = {}, {}
    for shot in SHOT_CONFIG:
        for sector in SECTORS:
            synthetic, folder = synthetic_panels(shot, sector, emissions_root, curve)
            measured = measured_panels(shot, sector)
            name = f"{shot}_{sector}"
            figures[name] = {
                "synthetic_peak": {"horizontal": float(synthetic[:48].max()), "vertical": float(synthetic[48:].max())},
                "measured_peak": {camera.split("_")[0]: float(data.max())
                                  for camera, data in zip(SECTORS[sector][1], measured)},
                **shared_color_limits([synthetic, *measured]),
            }
            folders[name] = folder
            print(f"{name}: log {figures[name]['log'][0]:.4e} to {figures[name]['log'][1]:.4e} W/m²")
    return figures, folders


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--emissions-root", type=Path, default=OUTPUT_DIR,
                        help="Root of the Stage 2 emissions, <root>/<shot>/<P1|P45>/emissions (default: $AXUV_OUTPUT_DIR).")
    parser.add_argument("--curve", choices=CURVES, default="worst", help="Responsivity curve of the synthetic panels.")
    parser.add_argument("--limits-only", action="store_true", help="Write the limits, draw nothing.")
    args = parser.parse_args()

    # Checked before the limits are written, as drawing would fail only afterwards
    thresholds_path = OUTPUT_DIR / "threshold_times.json"
    if not args.limits_only and not thresholds_path.exists():
        raise SystemExit(f"Error: {thresholds_path} not found. Run publications/plot_time_traces.py first.")
    if args.curve == "worst":
        try:
            worst_sensitivity(100.0)
        except FileNotFoundError as e:
            raise SystemExit(f"Error: {e}")

    figures, folders = compute_limits(args.emissions_root.expanduser().resolve(), args.curve)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    limits_path = OUTPUT_DIR / COLOR_LIMITS_FILE
    limits_path.write_text(json.dumps({"curve": args.curve, "variant": VARIANT, "figures": figures}, indent=2))
    print(f"Wrote {limits_path}")
    if args.limits_only:
        return

    try:
        draw_panels(args.curve, figures, folders)
    except BaseException:
        limits_path.unlink(missing_ok=True)
        print(f"Drawing failed, removed {limits_path}")
        raise


def draw_panels(curve, figures, folders):
    env = dict(os.environ, AXUV_OUTPUT_DIR=str(OUTPUT_DIR), MPLBACKEND="Agg")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")]))
    for name, folder in folders.items():
        (vmin, vmax), (lin_vmin, lin_vmax) = figures[name]["log"], figures[name]["linear"]
        subprocess.run(
            [sys.executable, str(REPO / "axuv/emission_to_measurement.py"), str(folder),
             "--combinations", f"{curve}_no_noise", "--scale", "both",
             "--vmin", repr(vmin), "--vmax", repr(vmax), "--lin-vmin", repr(lin_vmin), "--lin-vmax", repr(lin_vmax)],
            check=True, env=env,
        )
    subprocess.run([sys.executable, str(REPO / "axuv_measurement/plotting_from_shotfiles.py")], check=True, env=env)


if __name__ == "__main__":
    main()
