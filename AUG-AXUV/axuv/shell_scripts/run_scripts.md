## This was used to run the 1D (1 LOS) synthetic diagnostics

Forced locale to `C` so that the dots survive in the numbers.

```bash
for time in $(LC_ALL=C seq -f "%.4f" 2.3000 0.0005 2.3100); do
    echo "=== Observing at t=${time} s ==="
    python publications/sightline_DREAMoutput_Ne_SPI.py "$time" --pickle
done
```

## These options were run for the sensitivity calculation

- All with the default resolution of NR=60 and NZ=110. 
- Note the `nice` and `taskset` commands are machine-specific restrictions.
- The JOREK file given with `--jorek-file` (data key `jorek/step02410_out.h5`) is used to mask the poloidal cross-section to the plasma cross-section. The commands below take its local path from `fetch_data`:
  ```bash
  JOREK=$(python -m axuv.fetch_data --paths jorek/step02410_out.h5)
  ```
- Stage 1 writes its matrix to `$AXUV_OUTPUT_DIR`. To use it as a Stage 2 input, copy it to the local path of its `raytransfer/` key, upload it with `python -m axuv.publish_data`, and regenerate the index with `python -m axuv.data_index`.

### S5 reflections
```bash
python axuv/raytransfer_sensitivity.py --sectors S5 --reflections --pixel-samples 100000 --ray-max-depth 5 --jorek-file $JOREK --observe-processes 10
```

### S16 reflections
```bash
python axuv/raytransfer_sensitivity.py --sectors S16 --reflections --pixel-samples 100000 --ray-max-depth 5 --jorek-file $JOREK --observe-processes 10
```

### S5 no reflections
```bash
python axuv/raytransfer_sensitivity.py --sectors S5 --jorek-file $JOREK --observe-processes 10
```

### S16 no reflections
```bash
python axuv/raytransfer_sensitivity.py --sectors S16 --jorek-file $JOREK --observe-processes 10
```

### S5 etendue
```bash
python axuv/raytransfer_sensitivity.py --sectors S5 --observe-processes 10 --etendue-mode
```

### S16 etendue
```bash
python axuv/raytransfer_sensitivity.py --sectors S16 --observe-processes 10 --etendue-mode
```

## To verify the `RayTransferPipeline` against the `PowerPipeline` for sector 16
```bash
python publications/verify_uniform_emitter.py --sectors S16 --processes 10
```

## High spatial resolution --- 1 by 1 cm

### No reflections
```bash
nice -n 5 taskset -c 0-9 python axuv/raytransfer_sensitivity.py --sectors S5 --jorek-file $JOREK --observe-processes 10 --resolution-r 120 --resolution-z 220 -o output/raytransfer_S5_highres_norefl.h5

nice -n 5 taskset -c 10-19 python axuv/raytransfer_sensitivity.py --sectors S16 --jorek-file $JOREK --observe-processes 10 --resolution-r 120 --resolution-z 220 -o output/raytransfer_S16_highres_norefl.h5
```

### Reflections
```bash
nice -n 5 taskset -c 20-29 python axuv/raytransfer_sensitivity.py --sectors S5 --jorek-file $JOREK --observe-processes 10 --resolution-r 120 --resolution-z 220 --reflections -o output/raytransfer_S5_highres_refl.h5

nice -n 5 taskset -c 30-39 python axuv/raytransfer_sensitivity.py --sectors S16 --jorek-file $JOREK --observe-processes 10 --resolution-r 120 --resolution-z 220 --reflections -o output/raytransfer_S16_highres_refl.h5
```

## Emissions (stage 2) on a local machine

`run_emissions_local.sh` is the local counterpart of `parallel_submit_raytransfer.sh`. It runs `calculate_emissions_for_raytransfer.py` on every JOREK file of the four datasets (data keys `jorek/<shot>/<plane>/`, listed in `axuv/data_index.json`), P1 with the S16 matrix and P45 with the S5 matrix. The argument selects the lowres matrix variant, `raytransfer_<sector>_norefl.h5` or `raytransfer_<sector>_refl.h5`.
```bash
axuv/shell_scripts/run_emissions_local.sh norefl 8
axuv/shell_scripts/run_emissions_local.sh refl 8
```
- All inputs and the matrix are fetched with `python -m axuv.fetch_data` before the workers start, so no worker downloads anything.
- The second argument is the number of parallel jobs (default 8). Each process peaks at about 1.7 GB of memory, so size it by free memory.
- Results go to `$AXUV_OUTPUT_DIR/<shot>/<plane>/emissions/emissions_<variant>_lowres_masked_<time>.h5` (default `AXUV_OUTPUT_DIR`: `output/` in the `AUG-AXUV` folder), logs to `$AXUV_OUTPUT_DIR/<shot>/<plane>/stdout/output_<variant>_<file>.txt`.
- The neon lines come from the Cherab OpenADAS repository in `~/.cherab`. If it lacks the Ne data, the first worker installs it from Open-ADAS while the others wait; without internet access every run stops with `Atomic data missing in ...`. On such a machine, run `python -m axuv.atomic` beforehand, as described in the main readme.
- With 8 jobs, one variant takes about 30 min for all 402 files on a 16-core laptop.

Afterwards, `plot_and_save_synthetic_measurements.sh` (below) processes every variant found in the `emissions/` directories.

## Threshold-related plotting (W_th vertical lines)

The fractional `W_th` levels at which vertical lines are drawn are defined in a
single place — `WTH_THRESHOLDS` in `axuv/io.py`. `publications/plot_time_traces.py`
is the producer: it computes the threshold crossing times for each shot and
writes them to `output/threshold_times.json` (the `"sim"` times are used by the
synthetic figures, the `"exp"` times by the experimental ones). The two wrapper
scripts below run that step first, then the relevant plotting script. Both
resolve the repo root from their own location, set `MPLBACKEND=Agg`, and put the
repo root on `PYTHONPATH`, so they run on a headless server from any checkout.

To change the threshold levels, edit `WTH_THRESHOLDS` once and delete
`output/threshold_times.json` before re-running (cached entries are not
recomputed).

### Synthetic figures — wherever the synthetic data lives
Runs `plot_time_traces.py`, then `emission_to_measurement.py` on the four
dataset directories.
```bash
axuv/shell_scripts/plot_and_save_synthetic_measurements.sh
```

### Experimental figures — on the AUG shotfile server
Runs `plot_time_traces.py`, then `plotting_from_shotfiles.py`.
```bash
axuv/shell_scripts/plot_and_save_experimental_measurements.sh
```

### Running a single synthetic dataset by hand
`emission_to_measurement.py` takes the emissions directory as a positional
argument. Vertical lines are drawn by default (levels from `WTH_THRESHOLDS`);
override or disable them per run:
```bash
# Default thresholds
python axuv/emission_to_measurement.py output/40673/P1/emissions

# Custom threshold levels for this run only
python axuv/emission_to_measurement.py output/40673/P1/emissions --thresholds 0.8 0.2

# No vertical lines (only the no-line figures are saved)
python axuv/emission_to_measurement.py output/40673/P1/emissions --no-thresholds
```

### Log and linear colour scales
The diode time-evolution plots are drawn on a log colour scale by default. `--scale linear` or `--scale both` adds the linear version, saved next to the log figure with a `_lin` filename suffix. The wrapper script uses `--scale both`.
The linear colour limits default to 0 and the maximum of each figure's data; `--lin-vmin` and `--lin-vmax` override them, as `--vmin` and `--vmax` do for the log scale.
```bash
# Log and linear figures
python axuv/emission_to_measurement.py output/40673/P1/emissions --scale both

# Linear only, with a fixed upper colour limit
python axuv/emission_to_measurement.py output/40673/P1/emissions --scale linear --lin-vmax 5e7
```
For one colour scale per 4-panel figure (synthetic and measured), use `publications/plot_article_panels.py`. It computes the limits once and passes them to Stage 3 and `plotting_from_shotfiles.py`.
It leaves `color_limits.json` in `$AXUV_OUTPUT_DIR`. The experimental wrapper script uses that file if it exists, the synthetic one does not, so use a separate output folder for the article panels, or delete the file before running the wrappers.
For the experimental figures, `PLOT_SCALES` in `axuv_measurement/plotting_from_shotfiles.py` selects the scales, and the `limits` argument of `save_two_camera_plots` overrides the colour limits per scale, e.g. `limits={"linear": (0, 5e7)}`.
