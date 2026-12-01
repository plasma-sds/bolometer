# AUG-AXUV

Analysis and synthetic diagnostic toolkit for the AXUV bolometer system at
ASDEX Upgrade (AUG).

## Important requirements
- Linux (Cherab requirement)
- Python 3.14

---

## Repository layout

The repository is split into two independent Python packages with different
dependency stacks, reflecting the two main use cases:

| Package | Purpose | Key dependencies |
|---|---|---|
| `axuv` | Synthetic forward model (3-D ray tracing) | Raysect, Cherab |
| `axuv_measurement` | Experimental signal analysis | `aug_sfutils` (IPP-only) |


```
AUG-AXUV/                          ← repo root
│
├── axuv/                          ← synthetic diagnostics package
│   ├── __init__.py
│   ├── geometry.py                ← coordinate transforms, axis constants
│   ├── cameras.py                 ← Raysect scene builder, SECTOR_CAMERAS dict
│   ├── plasma.py                  ← Cherab spectral emission helpers
│   ├── responsivity.py            ← AXUV diode responsivity curves
│   ├── interpolation.py           ← JOREK → poloidal-grid interpolation
│   ├── datafiles.py               ← data keys, local paths via plasmasds_utility
│   ├── io.py                      ← ray-transfer HDF5 loading, output paths,
│   │                                 WTH_THRESHOLDS (W_th line levels)
│   ├── plotting.py                ← visualisation helpers
│   ├── cad_files.py               ← AUG vessel CAD mesh keys/helpers
│   ├── raytransfer_sensitivity.py ← Stage 1 CLI script (geometry matrix)
│   ├── calculate_emissions_for_raytransfer.py  ← Stage 2 (plasma emissions)
│   ├── emission_to_measurement.py ← Stage 3 (synthetic signals)
│   └── shell_scripts/             ← SLURM submission + plotting wrappers
│                                     (see shell_scripts/run_scripts.md)
│
├── axuv_measurement/              ← experimental signal analysis package
│   ├── __init__.py                ← re-exports full public API
│   ├── config.py                  ← signal names, diagnostic aliases,
│   │                                 channel ranges, ellipse mask, databases
│   ├── io.py                      ← HDF5 export/import pipeline
│   │                                 (axuv_to_hdf, calibrate_and_smooth, …)
│   ├── geometry.py                ← LOS class, q-surface utilities,
│   │                                 intersection-data generator
│   ├── processing.py              ← downsampling, repair, ridge filter,
│   │                                 interpolation helpers
│   ├── plotting.py                ← all plot_* / radiation_* / save_* functions
│   ├── plotting_from_shotfiles.py ← saves experimental camera figures
│   │                                 (with W_th vertical lines)
│   └── animation.py               ← poloidal scatter and line-plot animations
│
├── checks/adf15/                  ← checks of the W and B ADF15 files
│                                    (see its README.md)
│
├── tests/                         ← unit tests (cover axuv/ only; no AUG
│   ├── test_cameras.py              server required)
│   ├── test_geometry.py
│   ├── test_interpolation.py
│   ├── test_plotting.py
│   └── test_curve_selection.py      responsivity curve, colour limits
│
├── publications/                  ← figure-generating scripts for the paper
│   ├── plot_time_traces.py        ← W_th time traces; writes
│   │                                 output/threshold_times.json
│   ├── plot_sensitivity_matrices.py, plot_etendue.py, plot_sightlines.py,
│   │   plot_degraded_sensitivity.py, compare_highres_lowres.py,
│   │   plot_1D_dream_spectra.py, verify_uniform_emitter.py
│   ├── sightline_DREAMoutput_Ne_SPI.py  ← 1D LOS model on DREAM SPI output
│   ├── plot_article_panels.py     ← 4-panel article figures, common colour scale
│   ├── run_dream_spi_sightlines.py  ← 1D LOS runs on the DREAM SPI cases
│   │                                 with and without the W + B background
│   ├── plot_dream_spi_comparison.py ← summary table and plots of those runs
│   └── dream_spi/                ← checks on the DREAM SPI files themselves
│
├── measurement_utils/             ← scripts and calibration files for
│   │                                 working with experimental data
│   ├── amplification_lookup.py
│   ├── blc_xvu_calibration.py
│   ├── xvu_amplification.py
│   ├── signals.txt
│   └── data/
│
├── output/                        ← generated figures, CSVs, threshold_times.json
│
└── pyproject.toml                 ← editable-install / packaging config
```

---

## Setup

### Prerequisites

- Linux (Cherab requirement).
- Python 3.14 or newer. Cherab 1.6 requires Raysect 0.9.1 and NumPy 2; both ship wheels up to Python 3.14.
- NumPy is held below 2.5: `aug_sfutils` 0.9.3 uses `np.chararray`, which NumPy 2.5 removed, and cannot read shotfiles without it.
- `aug_sfutils` is no longer listed on PyPI. The `measurement` extra installs the 0.9.3 wheel from its direct file URL.
- [uv](https://docs.astral.sh/uv/) (recommended) or pip.

### Install with uv (recommended)

`uv.lock` pins the tested dependency set. From the `AUG-AXUV` folder:

```bash
cd AUG-AXUV
uv sync                          # creates .venv with Python 3.14, installs locked deps + pytest
source .venv/bin/activate
```

`uv sync` downloads Python 3.14 if it is not available on the system. Add `--extra measurement` to include `aug_sfutils`.

### Install with pip

pip ignores `uv.lock` and resolves within the bounds in `pyproject.toml`. Create the environment with a Python 3.14 interpreter:

```bash
cd AUG-AXUV
python3.14 -m venv .venv
source .venv/bin/activate
pip install -e .                 # add ".[measurement]" for aug_sfutils
pip install pytest               # the dev group in pyproject.toml is not installed by pip install -e
```

Both methods install `axuv` and `axuv_measurement` in editable mode, which is the only supported install method: the packages read their data files relative to the source tree, and the data is not included in a built wheel.

### Atomic data (Cherab / OpenADAS)

Stage 2 and `publications/sightline_DREAMoutput_Ne_SPI.py` evaluate emission with `cherab.openadas.OpenADAS`, which reads a local atomic-data repository (`~/.cherab/openadas/repository`). Install it once per user and machine after installing the package:

```bash
python -m axuv.atomic
```

This runs Cherab's `populate()` for the default Open-ADAS data and adds the Ne PEC files (`pec96#ne_pju#ne0` to `ne9`) listed in `ADF15_FILES` in `axuv/atomic.py`, which `populate()` leaves out. Downloads are cached in `_download_cache/` inside the repository, so a second run does not download again. On a machine without internet access, copy `~/.cherab/openadas/repository` from another machine, or point `--adas-path` at a local copy of the Open-ADAS file tree.

The spectral lines are taken from the installed repository. `axuv.atomic.line_models(plasma)` adds an excitation and a recombination line model for every transition with PEC data, for each species in the plasma composition. When an ion with bound electrons has no PEC data or no wavelengths, `line_models` runs the install for it (downloading if needed) and raises an error naming every ion still missing data afterwards, so a run never continues without the line radiation of a species. To add lines of another element, add its ADF15 files to `ADF15_FILES`.

Tungsten and boron have several PEC data sets in Open-ADAS, which Cherab's ADF15 parser does not read in full. `axuv/adf15.py` reads them, and `VARIANT_FILES` in `axuv/atomic.py` lists them. Each set is installed next to the others, with the set name in the transition keys (`"ic:487 -> ic:1"`), and a run picks one set per element:

| Element | Variants | Files |
|---|---|---|
| W | `ca`, `cl`, `ic`, `ls` | `pec40#w_<variant>#w0` to `w73`: `ic` intermediate coupling, `ls` LS coupling, `ca` and `cl` two line selections from the same configuration-average ADF04 data |
| B | `llu`, `llr` | `pec93#b`: B3+ uses `llu#b3` (not resolved by metastable) or `llr#b3` (resolved; only the blocks driven from the ground state are kept). B0+ to B2+ use `llu` and B4+ uses `llr` in both sets, their only pec93 files |

Pass the choice as `line_models(plasma, variants={"W": "ic", "B": "llr"})`, or as `--pec-variant W=ic --pec-variant B=llr` to `calculate_emissions_for_raytransfer.py` and `publications/sightline_DREAMoutput_Ne_SPI.py`. A plasma containing W needs a choice; B defaults to `llu`, which needs no assumption about the B3+ metastable population. `python -m axuv.atomic` installs all sets; `line_models` installs only the chosen set of an ion that lacks it.

The choice changes the radiated power, and no set is a complete model of it:

- Each W pec40 file holds at most 50 lines. `ic` and `ls` have 50 for every ion. `cl` has 50 except W0+. `ca` has fewer for 31 ions, down to a single line for W0+, W19+ to W23+ and W25+. The summed line power of the four sets differs by up to about 100× for the same ion (W20+ at 380 eV: `cl` 1.7e-15, `ic` 1.1e-17), and differs from the total line radiation in ADF11 PLT. `checks/adf15/` has the scripts that compare the files with ADF11 PLT and with Cherab's own parser.
- No W pec40 file has recombination PECs, so W recombination lines are left out (`line_models` warns).
- B3+ `llr` keeps only the emission driven from the ground state; the emission driven from the 1s2s ³S metastable is dropped. Its summed line power is 5 %, 23 %, 72 % and 97 % of `llu` at 10, 50, 200 and 1000 eV (any density from 1e18 to 1e20 m⁻³). `llu#b3` has no recombination PECs and lacks the 61.1 Å line. The `llu#b3` density grid ends at 1e20 m⁻³, so higher densities are clamped to it when extrapolation is allowed.

The install works around two Cherab 1.6 bugs: Cherab downloads over `http://`, which Open-ADAS answers with 404, and it writes some thermal charge-exchange data to the default repository even when another one is given.

### Data files

The input data is not tracked in git. It is served by the plasma-sds data server and fetched with [plasmasds_utility](https://github.com/plasma-sds/plasmasds_utility) under the client prefix `bolometer`, with the AUG-AXUV files below `aug-axuv/`.
The code names each file by its *data key*, the path below `aug-axuv/`, and gets its local path from `axuv.datafiles.data_path(key)`, which downloads the file first if it is not on disk.

| Data key | Contents | Tree | Used by |
|---|---|---|---|
| `geometry/AXUV_LOS_geom.txt` | diode and aperture geometry | private | `axuv.io`, camera setup (all stages) |
| `geometry/gc_d_lines.obj` | poloidal cross-section outline | private | `axuv.io.load_gc_d_lines`, plotting |
| `geometry/etendue_S5.h5`, `geometry/etendue_S16.h5` | ray-traced etendue (Stage 1 product) | private | Stage 3, `plot_etendue.py` |
| `responsivity/*.csv` | nominal, degraded and worst-case responsivity, error bars | public | `axuv.responsivity` (Stage 3) |
| `cad/{vessel,divertor,icrh,a_b_coils}/...` | AUG vessel CAD meshes (`.rsm`) | private | Stage 1 with `--reflections` |
| `raytransfer/raytransfer_{S5,S16}_{refl,norefl}.h5` | geometry matrices produced by Stage 1 | private | Stage 2, publication scripts |
| `jorek/step02410_out.h5`, `jorek/<shot>/<phase>/stepNNNNN_out.h5` | JOREK output files | private | Stage 1 (`--jorek-file` masking), Stage 2 |
| `traces/<shot>/{frad,ip,wth}-{exp,jorek}-<shot>.txt` | time traces | private | `plot_time_traces.py` |
| `dream/dream_output.h5` | DREAM run | public | sightline model, `plot_1D_dream_spectra.py` |

`DATA_TREES` in `axuv/datafiles.py` maps the first folder of a key to its tree.
Private data needs an SSH key accepted by the data server (`plasmasds_utility.set_ssh_key`); public data is downloaded over HTTPS.
Local copies are kept in `<data dir>/bolometer/{private,public}/aug-axuv/<key>`, by default under `~/.local/share/plasmasds/`.
Data copied by hand into the old layout (`axuv/data/` and `aug/`) is placed at the local paths of its keys with `python -m axuv.migrate_data` (hard links, no extra disk space; `--dry-run` shows the mapping, `--copy` copies instead).

The keys on the server are listed in `axuv/data_index.json`, since the utility cannot list server folders. `python -m axuv.fetch_data <key prefixes>` downloads every listed key under the prefixes (`--paths` prints their local paths, one per line, for shell scripts).

Local copies are uploaded to the server with `python -m axuv.publish_data <key prefixes>`, e.g. `python -m axuv.publish_data geometry jorek/40673` (`--dry-run` lists the files and whether each is on the server already). Keys already on the server are skipped; `--replace VERSION` replaces them and keeps the old files as `archive/VERSION/<key>`. Uploads need SSH access, also for public data. After uploading, regenerate the index with `python -m axuv.data_index` and commit it.

The Stage 1 `--jorek-file` and the Stage 2 input file are paths; print the local path of a key with:

```bash
python -c "from axuv.datafiles import data_path; print(data_path('jorek/step02410_out.h5'))"
```

### Environment variables

These optional variables are read:

| Variable | Default | Meaning |
|---|---|---|
| `PLASMASDS_DATA_DIR` | `~/.local/share/plasmasds` | where plasmasds_utility keeps the local copies of the data |
| `PLASMASDS_SERVER_ACCESS` | `all` (`public` when `CI` is set) | `all`, `public` (no private server), or `local` (no network: local copies only) |
| `PLASMASDS_QUIET` | unset | when set, the utility's once-per-process notices go to its log only |
| `AXUV_OUTPUT_DIR` | `output/` in the `AUG-AXUV` folder | root of everything the workflow writes: Stage 1 files, Stage 2 emissions, Stage 3 results, figures |
| `currentdir` | unset | dataset of a Stage 2 run, e.g. `40673/P1`; used when `--dataset` is not given |

Stage 2 writes to `$AXUV_OUTPUT_DIR/<dataset>/emissions/`, with the dataset given by `--dataset` (or `currentdir`), or to the directory given by `--output-dir`.
The shell scripts in `axuv/shell_scripts/` put their logs in `$AXUV_OUTPUT_DIR/<dataset>/stdout/`.

The Stage 2 scripts in `axuv/shell_scripts/` fetch their inputs with `python -m axuv.fetch_data` before starting the workers. The parallel submission scripts also need GNU `parallel`.

### `aug_sfutils` and shotfile access

`axuv_measurement` needs `aug_sfutils`, installed from PyPI by the `measurement` extra. The package installs anywhere, but reading AUG shotfiles requires access to the AUG shotfile system, available on the IPP TOKI cluster to members of the AUG group. Without it, only the synthetic `axuv` package is functional.

On TOKI, `module load aug_sfutils` provides the IPP-maintained build instead. A virtual environment only sees module-provided packages if it was created with `--system-site-packages`; otherwise use the `measurement` extra.

---

## `axuv` — synthetic diagnostics

A three-stage forward model that converts a plasma emission profile into a
predicted per-diode signal.

### Stage 1 — Geometry matrix

Computes how much emission from each plasma voxel reaches each diode via
Raysect ray tracing.  Outputs `$AXUV_OUTPUT_DIR/raytransfer_<sectors>_[no]refl.h5`
unless `--output` is given. Move the file into the data directory to use it as a
Stage 2 input.

```bash
# Sector 5, no reflections (fastest, good for iteration)
python axuv/raytransfer_sensitivity.py --sectors S5

# Sector 16, with reflections (requires AUG CAD files)
python axuv/raytransfer_sensitivity.py --sectors S16 --reflections

# Both sectors, custom resolution, explicit output path
python axuv/raytransfer_sensitivity.py --sectors S5 S16 \
    --resolution-r 30 --resolution-z 55 --pixel-samples 10000 \
    --output /data/results/raytransfer_both.h5

# Mask voxel grid to actual plasma extent from a JOREK file
python axuv/raytransfer_sensitivity.py --sectors S5 \
    --jorek-file <local path of jorek/step02410_out.h5>
```

### Stage 2 — Plasma emissions

Interpolates JOREK data onto the voxel grid, evaluates Cherab spectral
emission models, and folds with the geometry matrix.

```bash
# The ray-transfer matrix defaults to the data key raytransfer/raytransfer_S16_norefl.h5
python axuv/calculate_emissions_for_raytransfer.py \
    <local path of jorek/40673/P1/step01010_out.h5> --dataset 40673/P1
# writes $AXUV_OUTPUT_DIR/40673/P1/emissions/emissions_norefl_lowres_masked_<time>.h5
```

### 1D sightline on DREAM SPI cases

`publications/sightline_DREAMoutput_Ne_SPI.py` observes the spectrum along one chord through a cylinder model of a DREAM SPI plasma, either for the bundled DREAM output (`time` argument, section 3 of the paper) or for a case directory (`--case DIR --t-rel S`). `axuv/dream.py` joins a case's files (`init_0.h5`, `init_1.h5`, ..., `main.h5`, with main starting at `settings/init/filetimeindex` of the last init file, the TQ onset), drops the steps repeated at each join, and maps the species from the files' `ionmeta` names and Z: `D_th`, `D_fi` and `D_inj` are summed as deuterium. A species with more charge states than its element (the `B` species stored with Z = 6) has the states above the element's atomic number folded into the bare nucleus, and this is flagged in the outputs.

`publications/run_dream_spi_sightlines.py` runs the cases in `~/Data/AUG-AXUV/DREAM_SPI/` (40737 and 40949, without impurities and with W + B for W couplings `cl` and `ca`) on a 0.5 ms grid in time from the TQ onset, from two steps before the first fragment ablation to eight steps after the onset. It writes one HDF5 file per step under `$AXUV_OUTPUT_DIR/1D_DREAM_SPI/<run>/`, skips finished steps on restart, and stops after the steps in progress when the file `STOP` exists in that directory. The W and B line emission is also saved separately (`parts/W`, `parts/B`, `parts/rest`). `publications/plot_dream_spi_comparison.py` writes a summary table and the η_eff and power plots to `1D_DREAM_SPI/plots/`.

`publications/dream_spi/dream_radiated_energy.py` integrates DREAM's own `Tcold_radiation` over volume and time for each case, for comparison with the Cherab runs. `publications/dream_spi/dream_settings.py` prints the ion, radiation and code settings stored in a DREAM file. DREAM selects atomic data by Z and mass number, not by species name, so the `B` species with Z = 6 in these cases was simulated with carbon data: the DREAM commit used (83dedff) has no boron data, which was added in f73addc9 (DREAM PR #488).

### Stage 3 — Synthetic signals

Folds spectral power through the AXUV diode responsivity curve to produce a
scalar signal per diode per timestep. Takes the emissions directory produced by
Stage 2 as a positional argument.

```bash
python axuv/emission_to_measurement.py output/40673/P1/emissions
# writes $AXUV_OUTPUT_DIR/40673/P1/<variant>/<combination>/
```

The combinations are `nominal`, `degraded` and `worst` responsivity, each as `<curve>_no_noise` and `<curve>_noise`. `--combinations worst_no_noise,worst_noise` selects some of them. `worst` is the estimated lower limit of the responsivity and needs the optional data file `responsivity/worst_estimation.csv`; without it a default run skips the `worst` combinations, and asking for one is an error. In Python, `get_weighted_power(data, curve="nominal" | "degraded" | "worst")` selects the curve (default: nominal).

`publications/plot_article_panels.py` draws the panels of the 4-panel article figures (two synthetic, two measured) with one colour scale per figure: `vmax` is the largest value of the four panels, `vmin` is `1e-4 * vmax` (log) or 0 (linear). It writes the limits to `$AXUV_OUTPUT_DIR/color_limits.json`, which `plotting_from_shotfiles.py` uses, and reports, if the file exists. Use a new `AXUV_OUTPUT_DIR` (with a copy of `threshold_times.json`) and point `--emissions-root` at the Stage 2 data:

```bash
AXUV_OUTPUT_DIR=<new folder> python publications/plot_article_panels.py --emissions-root output --curve worst
```

`W_th` vertical lines are overlaid by default at the levels in `WTH_THRESHOLDS`
(`axuv/io.py`); the crossing times are read from `$AXUV_OUTPUT_DIR/threshold_times.json`,
which `publications/plot_time_traces.py` must have produced first. Override the
levels with `--thresholds T1 T2`, or disable the overlay with `--no-thresholds`
(the no-line figures are always saved either way).

To regenerate **all** synthetic figures in one go (runs `plot_time_traces.py`
first, then Stage 3 on every dataset), use the wrapper script:

```bash
axuv/shell_scripts/plot_and_save_synthetic_measurements.sh
```

See `axuv/shell_scripts/run_scripts.md` for the threshold-plotting workflow and
the matching experimental wrapper.

### Quick import examples

```python
import axuv

# Coordinate transform (no I/O at import time)
xyz = axuv.toroidal_to_cartesian(R=1.8, phi=22.5, z=0.0)

# Camera config dict — also safe at package level
from axuv.cameras import SECTOR_CAMERAS, create_observable_world
from axuv.io import AXUV_DF
world, cameras = create_observable_world(["S16"], AXUV_DF)

# Responsivity (CSV loaded lazily on first call)
from axuv.responsivity import get_weighted_power
```

---

## `axuv_measurement` — experimental signal analysis

Tools for extracting, calibrating, and analysing experimental AXUV signals
from AUG shotfiles.  Requires `aug_sfutils` and access to the AUG shot-file
server.

### Workflow overview

1. **Export** raw shotfile data to HDF5:
   `axuv_measurement.io.axuv_to_hdf(shot)`
2. **Calibrate and smooth** to a working HDF5 file:
   `axuv_measurement.io.calibrate_and_smooth(shot)`  ← pending logic rewrite
3. **Analyse** using plotting, processing, and geometry helpers.

### Sub-module overview

| Module | Key contents |
|---|---|
| `config` | `SIGNAL_NAMES`, diagnostic aliases (`D16`, `DHT`, …), channel ranges, ellipse mask, pre-loaded CSV databases |
| `io` | `axuv_to_hdf`, `calibrate_and_smooth`, `process_signals`, `read_data_base`, `calculate_indices` |
| `geometry` | `LOS` class, `plot_qsurfaces`, `get_intersecting_LOSs`, `generate_isect_data3d`, `_load_isect_matrix`, `_filter_by_polygon` |
| `processing` | `downsample`, `repair_2d_data`, `ridge_filter`, `upsample_interpolate`, `find_roots` |
| `plotting` | `plot_diag_non_mapped`, `plot_diff`, `plot_current`, `radiation_poloidal`, `radiation_inside_q2surface`, `plot_overview_1`, `save_sqrt`, `sum_LOSs`, `save_LOS_sums`, … |
| `animation` | `animate_poloidal`, `interp_anim`, `animate_with_q2` and their per-frame `update_*` callbacks |

### Quick import examples

```python
# Import what you need directly from the relevant sub-module
from axuv_measurement.config import D16, DHT, VERT_S16_RANGE
from axuv_measurement.io import read_data_base, calculate_indices
from axuv_measurement.plotting import plot_current, radiation_poloidal
from axuv_measurement.processing import ridge_filter, downsample
from axuv_measurement.geometry import LOS, plot_qsurfaces
from axuv_measurement.animation import animate_poloidal

# Or import everything via the package-level re-export
import axuv_measurement as am
am.plot_current(41000, start=2.3, end=2.45)
```

### Notes

- `axuv_to_hdf` and `calibrate_and_smooth` in `io.py` are due for a logic rewrite.
- The `measurement_utils/` directory contains standalone scripts and
  calibration files that import from `axuv_measurement`.
- `plotting_from_shotfiles.py` saves the experimental AXUV camera figures with
  `W_th` vertical lines (levels from `WTH_THRESHOLDS`, times read from
  `output/threshold_times.json`). Toggle the overlay with the
  `PLOT_THRESHOLD_LINES` flag at the top of that file. To regenerate everything
  on the AUG server, use `axuv/shell_scripts/plot_and_save_experimental_measurements.sh`.
- The `radiation_inside_q2surface` function replaces the former pair
  `radiation_inside_q2surface` / `radiation_inside_q2surface_2`; pass
  `use_sqrt=True` for the square-root-weighted variant.

---

## Tests

Tests live in `tests/` and cover the `axuv` synthetic package only; they
require Raysect and Cherab but **not** `aug_sfutils`, and no data files: the
`axuv.datafiles` tests run plasmasds_utility on a temporary local tree.

```bash
pytest tests/
```

Tests against the data server are opt-in. They use the SSH key saved with `plasmasds_utility.set_ssh_key`:

```bash
pytest tests/ -m server         # download into a temporary data folder (read only)
pytest tests/ -m server_write   # upload, refuse and archive small test files in the public tree
```

The server never deletes files, so the `server_write` files stay in `public_html/bolometer/aug-axuv/test_dataset/server_checks/` and `public_html/bolometer/aug-axuv/archive/` until removed by hand.

---

## Notes and caveats

- Reading shotfiles with `aug_sfutils` requires AUG shotfile access (IPP TOKI,
  AUG group), so `axuv_measurement` is effectively IPP-only.
- The synthetic `axuv` package requires the AXUV diode geometry data and
  JOREK plasma input; reflection calculations additionally require access to
  the AUG vessel CAD files.
