"""
axuv.responsivity
-----------------
Spectral responsivity of AXUV diodes and weighted-power integration.

Three responsivity curves are provided, selected by name in get_weighted_power:
  - Nominal  (sensitivity_function): for undamaged diodes
  - Degraded (degraded_sensitivity_function): for diodes exposed to high
    radiation doses. Measured above ~89.4 eV, assumed below
  - Worst    (worst_sensitivity): estimated lower limit of the responsivity.
    Its table, responsivity/worst_estimation.csv, is optional. Using the curve
    without it raises a FileNotFoundError.

The CSV data files (data keys responsivity/axuv_sensitivity.csv,
responsivity/degraded_sensitivity.csv, see axuv.datafiles) are loaded lazily
on first use so that importing this module does not crash when the files are
unavailable (e.g. during unit tests).

CSV format: two columns — photon_energy_eV, responsivity_A_per_W
"""

from __future__ import annotations

import numpy as np
from plasmasds_utility import PlasmasdsUtilityError

from axuv.cameras import WAVELENGTH_BIN_EDGES
from axuv.datafiles import data_path

# Photon energy [eV] of the lowest measured point of the degraded curve. Below it
# the degraded curve is an assumption, see degraded_sensitivity_function.
DEGRADED_THRESHOLD_EV: float = 89.4308
# Assumed low-energy part of the degraded curve: nominal * LOW_ENERGY_FACTOR, except
# for BLIND_RESPONSIVITY [A/W] in BLIND_RANGE_EV and a line in energy from there
# to RAMP_END_EV
LOW_ENERGY_FACTOR: float = 0.9
BLIND_RANGE_EV: tuple[float, float] = (4.0, 10.0)
BLIND_RESPONSIVITY: float = 0.01
RAMP_END_EV: float = 60.0
DETECTOR_CALIBRATION_AMPER_PER_WATT: float = 0.27

# Module-level cache — populated once on the first call
_sensitivity: np.ndarray | None = None
_degraded_sensitivity: np.ndarray | None = None
_worst_estimation: np.ndarray | None = None
# Why the optional worst-case table could not be loaded, if that happened
_worst_error: Exception | None = None

# Names of the responsivity curves accepted by get_weighted_power
CURVES: tuple[str, ...] = ("nominal", "degraded", "worst")


def _load_responsivity() -> None:
    """Load the responsivity CSV files into the module cache (idempotent)."""
    global _sensitivity, _degraded_sensitivity, _worst_estimation, _worst_error
    if _sensitivity is not None:
        return
    _sensitivity = np.genfromtxt(data_path("responsivity/axuv_sensitivity.csv"), delimiter=",")
    _degraded_sensitivity = np.genfromtxt(
        data_path("responsivity/degraded_sensitivity.csv"), delimiter=","
    )
    try:  # This is not strictly necessary for 99% of the work
        _worst_estimation = np.genfromtxt(
            data_path("responsivity/worst_estimation.csv"), delimiter=","
        )
    except (FileNotFoundError, PlasmasdsUtilityError) as e:
        _worst_estimation = None
        _worst_error = e


def sensitivity_function(where: np.ndarray | float) -> np.ndarray | float:
    """
    Nominal AXUV spectral responsivity [A/W] as a function of photon energy [eV].
    Interpolates the tabulated calibration data.
    """
    _load_responsivity()
    return np.interp(where, _sensitivity[:, 0], _sensitivity[:, 1])


def degraded_sensitivity_function(where: np.ndarray | float) -> np.ndarray | float:
    """
    Degraded AXUV spectral responsivity [A/W] as a function of photon energy [eV].

    From DEGRADED_THRESHOLD_EV up, the measured points are interpolated. Below it:
    nominal * 0.9, except for 0.01 A/W from 4 to 10 eV and a line from there to
    nominal * 0.9 at 60 eV.  Accepts scalars, lists, or NumPy arrays.
    """
    _load_responsivity()
    arr = np.atleast_1d(np.asarray(where, dtype=float))
    scalar = np.ndim(where) == 0

    measured = np.interp(arr, _degraded_sensitivity[:, 0], _degraded_sensitivity[:, 1])
    blind_start, blind_end = BLIND_RANGE_EV
    reduced_nominal = LOW_ENERGY_FACTOR * np.interp(arr, _sensitivity[:, 0], _sensitivity[:, 1])
    ramp_end = LOW_ENERGY_FACTOR * np.interp(RAMP_END_EV, _sensitivity[:, 0], _sensitivity[:, 1])
    ramp = np.interp(arr, [blind_end, RAMP_END_EV], [BLIND_RESPONSIVITY, ramp_end])
    result = np.select(
        [arr < blind_start, arr < RAMP_END_EV, arr < DEGRADED_THRESHOLD_EV],
        [reduced_nominal, ramp, reduced_nominal],
        default=measured,
    )
    return float(result[0]) if scalar else result


def worst_sensitivity(where: np.ndarray | float) -> np.ndarray | float:
    """
    Worst estimated AXUV spectral responsivity [A/W] as a function of photon energy [eV].

    Raises FileNotFoundError if the optional table worst_estimation.csv is not available.
    """
    _load_responsivity()
    if _worst_estimation is None:
        raise FileNotFoundError(
            "The worst-case responsivity needs the data file responsivity/worst_estimation.csv, "
            f"which could not be loaded ({_worst_error}). publications/plot_degraded_sensitivity.py "
            "writes the table to $AXUV_OUTPUT_DIR; copy it to that data key to use it."
        ) from _worst_error
    arr = np.atleast_1d(np.asarray(where, dtype=float))
    scalar = np.ndim(where) == 0

    result = np.interp(arr, _worst_estimation[:, 0], _worst_estimation[:, 1])
    return float(result[0]) if scalar else result


def get_weighted_power(
    diode_data: np.ndarray,
    curve: str = "nominal",
) -> np.ndarray:
    """
    Integrates per-bin spectral power [W/nm] against the AXUV responsivity curve [A/(W nm)], resulting in current [A].
    Uses WAVELENGTH_BIN_EDGES to calculate the energy bin edges for the integration.

    Parameters
    ----------
    diode_data : ndarray of shape (num_diodes, num_energy_bins)
        Spectral power for each diode at each energy bin centre.
    curve : {"nominal", "degraded", "worst"}
        Responsivity curve. Any other value raises a ValueError.

    Returns
    -------
    weighted_power : ndarray of shape (num_diodes,)
        Integrated power for each diode weighted by the responsivity curve.
    """
    if curve not in CURVES:
        raise ValueError(f"curve must be one of {CURVES}, got {curve!r}")
    energy_bin_edges = 1239.8 / WAVELENGTH_BIN_EDGES  # nm to eV, E = hc / lambda
    responsivity = {
        "nominal": sensitivity_function,
        "degraded": degraded_sensitivity_function,
        "worst": worst_sensitivity,
    }[curve]
    weighted_power = np.zeros(diode_data.shape[0])

    for i in range(len(energy_bin_edges) - 1):
        averaging_range = np.linspace(energy_bin_edges[i], energy_bin_edges[i+1], 100)
        average_weight = float(np.average(responsivity(averaging_range)))
        # for the integration we need to multiply by the bin width in wavelength!
        bin_width = abs(WAVELENGTH_BIN_EDGES[i+1] - WAVELENGTH_BIN_EDGES[i])
        weighted_power += diode_data[:, i] * average_weight * bin_width

    return weighted_power
