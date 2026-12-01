"""Tests for the spectral weighting in axuv.responsivity."""

import numpy as np
import pytest

import axuv.responsivity as resp
from axuv.cameras import WAVELENGTH_BIN_EDGES
from axuv.responsivity import (
    degraded_sensitivity_function,
    get_weighted_power,
    sensitivity_function,
)


def _flat_power(value: float = 1.0) -> np.ndarray:
    """One diode with the same spectral power [W/nm] in every wavelength bin."""
    return np.full((1, len(WAVELENGTH_BIN_EDGES) - 1), value)


def test_weighting_uses_photon_energy_in_ev():
    """A single bin is weighted with the responsivity at E = hc / lambda."""
    i = len(WAVELENGTH_BIN_EDGES) // 2
    data = np.zeros((1, len(WAVELENGTH_BIN_EDGES) - 1))
    data[0, i] = 1.0
    lo, hi = sorted((1239.8 / WAVELENGTH_BIN_EDGES[i], 1239.8 / WAVELENGTH_BIN_EDGES[i + 1]))
    expected_weight = np.average(sensitivity_function(np.linspace(lo, hi, 100)))
    width = abs(WAVELENGTH_BIN_EDGES[i + 1] - WAVELENGTH_BIN_EDGES[i])
    result = get_weighted_power(data, curve="nominal")
    assert result[0] == pytest.approx(expected_weight * width, rel=1e-6)


def test_degraded_differs_from_nominal():
    """The degraded curve lies below the nominal one, so a flat spectrum must differ."""
    nominal = get_weighted_power(_flat_power(), curve="nominal")
    degraded = get_weighted_power(_flat_power(), curve="degraded")
    assert degraded[0] < nominal[0]


def test_effective_responsivity_in_physical_range():
    """Effective responsivity of a flat spectrum lies inside the range of the curve itself."""
    width = np.abs(np.diff(WAVELENGTH_BIN_EDGES)).sum()
    energies = 1239.8 / WAVELENGTH_BIN_EDGES
    for name, curve in (("nominal", sensitivity_function), ("degraded", degraded_sensitivity_function)):
        eta = get_weighted_power(_flat_power(), curve=name)[0] / width
        values = curve(np.linspace(energies.min(), energies.max(), 1000))
        assert values.min() <= eta <= values.max()
        assert eta > 0.05  # the old nm/1239.8 conversion gave a constant 0.0156 A/W


def test_degraded_low_energy_shape(monkeypatch):
    """Below the lowest measured point: nominal * 0.9, a blind range, and a line ending at that point."""
    end = resp.DEGRADED_THRESHOLD_EV
    monkeypatch.setattr(resp, "_sensitivity", np.array([[1.0, 0.3], [2000.0, 0.3]]))
    monkeypatch.setattr(resp, "_degraded_sensitivity", np.array([[end, 0.21], [2000.0, 0.27]]))
    energies = np.array([2.0, 3.999, 4.0, 7.0, 10.0, (10.0 + end) / 2, end, 2000.0])
    expected = [0.27, 0.27, 0.01, 0.01, 0.01, 0.11, 0.21, 0.27]
    np.testing.assert_allclose(degraded_sensitivity_function(energies), expected)
    assert degraded_sensitivity_function(end - 1e-6) == pytest.approx(0.21, abs=1e-6)
    assert degraded_sensitivity_function(2.0) == pytest.approx(0.27)
