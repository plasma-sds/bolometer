"""Tests for the choice of the responsivity curve, Stage 3 combinations and shared colour limits."""

import json

import h5py
import numpy as np
import pytest

import axuv.emission_to_measurement as e2m
import axuv.io as aio
import axuv.responsivity as resp
from axuv.cameras import WAVELENGTH_BIN_EDGES
from axuv.plotting import shared_color_limits

BINS = len(WAVELENGTH_BIN_EDGES) - 1
TABLE_E = np.array([1.0, 2000.0])


@pytest.fixture
def curves(monkeypatch):
    """Constant responsivity tables, so no data files are needed: 0.3, 0.2 and 0.1 A/W."""
    for name, value in (("_sensitivity", 0.3), ("_degraded_sensitivity", 0.2), ("_worst_estimation", 0.1)):
        monkeypatch.setattr(resp, name, np.column_stack([TABLE_E, np.full(2, value)]))


@pytest.fixture
def no_worst(curves, monkeypatch):
    monkeypatch.setattr(resp, "_worst_estimation", None)


def _power(n=3):
    return np.random.default_rng(1).uniform(0.5, 2.0, (n, BINS))


def test_default_is_nominal(curves):
    np.testing.assert_array_equal(resp.get_weighted_power(_power()), resp.get_weighted_power(_power(), curve="nominal"))


def test_worst_uses_worst_sensitivity(curves):
    widths = np.abs(np.diff(WAVELENGTH_BIN_EDGES))
    np.testing.assert_allclose(resp.get_weighted_power(_power(), curve="worst"), 0.1 * (_power() @ widths))


@pytest.mark.parametrize("curve", ["bad", None, True, False])
def test_invalid_curve_raises(curves, curve):
    """Includes the positional True/False of the removed `degraded` flag."""
    with pytest.raises(ValueError, match="curve"):
        resp.get_weighted_power(_power(), curve)


def test_removed_degraded_flag_is_rejected(curves):
    with pytest.raises(TypeError, match="degraded"):
        resp.get_weighted_power(_power(), degraded=True)


def test_missing_worst_table_raises_clear_error(no_worst):
    with pytest.raises(FileNotFoundError, match="worst_estimation.csv"):
        resp.get_weighted_power(_power(), curve="worst")
    resp.get_weighted_power(_power(), curve="degraded")


def test_stage3_combinations():
    assert [c[0] for c in e2m._COMBINATIONS] == [
        "nominal_no_noise", "nominal_noise", "degraded_no_noise", "degraded_noise", "worst_no_noise", "worst_noise",
    ]
    for name, noise, curve in e2m._COMBINATIONS:
        assert name == f"{curve}_{'noise' if noise else 'no_noise'}"


def test_select_combinations_without_worst_table(no_worst, capsys):
    assert [c[2] for c in e2m.select_combinations()] == ["nominal"] * 2 + ["degraded"] * 2
    assert "worst_estimation.csv" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError):
        e2m.select_combinations(["worst_no_noise"])
    assert [c[0] for c in e2m.select_combinations(["degraded_noise"])] == ["degraded_noise"]


def test_time_evolution_passes_curve_and_shares_the_noise(curves, monkeypatch, tmp_path):
    spectra = _power(4)
    path = tmp_path / "emissions_refl_lowres_masked_0.001.h5"
    with h5py.File(path, "w") as f:
        for key, value in (("emissions", np.ones((1, BINS))), ("wavelengths", np.ones(BINS)),
                           ("energies", np.ones(BINS)), ("diode_measurements", spectra)):
            f[key] = value
    etendue = np.full(4, 1e-9)
    out = {}
    for noise in (False, True):
        for curve in resp.CURVES:
            np.random.seed(e2m._NOISE_SEED)
            out[curve, noise], _ = e2m.calculate_time_evolution(0, 4, [str(path)], etendue, noise=noise, curve=curve)
    np.testing.assert_allclose(out["worst", False], out["nominal", False] / 3)
    factor = out["nominal", True] / out["nominal", False]
    assert not np.allclose(factor, 1)
    np.testing.assert_allclose(out["worst", True] / out["worst", False], factor)
    np.random.seed(e2m._NOISE_SEED)
    plotted = e2m.plot_time_evolution(0, 4, [str(path), str(path)], etendue, noise=True, curve="worst")[3]
    np.testing.assert_allclose(plotted[:, 0], out["worst", True][:, 0])


def test_shared_limits_use_largest_panel():
    limits = shared_color_limits([np.array([1.0, np.nan]), np.array([[3e7, 2.0]]), np.array([-5.0])])
    assert limits["log"] == (pytest.approx(3e3), 3e7)
    assert limits["linear"] == (0.0, 3e7)


def test_load_color_limits(monkeypatch, tmp_path):
    monkeypatch.setattr(aio, "OUTPUT_DIR", tmp_path)
    assert aio.load_color_limits(40673, "S16") is None
    (tmp_path / aio.COLOR_LIMITS_FILE).write_text(
        json.dumps({"curve": "worst", "figures": {"40673_S16": shared_color_limits([np.array([1e8])])}})
    )
    assert aio.load_color_limits(40673, "S16") == {"log": (pytest.approx(1e4), 1e8), "linear": (0.0, 1e8)}
    assert aio.load_color_limits(40673, "S5") is None


def test_load_color_limits_reports_the_curve(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(aio, "OUTPUT_DIR", tmp_path)
    (tmp_path / aio.COLOR_LIMITS_FILE).write_text(
        json.dumps({"curve": "degraded", "figures": {"40673_S16": {"log": [1, 2], "linear": [0, 2]}}})
    )
    aio.load_color_limits(40673, "S16")
    assert "degraded" in capsys.readouterr().out


@pytest.mark.parametrize("content", ["not json", "{}", "[]", '{"curve": "worst", "figures": {"40673_S16": {}}}'])
def test_invalid_color_limits_name_the_file(monkeypatch, tmp_path, content):
    monkeypatch.setattr(aio, "OUTPUT_DIR", tmp_path)
    (tmp_path / aio.COLOR_LIMITS_FILE).write_text(content)
    with pytest.raises(ValueError, match=aio.COLOR_LIMITS_FILE):
        aio.load_color_limits(40673, "S16")
