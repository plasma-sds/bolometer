"""Tests of the scripts that make the article panels, run on synthetic data.

Covers the Stage 3 main block, publications/plot_article_panels.py, the colour limits of
axuv_measurement/plotting_from_shotfiles.py and the weighting in plot_radiated_power.py.
Needs no data files, no LaTeX and no shotfiles.
"""

import ast
import importlib.util
import json
import runpy
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest
from plasmasds_utility import PlasmasdsUtilityError

import axuv.io as aio
import axuv.plotting as aplt
import axuv.responsivity as resp
from axuv.cameras import WAVELENGTH_BIN_EDGES

REPO = Path(__file__).resolve().parent.parent
BINS = len(WAVELENGTH_BIN_EDGES) - 1
VALUES = {"nominal": 0.3, "degraded": 0.2, "worst": 0.1}
ALL = [f"{curve}_{noise}" for curve in VALUES for noise in ("no_noise", "noise")]


@pytest.fixture
def curves(monkeypatch):
    for attr, name in (("_sensitivity", "nominal"), ("_degraded_sensitivity", "degraded"), ("_worst_estimation", "worst")):
        monkeypatch.setattr(resp, attr, np.array([[1.0, VALUES[name]], [2000.0, VALUES[name]]]))


@pytest.fixture
def stage3(curves, monkeypatch, tmp_path):
    """Runs the main block of Stage 3 on small emission files, returns the CSV data per combination."""
    emissions = tmp_path / "in" / "40673" / "P1" / "emissions"
    emissions.mkdir(parents=True)
    rng = np.random.default_rng(1)
    for time in ("0.001", "0.002"):
        with h5py.File(emissions / f"emissions_refl_lowres_masked_{time}.h5", "w") as f:
            f["emissions"], f["wavelengths"], f["energies"] = np.ones((1, BINS)), np.ones(BINS), np.ones(BINS)
            f["diode_measurements"] = rng.uniform(0.5, 2.0, (96, BINS))
    out = tmp_path / "out"
    limits_seen = []
    real_plot = aplt.plot_diode_evolution

    def plot(times, data, scale="log", vmin=None, vmax=None, **kwargs):
        limits_seen.append((scale, vmin, vmax))
        return real_plot(times, data, scale=scale, vmin=vmin, vmax=vmax, **kwargs)

    monkeypatch.setattr(aio, "OUTPUT_DIR", out)
    monkeypatch.setattr(aio, "load_etendue", lambda sector: (np.full(96, 1e-9), None, ["d"] * 96))
    monkeypatch.setattr(aplt, "set_plt_rcparams", lambda *a, **k: None)
    monkeypatch.setattr(aplt, "save_png_pdf", lambda *a, **k: None)
    monkeypatch.setattr(aplt, "add_direction_arrow", lambda *a, **k: None)
    monkeypatch.setattr(aplt, "plot_diode_evolution", plot)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["emission_to_measurement.py", *args, "--no-thresholds"])
        runpy.run_path(str(REPO / "axuv/emission_to_measurement.py"), run_name="__main__")
        root = out / "40673/P1/refl_lowres_masked"
        return {p.name: np.loadtxt(p / "brightness_evolution.csv", delimiter=",")[:, 1:] for p in root.iterdir()}

    run.emissions, run.limits = str(emissions), limits_seen
    yield run
    plt.close("all")


def expected(emissions, curve):
    """Brightness of the test files, (times x diodes), from get_weighted_power itself."""
    rows = []
    for path in sorted(Path(emissions).iterdir()):
        with h5py.File(path) as f:
            power = resp.get_weighted_power(f["diode_measurements"][()], curve=curve)
        rows.append(power * 4 * np.pi / (resp.DETECTOR_CALIBRATION_AMPER_PER_WATT * 1e-9))
    return np.array(rows)


def test_stage3_writes_every_curve_and_shares_the_noise(stage3):
    out = stage3(stage3.emissions)
    assert sorted(out) == sorted(ALL)
    for curve in VALUES:
        np.testing.assert_allclose(out[f"{curve}_no_noise"], expected(stage3.emissions, curve))
        np.testing.assert_allclose(
            out[f"{curve}_noise"] / out[f"{curve}_no_noise"], out["nominal_noise"] / out["nominal_no_noise"]
        )
    assert not np.allclose(out["nominal_noise"], out["nominal_no_noise"])


def test_stage3_noise_comes_from_the_fixed_seed(stage3):
    out = stage3(stage3.emissions)
    np.random.seed(0)
    factor = np.random.normal(1.0, 0.1, 96)
    np.testing.assert_allclose(out["worst_noise"], out["worst_no_noise"] * factor)


@pytest.mark.parametrize("before", [True, False])
def test_stage3_selects_combinations_in_any_argument_order(stage3, before):
    option = ["--combinations", "worst_no_noise,degraded_noise"]
    out = stage3(*(option + [stage3.emissions] if before else [stage3.emissions] + option))
    assert sorted(out) == ["degraded_noise", "worst_no_noise"]


def test_stage3_rejects_unknown_combination(stage3, capsys):
    with pytest.raises(SystemExit):
        stage3(stage3.emissions, "--combinations", "best_noise")
    assert "worst_no_noise" in capsys.readouterr().err


def test_stage3_uses_the_given_limits(stage3):
    stage3(stage3.emissions, "--combinations", "worst_no_noise", "--scale", "both",
           "--vmin", "2", "--vmax", "20", "--lin-vmin", "1", "--lin-vmax", "30")
    assert stage3.limits == [("log", 2, 20)] * 2 + [("linear", 1, 30)] * 2


def test_stage3_without_worst_table(stage3, monkeypatch):
    monkeypatch.setattr(resp, "_worst_estimation", None)
    with pytest.raises(SystemExit, match="worst_estimation.csv"):
        stage3(stage3.emissions, "--combinations", "worst_no_noise")
    assert sorted(stage3(stage3.emissions)) == sorted(ALL[:4])


def test_curve_defaults_to_nominal(curves, monkeypatch):
    import axuv.emission_to_measurement as e2m
    used = []
    monkeypatch.setattr(e2m, "open_emission_data", lambda f: {"diode_measurements": np.ones((2, BINS))})
    monkeypatch.setattr(e2m, "get_weighted_power", lambda data, curve: used.append(curve) or np.ones(len(data)))
    names = ["emissions_refl_lowres_masked_0.1.h5", "emissions_refl_lowres_masked_0.2.h5"]
    e2m.calculate_time_evolution(0, 2, names, np.ones(2))
    e2m.plot_time_evolution(0, 2, names, np.ones(2))
    plt.close("all")
    assert used == ["nominal"] * 4


@pytest.mark.parametrize("error", [PlasmasdsUtilityError, FileNotFoundError])
def test_real_loader_reports_missing_worst_table(monkeypatch, tmp_path, error):
    table = tmp_path / "t.csv"
    table.write_text("1,0.3\n2000,0.3\n")

    def data_path(key):
        if "worst" in key:
            raise error("no such key")
        return table

    for name in ("_sensitivity", "_degraded_sensitivity", "_worst_estimation", "_worst_error"):
        monkeypatch.setattr(resp, name, None)
    monkeypatch.setattr(resp, "data_path", data_path)
    assert resp.sensitivity_function(10.0) == pytest.approx(0.3)
    with pytest.raises(FileNotFoundError, match="no such key.*copy it to that data key"):
        resp.worst_sensitivity(10.0)


# ── publications/plot_article_panels.py ───────────────────────────────────────
@pytest.fixture
def panels(curves, monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("plot_article_panels", REPO / "publications/plot_article_panels.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.calls = {"curve": [], "signals": [], "run": []}
    for shot in module.SHOT_CONFIG:
        for folder, _ in module.SECTORS.values():
            path = tmp_path / "in" / str(shot) / folder / "emissions"
            path.mkdir(parents=True)
            (path / "emissions_refl_lowres_masked_0.1.h5").touch()

    def evolution(first, last, files, etendue, curve=None, **kwargs):
        assert (first, last, kwargs) == (0, 96, {})
        module.calls["curve"].append(curve)
        return np.full((96, 3), 1e7), None

    def signals(**kwargs):
        module.calls["signals"].append(kwargs)
        # The measured panel sets the limit for one figure only
        peak = 5e7 if (kwargs["shot"], kwargs["camera"]) == (40673, "DHC_S5_horiz") else 1e6
        return np.full((48, 3), peak), None

    monkeypatch.setattr(module, "calculate_time_evolution", evolution)
    monkeypatch.setattr(module, "load_etendue", lambda sector: (np.ones(96), None, None))
    monkeypatch.setattr(module, "get_AXUV_signals", signals)
    monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(module.subprocess, "run", lambda cmd, **k: module.calls["run"].append((cmd, k)))
    module.OUTPUT_DIR.mkdir()
    (module.OUTPUT_DIR / "threshold_times.json").write_text("{}")

    def main(*args):
        monkeypatch.setattr(sys, "argv", ["plot_article_panels.py", "--emissions-root", str(tmp_path / "in"), *args])
        module.main()

    module.run_main = main
    module.limits_file = module.OUTPUT_DIR / aio.COLOR_LIMITS_FILE
    return module


@pytest.mark.parametrize("curve", list(VALUES))
def test_panels_use_the_chosen_curve(panels, curve):
    panels.run_main("--curve", curve)
    assert panels.calls["curve"] == [curve] * 4
    assert json.loads(panels.limits_file.read_text())["curve"] == curve
    for command, _ in panels.calls["run"][:4]:
        assert command[command.index("--combinations") + 1] == f"{curve}_no_noise"


def test_panel_limits_come_from_synthetic_and_measured(panels):
    panels.run_main()
    figures = json.loads(panels.limits_file.read_text())["figures"]
    assert figures["40673_S16"]["log"] == [pytest.approx(1e3), 1e7]
    assert figures["40673_S5"]["log"] == [pytest.approx(5e3), 5e7]
    assert figures["40673_S5"]["linear"] == [0, 5e7]


def test_panels_pass_the_limits_to_both_scripts(panels):
    panels.run_main()
    figures = json.loads(panels.limits_file.read_text())["figures"]
    assert len(panels.calls["run"]) == 5
    for (command, kwargs), name in zip(panels.calls["run"], ("40673_S16", "40673_S5", "41007_S16", "41007_S5")):
        assert command[1].endswith("emission_to_measurement.py")
        assert f"/{name.split('_')[0]}/{'P1' if name.endswith('S16') else 'P45'}/" in command[2]
        values = [float(command[command.index(o) + 1]) for o in ("--vmin", "--vmax", "--lin-vmin", "--lin-vmax")]
        assert values == figures[name]["log"] + figures[name]["linear"]
        assert kwargs["check"]
    command, kwargs = panels.calls["run"][4]
    assert command[1].endswith("plotting_from_shotfiles.py")
    assert kwargs["env"]["AXUV_OUTPUT_DIR"] == str(panels.OUTPUT_DIR)


def test_panels_measure_with_dark_offset_and_the_plotted_window(panels):
    panels.run_main("--limits-only")
    assert len(panels.calls["signals"]) == 8 and not panels.calls["run"]
    for kwargs in panels.calls["signals"]:
        assert kwargs.get("offset_window", 1.0) is not None  # None skips the subtraction
        window = panels.SHOT_CONFIG[kwargs["shot"]]
        assert kwargs["tbeg"] == window["starttime"]
        assert kwargs["tend"] == window["starttime"] + window["duration"]
        assert kwargs["gaussian_sigma"] == 10


def test_panels_stop_before_writing_without_threshold_times(panels):
    (panels.OUTPUT_DIR / "threshold_times.json").unlink()
    with pytest.raises(SystemExit, match="threshold_times.json"):
        panels.run_main()
    assert not panels.limits_file.exists()


def test_panels_remove_the_limits_if_drawing_fails(panels, monkeypatch):
    def fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(panels.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        panels.run_main()
    assert not panels.limits_file.exists()


def test_panels_without_worst_table_exit_cleanly(panels, monkeypatch):
    monkeypatch.setattr(resp, "_worst_estimation", None)
    with pytest.raises(SystemExit, match="worst_estimation.csv"):
        panels.run_main()


# ── Measured panels and the radiated power maps ───────────────────────────────
def test_measured_panels_use_the_limits_of_their_figure(monkeypatch, tmp_path):
    pytest.importorskip("aug_sfutils")
    import axuv_measurement.io as mio
    import axuv_measurement.plotting as mplt

    current, drawn = {}, []

    def signals(shot, camera, **kwargs):
        current[id_ := f"{shot}_{camera.split('_')[1]}"] = None
        signals.last = id_
        return np.ones((48, 3)), np.arange(3.0)

    def plot(times, data, scale="log", vmin=None, vmax=None, **kwargs):
        drawn.append((signals.last, scale, vmin, vmax))
        fig, ax = plt.subplots()
        return fig, ax, None

    figures = {
        f"{shot}_{sector}": {"log": [i + 1, 10 * (i + 1)], "linear": [0, 10 * (i + 1)]}
        for i, (shot, sector) in enumerate([(40673, "S16"), (40673, "S5"), (41007, "S16"), (41007, "S5")])
    }
    (tmp_path / aio.COLOR_LIMITS_FILE).write_text(json.dumps({"curve": "worst", "figures": figures}))
    (tmp_path / "threshold_times.json").write_text("{}")
    monkeypatch.setattr(aio, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(mio, "get_AXUV_signals", signals)
    monkeypatch.setattr(mplt, "set_plt_rcparams", lambda *a, **k: None)
    monkeypatch.setattr(aplt, "save_png_pdf", lambda *a, **k: None)
    monkeypatch.setattr(aplt, "add_direction_arrow", lambda *a, **k: None)
    monkeypatch.setattr(aplt, "plot_diode_evolution", plot)
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    runpy.run_path(str(REPO / "axuv_measurement/plotting_from_shotfiles.py"))
    plt.close("all")
    assert len(drawn) == 16
    for name, scale, vmin, vmax in drawn:
        assert [vmin, vmax] == figures[name][scale]


def test_radiated_power_is_weighted_with_the_degraded_curve(curves):
    """Runs only the function, as the script computes the figures on import."""
    source = (REPO / "publications/plot_radiated_power.py").read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "per_voxel_power")
    space = {"np": np, "get_weighted_power": resp.get_weighted_power}
    exec(ast.get_source_segment(source, node), space)
    spectra = np.ones((2, BINS))
    np.testing.assert_allclose(
        space["per_voxel_power"](spectra, WAVELENGTH_BIN_EDGES, "weighted"),
        resp.get_weighted_power(spectra, curve="degraded"),
    )
