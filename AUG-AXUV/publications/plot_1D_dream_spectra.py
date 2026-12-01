# %%
from scipy.constants import alpha
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt

from axuv.datafiles import data_path
from axuv.io import OUTPUT_DIR
from axuv.plotting import set_plt_rcparams
from axuv.responsivity import degraded_sensitivity_function, sensitivity_function, worst_sensitivity

set_plt_rcparams()

data_dir = OUTPUT_DIR / "1D_data"
output_dir = OUTPUT_DIR / "1D_plots"
os.makedirs(output_dir, exist_ok=True)

# %% Figure 1: time evolution of η_eff

times = []
eta_effs_degraded = []
eta_effs_nominal = []
eta_effs_worst = []

for hdf5_path in sorted(data_dir.glob("highres_*.h5")):
    with h5py.File(hdf5_path, "r") as h5f:
        spectral_power = np.asarray(h5f["spectral_power_mean"])
        photon_energies = np.asarray(h5f["photon_energies_eV"])
        t = float(h5f.attrs["observation_time_s"])

    R = degraded_sensitivity_function(photon_energies)
    R_nominal = sensitivity_function(photon_energies)
    R_worst = worst_sensitivity(photon_energies)

    eta_effs_degraded.append(np.sum(spectral_power * R) / np.sum(spectral_power))
    eta_effs_nominal.append(np.sum(spectral_power * R_nominal) / np.sum(spectral_power))
    eta_effs_worst.append(np.sum(spectral_power * R_worst) / np.sum(spectral_power))
    times.append(t)

times = np.array(times)
eta_effs_degraded = np.array(eta_effs_degraded)
eta_effs_nominal = np.array(eta_effs_nominal)
eta_effs_worst = np.array(eta_effs_worst)

fig, ax = plt.subplots(figsize=(7, 4))

ax.plot(times, eta_effs_nominal, color="k", marker="o", markersize=4, label="Nominal")
ax.plot(times, eta_effs_degraded, color="r", ls="--", marker="o", markersize=4, label="Degraded", zorder=4)
ax.plot(times, eta_effs_worst, color="b", ls="-.", marker="o", markersize=4, label="Reduced sensitivity")
ax.fill_between(times, eta_effs_nominal, eta_effs_worst, hatch="//", facecolor="none", alpha=0.3, edgecolor="grey")

ax.axvline(2.301, linestyle="--", color="blue", linewidth=2)
ax.axvline(2.3035, linestyle="--", color="magenta", linewidth=2)
ax.set_xlabel("Time (s)")
ax.set_ylabel(r"$\eta_\text{eff}$ (A W$^{-1}$)")
ax.set_ylim(0, 0.3)
ax.set_xlim(2.3, 2.31)
ax.legend(fontsize="small", ncols=2, framealpha=1.0)
plt.savefig(output_dir / "eta_eff_time_evolution.png")
plt.savefig(output_dir / "eta_eff_time_evolution.pdf", format="PDF")
plt.show()
plt.close()
print("Saved eta_eff time evolution")

# %% Figure 2: spectra at two time steps

# zorder: the 2.301 s spectrum is drawn on top so its Ly-alpha peak at 10.2 eV stays
# visible where the 2.3035 s spectrum has a peak at the same energy
_SPECTRA = [
    (2.3010, "blue",    r"$t = 2.301\,\mathrm{s}$ (fragment arrival)", 3),
    (2.3035, "magenta", r"$t = 2.3035\,\mathrm{s}$ (TQ)", 2),
]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax2 = ax.twinx()

for t_val, color, label, zorder in _SPECTRA:
    fname = data_dir / f"highres_{t_val:.4f}s.h5"
    with h5py.File(fname, "r") as h5f:
        power = np.asarray(h5f["spectral_power_mean"])
        energies = np.asarray(h5f["photon_energies_eV"])
        max_energy = 1239.8 / float(h5f.attrs["min_wavelength_nm"])

    # sort ascending in photon energy (HDF5 stores ascending wavelength → descending energy)
    order = np.argsort(energies)
    energies = energies[order]
    power = power[order]

    # Add another datapoint after the largest energy so that the plotting doesn't get cut off
    # due to using plt.step(..., where="mid")
    energies = np.append(energies, max_energy)
    power = np.append(power, power[-1])

    # per nm -> per eV: |d lambda / dE| = hc / E^2 = 1239.84 / E^2 nm/eV
    power = power * 1239.84 / energies**2

    ax.step(energies, power, where="mid", color=color, label=label, linewidth=1, zorder=zorder)

ax.set_yscale("log")

# overlay the reduced sensitivity (worst estimation curve) on right axis using energy grid from last file
R_worst = worst_sensitivity(energies)
ax2.plot(energies, R_worst, color="k", linestyle="--", linewidth=2,
         label="Reduced sensitivity")

ax.set_xscale("log")
ax.set_xlim(1, 5e3)
ax.set_ylim(1e-3, 1e8)
ax.set_xlabel("Photon energy (eV)")
# spectral_power_mean comes from a Raysect SightLine with the default sensitivity
# (etendue) of 1 m^2 sr and a SpectralPowerPipeline0D (W/nm), converted to W/eV above;
# the figure caption states the unit etendue
ax.set_ylabel(r"Spectral power (W eV$^{-1}$)")
ax2.set_ylabel(r"Responsivity (A W$^{-1}$)")

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=12)

plt.savefig(output_dir / "spectra_2t.png")
plt.savefig(output_dir / "spectra_2t.pdf", format="PDF")
plt.show()
plt.close()
print("Saved two-spectra figure to", output_dir)

# %% Figure 3: DREAM average electron temperature and plasma current time evolution

savefolder = OUTPUT_DIR / "1D_plots"
os.makedirs(savefolder, exist_ok=True)

# Data is a DREAM hdf5 output file: data key dream/dream_output.h5
# read file with h5py, get datasets from "eqsys": T_cold, I_p
# from "grid": t
with h5py.File(data_path("dream/dream_output.h5"), "r") as h5f:
    T_cold = np.asarray(h5f["eqsys"]["T_cold"])
    I_plasma = np.asarray(h5f["eqsys"]["I_p"])
    times = np.asarray(h5f["grid"]["t"]) + 2.3
# electron temperature is 2D (r, t), plasma current is 1D (t)
average_T_cold = np.mean(T_cold, axis=1)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(times, average_T_cold, color="r", label=r"$<T_{\mathrm{e}}>$ [eV]")

ax.set_yscale("log")
ax.set_xlabel("Time [s]")
ax.set_ylabel("Electron temperature [eV]")
ax.set_xlim(2.3, 2.31)

ax2 = ax.twinx()
ax2.plot(times, I_plasma / 1e3, color="k", label=r"I$_{\mathrm{p}}$ [kA]")
ax2.set_ylim(0, 900)
ax2.set_ylabel("Plasma current [kA]")

# add two vertical dashed lines where the spectra were taken
# first after shard arrival, second during TQ
ax2.axvline(2.301, color="b", linestyle="--", label=r"1$^{\mathrm{st}}$ spectrum" + "\nshard arrival")
ax2.axvline(2.3035, color="magenta", linestyle="--", label=r"2$^{\mathrm{nd}}$ spectrum" + "\nduring TQ")

# show one combined legend for the two axes
plt.legend(ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0],
           ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1], loc="upper right")

plt.savefig(OUTPUT_DIR / "1D_plots" / "dream_time_evolution.png", dpi=300, bbox_inches="tight")
plt.savefig(OUTPUT_DIR / "1D_plots" / "dream_time_evolution.pdf", format="PDF", bbox_inches="tight")
plt.show()
