# %%
import numpy as np
import matplotlib.pyplot as plt

from axuv.datafiles import data_path
from axuv.io import OUTPUT_DIR
from axuv.plotting import set_plt_rcparams
from axuv.responsivity import BLIND_RANGE_EV, DEGRADED_THRESHOLD_EV, RAMP_END_EV, degraded_sensitivity_function

set_plt_rcparams()

output_dir = OUTPUT_DIR
output_dir.mkdir(parents=True, exist_ok=True)

# %% Load data
nominal = np.loadtxt(data_path("responsivity/axuv_sensitivity.csv"), delimiter=",")
degraded = np.loadtxt(data_path("responsivity/degraded_sensitivity.csv"), delimiter=",")
errorbars = np.loadtxt(data_path("responsivity/degraded_errorbars.csv"), delimiter=",")

# errorbars has pairs of rows per degraded point: upper bound then lower bound
upper_error = errorbars[0::2, 1]
lower_error = errorbars[1::2, 1]
yerr = np.array([degraded[:, 1] - lower_error, upper_error - degraded[:, 1]])

# Energy grid of the degraded and reduced sensitivity lines
degraded_min_e = degraded[:, 0].min()
degraded_max_e = degraded[:, 0].max()
x_full = np.logspace(
    np.log10(nominal[:, 0].min()),
    np.log10(max(nominal[:, 0].max(), degraded_max_e)),
    500,
)

# Reduced sensitivity: below the lowest measured point it is the degraded curve, cut off at the
# lower end of the error bar of that point
cutoff = lower_error[0]
# energy where the degraded line reaches the cutoff
line_e = np.array([BLIND_RANGE_EV[1], RAMP_END_EV])
cutoff_start_e = np.interp(cutoff, degraded_sensitivity_function(line_e), line_e)
# Extra points below the lowest measured point, so that the table has the same kinks as the degraded curve
kinks = [np.nextafter(BLIND_RANGE_EV[0], 0), *BLIND_RANGE_EV, cutoff_start_e, RAMP_END_EV,
         degraded_min_e, DEGRADED_THRESHOLD_EV]
x_full = np.unique(np.concatenate([x_full, nominal[nominal[:, 0] < degraded_min_e, 0], kinks]))
lower_error_interp = np.interp(x_full, degraded[:, 0], lower_error)

in_measured_range = (x_full >= degraded_min_e) & (x_full <= degraded_max_e)
combined_degraded = degraded_sensitivity_function(x_full)

worst_estimation = np.where(x_full < cutoff_start_e, combined_degraded, cutoff)
# In measured range, take the lower errors and interpolate in between
worst_estimation[in_measured_range] = lower_error_interp[in_measured_range]

# Save x_full and worst_estimation as two columns in csv. Copy it to the data key
# responsivity/worst_estimation.csv (and upload it) to make it an input of the workflow.
np.savetxt(output_dir / "worst_estimation.csv", np.column_stack((x_full, worst_estimation)), delimiter=",")

# %% Plot
fig, ax = plt.subplots(figsize=(7, 4.5))

line1, = ax.plot(nominal[:, 0], nominal[:, 1], color="k", label="Nominal")
line2, = ax.plot(x_full, combined_degraded, linestyle="--", color="r", label="Degraded", zorder=21)
err2 = ax.errorbar(
    degraded[:, 0], degraded[:, 1],
    yerr=yerr,
    fmt="o",
    capsize=4,
    color="r",
    label="Measured (degraded)",
)
# Measured points below the lowest point used for the degraded responsivity.
# Digitised from Bernert et al. 2014, Rev. Sci. Instrum. 85 033503, figures 4 and 5
# (the two figures agree where both show a point). The 50 eV point is left out: its
# average lies above the published axis (> 0.5 A/W).
# Bernert et al. attribute the rise below 70 eV to the large error bars.
# Bars that leave the plot range run off the axis.
Y_TOP = 0.55
low_e = np.array([60.0, 70.0, 80.0])
low_val = np.array([0.275, 0.218, 0.214])
low_lower = np.array([-0.1, -0.1, 0.131])            # below 0: bar runs off the axis
low_upper = np.array([Y_TOP + 0.1, 0.450, 0.297])  # above Y_TOP: bar runs off the axis
err_low = ax.errorbar(
    low_e, low_val,
    yerr=np.array([low_val - low_lower, low_upper - low_val]),
    fmt="s",
    markersize=5,
    capsize=4,
    color="gray",
    label="Measured, not used",
)
line3, = ax.plot(x_full, worst_estimation, linestyle="-.", color="b", label="Reduced sensitivity", zorder=20)

ax.set_xscale("log")
ax.set_xlabel("Energy [eV]")
ax.set_ylabel("Sensitivity [A/W]")

ax.set_ylim(0, Y_TOP)
ax.set_xlim(1, )

ax.legend(handles=[line1, line2, err2, err_low, line3], fontsize="small", loc="upper right")

plt.savefig(output_dir / "degraded_sensitivity.png", dpi=300, bbox_inches="tight")
plt.savefig(output_dir / "degraded_sensitivity.pdf", format="PDF", bbox_inches="tight")
plt.show()
