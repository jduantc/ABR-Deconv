"""Plot the validation guidance sweep and its separate test results."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results/eeg_method_comparison"
OUT = HERE / "figures"
INK = "#263346"
TEAL = "#16777C"
ORANGE = "#BD6033"
BLUE = "#47668F"

with (RESULTS / "selection.json").open() as f:
    sweep = json.load(f)
with (RESULTS / "summary.csv").open(newline="") as f:
    test = {(r["group"], r["method"]): 1000 * float(r["mean_abr_rmse_uv"])
            for r in csv.DictReader(f)}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#B9C4CE",
    "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
})

cases = [
    ("white_0.2_0.5", "White noise, 0.2 µV SD", TEAL, "o"),
    ("calibrated_white_0.5", "White noise, RMS matched", BLUE, "s"),
    ("recorded_colored_model_0.5", "Recorded background", ORANGE, "^"),
]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.2, 4.1), layout="constrained",
                            gridspec_kw={"width_ratios": [1.13, 1]})

for key, label, color, marker in cases:
    result = sweep[key]
    scores = {float(strength): 1000 * rmse for strength, rmse in result["gains"].items()}
    steps = sorted(scores)
    best = result["guidance"]
    ax.plot(steps, [scores[s] for s in steps], color=color, label=label,
            marker=marker, markersize=4, linewidth=1.6)
    ax.scatter(best, scores[best], s=85, marker=marker, facecolors="none",
               edgecolors=color, linewidths=1.15, zorder=5)

ax.set_xscale("symlog", linthresh=.1, linscale=.65)
ax.set(yscale="log",
       xlabel="DPS guidance strength", ylabel="Mean ABR RMSE (nV)", ylim=(6.8, 460))
ax.set_xticks([0, .1, 1, 6.25, 30, 100, 300],
             ["0", "0.1", "1", "6.25", "30", "100", "300"])
ax.yaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200, 400]))
ax.set_yticklabels(["10", "20", "50", "100", "200", "400"])
ax.xaxis.set_minor_locator(NullLocator())
ax.yaxis.set_minor_locator(NullLocator())
ax.legend(loc="upper left", frameon=False, fontsize=8.5)

test_cases = [(key, label + ", 0.5 s") for key, label, _, _ in cases]
test_cases.append(("recorded_colored_model_5", "Recorded background, 5 s"))
for i, (key, label) in enumerate(test_cases):
    chosen = sweep[key]["guidance"]
    for offset, method, color, marker in [
        (-.13, "unguided", "#68798C", "s"), (.13, "dps", TEAL, "o")
    ]:
        error = test[key, method]
        bx.plot([0, error], [i + offset, i + offset], color=color, alpha=.35, lw=2)
        bx.scatter(error, i + offset, color=color, s=24, marker=marker, zorder=3,
                   label=("Zero guidance" if method == "unguided" else "Selected guidance") if i == 0 else None)
        bx.annotate(f"{error:.2f}", (error, i + offset), xytext=(4, 0),
                    textcoords="offset points", va="center", color=color, fontsize=8)

bx.set(xlabel="Mean ABR RMSE (nV)",
       xlim=(0, 27), ylim=(-.6, len(test_cases)-.4))
bx.set_yticks(range(len(test_cases)),
              [f"{label}\nζ = {sweep[key]['guidance']:g}" for key, label in test_cases],
              fontsize=8.6)
bx.invert_yaxis()
bx.spines["left"].set_visible(False)
bx.tick_params(axis="y", length=0, pad=5)
for axis, grid_axis in ((ax, "y"), (bx, "x")):
    axis.set_axisbelow(True)
    axis.grid(axis=grid_axis, color="#E5EBF1", linewidth=.7)
ax.set_title("A  Validation sweep (0.5 s EEG)", loc="left", fontweight="bold", fontsize=10)
bx.set_title("B  Held-out test error", loc="left", fontweight="bold", fontsize=10)
bx.legend(loc="lower right", bbox_to_anchor=(1, -.28), frameon=False, fontsize=8, ncol=2,
          borderaxespad=0)

fig.savefig(OUT / "dps_guidance_sweep.pdf", bbox_inches="tight")
fig.savefig(HERE / "dps_guidance_sweep.png", dpi=240, bbox_inches="tight")
