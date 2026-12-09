"""Cleaner versions of rmse_comparison and training_steps (waveforms.png is left as is).

    python experiments/abr_dataset_long_report2.py [--step 60000]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abr_dataset_long_report as R

OUT, NAMES, LABELS, COLORS = R.OUT, R.NAMES, R.LABELS, R.COLORS
INK, MUTED, GRID = R.INK, R.MUTED, R.GRID
SHORT = {"A_current": "A", "B_calibrated": "B", "C_richer": "C", "D_templates": "D", "E_mixed": "E"}


def setup():
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                         "grid.color": GRID, "grid.linewidth": .9, "axes.axisbelow": True,
                         "xtick.major.size": 0, "ytick.major.size": 0})


def legend(fig, y=-.01):
    h = [plt.Line2D([], [], marker="o", lw=2.4, ms=8, color=COLORS[n], mec="white", label=LABELS[n]) for n in NAMES]
    h.append(plt.Line2D([], [], color=INK, ls=(0, (4, 2)), lw=1.6, label="predicting zeros"))
    fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, fontsize=10, bbox_to_anchor=(.5, y),
               columnspacing=1.4, handletextpad=.5)


def line(ax, x, y, color, lo=None, hi=None):
    if lo is not None:
        ax.fill_between(x, lo, hi, color=color, alpha=.13, lw=0)
    ax.plot(x, y, "-o", color=color, lw=2.6, ms=8, mec="white", mew=1.8, zorder=3)


def fig_rmse(step):
    syn = [r for r in R.read(OUT / "synthetic_eval.csv") if int(float(r["step"])) == step]
    real = [r for r in R.read(OUT / "real_eval.csv") if int(float(r["step"])) == step]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [4, 5]}, layout="constrained")
    levels = R.SYN_LEVELS
    x = np.arange(len(levels))
    for n in NAMES:
        st = [R.boot([float(r["rmse_uv"]) for r in syn if r["dataset"] == n and r["level"] == k]) for k, _ in levels]
        line(a, x, [s[0] for s in st], COLORS[n])
    zero = [np.mean([float(r["zero_rmse_uv"]) for r in syn if r["level"] == k]) for k, _ in levels]
    a.plot(x, zero, color=INK, ls=(0, (4, 2)), lw=1.8, zorder=2)
    a.set_xticks(x, [l for _, l in levels])
    a.set_title("Known synthetic ABRs, realistic EEG noise", loc="left", fontsize=12, fontweight="bold")
    a.set_xlabel("equivalent recording length")
    a.set_ylabel("RMSE of reconstructed ABR (µV)")
    trials = sorted({int(float(r["trials"])) for r in real})
    secs = {k: next(float(r["seconds"]) for r in real if int(float(r["trials"])) == k) for k in trials}
    names_x = [f"{secs[k]:.0f} s" if secs[k] < 120 else f"{secs[k] / 60:.0f} min" for k in trials]
    xr = np.arange(len(trials))
    for n in NAMES:
        y = [next(float(r["rmse_uv"]) for r in real if r["dataset"] == n and int(float(r["trials"])) == k) for k in trials]
        line(b, xr, y, COLORS[n])
    z = next(float(r["zero_rmse_uv"]) for r in real)
    b.plot(xr, [z] * len(xr), color=INK, ls=(0, (4, 2)), lw=1.8, zorder=2)
    b.set_xticks(xr, names_x)
    b.set_title("Real recorded EEG, reference from other trials", loc="left", fontsize=12, fontweight="bold")
    b.set_xlabel("amount of real EEG used")
    lo = min(a.get_ylim()[0], b.get_ylim()[0])
    for ax in (a, b):
        ax.set_ylim(0.005, 0.0235)
    legend(fig, y=-.07)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"rmse_comparison.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_steps():
    syn, real = R.read(OUT / "synthetic_eval.csv"), R.read(OUT / "real_eval.csv")
    kmax = max(int(float(r["trials"])) for r in real)
    panels = [("syn", "9min", "Synthetic EEG, ≈9 min"), ("syn", "50s", "Synthetic EEG, 50 s"),
              ("real", kmax, f"Real EEG, {kmax * 8.8 / 60:.0f} min")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True, layout="constrained")
    for ax, (kind, sel, title) in zip(axes, panels):
        ax.axhline(1, color=INK, ls=(0, (4, 2)), lw=1.8, zorder=2)
        for n in NAMES:
            rows = [r for r in (syn if kind == "syn" else real)
                    if r["dataset"] == n and (r["level"] == sel if kind == "syn" else int(float(r["trials"])) == sel)]
            steps = sorted({int(float(r["step"])) for r in rows})
            y = [np.mean([float(r["rmse_uv"]) / float(r["zero_rmse_uv"]) for r in rows if int(float(r["step"])) == s]) for s in steps]
            ax.plot(steps, y, "-o", color=COLORS[n], lw=2.6, ms=8, mec="white", mew=1.8, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks([1000, 5000, 20000, 60000], ["1k", "5k", "20k", "60k"])
        ax.minorticks_off()
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.set_xlabel("training updates")
    axes[0].set_ylabel("RMSE ÷ RMSE of predicting zeros")
    axes[0].set_ylim(.45, 1.28)
    fig.suptitle("Error over training", x=.01, ha="left",
                 fontsize=13.5, fontweight="bold")
    legend(fig, y=-.09)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"training_steps.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, default=60000)
    setup()
    fig_rmse(p.parse_args().step)
    fig_steps()
