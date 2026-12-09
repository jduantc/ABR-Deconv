"""Figures and tables for results/abr_dataset_long.

 rmse_comparison   RMSE of every training dataset: recovery of known synthetic ABRs (4 recording lengths) and
                   reconstruction from real EEG (5 recording lengths), each next to the predict-zeros baseline.
 waveforms         one reconstructed waveform per dataset: from synthetic EEG vs its truth (top), and from real
                   EEG vs the reference estimated from other trials (bottom).
 training_steps    RMSE against training update.

    python experiments/abr_dataset_long_report.py [--step 60000]
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[0] / "results/abr_dataset_long"
NAMES = ["A_current", "B_calibrated", "C_richer", "D_templates", "E_mixed"]
LABELS = {"A_current": "A  analytic generator", "B_calibrated": "B  analytic, scaled to real peak",
          "C_richer": "C  five-component synthetic", "D_templates": "D  real exp301 reference",
          "E_mixed": "E  half C, half D"}
COLORS = dict(zip(NAMES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SYN_LEVELS = [("0.5s", "0.5 s"), ("5s", "5 s"), ("50s", "50 s"), ("9min", "≈9 min")]
rng = np.random.default_rng(0)


def read(path):
    return list(csv.DictReader(open(path))) if Path(path).exists() else []


def boot(v, draws=3000):
    v = np.asarray(v, float)
    m = [rng.choice(v, len(v)).mean() for _ in range(draws)]
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def style():
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})


def dots(ax, groups, series, color_of, label_of, zero_of):
    """groups: x labels; series: names; values via callbacks returning (mean, lo, hi) per (series, group)."""
    k = len(series)
    for gi, g in enumerate(groups):
        z = zero_of(g)
        if z is not None:
            ax.plot([gi - .42, gi + .42], [z, z], color=INK, lw=1.4, ls=(0, (4, 2)), zorder=1)
        for si, s in enumerate(series):
            r = label_of(s, g)
            if r is None:
                continue
            x = gi + (si - (k - 1) / 2) * .14
            ax.plot([x, x], [r[1], r[2]], color=color_of[s], lw=2.2, solid_capstyle="round")
            ax.plot(x, r[0], "o", ms=8, color=color_of[s], mec="white", mew=1.6, zorder=3)
    ax.set_xticks(range(len(groups)), [g for g in groups])
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)


def main(step):
    style()
    syn = [r for r in read(OUT / "synthetic_eval.csv") if int(float(r["step"])) == step]
    real = [r for r in read(OUT / "real_eval.csv") if int(float(r["step"])) == step]
    names = [n for n in NAMES if any(r["dataset"] == n for r in syn + real)]

    # ---- Figure 1: RMSE comparison
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [4, 5]}, layout="constrained")
    def syn_stat(s, lv):
        v = [float(r["rmse_uv"]) for r in syn if r["dataset"] == s and r["level"] == lv]
        return boot(v) if v else None
    def syn_zero(lv):
        v = [float(r["zero_rmse_uv"]) for r in syn if r["level"] == lv]
        return float(np.mean(v)) if v else None
    dots(a, [l for _, l in SYN_LEVELS], names, COLORS,
         lambda s, g: syn_stat(s, dict((l, k) for k, l in SYN_LEVELS)[g]), lambda g: syn_zero(dict((l, k) for k, l in SYN_LEVELS)[g]))
    a.set_title("Recovering known synthetic ABRs from realistic EEG", loc="left", fontsize=11, fontweight="bold")
    a.set_xlabel("Equivalent recording length")
    a.set_ylabel("RMSE of reconstructed ABR (µV)")
    counts = sorted({int(float(r["trials"])) for r in real})
    secs = {int(float(r["trials"])): float(r["seconds"]) for r in real}
    glabel = lambda k: f"{secs[k]:.0f} s" if secs[k] < 120 else f"{secs[k] / 60:.0f} min"
    def real_stat(s, g):
        k = next(c for c in counts if glabel(c) == g)
        v = [float(r["rmse_uv"]) for r in real if r["dataset"] == s and int(float(r["trials"])) == k]
        return (v[0], v[0], v[0]) if v else None
    def real_zero(g):
        v = [float(r["zero_rmse_uv"]) for r in real]
        return v[0] if v else None
    dots(b, [glabel(k) for k in counts], names, COLORS, real_stat, real_zero)
    b.set_title("Reconstructing from real recorded EEG (reference from other trials)", loc="left", fontsize=11, fontweight="bold")
    b.set_xlabel("Real EEG used")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=COLORS[n], label=LABELS[n]) for n in names]
    handles.append(plt.Line2D([], [], color=INK, ls=(0, (4, 2)), lw=1.4, label="predicting zeros"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(f"DPS reconstruction RMSE by training dataset (UNet, step {step:,}). Lower is better; below the dashed line beats zeros",
                 x=.01, ha="left", fontsize=12.5, fontweight="bold")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"rmse_comparison.{ext}", dpi=200)
    plt.close(fig)

    # ---- Figure 2: one waveform per dataset
    sp, rp = OUT / "synthetic_predictions.npz", OUT / "real_predictions.npz"
    if sp.exists() and rp.exists():
        S, R = np.load(sp, allow_pickle=True), np.load(rp)
        t = (np.arange(256) - 50) / 10
        labels = S["labels"]
        record = int(np.flatnonzero(labels == "real_ref")[0])
        level, k = "9min", max(counts)
        fig, axes = plt.subplots(2, len(names), figsize=(3.0 * len(names) + 1, 6.4), sharex=True, layout="constrained")
        axes = np.atleast_2d(axes).reshape(2, -1)
        for j, n in enumerate(names):
            key = f"{n}|{step}|{level}"
            if key in S:
                ax = axes[0, j]
                ax.plot(t, S["truth"][record], color=INK, lw=2, label="true ABR")
                ax.plot(t, S[key][record], color=COLORS[n], lw=2, label="reconstruction")
            key = f"{n}|{step}|{k}"
            if key in R:
                ax = axes[1, j]
                ax.plot(t, R["reference"], color=INK, lw=2, label="reference from other trials")
                ax.plot(t, R[key], color=COLORS[n], lw=2, label="reconstruction from real EEG")
            axes[0, j].set_title(LABELS[n], fontsize=9.5, loc="left")
            for i in range(2):
                axes[i, j].axhline(0, color=GRID, lw=1)
                axes[i, j].set_xlim(-2, 15)
            axes[1, j].set_xlabel("time after pulse (ms)")
        axes[0, 0].set_ylabel("synthetic EEG (≈9 min)\nABR (µV)")
        axes[1, 0].set_ylabel(f"real EEG ({secs[k] / 60:.0f} min)\nABR (µV)")
        for row in (0, 1):
            ymax = max(abs(ax_.get_ylim()[0]) for ax_ in axes[row]), max(ax_.get_ylim()[1] for ax_ in axes[row])
            for ax_ in axes[row]:
                ax_.set_ylim(-ymax[0], ymax[1])
        axes[0, 0].legend(frameon=False, fontsize=8.5, loc="lower right")
        axes[1, 0].legend(frameon=False, fontsize=8.5, loc="lower right")
        fig.suptitle("Reconstructed waveform from each training dataset: synthetic EEG (top) and real EEG (bottom)",
                     x=.01, ha="left", fontsize=12.5, fontweight="bold")
        for ext in ("png", "pdf", "svg"):
            fig.savefig(OUT / f"waveforms.{ext}", dpi=200)
        plt.close(fig)

    # ---- Figure 3: training steps
    syn_all, real_all = read(OUT / "synthetic_eval.csv"), read(OUT / "real_eval.csv")
    if syn_all or real_all:
        panels = [("synthetic", "9min", "Synthetic EEG, ≈9 min"), ("synthetic", "50s", "Synthetic EEG, 50 s"),
                  ("real", max(counts) if counts else 0, "Real EEG, longest")]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
        for ax, (kind, sel, title) in zip(axes, panels):
            zero = None
            for n in NAMES:
                if kind == "synthetic":
                    rows = [r for r in syn_all if r["dataset"] == n and r["level"] == sel]
                else:
                    rows = [r for r in real_all if r["dataset"] == n and int(float(r["trials"])) == sel]
                steps = sorted({int(float(r["step"])) for r in rows})
                if not steps:
                    continue
                ys = [np.mean([float(r["rmse_uv"]) for r in rows if int(float(r["step"])) == s]) for s in steps]
                zero = np.mean([float(r["zero_rmse_uv"]) for r in rows])
                ax.plot(steps, ys, "-o", color=COLORS[n], lw=2.2, ms=7, mec="white", mew=1.4, label=LABELS[n])
            if zero is not None:
                ax.axhline(zero, color=INK, lw=1.4, ls=(0, (4, 2)))
            ax.set_xscale("log")
            ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
            ax.set_xlabel("training updates")
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color=GRID, lw=.8)
        axes[0].set_ylabel("RMSE (µV)")
        axes[0].legend(frameon=False, fontsize=8.5)
        fig.suptitle("RMSE over training (dashed line = predicting zeros)", x=.01, ha="left", fontsize=12.5, fontweight="bold")
        for ext in ("png", "pdf", "svg"):
            fig.savefig(OUT / f"training_steps.{ext}", dpi=200)
        plt.close(fig)

    # ---- tables
    lines = ["| dataset | truth set | length | RMSE µV [95% CI over records] | zeros µV | guidance |", "|---|---|---|---|---|---|"]
    for n in names:
        for lv, ll in SYN_LEVELS:
            for ts in ("all", "A_current", "B_calibrated", "C_richer", "real_ref"):
                rows = [r for r in syn if r["dataset"] == n and r["level"] == lv and (ts == "all" or r["truth_set"] == ts)]
                if rows:
                    m, lo, hi = boot([float(r["rmse_uv"]) for r in rows])
                    lines.append(f"| {n} | {ts} | {ll} | {m:.5f} [{lo:.5f}, {hi:.5f}] | {np.mean([float(r['zero_rmse_uv']) for r in rows]):.5f} | {rows[0]['guidance']} |")
        for k in counts:
            r = next((r for r in real if r["dataset"] == n and int(float(r["trials"])) == k), None)
            if r:
                lines.append(f"| {n} | real EEG | {glabel(k)} | {float(r['rmse_uv']):.5f} | {float(r['zero_rmse_uv']):.5f} | {r['guidance']} |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, default=60000)
    main(p.parse_args().step)
