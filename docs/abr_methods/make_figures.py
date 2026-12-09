"""Build the vector figures for the ABR methods write-up."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LEO = HERE.parents[1]
sys.path.insert(0, str(LEO))
from data.abr_waveforms import AMPLITUDE_SCALE_UV, TIME_MS, generate_responses
from diffusion.abr_schedule import cosine_schedule

OUT = HERE / "figures"
INK = "#263346"
TEAL = "#096E70"
COPPER = "#AB4E27"
BLUE = "#3B5683"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#A7B2BE", "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": "white", "pdf.fonttype": 42,
})


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def grid(ax):
    ax.grid(axis="y", color="#E4EAF0", lw=.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=.6)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


def architecture_curves(rows):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.4), layout="constrained")
    steps = sorted({int(row["updates"]) for row in rows})
    ticks = [12000, 25000, 50000, 100000, 200000, 300000]
    for ax, metric, title in zip(
        axes, ("denoising_rmse_uv", "reconstruction_rmse_uv"),
        ("Denoising a noisy ABR", "Reconstructing from simulated EEG"),
    ):
        for key, label, color, marker in (
            ("mlp", "MLP", BLUE, "s"),
            ("unet", "U-Net", COPPER, "^"),
            ("diffwave_m", "DiffWave-M", TEAL, "o"),
        ):
            values = np.array([
                [1000 * float(r[metric]) for r in rows if r["model"] == key and int(r["updates"]) == step]
                for step in steps
            ])
            ax.plot(steps, values.mean(axis=1), color=color, marker=marker, ms=4, lw=1.6, label=label)
        ax.set(xscale="log", title=title, xlabel="Optimizer updates", ylabel="RMSE (nV)")
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.set_xticklabels([f"{t//1000}k" for t in ticks], fontsize=8)
        ax.minorticks_off()
        grid(ax)
    axes[0].legend(frameon=False, loc="upper right", fontsize=8)
    save(fig, "architecture_curves")


def diffusion_noise(clean, scale):
    alpha = cosine_schedule().numpy()
    noise = np.random.default_rng(814).normal(size=len(clean))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.53), sharey=True, layout="constrained")
    for ax, t in zip(axes, (10, 90, 180)):
        noisy = np.sqrt(alpha[t]) * clean / scale + np.sqrt(1-alpha[t]) * noise
        ax.plot(TIME_MS, noisy, color=TEAL, lw=1)
        ax.set(title=rf"$t={t}$   |   $\bar{{\alpha}}_t={alpha[t]:.2f}$",
               xlabel="Time from pulse (ms)", xlim=(-5, 20.5), xticks=[-5, 0, 10, 20])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
        grid(ax)
    axes[0].set_ylabel("Model units")
    save(fig, "diffusion_noise")


def generated_responses(bank):
    fig, ax = plt.subplots(figsize=(7.1, 1.85), layout="constrained")
    ax.axvline(0, color="#8F9BAB", lw=.75, ls=":")
    for waveform in bank[1:21]:
        ax.plot(TIME_MS, waveform, color=TEAL, alpha=.19, lw=.9)
    ax.plot(TIME_MS, bank[0], color=TEAL, lw=1.7)
    ax.set(xlabel="Time from pulse (ms)", ylabel="ABR (µV)", xlim=(-5, 20.5),
           xticks=[-5, 0, 5, 10, 15, 20])
    grid(ax)
    save(fig, "synthetic_abrs")


def noise_benchmark(rows):
    labels = [
        ("calibrated_white_5", "RMS-matched\nwhite noise"),
        ("recorded_white_model_5", "Recorded background\nwhite noise model"),
        ("recorded_colored_model_5", "Recorded background\nspectrum weighted"),
    ]
    scores = {(r["group"], r["method"]): 1000 * float(r["mean_abr_rmse_uv"]) for r in rows}
    fig, ax = plt.subplots(figsize=(7.1, 2.12), layout="constrained")
    x = np.arange(len(labels))
    for offset, method, name, color in [(-.16, "dps", "DiffWave DPS", TEAL), (.16, "wiener", "Wiener", COPPER)]:
        bars = ax.bar(x + offset, [scores[k, method] for k, _ in labels], width=.30, color=color, label=name)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, color=INK, padding=2)
    ax.set(xticks=x, xticklabels=[label for _, label in labels], ylabel="ABR RMSE (nV)", ylim=(0, 38))
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
    grid(ax)
    save(fig, "background_benchmark")



def diffwave_path():
    fig, ax = plt.subplots(figsize=(7.1, 1.53), layout="constrained")
    ax.set(xlim=(0, 7.1), ylim=(0, 1.58))
    ax.set_axis_off()
    box = dict(boxstyle="round,pad=.38,rounding_size=.13", ec="#ADBAC7", fc="#F3F6F9", lw=.85)
    highlight = dict(boxstyle="round,pad=.42,rounding_size=.13", ec=TEAL, fc="#E7F5F2", lw=.9)
    blocks = [
        (.70, "Noisy ABR +\nsample times"),
        (2.03, "1×1 input\nprojection"),
        (3.45, "12 gated\nresidual blocks"),
        (4.94, "Sum the\nskip outputs"),
        (6.34, "1×1 readout\nto $\\hat v$"),
    ]
    for pos, label in blocks:
        ax.text(pos, .60, label, ha="center", va="center", fontsize=9.4,
                bbox=highlight if pos == 3.45 else box)
    arrow = dict(arrowstyle="-|>", color="#65778D", lw=1.05, mutation_scale=10)
    for left, right in [(1.26, 1.58), (2.49, 2.85), (4.07, 4.46), (5.43, 5.79)]:
        ax.annotate("", (right, .60), (left, .60), arrowprops=arrow)
    ax.text(3.45, 1.49, "Diffusion step → learned embedding", ha="center", va="center", fontsize=9)
    ax.annotate("", (3.45, .90), (3.45, 1.33), arrowprops=arrow)
    ax.text(3.45, .12, "Dilation sequence 1, 2, 4, 8, 16, 32, repeated twice",
            ha="center", va="center", fontsize=8.5, color=INK)
    save(fig, "diffwave_path")


def plot_reconstructions(waves, panels, name, reference_label):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.95), sharey=True, layout="constrained")
    for ax, (group, case, title) in zip(axes, panels):
        prefix = f"{group}__{case}__"
        for key, label, color, ls in (
            ("target", reference_label, INK, "--"),
            ("dps", "DPS", TEAL, "-"),
            ("wiener", "Wiener", COPPER, "-"),
        ):
            ax.plot(TIME_MS, waves[prefix + key], label=label, color=color, ls=ls, lw=1.4)
        ax.axvline(0, color="#AAB6C3", lw=.65, ls=":")
        ax.set(title=title, xlim=(-5, 20.5), xticks=[-5, 0, 5, 10, 15, 20],
               xlabel="Time from pulse (ms)")
        grid(ax)
    axes[0].set_ylabel("ABR (µV)")
    axes[0].legend(frameon=False, loc="upper right", fontsize=7.6, handlelength=2)
    save(fig, name)


def heldout_prediction(rows):
    observed = {(row["group"], row["case"], row["method"]): float(row["held_gain_nv2"])
                for row in rows if row["held_gain_nv2"]}
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.6), sharex=True, sharey=True,
                             layout="constrained")
    for ax, subject in zip(axes, ("sub-exp301", "sub-exp304")):
        for i, method, label, color in [(0, "dps", "DPS", TEAL), (1, "wiener", "Wiener", COPPER)]:
            for offset, design, fill in [
                (-.16, "real_joint_colored_300", True), (.16, "real_shuffle_300", False)
            ]:
                value = observed[design, subject, method]
                ax.barh(i + offset, value, height=.26, edgecolor=color,
                        facecolor=color if fill else "white", linewidth=1.05)
        ax.axvline(0, color=INK, lw=.85)
        ax.set(title=subject, xlim=(-400, 55), xlabel="Held-out prediction gain (nV²)")
        ax.grid(axis="x", color="#E4EAF0", lw=.65)
        ax.set_axisbelow(True)
    axes[0].set_yticks([0, 1], ["DPS", "Wiener"])
    axes[0].invert_yaxis()
    save(fig, "heldout_prediction")


def main():
    OUT.mkdir(exist_ok=True)
    long_run = LEO / "results/long_architecture_comparison"
    comparison = LEO / "results/eeg_method_comparison"
    architecture_curves(read_csv(long_run / "metrics.csv"))
    waveforms, zero = generate_responses(64, 5000)
    bank = waveforms[~zero] * AMPLITUDE_SCALE_UV
    diffusion_noise(bank[0], .019724719138286887)
    generated_responses(bank)
    noise_benchmark(read_csv(comparison / "summary.csv"))
    diffwave_path()
    with np.load(comparison / "predictions.npz") as waves:
        synthetic = [
            ("calibrated_white_5", "case04", "RMS-matched white noise"),
            ("recorded_colored_model_5", "case04", "Recorded background, weighted fit"),
        ]
        left, right = [f"{group}__{case}__target" for group, case, _ in synthetic]
        np.testing.assert_array_equal(waves[left], waves[right])
        plot_reconstructions(waves, synthetic, "synthetic_reconstructions", "True ABR")
        real = [("real_joint_colored_300", subject, subject)
                for subject in ("sub-exp301", "sub-exp304")]
        plot_reconstructions(waves, real, "real_reconstructions", "Independent reference")
    heldout_prediction(read_csv(comparison / "metrics.csv"))


if __name__ == "__main__":
    main()
