"""DPS guidance sweep for one saved checkpoint. Nothing is trained.

Run from ABR-Deconv:
    python -m diffusion.guidance_sweep checkpoints/unet.pt

For each noise level, runs DPS at every guidance value on 12 tuning recordings and on the
12 test recordings, prints the RMSE of both, and saves a plot. The guidance to use is the
one with the lowest RMSE on the tuning recordings.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from data.synthetic import NOISE_UV, test_recordings
from diffusion.dps import dps, load

GRID = 10 ** np.arange(0.5, 3.01, 0.125)  # 3.16 to 1000, 8 values per decade


def rmse(network, model, scale, recordings, noise_uv, guidance):
    """RMSE in uV of the mean of 32 samples, averaged over the recordings."""
    truth, matrix, eeg = recordings
    estimate = dps(network, model, scale, eeg[noise_uv], matrix, noise_uv, guidance).mean(1)
    return float(np.sqrt(np.mean((estimate - truth) ** 2, axis=-1)).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    network, model, scale = load(args.checkpoint, "cuda" if torch.cuda.is_available() else "cpu")

    tuning = test_recordings(waveform_seed=90423, noise_seed=2000)
    test = test_recordings()

    fig, axes = plt.subplots(1, len(NOISE_UV), figsize=(12, 3.5))
    for ax, noise_uv in zip(axes, NOISE_UV):
        print(f"noise {noise_uv} uV")
        print("  guidance   tuning RMSE   test RMSE")
        tuning_errors, test_errors = [], []
        for guidance in GRID:
            tuning_errors.append(rmse(network, model, scale, tuning, noise_uv, guidance))
            test_errors.append(rmse(network, model, scale, test, noise_uv, guidance))
            print(f"  {guidance:8.2f}   {tuning_errors[-1]:.5f}       {test_errors[-1]:.5f}")
        best = int(np.nanargmin(tuning_errors))
        print(f"  lowest on tuning recordings: guidance {GRID[best]:.2f}, test RMSE {test_errors[best]:.5f}")

        ax.plot(GRID, tuning_errors, marker=".", label="tuning recordings")
        ax.plot(GRID, test_errors, marker=".", label="test recordings")
        ax.axvline(GRID[best], color="gray", linestyle="--", label="lowest on tuning recordings")
        ax.set(xscale="log", xlabel="guidance", title=f"noise {noise_uv} uV")
        lowest = np.nanmin(tuning_errors + test_errors)
        ax.set_ylim(0.9 * lowest, 3 * lowest)
    axes[0].set_ylabel("RMSE (uV)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(f"figs/guidance_sweep_{Path(args.checkpoint).stem}.png", dpi=130)


if __name__ == "__main__":
    main()
