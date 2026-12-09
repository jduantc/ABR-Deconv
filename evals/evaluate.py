"""Evaluate unguided ABR diffusion draws with MMD, waveform summaries, and
nearest-training RMSE for generated and held-out waveforms.

Uses checkpoint from checkpoints/unet.pt and saves/loads draws from 
../abr_prior_samples.npy. Can change path with "checkpoint_path" variable

Run from ABR-Deconv:
    python -m evals.evaluate                           # Evaluate saved draws.
    python -m evals.evaluate --new-samples 128 --save  # Generate and save draws.
    python -m evals.evaluate --plot                    # Plot draws and reference.
"""

import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

from diffusion.dps import dps, load
from data.synthetic import TIME_MS, waveforms_uv
from evals.metrics import mmd, wave_summary, closest_trainwave


def plot_samples(generated, reference):
    fig, axes = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(9, 7))
    for ax, samples, title in zip(axes, (generated, reference), ("Generated draws", "Training reference")):
        ax.plot(TIME_MS, samples.T, color="tab:blue", alpha=0.2, linewidth=1)
        ax.plot(TIME_MS, samples.mean(axis=0), color="navy", linewidth=2, label="Mean")
        ax.axvline(0, color="gray", linestyle="--", linewidth=1, label="Stimulus onset")
        ax.set(title=title, ylabel="Amplitude (µV)")
        ax.legend()
    axes[-1].set_xlabel("Time relative to stimulus (ms)")
    fig.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-samples", type=int, default=None)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    # generate samples from the trained model (or load previously saved samples)
    if args.new_samples is not None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        checkpoint_path = "checkpoints/unet.pt"
        network, model, scale = load(checkpoint_path, device)

        # generate unguided samples from the model
        samples = dps(
            network, model, scale,
            eeg_uv=np.zeros((1, 1)), matrix=np.zeros((1, 256)),
            noise_uv=1.0, guidance=0.0, samples=args.new_samples, seed=0,
        )

        # save samples
        if args.save: np.save("../abr_prior_samples.npy", samples)

    else:
        samples = np.load("../abr_prior_samples.npy") 

    generated = samples[0] if samples.ndim == 3 else samples
    n = len(generated)

    # generate the exact training set used and select reference sample
    train_uv = waveforms_uv(20_000, 5000)
    rng = np.random.default_rng(123)
    calibration = rng.choice(train_uv, 512, replace=False)
    blur = torch.pdist(torch.from_numpy(calibration)).median().item()
    reference = rng.choice(train_uv, n)

    # compute MMD^2 for the reference vs reference and generated vs reference
    baseline = [mmd(rng.choice(train_uv, n), reference, blur=blur) for _ in range(5)]
    model_score = mmd(generated, reference, blur=blur)
    
    print(f"Prior evaluation ({n} draws per set, Gaussian bandwidth {blur:.4g} uV)")
    print(f"Model vs. training reference MMD^2: {model_score:.6g}")
    print(f"Reference vs. reference MMD^2 (5 runs): {np.mean(baseline):.6g} mean "
          f"[{min(baseline):.6g}, {max(baseline):.6g}] range")

    for name, waveforms in (("Model", generated), ("Reference", reference)):
        flat, peaks, latencies = wave_summary(waveforms, TIME_MS)
        print(f"{name} near-flat (absolute peak < 0.01 uV): {flat:.1%}")
        if peaks is not None:
            print(f"  Non-flat p10/median/p90: peak {peaks.round(4)} uV, latency {latencies.round(2)} ms")

    # plot to compared the generated vs reference waves
    if args.plot: plot_samples(generated, reference)

    # check overfitting with difference between generated and training set
    held_out = waveforms_uv(n, 65)
    for name, draws in [("Generated", generated), ("Held out", held_out)]:
        non_flat = np.abs(draws).max(axis=1) >= 0.01
        _, rmse_uv = closest_trainwave(draws[non_flat], train_uv)
        if rmse_uv.size:
            print(name, "p10 / median / p90 RMSE (µV):",
                np.percentile(rmse_uv, [10, 50, 90]))


if __name__ == "__main__":
    main()
