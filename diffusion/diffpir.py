"""DiffPIR (Zhu et al. 2023, "Denoising Diffusion Models for Plug-and-Play Image Restoration")
for one saved checkpoint. Nothing is trained.

Run from ABR-Deconv:
    python -m diffusion.diffpir checkpoints/unet.pt

Model: eeg = matrix @ waveform + white noise with standard deviation noise_uv.
The network works on x = waveform / scale, so the model in x is eeg = A x + noise, A = scale * matrix.

One step at noise level t, going from x_t to x_(t-1):

  1. Denoise.     x0 = the network's estimate of the clean x given x_t.

  2. Data step.   Pull x0 towards the EEG:
                      x0_data = argmin_x  |eeg - A x|^2 / noise_uv^2  +  rho_t |x - x0|^2
                      rho_t   = lam * alpha_bar_t / (1 - alpha_bar_t)
                  The model is linear, so this has a closed form:
                      x0_data = (A'A / noise_uv^2 + rho_t I)^-1 (A'eeg / noise_uv^2 + rho_t x0)
                  rho_t is small at high noise levels (the EEG decides) and large at low
                  noise levels (the network decides). A larger lam trusts the network more.

  3. Add noise.   noise_hat = (x_t - sqrt(alpha_bar_t) x0_data) / sqrt(1 - alpha_bar_t)
                  x_(t-1)   = sqrt(alpha_bar_(t-1)) x0_data
                              + sqrt(1 - alpha_bar_(t-1)) (sqrt(1 - zeta) noise_hat + sqrt(zeta) new_noise)
                  zeta = 0 keeps the noise implied by x_t, zeta = 1 replaces it with new noise.

The last step returns x0_data. Unlike DPS, no gradient goes through the network.
It uses the same noise levels as DPS (diffusion/schedule.py), so the same number of network calls.
"""

import argparse

import numpy as np
import torch

from data.synthetic import NOISE_UV, test_recordings
from diffusion.dps import load
from diffusion.schedule import predict_clean, schedule

LAMBDAS = 10 ** np.arange(-1, 1.01, 0.25)  # 0.1 to 10


@torch.no_grad()
def diffpir(network, model, scale, eeg_uv, matrix, noise_uv, lam=1.0, zeta=1.0, samples=32, seed=0):
    """eeg_uv (recordings, time) in uV, matrix (time, 256), noise_uv the noise standard deviation.
    Returns (recordings, samples, 256) in uV."""
    device = next(model.parameters()).device
    alpha_bar, levels = schedule(network)
    alpha_bar, levels = alpha_bar.to(device), levels.to(device)
    A = scale * torch.as_tensor(matrix, dtype=torch.float64, device=device)
    eeg = torch.as_tensor(eeg_uv, dtype=torch.float64, device=device).repeat_interleave(samples, dim=0)
    AtA = A.T @ A / noise_uv ** 2
    Aty = eeg @ A / noise_uv ** 2
    identity = torch.eye(A.shape[1], dtype=torch.float64, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    current = torch.randn((len(eeg), A.shape[1]), device=device, generator=generator)

    for k in range(len(levels) - 1, -1, -1):
        t = levels[k]
        a = alpha_bar[t]

        # 1. Denoise.
        clean = predict_clean(network, model, current, t.expand(len(current)), alpha_bar)

        # 2. Data step.
        rho = lam * a / (1 - a)
        clean = torch.linalg.solve(AtA + rho * identity, (Aty + rho * clean.double()).T).T.float()
        if k == 0:
            break

        # 3. Add noise.
        previous_a = alpha_bar[levels[k - 1]]
        noise_hat = (current - a.sqrt() * clean) / (1 - a).sqrt()
        new_noise = torch.randn(current.shape, device=device, generator=generator)
        current = previous_a.sqrt() * clean
        current = current + (1 - previous_a).sqrt() * (np.sqrt(1 - zeta) * noise_hat + np.sqrt(zeta) * new_noise)

    return (clean * scale).view(-1, samples, A.shape[1]).cpu().numpy()


def rmse(network, model, scale, recordings, noise_uv, lam):
    """RMSE in uV of the mean of 32 samples, averaged over the recordings."""
    truth, matrix, eeg = recordings
    estimate = diffpir(network, model, scale, eeg[noise_uv], matrix, noise_uv, lam).mean(1)
    return float(np.sqrt(np.mean((estimate - truth) ** 2, axis=-1)).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    network, model, scale = load(args.checkpoint, "cuda" if torch.cuda.is_available() else "cpu")

    # lam is picked on the tuning recordings and scored on the test recordings.
    tuning = test_recordings(waveform_seed=90423, noise_seed=2000)
    test = test_recordings()
    for noise_uv in NOISE_UV:
        print(f"noise {noise_uv} uV")
        print("  lambda   tuning RMSE   test RMSE")
        tuning_errors, test_errors = [], []
        for lam in LAMBDAS:
            tuning_errors.append(rmse(network, model, scale, tuning, noise_uv, lam))
            test_errors.append(rmse(network, model, scale, test, noise_uv, lam))
            print(f"  {lam:6.2f}   {tuning_errors[-1]:.5f}       {test_errors[-1]:.5f}")
        best = int(np.nanargmin(tuning_errors))
        print(f"  lowest on tuning recordings: lambda {LAMBDAS[best]:.2f}, test RMSE {test_errors[best]:.5f}")


if __name__ == "__main__":
    main()
