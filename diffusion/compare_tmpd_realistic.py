"""DPS vs TMPD on the realistic-EEG test (real pulse timings + recorded quiet EEG), with spectral whitening.

Same split as experiments/realistic_eeg_whitening.py: validation subject exp302 (tuning only), test exp304.
Whitening weights come from the validation subject's quiet EEG only; after whitening the noise is treated as
white with std sigma_w, measured on the validation noise of the same condition.

    PYTHONPATH=<integrated root>:<integrated root>/experiments \
      $GPU/.venv/bin/python -m diffusion.compare_tmpd_realistic --checkpoint <unet .pt> [--no-whiten]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import welch

import realistic_eeg as data
from diffusion.compare_tmpd import SCALE, load_leo_model, metrics, run
from data.synthetic import generate_responses

CONDITIONS = ["real_quiet_half", "real_quiet_native", "real_quiet_double"]
GRIDS = {"dps": [1, 3, 10, 30, 100, 300], "tmpd": [1, 2, 4, 8], "tmpd_diag": [1, 2, 4, 8]}


def spectral_weights(noise):
    f, p = welch(noise, fs=data.FS, nperseg=1000, noverlap=500, axis=1)
    p = p.mean(0)
    target = np.fft.rfftfreq(data.N, 1 / data.FS)
    psd = np.interp(target, f, p)
    band = (target >= 30) & (target <= 2000)
    floor = float(np.quantile(psd[band], .1))
    w = np.zeros_like(psd)
    w[band] = 1 / np.sqrt(np.maximum(psd[band], floor))
    w[band] /= np.sqrt(np.mean(w[band] ** 2))
    return w


def apply(obs, w):
    out = dict(obs)
    out["matrix"] = np.fft.irfft(np.fft.rfft(obs["matrix"], axis=0) * w[:, None], n=data.N, axis=0)
    out["eeg"] = np.fft.irfft(np.fft.rfft(obs["eeg"], axis=1) * w[None, :], n=data.N, axis=1)
    out["noise"] = np.fft.irfft(np.fft.rfft(obs["noise"], axis=1) * w[None, :], n=data.N, axis=1)
    return out


def wiener(obs, sigma, train):
    cov = np.cov(train.T) + 1e-10 * np.eye(256)
    inv_cov, mu, A = np.linalg.inv(cov), train.mean(0), obs["matrix"]
    return np.linalg.solve(A.T @ A / sigma ** 2 + inv_cov, A.T @ obs["eeg"].T / sigma ** 2 + (inv_cov @ mu)[:, None]).T


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--val-samples", type=int, default=2)
    p.add_argument("--jacobian-every", type=int, default=4)
    p.add_argument("--no-whiten", action="store_true", help="ablation: treat the coloured noise as white")
    p.add_argument("--out", default="tmpd_realistic.json")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_leo_model(args.checkpoint, device)
    val, _, _ = data.build("sub-exp302", 8, 97501, 815001)
    test, _, _ = data.build("sub-exp304", 10, 97512, 815012)
    w = spectral_weights(val["real_quiet_native"]["noise"])
    if args.no_whiten:
        w = np.ones_like(w)
    train = generate_responses(20_000, 5000)[0].astype(np.float64) * SCALE
    grids = {m: ([g[len(g) // 2]] if args.quick else g) for m, g in GRIDS.items()}
    results = {}
    for condition in CONDITIONS[:1] if args.quick else CONDITIONS:
        v, t = apply(val[condition], w), apply(test[condition], w)
        sigma = float(np.sqrt(np.mean(v["noise"] ** 2)))  # validation noise level only
        row = {"sigma_w": sigma, "wiener": metrics(wiener(t, sigma, train), t["truth"])}
        print(f"{condition}: sigma_w {sigma:.4g}  wiener RMSE {row['wiener'][0]:.5f}  SNR {row['wiener'][1]:.2f} dB", flush=True)
        for m, grid in grids.items():
            t0 = time.time()
            kw = {} if m == "dps" else {"jacobian_every": args.jacobian_every}
            best = min(grid, key=lambda z: metrics(run(model, v["eeg"], v["matrix"], sigma, m, z,
                                                      args.val_samples, 1, **kw).mean(1), v["truth"])[0])
            est = run(model, t["eeg"], t["matrix"], sigma, m, best, args.samples, 0, **kw)
            row[m] = metrics(est.mean(1), t["truth"])
            row[m + " zeta"] = best
            row[m + " single-sample RMSE"] = metrics(est[:, 0], t["truth"])[0]
            print(f"{condition}: {m:10s} zeta {best:<6.3g} RMSE {row[m][0]:.5f}  SNR {row[m][1]:6.2f} dB  "
                  f"({time.time() - t0:.0f}s)", flush=True)
        results[condition] = row
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
