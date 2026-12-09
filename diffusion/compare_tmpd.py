"""Compare plain DPS, TMPD (full / diagonal covariance) and linear baselines on the synthetic test recordings.

Run from ABR-Deconv-integrated with the GPU-study venv:
    GPU=".../ABR-Deconv-GPU-Study/Leo"
    $GPU/.venv/bin/python -m diffusion.compare_tmpd --checkpoint $GPU/runs/comparison_16k/models/analytic_unet_17/step_16000.pt
Guidance strengths are tuned per method and noise level on separate validation recordings, never on the test set.
"""

import argparse
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

from data.synthetic import NOISE_UV, generate_responses, stimulus_matrix, test_recordings, SAMPLE_RATE, AMPLITUDE_SCALE_UV
from diffusion import tmpd

SCALE = AMPLITUDE_SCALE_UV  # model units are 0.1 uV


def load_leo_model(checkpoint, device):
    leo = Path(checkpoint).resolve().parents[4]
    sys.modules["data"] = types.SimpleNamespace(WAVEFORM_LENGTH=256)  # model.py only needs this constant
    spec = importlib.util.spec_from_file_location("leo_model", leo / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    del sys.modules["data"]
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = module.make_model(ck["architecture"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval().requires_grad_(False)


def recordings(waveform_seed, noise_seed, count=12):
    """Same construction as data.synthetic.test_recordings, on other seeds (for tuning)."""
    responses, is_zero = generate_responses(40, waveform_seed)
    truth = responses[~is_zero][:count].astype(np.float64) * SCALE
    _, matrix, _ = test_recordings(count=1)
    noise = np.array([np.random.default_rng(noise_seed + i).normal(size=matrix.shape[0]) for i in range(count)])
    return truth, matrix, {s: truth @ matrix.T + s * noise for s in NOISE_UV}


def metrics(estimate, truth):
    err = estimate - truth
    rmse = float(np.sqrt((err ** 2).mean(-1)).mean())
    live = (truth ** 2).sum(-1) > 0  # null-ABR control records have no signal power, so no SNR
    snr = float(10 * np.log10((truth[live] ** 2).sum(-1) / (err[live] ** 2).sum(-1)).mean())
    return rmse, snr


def linear_baselines(matrix):
    """Gaussian-prior MAP (Wiener) with the prior covariance estimated from training waveforms."""
    train = generate_responses(20_000, 5000)[0].astype(np.float64) * SCALE
    cov = np.cov(train.T) + 1e-10 * np.eye(256)
    mu = train.mean(0)
    AtA, inv_cov = matrix.T @ matrix, np.linalg.inv(cov)

    def wiener(eeg, sigma):
        return np.linalg.solve(AtA / sigma ** 2 + inv_cov, matrix.T @ eeg.T / sigma ** 2 + (inv_cov @ mu)[:, None]).T

    def ridge(eeg, lam):
        return np.linalg.solve(AtA + lam * np.eye(256), matrix.T @ eeg.T).T
    return wiener, ridge


def run(model, eeg, matrix, sigma, mode, zeta, samples, seed, **kw):
    out = tmpd.sample(model, eeg / SCALE, matrix, sigma / SCALE, mode=mode, zeta=zeta,
                      samples=samples, seed=seed, **kw)
    return out.cpu().numpy().astype(np.float64) * SCALE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--val-samples", type=int, default=4)
    p.add_argument("--jacobian-every", type=int, default=1)
    p.add_argument("--out", default="tmpd_results.json")
    p.add_argument("--quick", action="store_true", help="tiny grid, for a smoke test")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_leo_model(args.checkpoint, device)

    grids = {"dps": [10, 10 ** 1.5, 100, 10 ** 2.5, 1000], "tmpd": [0.25, 0.5, 1, 2, 4],
             "tmpd_diag": [0.25, 0.5, 1, 2, 4]}
    if args.quick:
        grids = {"dps": [100], "tmpd": [1], "tmpd_diag": [1]}
    methods = list(grids)

    vt, matrix, veeg = recordings(777, 4000)
    truth, _, eeg = test_recordings()
    wiener, ridge = linear_baselines(matrix)
    results = {}
    for sigma in NOISE_UV:
        row = {}
        # Linear baselines. Ridge lambda tuned on validation; Wiener knows the true noise level.
        lams = [1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]
        lam = min(lams, key=lambda l: metrics(ridge(veeg[sigma], l), vt)[0])
        row["ridge"] = metrics(ridge(eeg[sigma], lam), truth)
        row["wiener (Gaussian MAP)"] = metrics(wiener(eeg[sigma], sigma), truth)
        for m in methods:
            t0 = time.time()
            best = min(grids[m], key=lambda z: metrics(
                run(model, veeg[sigma], matrix, sigma, m, z, args.val_samples, 1,
                    **({} if m == "dps" else {"jacobian_every": args.jacobian_every})).mean(1), vt)[0])
            kw = {} if m == "dps" else {"jacobian_every": args.jacobian_every}
            est = run(model, eeg[sigma], matrix, sigma, m, best, args.samples, 0, **kw)
            mean_rmse, mean_snr = metrics(est.mean(1), truth)
            single_rmse, _ = metrics(est[:, 0], truth)
            row[m] = (mean_rmse, mean_snr)
            row[m + " single-sample RMSE"] = single_rmse
            row[m + " zeta"] = best
            print(f"noise {sigma}: {m:10s} zeta {best:<8.3g} mean-RMSE {mean_rmse:.5f}  SNR {mean_snr:6.2f} dB  "
                  f"single {single_rmse:.5f}  ({time.time() - t0:.0f}s)", flush=True)
        results[str(sigma)] = row
        print(f"noise {sigma}: ridge {row['ridge'][0]:.5f} ({row['ridge'][1]:.2f} dB)  "
              f"wiener {row['wiener (Gaussian MAP)'][0]:.5f} ({row['wiener (Gaussian MAP)'][1]:.2f} dB)", flush=True)
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
