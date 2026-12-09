"""Reconstruct the ABR from REAL recorded EEG (wizard trials of one subject) with DPS, for every long-trained UNet.

Reconstruction uses the first K wizard trials (each 8.8 s of EEG, starting 1 s after onset, real pulse times).
The comparison reference is estimated by deconvolution from DIFFERENT trials of the same subject (no shared noise).
It is itself a noisy estimate, not a noise-free ground truth, so its RMSE has a floor.
Guidance is tuned per model and K on sub-exp302 (own reference), then applied to sub-exp304.

    python -u experiments/abr_dataset_long_real.py [--steps 1000 5000 20000 60000]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import sosfilt

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0]), str(HERE)]
import abr_dataset_long_train as T
import realistic_eeg as eeg
from abr_dataset_long_eval import load, GRID
from guidance_sweep import sample
from legacy_phoom.data.synthetic import stimulus_matrix

adc = T.adc
OUT = T.OUT
LENGTH = 88000
TRIAL_COUNTS = (1, 4, 12, 40, 100)


def usable_trials(src):
    out = []
    for e in src["events"]:
        if e["trial_type"] != "stimulus_start" or e["stimulus_type"] != "wizard":
            continue
        start = int(e["sample_corrected"])
        path = eeg.DATA / "stimuli/exp3_f0s2/wizard" / f"wizard_shifted_{int(float(e['token'])) + 1:04d}.hdf5"
        if start >= 10000 and start + 10000 + LENGTH <= len(src["raw"]) and path.exists():
            out.append((e, path))
    return out


def pulse_indices(path, clock, key="key_pulseinds_true", idx=6):
    with eeg.h5py.File(path) as f:
        d = f["expyfun"]
        fs = float(np.asarray(d["key_fs"][()]).reshape(-1)[0])
        return (np.asarray(d[key][f"idx_{idx}"][()]) / fs / clock * 10000).astype(int)


def trial_terms(src, clock, event, path):
    """Filtered EEG and filtered pulse-train matrix for one trial, same processing as realistic_eeg.build."""
    start = int(event["sample_corrected"]) + eeg.GUARD
    y = eeg.eeg_segment(src, start, length=LENGTH)
    train = np.zeros(eeg.GUARD + LENGTH, dtype=np.float32)
    times = pulse_indices(path, clock)
    np.add.at(train, times[(times >= 0) & (times < len(train))], 1.)
    context = stimulus_matrix(train).numpy().astype(np.float64)
    X = sosfilt(eeg.filters(), context, axis=0)[eeg.GUARD:]
    return y, X - X.mean(0)


def stat_sums(src, clock, trials):
    A, b, yy, n = np.zeros((256, 256)), np.zeros(256), 0., 0
    for event, path in trials:
        y, X = trial_terms(src, clock, event, path)
        A += X.T @ X
        b += X.T @ y
        yy += y @ y
        n += len(y)
    return A, b, yy, n


def reference_from(src, clock, trials):
    """Deconvolution estimate (as adc.reference) from the given trials only."""
    n = 101000
    xy, xx = np.zeros(n, complex), np.zeros(n)
    fxy, fxx = np.zeros(n, complex), np.zeros(n)
    weight, used = 0., 0
    for event, path in trials:
        start = int(event["sample_corrected"])
        segment = adc.reference_channels_uv(src["raw"][start - 10000:start + n], src["resolution"])
        y = sosfilt(adc.recording_filter_sos(), segment)[10000:]
        y -= y.mean()
        with eeg.h5py.File(path) as f:
            d = f["expyfun"]
            fs = float(np.asarray(d["key_fs"][()]).reshape(-1)[0])
            trains = []
            for key, count in [("key_pulseinds_true", 10), ("key_pulseinds_fake", 5)]:
                x = np.zeros((count, n))
                for i in range(count):
                    ix = (np.asarray(d[key][f"idx_{i}"][()]) / fs / clock * 10000).astype(int)
                    x[i, ix[(ix >= 0) & (ix < n)]] = 1
                trains.append(np.fft.fft(x, axis=-1))
        X, F = trains
        Y = np.fft.fft(y)
        w = 1 / y.var()
        xy += X[6].conj() * Y * w
        xx += np.mean(abs(X) ** 2, axis=0)
        fxy += np.mean(F.conj(), axis=0) * Y * w
        fxx += np.mean(abs(F) ** 2, axis=0)
        weight += w
        used += 1
    response = np.fft.ifft(xy / weight / np.maximum(xx / used, 1e-12)).real
    response -= np.fft.ifft(fxy / weight / np.maximum(fxx / used, 1e-12)).real
    return response[(np.arange(256) - 50) % n]


def subject_data(subject):
    src = eeg.source(subject)
    clock = eeg.pulse_source(src)[3]["clock_adjust"]
    trials = usable_trials(src)
    k = max(TRIAL_COUNTS)
    assert len(trials) >= k + 15, (subject, len(trials))
    recon, held_out = trials[:k], trials[k:]
    ref = reference_from(src, clock, held_out)
    sums = {n: stat_sums(src, clock, recon[:n]) for n in TRIAL_COUNTS}
    return ref, sums, len(held_out)


def to_stats(sums, scale):
    A, b, yy, n = sums
    f = lambda a, p: torch.tensor(a, dtype=torch.float32, device="cuda") * p
    return {"A": f(A / n, 1.), "b": f(b / n, 1 / scale)[None], "yy": f(np.array([yy / n]), 1 / scale ** 2)}


def reconstruct(model, scale, sums, g, draws, seed):
    return sample(model, to_stats(sums, scale), g, draws, seed, "cuda").mean(1)[0] * scale


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, nargs="+", default=[1000, 5000, 20000, 60000])
    p.add_argument("--draws", type=int, default=16)
    args = p.parse_args()
    vref, vsums, _ = subject_data("sub-exp302")
    tref, tsums, held = subject_data("sub-exp304")
    print("held-out trials for the exp304 reference:", held, flush=True)
    rows, waves = [], {"reference": tref.astype(np.float32), "validation_reference": vref.astype(np.float32)}
    zero = float(np.sqrt(np.mean(tref ** 2)))
    for step in args.steps:
        for name in adc.NAMES:
            ckpt = T.CACHE / f"{name}_step_{step}.pt"
            if not ckpt.exists():
                continue
            model, scale = load(ckpt)
            for k in TRIAL_COUNTS:
                scores = {g: float(np.sqrt(np.mean((reconstruct(model, scale, vsums[k], g, 8, 1) - vref) ** 2))) for g in GRID}
                best = min(scores, key=scores.get)
                pred = reconstruct(model, scale, tsums[k], best, args.draws, 0)
                err = float(np.sqrt(np.mean((pred - tref) ** 2)))
                rows.append({"dataset": name, "step": step, "trials": k, "seconds": k * LENGTH / eeg.FS, "guidance": best,
                             "rmse_uv": err, "zero_rmse_uv": zero, "corr": float(np.corrcoef(pred, tref)[0, 1])})
                waves[f"{name}|{step}|{k}"] = pred.astype(np.float32)
                print(f"{name} step {step} {k} trials: guidance {best}  RMSE {err:.5f}  zero {zero:.5f}", flush=True)
            del model
            torch.cuda.empty_cache()
    with (OUT / "real_eval.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(OUT / "real_predictions.npz", **waves)


if __name__ == "__main__":
    main()
