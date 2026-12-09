"""Recover known synthetic ABRs from EEG built by the realistic pipeline, with DPS, for every long-trained UNet.

EEG = truth @ real-pulse matrix + recorded quiet EEG of the test subject (exp304) x noise multiplier.
The multiplier stands for recording length: noise std falls as 1/sqrt(time), so 1, .316, .1, .03 correspond to
0.5 s, 5 s, 50 s and about 9 min of recording (assuming stationary noise).
Truth sets (held out, never trained on): A_current, B_calibrated, C_richer recipes with new seeds, and real_ref =
the exp304 reference ABR with random shift/gain. Guidance is tuned per model and noise level on exp302 only.

    python -u experiments/abr_dataset_long_eval.py [--steps 1000 5000 20000 60000]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0]), str(HERE)]
import abr_dataset_long_train as T
import realistic_eeg as eeg
from guidance_sweep import sample
from models.abr_denoiser import UNetDenoiser
from realistic_eeg_study import stats

adc = T.adc
OUT = T.OUT
LEVELS = {"0.5s": 1.0, "5s": 10 ** -.5, "50s": 0.1, "9min": 0.03}
GRID = [0, .3, 1, 3, 10, 30, 100]
TRUTH_SETS = ("A_current", "B_calibrated", "C_richer", "real_ref")


def pack(subject):
    src = eeg.source(subject)
    mats, _, _, meta = eeg.pulse_source(src)
    windows, i = [], 0
    while True:
        start = int((2.5 + .5 * i) * eeg.FS)
        if start + eeg.N > meta["first_playback_sample"] - eeg.FS // 2:
            break
        windows.append(eeg.eeg_segment(src, start))
        i += 1
    return mats["real"], np.stack(windows)


def truths(seed, subject, per, train_ref):
    sets, zeros = T.build_datasets(400, train_ref, seed=seed)
    out = {n: sets[n][~zeros][:per] for n in TRUTH_SETS[:3]}
    out["real_ref"] = adc.augment(adc.reference(subject), per, np.random.default_rng(seed))
    return out


def observations(truth_sets, matrix, windows, multiplier):
    labels, truth, y = [], [], []
    for name, w in truth_sets.items():
        for k, t in enumerate(w):
            labels.append(name)
            truth.append(t)
            y.append(t @ matrix.T + multiplier * windows[(len(truth) - 1) % len(windows)])
    return np.array(labels), np.array(truth), {"matrix": matrix, "eeg": np.array(y)}


def load(path):
    ck = torch.load(path, map_location="cuda", weights_only=True)
    model = UNetDenoiser().cuda().eval().requires_grad_(False)
    model.load_state_dict(ck["state"])
    return model, float(ck["scale"])


def reconstruct(model, scale, obs, g, draws, seed):
    st = stats(obs, scale, "cuda")
    return sample(model, st, g, draws, seed, "cuda").mean(1) * scale


def rmse(pred, truth):
    return np.sqrt(np.mean((pred - truth) ** 2, axis=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, nargs="+", default=[1000, 5000, 20000, 60000])
    p.add_argument("--per", type=int, default=8)
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--out", default=str(OUT / "synthetic_eval.csv"))
    args = p.parse_args()
    train_ref = adc.reference("sub-exp301")
    vmat, vwin = pack("sub-exp302")
    tmat, twin = pack("sub-exp304")
    vtruth = truths(888000, "sub-exp302", 4, train_ref)
    ttruth = truths(777000, "sub-exp304", args.per, train_ref)
    rows, preds = [], {}
    done = set()
    out = Path(args.out)
    if out.exists():
        old = list(csv.DictReader(out.open()))
        rows = [{k: (v if k in ("dataset", "level", "truth_set") else float(v)) for k, v in r.items()} for r in old]
        done = {(r["dataset"], int(r["step"])) for r in rows}
        if (OUT / "synthetic_predictions.npz").exists():
            preds = dict(np.load(OUT / "synthetic_predictions.npz"))
    for step in args.steps:
        for name in adc.NAMES:
            ckpt = T.CACHE / f"{name}_step_{step}.pt"
            if (name, step) in done or not ckpt.exists():
                continue
            model, scale = load(ckpt)
            for level, m in LEVELS.items():
                vl, vt, vobs = observations(vtruth, vmat, vwin, m)
                scores = {g: rmse(reconstruct(model, scale, vobs, g, 4, 1), vt).mean() for g in GRID}
                best = min(scores, key=scores.get)
                labels, truth, tobs = observations(ttruth, tmat, twin, m)
                pred = reconstruct(model, scale, tobs, best, args.draws, 0)
                err, zero = rmse(pred, truth), np.sqrt(np.mean(truth ** 2, axis=1))
                for i in range(len(err)):
                    rows.append({"dataset": name, "step": step, "level": level, "truth_set": labels[i], "record": i,
                                 "guidance": best, "rmse_uv": float(err[i]), "zero_rmse_uv": float(zero[i])})
                preds[f"{name}|{step}|{level}"] = pred.astype(np.float32)
                preds["truth"] = truth.astype(np.float32)
                preds["labels"] = labels
                print(f"{name} step {step} {level}: guidance {best}  RMSE {err.mean():.5f}  zero {zero.mean():.5f}", flush=True)
            del model
            torch.cuda.empty_cache()
            with out.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            np.savez_compressed(OUT / "synthetic_predictions.npz", **preds)


if __name__ == "__main__":
    main()
