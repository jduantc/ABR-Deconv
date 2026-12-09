"""Long UNet training on the five ABR prior datasets (A_current ... E_mixed), UNet only.

Same recipes as abr_dataset_comparison.py, but 100,000 waveforms per dataset and 60,000 updates at batch 256,
with EMA checkpoints saved at several steps so reconstruction can be compared across training.

    PYTHONPATH=<Leo>:<Leo>/experiments:<h5py> python -u experiments/abr_dataset_long_train.py [--steps 60000]
Resumable: a finished dataset (final checkpoint present) is skipped.
"""
import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0]), str(HERE)]
import abr_dataset_comparison as adc
from data.abr_waveforms import generate_responses
from diffusion.abr_schedule import cosine_schedule, make_training_pair
from models.abr_denoiser import UNetDenoiser

OUT = adc.ROOT / "results/abr_dataset_long"
CACHE = Path("/mnt/sde2/cs163/abr_dataset_long")
CHECKPOINT_STEPS = (1000, 2000, 5000, 10000, 20000, 40000, 60000)


def build_datasets(count, train_ref, seed=20261039):
    rng = np.random.default_rng(seed + 1)
    chunks, zeros = [], []
    for j in range(0, count, 2000):
        w, z = generate_responses(min(2000, count - j), seed + j)
        chunks.append(w), zeros.append(z)
    a = np.concatenate(chunks).astype(float) * .1
    zeros = np.concatenate(zeros)
    peak = np.max(abs(train_ref))
    b = a * peak / max(np.median(np.max(abs(a[~zeros]), axis=1)), 1e-9)
    t = (np.arange(256) - 50) / 10
    rich = np.zeros_like(a)
    for lat, width, amp in [(1.7, .25, .3), (3.9, .3, .4), (5.8, .45, 1), (7.5, .9, -.8), (13, 2.5, .4)]:
        rich += rng.normal(amp, .1, (len(a), 1)) * np.exp(-.5 * ((t - rng.normal(lat, .25, (len(a), 1))) / width) ** 2)
    rich *= peak
    d = adc.augment(train_ref, len(a), rng)
    half = count // 2
    mixed = np.concatenate([rich[:half], d[:count - half]])
    sets = dict(zip(adc.NAMES, [a, b, rich, d, mixed]))
    for w in sets.values():
        w[zeros] = 0
    return sets, zeros


def train(name, waves, scale, steps, batch, seed=42):
    final = CACHE / f"{name}_step_{steps}.pt"
    if final.exists():
        print("SKIP", name, flush=True)
        return
    torch.manual_seed(seed)
    model = UNetDenoiser().cuda()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0)
    x = torch.tensor(waves / scale, dtype=torch.float32, device="cuda")
    schedule = cosine_schedule().cuda()
    log = []
    t0 = time.time()
    for step in range(1, steps + 1):
        clean = x[torch.randint(len(x), (batch,), device="cuda")]
        ts = torch.randint(200, (batch,), device="cuda")
        noisy, target = make_training_pair(clean, ts, torch.randn_like(clean), schedule)
        loss = (model(noisy, ts) - target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
        with torch.no_grad():
            for e, p in zip(ema.parameters(), model.parameters()):
                e.lerp_(p, .005)
        if step % 500 == 0:
            log.append({"step": step, "loss": float(loss), "seconds": time.time() - t0})
            print("TRAIN", name, step, f"{float(loss):.4f}", f"{time.time() - t0:.0f}s", flush=True)
        if step in CHECKPOINT_STEPS or step == steps:
            torch.save({"state": ema.state_dict(), "scale": scale, "step": step}, CACHE / f"{name}_step_{step}.pt")
    with (OUT / f"{name}_training_loss.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "loss", "seconds"])
        w.writeheader()
        w.writerows(log)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--count", type=int, default=100000)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    adc.CACHE.mkdir(parents=True, exist_ok=True)
    train_ref = adc.reference("sub-exp301")
    scale = max(float(np.std(train_ref)), 1e-6)
    sets, zeros = build_datasets(args.count, train_ref)
    for name, waves in sets.items():
        np.savez_compressed(CACHE / f"{name}.npz", responses_uv=waves.astype("float32"), is_zero=zeros)
    (OUT / "protocol.json").write_text(json.dumps({
        "architecture": "unet", "prediction": "v", "diffusion_steps": 200, "steps": args.steps, "batch": args.batch,
        "lr": 2e-4, "ema": .005, "waveforms_per_dataset": args.count, "seed": 42, "scale": scale,
        "checkpoint_steps": [s for s in CHECKPOINT_STEPS if s <= args.steps], "training_reference_subject": "sub-exp301",
        "samples_seen": args.steps * args.batch}, indent=2) + "\n")
    for name, waves in sets.items():
        train(name, waves, scale, args.steps, args.batch)
    (OUT / "TRAINING_DONE").write_text("done\n")


if __name__ == "__main__":
    main()
