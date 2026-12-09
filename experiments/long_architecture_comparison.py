"""Train matched architectures and evaluate reconstruction at checkpoints."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('WANDB_BASE_URL', 'https://api.forge.coreweave.com')
import copy
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import architecture_validation as experiment
from models.abr_architectures import make
from diffusion.abr_schedule import cosine_schedule, make_training_pair

OUT = ROOT / 'results/long_architecture_comparison'
CHECKPOINTS = (12000, 25000, 50000, 100000)
MODELS = ('mlp', 'unet', 'diffwave_m')


def write_rows(rows):
    with (OUT / 'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)


def main():
    import wandb
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'protocol.json').exists():
        raise FileExistsError('Choose a new results folder')
    torch.set_num_threads(1)
    device = 'cuda'
    config = {'models': MODELS, 'training_seeds': [0, 1], 'train_count': 20000,
              'checkpoints': CHECKPOINTS, 'batch': 64, 'learning_rate': .001,
              'warmup_updates': 500, 'ema_update_rate': .005, 'weight_decay': 0,
              'diffusion_steps': 200, 'prediction': 'v', 'guidance': 6.25,
              'reconstruction_validation_abrs': 16, 'reconstruction_draws': 4,
              'denoising_validation_abrs': 1000, 'selection': 'none across checkpoints',
              'noise_uv': [.05, .2, .5], 'note': 'New training from scratch. Existing EMA-only checkpoints do not include optimizer state. Reconstruction is validation RMSE on simulated EEG, not held-out test performance.'}
    (OUT / 'protocol.json').write_text(json.dumps(config, indent=2))
    (OUT / 'STATUS.txt').write_text('RUNNING\n')
    run = wandb.init(entity='abr-deconv', project='abr-long-architectures', name='Matched MLP U-Net DiffWave training curves', config=config)
    (OUT / 'forge_url.txt').write_text(run.url)
    train_uv = experiment.waveforms(20000, 5000)
    scale = float(train_uv.std())
    train = torch.tensor(train_uv / scale, dtype=torch.float32, device=device)
    val = torch.tensor(experiment.waveforms(1000, 6000) / scale, dtype=torch.float32, device=device)
    schedule = cosine_schedule().to(device)
    truth = experiment.nonzero(16, 95111, (3., 7.))
    obs = experiment.observations(truth, 711001, scale, device)
    rows = []
    for name in MODELS:
        for seed in (0, 1):
            torch.manual_seed(seed)
            model = make(name).to(device)
            ema = copy.deepcopy(model).eval().requires_grad_(False)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0)
            rng = torch.Generator(device=device).manual_seed(1000 + seed)
            started = time.monotonic()
            for step in range(1, CHECKPOINTS[-1] + 1):
                optimizer.param_groups[0]['lr'] = .001 * min(1., step / 500)
                clean = train[torch.randint(len(train), (64,), generator=rng, device=device)]
                t = torch.randint(200, (64,), generator=rng, device=device)
                noise = torch.randn(clean.shape, generator=rng, device=device)
                noisy, target = make_training_pair(clean, t, noise, schedule)
                loss = (model(noisy, t) - target).square().mean()
                if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss {name} {step}')
                optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                with torch.no_grad():
                    for e, p in zip(ema.parameters(), model.parameters()): e.lerp_(p, .005)
                if step % 1000 == 0:
                    run.log({f'{name}/seed{seed}/train_v_mse': float(loss), 'update': step})
                    (OUT / 'PROGRESS.txt').write_text(f'{name} seed {seed}: {step:,}/100,000 updates\n')
                if step in CHECKPOINTS:
                    denoise = experiment.mean_rmse(experiment.denoise_error(ema, val, schedule, experiment.T_EVAL, 4242)) * scale
                    reconstruction = float(experiment.reconstruct(ema, obs, scale, 6.25, 4, 311, device, chunk=4).mean())
                    row = {'model': name, 'seed': seed, 'updates': step, 'denoising_rmse_uv': denoise,
                           'reconstruction_rmse_uv': reconstruction, 'elapsed_seconds': time.monotonic()-started}
                    rows.append(row);write_rows(rows)
                    torch.save({'model': model.state_dict(), 'ema': ema.state_dict(), 'optimizer': optimizer.state_dict(),
                                'generator': rng.get_state(), 'updates': step, 'scale': scale}, OUT / f'{name}_seed{seed}_last.pt')
                    run.log({f'{name}/seed{seed}/denoising_rmse_uv': denoise,
                             f'{name}/seed{seed}/reconstruction_rmse_uv': reconstruction, 'update': step})
                    print('CHECKPOINT', json.dumps(row), flush=True)
    run.finish(); (OUT / 'STATUS.txt').write_text('COMPLETE\n')

if __name__ == '__main__': main()
