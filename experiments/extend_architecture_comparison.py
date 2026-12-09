"""Continue matched architecture runs from 100,000 to 300,000 updates."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('WANDB_BASE_URL', 'https://api.forge.coreweave.com')
import copy
import csv
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import architecture_validation as experiment
from models.abr_architectures import make
from diffusion.abr_schedule import cosine_schedule, make_training_pair

OUT = ROOT / 'results/long_architecture_comparison'
CHECKPOINTS = (150000, 200000, 300000)
MODELS = ('mlp', 'unet', 'diffwave_m')


def main():
    import wandb
    if (OUT / 'STATUS.txt').read_text().strip() != 'COMPLETE':
        raise RuntimeError('The initial runs must finish before continuing.')
    if (OUT / 'extension_protocol.json').exists():
        raise FileExistsError('Extension results already exist')
    torch.set_num_threads(1)
    config = {'starting_updates': 100000, 'target_updates': 300000,
              'checkpoints': CHECKPOINTS, 'models': MODELS, 'seeds': [0, 1],
              'learning_rate': .001, 'batch': 64, 'guidance': 6.25,
              'note': 'Restores each 100k optimizer and batch-generator state. Reconstruction uses validation data.'}
    (OUT / 'extension_protocol.json').write_text(json.dumps(config, indent=2))
    (OUT / 'EXTENSION_STATUS.txt').write_text('RUNNING\n')
    run = wandb.init(entity='abr-deconv', project='abr-long-architectures',
                     name='Continue matched architectures to 300k', config=config)
    (OUT / 'extension_forge_url.txt').write_text(run.url)
    train_uv = experiment.waveforms(20000, 5000)
    scale = float(train_uv.std())
    train = torch.tensor(train_uv / scale, dtype=torch.float32, device='cuda')
    val = torch.tensor(experiment.waveforms(1000, 6000) / scale, dtype=torch.float32, device='cuda')
    schedule = cosine_schedule().cuda()
    truth = experiment.nonzero(16, 95111, (3., 7.))
    obs = experiment.observations(truth, 711001, scale, 'cuda')
    with (OUT / 'metrics.csv').open() as f:
        rows = list(csv.DictReader(f))
    for name in MODELS:
        for seed in (0, 1):
            path = OUT / f'{name}_seed{seed}_last.pt'
            checkpoint = torch.load(path, map_location='cuda', weights_only=True)
            if checkpoint['updates'] != 100000 or abs(checkpoint['scale'] - scale) > 1e-12:
                raise ValueError(f'Checkpoint mismatch: {path}')
            model = make(name).cuda(); model.load_state_dict(checkpoint['model'])
            ema = copy.deepcopy(model).eval().requires_grad_(False)
            ema.load_state_dict(checkpoint['ema'])
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0)
            optimizer.load_state_dict(checkpoint['optimizer'])
            rng = torch.Generator(device='cuda'); rng.set_state(checkpoint['generator'].cpu())
            started = time.monotonic()
            for step in range(100001, 300001):
                clean = train[torch.randint(len(train), (64,), generator=rng, device='cuda')]
                t = torch.randint(200, (64,), generator=rng, device='cuda')
                noise = torch.randn(clean.shape, generator=rng, device='cuda')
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
                    (OUT / 'EXTENSION_PROGRESS.txt').write_text(f'{name} seed {seed}: {step:,}/300,000 updates\n')
                if step in CHECKPOINTS:
                    denoise = experiment.mean_rmse(experiment.denoise_error(ema, val, schedule, experiment.T_EVAL, 4242)) * scale
                    reconstruction = float(experiment.reconstruct(ema, obs, scale, 6.25, 4, 311, 'cuda', chunk=4).mean())
                    row = {'model': name, 'seed': seed, 'updates': step, 'denoising_rmse_uv': denoise,
                           'reconstruction_rmse_uv': reconstruction, 'elapsed_seconds': time.monotonic()-started}
                    rows.append(row)
                    with (OUT / 'metrics.csv').open('w', newline='') as f:
                        writer = csv.DictWriter(f, fieldnames=row); writer.writeheader(); writer.writerows(rows)
                    torch.save({'model': model.state_dict(), 'ema': ema.state_dict(), 'optimizer': optimizer.state_dict(),
                                'generator': rng.get_state(), 'updates': step, 'scale': scale}, OUT / f'{name}_seed{seed}_extended.pt')
                    run.log({f'{name}/seed{seed}/denoising_rmse_uv': denoise,
                             f'{name}/seed{seed}/reconstruction_rmse_uv': reconstruction, 'update': step})
                    print('CHECKPOINT', json.dumps(row), flush=True)
    run.finish(); (OUT / 'EXTENSION_STATUS.txt').write_text('COMPLETE\n')

if __name__ == '__main__': main()
