"""Draw training curves from available checkpoint metrics."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / 'results/long_architecture_comparison'
with (OUT / 'metrics.csv').open() as f:
    rows = list(csv.DictReader(f))
models = [('mlp', 'MLP', '#5478aa'), ('unet', 'U-Net', '#2a9d8f'), ('diffwave_m', 'DiffWave-M', '#805da9')]
fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
for ax, (metric, title) in zip(axes, [('denoising_rmse_uv','Denoising'),('reconstruction_rmse_uv','EEG reconstruction')]):
    for key, label, color in models:
        group = [r for r in rows if r['model'] == key]
        steps = sorted({int(r['updates']) for r in group})
        if not steps: continue
        means = [np.mean([float(r[metric]) for r in group if int(r['updates']) == step]) for step in steps]
        ax.plot(np.array(steps)/1000, means, marker='o', label=label, color=color, linewidth=2)
        for seed in sorted({int(r['seed']) for r in group}):
            selected = sorted([r for r in group if int(r['seed'])==seed],key=lambda r:int(r['updates']))
            ax.plot([int(r['updates'])/1000 for r in selected], [float(r[metric]) for r in selected], color=color, alpha=.2, linewidth=1)
    ax.set(title=title, xlabel='Training updates (thousands)', ylabel='Validation ABR RMSE (µV)')
    ax.grid(alpha=.2); ax.spines[['top','right']].set_visible(False); ax.legend(frameon=False)
fig.suptitle('Training longer: denoising and reconstruction', fontsize=17, weight='bold')
for ext in ('png','pdf','svg'):fig.savefig(OUT/f'training_curves.{ext}', dpi=200)
(OUT/'REPORT.html').write_text('''<!doctype html><meta charset="utf-8"><title>Long architecture comparison</title><style>body{font:17px/1.6 system-ui;max-width:1000px;margin:50px auto;color:#203348}img{width:100%}</style><h1>Training longer</h1><p>Both plots use validation data. Each checkpoint uses 20,000 training ABRs, batch 64, learning rate 0.001, 200 diffusion steps, two training seeds, and fixed guidance 6.25 for reconstruction. The light lines represent seeds; the strong lines represent their mean when both are available.</p><img src="training_curves.png"><p>The EEG is simulated using regular pulses and white noise. The denoising metric averages 20 noise levels. Reconstruction averages four samples per EEG and 16 ABRs at three noise levels. Checkpoint values show observed RMSE, which may increase or decrease during training.</p><p><a href="metrics.csv">Checkpoint data</a> · <a href="protocol.json">Full settings</a></p>''')
