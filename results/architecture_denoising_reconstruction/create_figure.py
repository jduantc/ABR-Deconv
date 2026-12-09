"""Plot the matched 12,000-update architecture comparison."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SOURCE = Path('/home/leki/Caltech/Year 4/CS163/ABR-Deconv-publish/Leo/runs/arch_comparison/full')
OUT = Path(__file__).resolve().parent
models = [('mlp', 'MLP'), ('unet', 'U-Net'), ('diffwave_m', 'DiffWave-M')]
rows = []
for architecture, label in models:
    for seed in (0, 1):
        path = SOURCE / architecture / f'seed{seed}' / 'result.json'
        result = json.loads(path.read_text())
        rows.append({'model': label, 'architecture': architecture, 'seed': seed,
                     'denoising_rmse_uv': result['best_test_rmse_uv_mean'],
                     'reconstruction_rmse_uv': result['recon_rmse_uv_mean'],
                     'guidance': result['guidance'], 'learning_rate': result['lr'],
                     'updates': result['steps'], 'batch': result['batch'],
                     'training_minutes': result['train_seconds']/60, 'source': str(path)})

with (OUT / 'results.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'text.color': '#193149', 'axes.labelcolor': '#30485f',
                     'xtick.color': '#30485f', 'ytick.color': '#30485f'})
fig, ax = plt.subplots(figsize=(10.5, 6), layout='constrained')
x = np.arange(len(models)); width = .32
metrics = [('denoising_rmse_uv', 'Denoising RMSE', '#526FD1'),
           ('reconstruction_rmse_uv', 'EEG reconstruction RMSE', '#E18B6B')]
for j, (field, label, color) in enumerate(metrics):
    groups = [[row[field] for row in rows if row['model'] == name] for _, name in models]
    means = [np.mean(group) for group in groups]
    pos = x + (j-.5)*width
    bars = ax.bar(pos, means, width, color=color, label=label, zorder=2)
    ax.bar_label(bars, fmt='%.5f', padding=5, fontsize=9, color='#243c52')
    for i, group in enumerate(groups):
        ax.scatter([pos[i]-.035, pos[i]+.035], group, s=22, color='#263455', edgecolors='white', linewidths=0.5, zorder=3)
ax.set_xticks(x, [label for _,label in models]); ax.set_ylabel('ABR RMSE (µV)')
ax.set_title('Denoising and EEG reconstruction by architecture', loc='left', fontsize=17, weight='bold', pad=20)
ax.grid(axis='y', color='#dbe5e8', linewidth=.8, zorder=0)
ax.set_ylim(0, .0142); ax.legend(frameon=False, loc='upper left', ncol=2)
for ext in ('png','pdf','svg'): fig.savefig(OUT / f'architecture_comparison.{ext}', dpi=220, facecolor='white')
plt.close(fig)

mean_minutes = {name: np.mean([r['training_minutes'] for r in rows if r['model']==name]) for _,name in models}
(OUT / 'README.md').write_text(f'''# Denoising and EEG reconstruction comparison

The figure shows the mean of two training seeds. Dots show individual seed results.

## Shared training settings

- 20,000 synthetic ABRs, with 1,000 validation and 2,000 denoising test ABRs.
- 12,000 optimizer updates per run, batch size 64, learning rate 0.001, AdamW with zero weight decay, 500-step learning-rate warmup, EMA update rate 0.005, gradient clip 1.0.
- Predict v with mean squared error, 200-step cosine diffusion schedule. Waveforms are scaled by training-set standard deviation (about 0.01972 µV).
- Two training seeds, matched training and evaluation waveform seeds. The best validation-denoising checkpoint was selected for each model, and happened to be the 12,000-update checkpoint in all six runs.
- Average training time per seed was {mean_minutes['MLP']:.1f} minutes for MLP, {mean_minutes['U-Net']:.1f} minutes for U-Net and {mean_minutes['DiffWave-M']:.1f} minutes for DiffWave-M on the original hardware.

## Metrics and reconstruction settings

- Denoising RMSE is the arithmetic mean of clean-ABR RMSE at 20 diffusion steps, 0, 10, ..., 190. At each step RMSE is computed over the held-out waveforms and their samples.
- Reconstruction RMSE is the mean per-waveform ABR RMSE for 48 synthetic test ABRs at each of three white-noise SDs, 0.05, 0.2 and 0.5 µV. The simulated EEG lasts 0.5 s with regular pulses every 10 ms.
- All models use a 200-step reverse diffusion sampler and an EEG residual RMS without noise-SD normalization. The guidance grid was 0, 3, 6.25 and 12, selected on 16 separate validation ABRs. All six models selected 6.25. Four reconstructions were averaged for each test EEG before RMSE was calculated.
- The denoising and reconstruction metrics use different test sets and aggregation methods. Each compares the same metric across models. They are reported together to make the two tasks visible.
- These are previously completed synthetic EEG experiments with two seeds. The recorded-background comparisons are reported elsewhere and do not establish clinical performance.

Raw per-seed values and original file locations are in results.csv.
''')
print('Created', OUT / 'architecture_comparison.png')
