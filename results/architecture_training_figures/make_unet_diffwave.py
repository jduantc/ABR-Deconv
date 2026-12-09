"""Compare U-Net and DiffWave-M reconstruction at matched checkpoints."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
steps = [12000, 25000, 50000, 100000]
with (root.parent / 'long_architecture_comparison' / 'metrics.csv').open(newline='') as f:
    rows = list(csv.DictReader(f))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bcc5d0', 'xtick.color': '#536277',
                     'ytick.color': '#536277', 'svg.fonttype': 'none'})
fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')
for model, label, color in [('unet', 'U-Net', '#ce7954'), ('diffwave_m', 'DiffWave-M', '#31927f')]:
    runs = []
    for seed in (0, 1):
        values = {int(row['updates']): float(row['reconstruction_rmse_uv']) for row in rows
                  if row['model'] == model and int(row['seed']) == seed}
        runs.append([values[step] for step in steps])
    ax.plot(steps, np.mean(runs, axis=0), color=color, label=label, linewidth=3.2,
            marker='o', markersize=8, markeredgecolor='white', markeredgewidth=1.2)
ax.set_title('ABR reconstruction RMSE', fontsize=21, fontweight='bold', color='#19283b', pad=25)
ax.set_xlabel('Training updates', labelpad=12, color='#273549')
ax.set_ylabel('RMSE (µV)', labelpad=12, color='#273549')
ax.set_xticks(steps, ['12k', '25k', '50k', '100k'])
ax.set_xlim(7000, 105000)
ax.set_ylim(0.00462, 0.00488)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.5f}'))
ax.grid(axis='y', color='#e8edf2', linewidth=1)
ax.set_axisbelow(True)
ax.tick_params(length=0, pad=8)
ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.02), ncol=2, frameon=False,
          handlelength=2.2, columnspacing=2.4)
fig.tight_layout(pad=2.3)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(root / f'reconstruction_unet_diffwave.{ext}', dpi=220, facecolor='white')
