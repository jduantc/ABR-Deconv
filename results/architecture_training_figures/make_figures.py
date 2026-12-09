"""Plot the completed, matched 12k–100k architecture comparison."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'long_architecture_comparison' / 'metrics.csv'
CHECKPOINTS = [12000, 25000, 50000, 100000]
MODELS = [('mlp', 'MLP', '#3b64a0'), ('unet', 'U-Net', '#ce7954'),
          ('diffwave_m', 'DiffWave-M', '#31927f')]
with SOURCE.open(newline='') as f:
    rows = list(csv.DictReader(f))

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bcc5d0', 'axes.labelcolor': '#273549',
                     'xtick.color': '#536277', 'ytick.color': '#536277',
                     'figure.facecolor': 'white', 'axes.facecolor': 'white',
                     'savefig.facecolor': 'white', 'svg.fonttype': 'none'})

def draw(ax, metric, title):
    for key, label, color in MODELS:
        series = []
        for seed in (0, 1):
            lookup = {int(r['updates']): float(r[metric]) for r in rows
                      if r['model'] == key and int(r['seed']) == seed}
            if not all(step in lookup for step in CHECKPOINTS):
                raise ValueError(f'Missing checkpoint for {key} seed {seed}')
            values = np.array([lookup[s] for s in CHECKPOINTS])
            series.append(values)
            ax.plot(CHECKPOINTS, values, color=color, alpha=.24, linewidth=1.2)
        avg = np.mean(series, axis=0)
        ax.plot(CHECKPOINTS, avg, color=color, linewidth=2.6, marker='o',
                markersize=5.8, markeredgecolor='white', markeredgewidth=.8, label=label)
    ax.set_title(title, loc='left', fontsize=15, fontweight='bold', color='#19283b', pad=14)
    ax.set_xticks(CHECKPOINTS, ['12k', '25k', '50k', '100k'])
    ax.set_xlim(7000, 105000)
    ax.set_xlabel('Training updates', labelpad=9)
    ax.set_ylabel('ABR RMSE (µV)', labelpad=9)
    ax.grid(axis='y', color='#e8edf2', linewidth=.9)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.4f}'))

fig, axes = plt.subplots(1, 2, figsize=(13.5, 6), gridspec_kw={'wspace': .28})
draw(axes[0], 'denoising_rmse_uv', 'Denoising')
draw(axes[1], 'reconstruction_rmse_uv', 'EEG reconstruction')
fig.text(.075, .94, 'How training changes ABR accuracy', fontsize=22, fontweight='bold', color='#18273a')
fig.text(.075, .887, 'Matched architecture comparison  |  Lower RMSE is better', fontsize=11.5, color='#657487')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .84), ncol=3,
           frameon=False, handlelength=2.4, columnspacing=3, fontsize=11)
fig.subplots_adjust(left=.075, right=.97, top=.68, bottom=.27)
fig.text(.075, .115, 'Bold lines: mean of 2 training seeds   ·   Faint lines: individual seeds', fontsize=10, color='#536277')
fig.text(.075, .075, 'Validation on synthetic ABRs / simulated EEG  ·  Fixed guidance: 6.25  ·  Batch: 64  ·  200 diffusion steps',
         fontsize=9.5, color='#657487')
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(HERE / f'architecture_rmse_vs_training.{ext}', dpi=220)
plt.close(fig)
