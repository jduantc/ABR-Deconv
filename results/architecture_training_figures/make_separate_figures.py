"""Create separate, presentation-ready architecture comparison figures."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
STEPS = [12000, 25000, 50000, 100000]
MODELS = [('mlp', 'MLP', '#3b64a0'), ('unet', 'U-Net', '#ce7954'),
          ('diffwave_m', 'DiffWave-M', '#31927f')]
with (HERE.parent / 'long_architecture_comparison' / 'metrics.csv').open(newline='') as f:
    rows = list(csv.DictReader(f))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13,
                    'axes.spines.top': False, 'axes.spines.right': False,
                    'axes.edgecolor': '#bcc5d0', 'xtick.color': '#536277',
                    'ytick.color': '#536277', 'svg.fonttype': 'none'})
for metric, title, filename in [
    ('denoising_rmse_uv', 'ABR denoising RMSE', 'denoising_rmse'),
    ('reconstruction_rmse_uv', 'ABR reconstruction RMSE', 'reconstruction_rmse'),
]:
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')
    for key, label, color in MODELS:
        series = []
        for seed in (0, 1):
            lookup = {int(r['updates']): float(r[metric]) for r in rows
                      if r['model'] == key and int(r['seed']) == seed}
            series.append([lookup[step] for step in STEPS])
        ax.plot(STEPS, np.mean(series, axis=0), color=color, label=label,
                linewidth=3.2, marker='o', markersize=8,
                markeredgecolor='white', markeredgewidth=1.2)
    ax.set_title(title, fontsize=21, fontweight='bold', color='#19283b', pad=25)
    ax.set_xlabel('Training updates', labelpad=12, color='#273549')
    ax.set_ylabel('RMSE (µV)', labelpad=12, color='#273549')
    ax.set_xticks(STEPS, ['12k', '25k', '50k', '100k'])
    ax.set_xlim(7000, 105000)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.4f}'))
    ax.grid(axis='y', color='#e8edf2', linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=8)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.02), ncol=3,
              frameon=False, handlelength=2.2, columnspacing=2.4)
    fig.tight_layout(pad=2.3)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(HERE / f'{filename}.{ext}', dpi=220, facecolor='white')
    plt.close(fig)
