"""Plot the saved real EEG reconstructions and independent ABR references."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import numpy as np


OUT = Path(__file__).resolve().parents[1] / 'results/eeg_method_comparison'
TIME = (np.arange(256) - 50) / 10
SUBJECTS = ('sub-exp301', 'sub-exp304')
DURATIONS = {30: '35 s', 120: '2 min 3 s', 300: '5 min 8 s', 600: '10 min 7 s'}
DESIGNS = {
    'real_joint_colored': 'Joint fit with noise spectrum weighting',
    'real_joint': 'Joint fit with white measurement model',
    'real_single': 'Single band fit with white measurement model',
    'real_shuffle': 'Shifted pulse timing control',
}
STYLES = {
    'target': ('Independent reference', '#232933', '-', 2.0),
    'dps': ('DiffWave DPS', '#087C77', '-', 1.8),
    'wiener': ('Wiener', '#B8602F', '-', 1.6),
    'ridge': ('Ridge', '#3A6094', (0, (5, 2)), 1.4),
    'unguided': ('Unguided DiffWave', '#885CA4', (0, (4, 2)), 1.35),
    'prior_mean': ('Prior mean', '#766A57', (0, (1, 2.3)), 1.2),
    'zero': ('Zero baseline', '#7F8B98', (0, (3, 3)), 0.9),
}
MAIN = ('target', 'dps', 'wiener', 'ridge', 'unguided', 'prior_mean', 'zero')

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'text.color': '#17243A', 'axes.labelcolor': '#33435A',
    'xtick.color': '#495A70', 'ytick.color': '#495A70',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.spines.left': False, 'axes.spines.bottom': False,
    'figure.facecolor': 'white', 'pdf.fonttype': 42,
})


def style(method):
    label, color, line, width = STYLES[method]
    return dict(label=label, color=color, linestyle=line, linewidth=width)


def plot_wave(ax, data, prefix, method):
    ax.plot(TIME, data[prefix + method], **style(method),
            zorder={'target': 4, 'dps': 5, 'zero': 2}.get(method, 3))


def format_axis(ax, limit, bottom):
    ax.set(xlim=(-5, 20.5), ylim=(-limit, limit), xticks=[-5, 0, 5, 10, 15, 20])
    ax.axvline(0, color='#C8D2DF', lw=.8, zorder=1)
    ax.grid(axis='y', color='#E7ECF2', linewidth=.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(4, symmetric=True))
    ax.tick_params(length=0, pad=5, labelbottom=bottom)
    if bottom:
        ax.set_xlabel('Time from pulse (ms)', labelpad=8)


def make_page(data, design, durations):
    rows = len(durations)
    fig, axes = plt.subplots(rows, 2, figsize=(12, max(5.3, rows * 2.2 + 2.25)),
                             squeeze=False)
    fig.subplots_adjust(left=.133, right=.97, bottom=.08, top=.69 if rows == 1 else .79,
                        wspace=.16, hspace=.26)
    fig.text(.133, .958, 'Reconstructed ABRs from real EEG', size=23, weight='bold', va='top')
    fig.text(.133, .912 if rows > 1 else .868,
             f'{DESIGNS[design]}  ·  4 kHz left ear',
             size=11.5, color='#495A70', va='top')
    fig.legend(handles=[Line2D([], [], **style(m)) for m in MAIN],
               loc='upper left', bbox_to_anchor=(.126, .879 if rows > 1 else .81),
               ncol=4, frameon=False, handlelength=2.6, columnspacing=2, fontsize=10)
    fig.supylabel('ABR amplitude (µV)', x=.028, y=.435, fontsize=11, color='#33435A')
    prefixes = [f'{design}_{duration}__{subject}__'
                for duration in durations for subject in SUBJECTS]
    limit = max(np.max(np.abs(data[p + method])) for p in prefixes for method in MAIN) * 1.1
    for row, duration in enumerate(durations):
        for col, subject in enumerate(SUBJECTS):
            prefix = f'{design}_{duration}__{subject}__'
            ax = axes[row, col]
            for method in MAIN:
                plot_wave(ax, data, prefix, method)
            format_axis(ax, limit, row == rows-1)
            if row == 0:
                ax.set_title(subject, loc='left', fontweight='bold', pad=11)
            if col == 0:
                ax.set_ylabel(DURATIONS[duration], weight='bold', labelpad=12, fontsize=10)
            else:
                ax.tick_params(labelleft=False)
    return fig


def make_draw_page(data, design, durations):
    rows = len(durations)
    fig, axes = plt.subplots(rows, 2, figsize=(11, max(5, 2.1*rows+2)),
                             squeeze=False)
    fig.subplots_adjust(left=.115, right=.97, top=.81 if rows > 1 else .71,
                        bottom=.085 if rows > 1 else .15, wspace=.21, hspace=.22)
    fig.text(.115, .95, 'Individual DiffWave DPS reconstructions', size=19, weight='bold', va='top')
    fig.text(.115, .906 if rows > 1 else .855, DESIGNS[design]+'  ·  Amplitude in µV',
             color='#495A70', va='top')
    handles = [Line2D([], [], **style(m)) for m in ('target','dps')]
    handles.append(Line2D([], [], color=STYLES['dps'][1], alpha=.3, label='Individual DPS draw'))
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.105, .878 if rows > 1 else .815),
               ncol=3, frameon=False, fontsize=9)
    prefixes = [f'{design}_{duration}__{subject}__'
                for duration in durations for subject in SUBJECTS]
    limit = 1.08 * max(np.max(np.abs(data[p + m])) for p in prefixes for m in ('target', 'dps_draws'))
    for i, duration in enumerate(durations):
        for j, subject in enumerate(SUBJECTS):
            ax = axes[i, j]
            prefix = f'{design}_{duration}__{subject}__'
            for draw in data[prefix+'dps_draws']:
                ax.plot(TIME, draw, color=STYLES['dps'][1], alpha=.27, lw=.95)
            for method in ('target', 'dps'):
                plot_wave(ax, data, prefix, method)
            format_axis(ax, limit, i == rows-1)
            if i == 0:
                ax.set_title(subject, loc='left', fontweight='bold', pad=10)
            if j == 0:
                ax.set_ylabel(DURATIONS[duration], weight='bold', labelpad=12)
    return fig


def main():
    with np.load(OUT/'predictions.npz') as predictions, np.load(OUT/'ridge_waveforms.npz') as ridge:
        data = {k: arr[k] for arr in (predictions, ridge) for k in arr.files if k.startswith('real_')}
    with PdfPages(OUT/'all_real_abr_waveforms.pdf') as pdf:
        for index, design in enumerate(DESIGNS):
            durations = (300,) if design == 'real_shuffle' else tuple(DURATIONS)
            fig = make_page(data, design, durations)
            pdf.savefig(fig)
            if index == 0:
                fig.savefig(OUT/'all_real_abr_waveforms.png', dpi=250)
            plt.close(fig)
            fig = make_draw_page(data, design, durations)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == '__main__':
    main()
