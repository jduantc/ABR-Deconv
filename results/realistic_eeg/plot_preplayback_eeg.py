"""Plot the background EEG segment and its timing before playback."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import sosfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT)]
import realistic_eeg as study

subject = 'sub-exp304'
src = study.source(subject)
first = next(event for event in src['events'] if event['trial_type'] == 'stimulus_start')
onset = int(first['sample']) / study.FS
start_sample = 25000
segment = study.eeg_segment(src, start_sample)
with np.load(HERE / 'examples.npz') as saved:
    original = saved['quiet_eeg'][0]
if not np.allclose(segment, original, atol=1e-10):
    raise ValueError('Extracted EEG does not match the saved experiment background')

context_start = 1.5
context_end = 9.0
start = int(context_start * study.FS)
end = int(context_end * study.FS)
raw = src['raw'][start:end].astype(np.float64) * src['resolution'][None, :] / 100
referenced = .5 * (raw[:, 0] + raw[:, 1] - raw[:, 2])
context = sosfilt(study.filters(), referenced)
context -= context.mean()
time = np.arange(len(context)) / study.FS + context_start
segment_time = np.arange(len(segment)) / study.FS + start_sample / study.FS

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.labelcolor':'#32465c',
                     'xtick.color':'#53677b','ytick.color':'#53677b'})
fig, axes = plt.subplots(2, 1, figsize=(12, 7), layout='constrained',
                         gridspec_kw={'height_ratios':[1.1, 1]})
ax = axes[0]
ax.plot(time, context, lw=.45, color='#7a8a9b')
ax.axvspan(2.5, 3.0, color='#526fd1', alpha=.18, label='Background segment')
ax.axvline(onset, color='#d17a57', lw=2, ls='--', label=f'First annotated playback · {onset:.3f} s')
ax.set(title='EEG around the first annotated playback', xlabel='Time from recording start (seconds)', ylabel='EEG (µV)')
ax.legend(frameon=False, loc='upper left'); ax.grid(alpha=.15)
ax = axes[1]
ax.plot(segment_time, segment, lw=.9, color='#526fd1')
ax.set(title='Exact background segment used in the simulation', xlabel='Time from recording start (seconds)', ylabel='EEG (µV)', xlim=(2.5, 3.0))
ax.grid(alpha=.15)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(HERE / f'preplayback_background.{ext}', dpi=200, facecolor='white')
print(f'Background 2.5–3.0 s; first annotated stimulus start {onset:.4f} s; exact stored segment verified')
