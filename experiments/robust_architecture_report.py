"""Summarize the multi-recording architecture comparison."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / 'results/robust_architecture_comparison'
with (OUT / 'test.csv').open() as f:
    rows = list(csv.DictReader(f))
choices = json.loads((OUT / 'selection.json').read_text())
labels = {'zero': 'Zero output', 'ridge': 'Ridge deconvolution', 'unet_t': 'U-Net + time',
          'diffwave_m': 'DiffWave-M', 'unet_t_unguided': 'U-Net, zero guidance',
          'diffwave_m_unguided': 'DiffWave, zero guidance'}
methods = list(labels)
colors = ['#a7afb8', '#d19758', '#58a59b', '#8169a9', '#b2d8d1', '#cab9dc']
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True, layout='constrained')
summary = []
for ax, duration in zip(axes, [.5, 5.]):
    means = []
    for method in methods:
        group = [r for r in rows if r['method'] == method and float(r['duration_s']) == duration]
        means.append(float(np.mean([float(r['rmse_uv']) for r in group])))
        summary.append({'duration_s': duration, 'method': method, 'mean_rmse_uv': means[-1]})
    bars = ax.barh([labels[m] for m in methods], means, color=colors)
    ax.bar_label(bars, fmt='%.4f', padding=3, fontsize=9)
    ax.invert_yaxis(); ax.set_title(f'{duration:g} seconds of EEG'); ax.set_xlabel('ABR RMSE (µV)')
    ax.spines[['top', 'right']].set_visible(False); ax.set_xlim(0, max(means)*1.25)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(OUT / f'comparison.{ext}', dpi=200)
(OUT / 'summary.json').write_text(json.dumps({'means': summary, 'selection': choices}, indent=2))
table = ''.join(f"<tr><td>{r['duration_s']:g} s</td><td>{labels[r['method']]}</td><td>{r['mean_rmse_uv']:.6f}</td></tr>" for r in summary)
(OUT / 'REPORT.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>ABR reconstruction across EEG recordings</title><style>body{{font:17px/1.6 system-ui;color:#203348;max-width:1000px;margin:50px auto;padding:0 20px}}img{{width:100%}}td,th{{text-align:left;padding:8px;border-bottom:1px solid #ddd}}pre{{white-space:pre-wrap}}</style><h1>ABR reconstruction across EEG recordings</h1><p>Known synthetic ABRs were added to ongoing recorded EEG from six test subjects. The recordings contain their own evoked responses to unrelated stimuli. Three other recordings were used for validation. Each waveform used the same real 4 kHz-left pulse train, with 0.5 or 5 seconds of EEG.</p><img src="comparison.png"><table><tr><th>Duration</th><th>Method</th><th>Mean RMSE (µV)</th></tr>{table}</table><h2>Training and guidance</h2><p>DiffWave-M and U-Net with time conditioning were each trained for 12,000 updates with 20,000 synthetic ABRs and two seeds. Guidance was selected per model, seed and duration on three validation cases from 0, 0.1, 1, 3, 10 and 30. Eight sampled reconstructions were averaged for each test EEG. Ridge strength was selected on the same validation cases.</p><pre>{json.dumps(choices,indent=2)}</pre><h2>Interpretation</h2><p>The prior study used only ten 0.5-second cases from one test participant and reused one pulse segment. This run uses six test recordings and a longer window, but six participants are still a small sample. Participant identities across experiments have not been independently linked, so train/test participants may overlap. The background contains activity from its original stimulus and is not clean independent noise. The injected targets use one synthetic ABR generator and one pulse train, and there are no zero-response cases. Actual real EEG has no known ground-truth ABR in this evaluation. Results compare reconstruction under these simulation conditions and should not be read as clinical accuracy.</p><p><a href="test.csv">Per-record results</a> · <a href="validation.csv">Validation sweep</a> · <a href="protocol.json">Protocol</a></p>''', encoding='utf-8')
print('Report:', OUT / 'REPORT.html')
