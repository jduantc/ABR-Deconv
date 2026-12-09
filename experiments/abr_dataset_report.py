"""Plot the completed five-dataset pilot without changing its selections."""
import base64
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / 'results/abr_dataset_study'
with (OUT / 'pilot_test_metrics.csv').open() as f:
    rows = list(csv.DictReader(f))
names = sorted({r['dataset'] for r in rows})
conditions = ['real_quiet_half', 'real_quiet_native', 'real_quiet_double']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig, ax = plt.subplots(figsize=(10,5), layout='constrained')
colors = ['#5979bc','#329f98','#c99349']
x = np.arange(len(names))
for j,c in enumerate(conditions):
    means = [np.mean([float(r['rmse_uv']) for r in rows if r['dataset']==name and r['condition']==c]) for name in names]
    ax.bar(x+(j-1)*.25,means,.25,label=['Half background','Native background','Double background'][j],color=colors[j])
ax.set_xticks(x,['Current','Calibrated','Richer','Real templates','Mixed'])
ax.set_ylabel('ABR reconstruction RMSE (µV)')
ax.legend(frameon=False)
for ext in ['png','pdf','svg']:
    fig.savefig(OUT/f'pilot_comparison.{ext}',dpi=200)
img=base64.b64encode((OUT/'pilot_comparison.png').read_bytes()).decode()
table=''.join(f'<tr><td>{n}</td><td>{c}</td><td>{np.mean([float(r["rmse_uv"]) for r in rows if r["dataset"]==n and r["condition"]==c]):.6f}</td></tr>' for n in names for c in conditions)
(OUT/'PILOT_REPORT.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>Five ABR datasets</title><style>body{{max-width:1000px;margin:45px auto;padding:20px;font:17px/1.6 system-ui;color:#223348}}img{{width:100%}}td,th{{padding:10px;text-align:left}}</style><h1>Five ABR datasets: initial comparison</h1><p>Each U-Net trained for 20,000 updates with the same settings. Guidance was selected on exp302; the test uses exp304 recorded background. Training reference templates come from exp301 only. All models see identical test EEG.</p><img src="data:image/png;base64,{img}"><table><tr><th>Dataset</th><th>Background</th><th>Mean RMSE µV</th></tr>{table}</table><p>This is a single-band, 500 ms pilot with one training seed and one training reference participant. Real reference estimates retain measurement noise. Test targets combine independent synthetic examples and augmented held-out noisy reference estimates, with one zero-response case. Reference waveforms already contain acquisition filtering; applying them through the filtered simulator defines an additional filtered measurement. These results therefore do not establish performance on the unfiltered physiological ABR.</p><p>The broader multi-participant, multi-minute study and Gaussian and mean-waveform baseline comparisons remain to be completed. No population-level claim should be made from this pilot.</p>''')
print(OUT/'PILOT_REPORT.html')
