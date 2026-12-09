"""Add the earlier DiffWave architecture screen to the summary."""
import glob,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('/home/leki/Caltech/Year 4/CS163/ABR-Deconv-publish/Leo/runs/arch_comparison/full')
out=Path(__file__).resolve().parent
models=['mlp','unet','unet_t','diffwave_s','diffwave_m']
labels=['MLP','U-Net','U-Net + time','DiffWave-S','DiffWave-M']
data={m:[json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(root/m/'seed*'/'result.json')))] for m in models}
means=[np.mean([r['recon_rmse_uv_mean'] for r in data[m]]) for m in models]
fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained');bars=ax.bar(labels,means,color=['#a6b1c2','#5478aa','#2a9d8f','#b789b4','#805da9']);ax.bar_label(bars,fmt='%.5f',padding=4,fontsize=9)
for i,m in enumerate(models):ax.scatter([i]*len(data[m]),[r['recon_rmse_uv_mean'] for r in data[m]],s=15,color='#243344',zorder=3)
ax.set(ylabel='Mean reconstruction RMSE (µV)',title='Architecture screen · synthetic EEG');ax.set_ylim(0,max(means)*1.25);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
for ext in ('png','pdf','svg'):fig.savefig(out/f'06_diffwave_comparison.{ext}',dpi=200)
plt.close(fig)
(out/'diffwave_values.json').write_text(json.dumps({m:[{'seed':r['seed'],'rmse_uv':r['recon_rmse_uv_mean'],'lr':r['lr'],'guidance':r['guidance'],'updates':r['steps']} for r in data[m]] for m in models},indent=2))
p=out/'REPORT.html';s=p.read_text();marker='<section><h2>Real EEG: what we know</h2>'
section='<section><h2>DiffWave architecture screen</h2><img src="06_diffwave_comparison.png" alt="DiffWave and U-Net reconstruction RMSE"><p>In a separate 12,000-update study with 20,000 synthetic training waveforms and two seeds, DiffWave-M and U-Net with time conditioning both achieved about 0.00469 µV reconstruction RMSE; plain U-Net achieved 0.00499 µV. DiffWave performed better than plain U-Net in this setting. These are not the two-million-update experiments and do not establish performance on recorded EEG. Each dot is a training seed.</p><p class="settings"><strong>Experiment settings</strong><br>Training: 12,000 updates, 20,000 synthetic ABRs, batch 64, learning rate 0.001 and two training seeds for each architecture. Reconstruction: 200 diffusion steps, guidance 6.25 selected on validation and four samples averaged per test EEG. Each dot is a training seed.</p><p><a href="diffwave_values.json">Per-seed results and settings</a></p></section>'
latest = '<section><h2>DiffWave vs U-Net with recorded EEG background</h2><img src="../diffwave_realistic_eeg/comparison.png" alt="DiffWave versus U-Net on recorded background"><p>DiffWave-M test RMSE was 0.01956 µV and U-Net was 0.02022 µV using selected guidance. Zero guidance achieved 0.01728 µV and 0.01769 µV respectively on the same test cases.</p><p class="settings"><strong>Experiment settings</strong><br>Training: the same 12,000-update DiffWave-M and U-Net checkpoints, two seeds each, trained on 20,000 synthetic ABRs. Reconstruction: 200 diffusion steps. Guidance 3 was selected for each model and seed using exp302 validation data. Each test EEG used eight averaged samples, with 10 test cases from exp304 including one null. These subjects have appeared in earlier work.</p><p><a href="../diffwave_realistic_eeg/REPORT.html">Full comparison</a></p></section>'
section += latest
if marker not in s:raise RuntimeError('Report section missing')
p.write_text(s.replace(marker,section+marker),encoding='utf-8')
