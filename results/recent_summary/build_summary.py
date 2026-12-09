"""Summarize existing reconstruction experiments and create presentation figures."""
import csv, json, html
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
R=OUT.parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'grid.alpha':.2})

def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def save(fig,name):
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'{name}.{ext}',dpi=200,facecolor='white')
    plt.close(fig)

def mean(rows):return np.mean([float(r['rmse_uv']) for r in rows])

old=read(R/'mlp_unet_eeg_comparison/old_test_per_record.csv')
new=read(R/'mlp_unet_eeg_comparison/new_test_per_record.csv')
models=['existing_mlp_2m','mlp','unet']; labels=['Existing MLP','Tuned MLP','U-Net']
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
vals=[mean([r for r in old if r['model']==m]) for m in models]
bars=ax.bar(labels,vals,color=['#a6b1c2','#5478aa','#2a9d8f'],width=.58)
ax.bar_label(bars,fmt='%.5f',padding=4);ax.set(ylabel='Mean ABR RMSE (µV)',title='Original simulated EEG: U-Net vs MLP')
ax.set_ylim(0,max(vals)*1.25);ax.grid(axis='y');save(fig,'01_original_eeg')

fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
models=['mlp','unet'];vals=[mean([r for r in new if r['model']==m and r['condition']=='real_quiet_native' and r['method']=='selected']) for m in models]
bars=ax.bar(['MLP · guidance 0.1','U-Net · guidance 0'],vals,color=['#5478aa','#2a9d8f'],width=.5)
ax.bar_label(bars,fmt='%.5f',padding=4);ax.set(ylabel='Mean ABR RMSE (µV)',title='Recorded EEG background: native amplitude');ax.set_ylim(0,max(vals)*1.25);ax.grid(axis='y');save(fig,'02_recorded_background')

pilot=read(R/'abr_dataset_study/pilot_test_metrics.csv');names=['A_current','B_calibrated','C_richer','D_templates','E_mixed'];labels=['Current','Calibrated','Richer','Templates','Mixed']
vals=[mean([r for r in pilot if r['dataset']==m and r['condition']=='real_quiet_native']) for m in names]
fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained');bars=ax.bar(labels,vals,color=['#a6b1c2','#7491b2','#2a9d8f','#c7875b','#667c9c'])
ax.bar_label(bars,fmt='%.5f',padding=4,fontsize=9);ax.axhline(.01811545989854432,color='#5a6472',linestyle='--',label='Always predict zero')
ax.set(ylabel='Mean ABR RMSE (µV)',title='Five ABR training datasets · U-Net pilot');ax.set_ylim(0,max(vals)*1.28);ax.legend(frameon=False);ax.grid(axis='y');save(fig,'03_dataset_pilot')

g=read(R/'unet_wide_guidance/validation.csv');positive=[r for r in g if float(r['guidance'])>0 and r['validation_rmse_uv']]
fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained');ax.semilogx([float(r['guidance']) for r in positive],[float(r['validation_rmse_uv']) for r in positive],'-o',color='#326e8a',markersize=4)
ax.axhline(float(g[0]['validation_rmse_uv']),color='#c8794a',linestyle='--',label='Zero guidance · selected')
ax.set(xlabel='Guidance strength (log scale)',ylabel='Validation ABR RMSE (µV)',title='Wide guidance sweep · realistic background');ax.grid(True);ax.legend(frameon=False);save(fig,'04_guidance_sweep')

snapshot=json.loads((R/'training_progress_2026_11_20/snapshot.json').read_text())
rows=[r for r in snapshot['validation'] if r['ema_rate']=='0.005' and int(r['update']) in (500000,1000000,2000000,5000000)]
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained');ax.plot([int(r['update'])/1e6 for r in rows],[float(r['rmse_uv']) for r in rows],'-o',color='#5478aa',lw=2.5)
ax.set(xlabel='MLP training updates (millions)',ylabel='Validation ABR RMSE (µV)',title='Training longer: reconstruction approaches a plateau');ax.grid(True);save(fig,'05_training_length')

sections=[('01_original_eeg','Original synthetic EEG','The tuned U-Net had lower mean test RMSE than both MLPs across three white-noise levels. Both new models trained for 2 million updates. The existing MLP used a different batch size; this is not a pure architecture ablation.'),('02_recorded_background','Recorded EEG background','Known synthetic ABRs were mixed with real pulse timing and recorded pre-playback EEG. MLP guidance was 0.1; U-Net guidance was zero, so its estimate ignored the EEG. One held-out participant, 10 cases including one null.'),('03_dataset_pilot','ABR training datasets','Five U-Nets trained for 20,000 updates. Richer synthetic training had the lowest mean RMSE, but every model selected zero guidance. The test included noisy estimated references and synthetic targets; reference-derived targets also incurred extra acquisition filtering in the simulator. The dashed line is a zero-output baseline.'),('04_guidance_sweep','Wide guidance search','The richer-data U-Net was evaluated from zero through 1,000. Zero guidance gave the best validation RMSE (0.02288 µV); test RMSE was 0.01893 µV. The subjects appeared in earlier work, and the sample is small. This does not demonstrate EEG-driven recovery.'),('05_training_length','Training duration','The MLP checkpoint study used synthetic validation data and normalized guidance. Reconstruction improved through about 2 million updates and changed little at 5 million. This is one training run, so small changes do not establish a general optimum.')]
settings = {
    '01_original_eeg': 'Training: 2 million updates per model, 20,000 training ABRs. The new MLP and U-Net used batch 64 and learning rates 0.0002 and 0.0004 respectively. The existing MLP used batch 256. Reconstruction: 200 diffusion steps, guidance 6.25 for each model, 32 samples averaged per EEG, three white-noise levels.',
    '02_recorded_background': 'Training: the same 2-million-update MLP and U-Net checkpoints. Reconstruction: 200 diffusion steps, 16 samples averaged. At native background amplitude, validation selected guidance 0.1 for MLP and 0 for U-Net. Validation used exp302 and test used exp303, with 10 test cases including one zero target.',
    '03_dataset_pilot': 'Training: five U-Nets, each 20,000 updates with batch 64, learning rate 0.0002, and one training seed. Reconstruction: 200 diffusion steps, 16 test samples averaged. All five selected guidance 0 from the grid 0, 0.1, 0.3, 1, 3, 6.25 and 12.',
    '04_guidance_sweep': 'Training: the richer-data U-Net from the 20,000-update pilot. Reconstruction: 200 diffusion steps, 8 validation samples and 16 test samples averaged. Guidance was tested from 0 to 1,000 across 18 values and 0 was selected on validation.',
    '05_training_length': 'Training: one MLP run with checkpoints at 0.5, 1, 2 and 5 million updates, EMA update rate 0.005. Reconstruction: 200 diffusion steps and noise-normalized guidance 10, 31.6 and 100 at noise SDs 0.05, 0.2 and 0.5 µV respectively. These strengths use a different loss scaling from the other graphs.'
}
content = ''.join(
    f'<section><h2>{html.escape(title)}</h2><img src="{name}.png" alt="{html.escape(title)}"><p>{html.escape(desc)}</p><p class="settings"><strong>Experiment settings</strong><br>{html.escape(settings[name])}</p></section>'
    for name, title, desc in sections
)
(OUT/'REPORT.html').write_text('''<!doctype html><html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Recent ABR reconstruction results</title><style>body{font:17px/1.6 system-ui;color:#203348;background:#f3f6fa;max-width:1050px;margin:40px auto;padding:0 20px}section{background:white;border-radius:12px;padding:24px;margin:20px 0}img{width:100%}h1{font-size:2.4em}a{color:#246e8d}.note{background:#fff5e8;padding:15px}.settings{background:#edf4f8;border-radius:8px;padding:14px}</style><h1>Recent ABR reconstruction results</h1><section><p>These experiments measure the difference between a reconstructed ABR and a known synthetic or estimated target. Lower RMSE is better.</p><p class="note">The newest realistic-background experiments selected zero EEG guidance. Their results mainly assess the waveform prior and do not establish recovery from real EEG.</p></section>'''+content+'''<section><h2>Real EEG: what we know</h2><p>Phoom’s exp301 wizard comparison reported 5-minute RMSE against a 35-minute reference: Gaussian 0.0066 µV, diffusion 0.0071 µV, and paper estimator 0.0129 µV. The reference includes the scored minutes, so noise is shared and the comparison can be biased. It is not ground-truth RMSE. The requested disjoint-reference comparison remains outstanding.</p><p>Sources: <a href="../mlp_unet_eeg_comparison/REPORT.html">MLP/U-Net comparison</a> · <a href="../abr_dataset_study/PILOT_REPORT.html">Dataset pilot</a> · <a href="../unet_wide_guidance/REPORT.html">Wide guidance sweep</a> · <a href="../training_progress_2026_11_20/TRAINING_PROGRESS_REPORT.html">Training snapshot</a> · <a href="https://forge.coreweave.com/wandb/abr-deconv/abr-unet-guidance/runs/gy9fxrg4">Guidance on Forge</a></p></section></html>''',encoding='utf-8')
print('Created',OUT/'REPORT.html')
