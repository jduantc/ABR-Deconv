"""Compare saved architectures on recorded-background synthetic EEG."""
import argparse
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('WANDB_BASE_URL','https://api.forge.coreweave.com')
import csv, json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/'results/diffwave_realistic_eeg'
sys.path[:0]=[str(HERE),str(ROOT)]
import realistic_eeg as data
from realistic_eeg_study import stats,estimate
from models import abr_architectures as archs
GRID=[0,.0001,.001,.01,.03,.1,.3,1,3,10,30,100]

def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def predict(model,obs,scale,g,draws,seed):
    results=[]
    for i in range(len(obs['truth'])):
        sub={'matrix':obs['matrix'],'eeg':obs['eeg'][i:i+1]}
        results.append(estimate(model,stats(sub,scale,'cuda'),scale,g,draws,seed+i)[0])
    return np.stack(results)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--checkpoint-dir', type=Path, default=ROOT / 'runs/arch_comparison/full',
        help='Directory containing architecture/seedN/best_ema.pt checkpoints.',
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise FileExistsError('Output exists')
    torch.set_num_threads(1)
    config={'models':['unet','diffwave_m'],'training_updates':12000,'training_seeds':[0,1],
      'validation_subject':'sub-exp302','test_subject':'sub-exp304','guidance_grid':GRID,
      'validation_draws':4,'test_draws':8,'condition':'real 4kHz-left pulse timings and native recorded pre-playback EEG',
      'selection':'guidance selected separately per model and training seed on validation cases',
      'limitation':'Previously used subjects; 500ms; synthetic targets, not real ABR ground truth; 1 null per split; two training seeds'}
    (OUT/'protocol.json').write_text(json.dumps(config,indent=2));(OUT/'STATUS.txt').write_text('RUNNING\n')
    import wandb
    run=wandb.init(entity='abr-deconv',project='abr-diffwave-realistic',name='DiffWave vs U-Net recorded EEG background',config=config)
    (OUT/'forge_url.txt').write_text(run.url)
    validation,vm,_=data.build('sub-exp302',8,48271,48272)
    (OUT/'validation_sources.json').write_text(json.dumps(vm,indent=2))
    choices={};valrows=[];models={}
    for name in config['models']:
        for seed in config['training_seeds']:
            ck = args.checkpoint_dir / name / f'seed{seed}' / 'best_ema.pt'
            state=torch.load(ck,map_location='cuda',weights_only=True)
            model=archs.make(name).cuda().eval().requires_grad_(False);model.load_state_dict(state['state'])
            scale=float(state['scale']);models[(name,seed)]=(model,scale)
            obs=validation['real_quiet_native'];scores=[]
            for g in GRID:
                try:
                    p=predict(model,obs,scale,g,4,881)
                    score=float(np.sqrt(np.mean((p-obs['truth'])**2,axis=1)).mean())
                    if not np.isfinite(score):score=None
                except RuntimeError as e:
                    print('FAIL',name,seed,g,str(e),flush=True);score=None
                row={'model':name,'seed':seed,'guidance':g,'rmse_uv':score};valrows.append(row);save(OUT/'validation.csv',valrows)
                if score is not None:scores.append(row);run.log({f'validation/{name}/seed{seed}/rmse_uv':score,'guidance':g})
                print('VALIDATION',row,flush=True)
            choices[f'{name}_{seed}']=min(scores,key=lambda r:r['rmse_uv'])
    (OUT/'selection.json').write_text(json.dumps(choices,indent=2));(OUT/'SELECTION_FROZEN').write_text('Frozen before test generation.\n')
    test,tm,_=data.build('sub-exp304',10,48273,48274)
    (OUT/'test_sources.json').write_text(json.dumps(tm,indent=2));rows=[];predictions={'truth':test['real_quiet_native']['truth']}
    for (name,seed),(model,scale) in models.items():
        obs=test['real_quiet_native'];g=choices[f'{name}_{seed}']['guidance']
        for method,value in [('selected',g),('zero',0)]:
            p=predict(model,obs,scale,value,8,991);predictions[f'{name}_{seed}_{method}']=p
            for i,e in enumerate(np.sqrt(np.mean((p-obs['truth'])**2,axis=1))):
                rows.append({'model':name,'seed':seed,'method':method,'guidance':value,'record':i,'null_control':i==9,'rmse_uv':float(e)})
            run.log({f'test/{name}/seed{seed}/{method}_rmse_uv':float(np.sqrt(np.mean((p-obs['truth'])**2,axis=1)).mean())})
        save(OUT/'test.csv',rows)
    np.savez_compressed(OUT/'predictions.npz',**predictions)
    fig,ax=plt.subplots(figsize=(8,4.7),layout='constrained');names=['unet','diffwave_m'];labels=['U-Net','DiffWave-M'];means=[]
    for name in names:means.append(np.mean([r['rmse_uv'] for r in rows if r['model']==name and r['method']=='selected']))
    bars=ax.bar(labels,means,color=['#2a9d8f','#805da9'],width=.55);ax.bar_label(bars,fmt='%.5f',padding=4)
    for i,name in enumerate(names):
        for seed in [0,1]:ax.scatter(i,np.mean([r['rmse_uv'] for r in rows if r['model']==name and r['seed']==seed and r['method']=='selected']),color='#253344',s=22,zorder=3)
    ax.set(ylabel='ABR reconstruction RMSE (µV)',title='Recorded EEG background · lower is better');ax.set_ylim(0,max(means)*1.25);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'comparison.{ext}',dpi=200)
    (OUT/'summary.json').write_text(json.dumps({'mean_test_rmse_uv':dict(zip(names,means)),'selection':choices},indent=2))
    (OUT/'REPORT.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>DiffWave vs U-Net</title><style>body{{font:17px/1.6 system-ui;max-width:900px;margin:50px auto;color:#203348}}img{{width:100%}}</style><h1>DiffWave vs U-Net</h1><p>U-Net mean test RMSE {means[0]:.6f} µV; DiffWave-M {means[1]:.6f} µV. Dots show training seeds.</p><img src="comparison.png"><p>Known synthetic ABRs, real 4 kHz left pulse timing, native recorded EEG background, 500 ms, 10 test cases including one null. Guidance selected per model and seed using eight validation cases. Both participants were used previously, so this is exploratory. Zero guidance ignores the EEG.</p><pre>{json.dumps(choices,indent=2)}</pre>''')
    run.log({'comparison':wandb.Image(str(OUT/'comparison.png'))});run.finish();(OUT/'STATUS.txt').write_text('COMPLETE\n')

if __name__=='__main__':main()
