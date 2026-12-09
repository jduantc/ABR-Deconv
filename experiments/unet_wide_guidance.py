"""Wide U-Net DPS guidance sweep on synthetic ABRs plus recorded EEG."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('WANDB_BASE_URL','https://api.forge.coreweave.com')
import csv, json, sys, hashlib
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT)]
import realistic_eeg as data
from realistic_eeg_study import stats,estimate
from models.abr_denoiser import UNetDenoiser

OUT=ROOT/'results/unet_wide_guidance'
CHECKPOINT=Path('/mnt/sde2/cs163/abr_dataset_study/C_richer.pt')
GRID=[0,1e-5,3e-5,1e-4,3e-4,.001,.003,.01,.03,.1,.3,1,3,10,30,100,300,1000]

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists(): raise FileExistsError('Results already exist; do not overwrite')
    torch.set_num_threads(1)
    checkpoint=torch.load(CHECKPOINT,map_location='cuda',weights_only=True)
    model=UNetDenoiser().cuda().eval().requires_grad_(False)
    model.load_state_dict(checkpoint['state']); scale=float(checkpoint['scale'])
    protocol={'checkpoint':str(CHECKPOINT),'sha256':hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),'model':'richer ABR U-Net, 20k updates','grid':GRID,'val_subject':'sub-exp302','test_subject':'sub-exp304','val_count':8,'test_count':10,'val_draws':8,'test_draws':16,'condition':'recorded quiet EEG at native amplitude with synthetic known ABR and real 4 kHz left pulse timing','note':'Exploratory: both subjects used in previous experiments; 500 ms windows, one null control. Validation selects guidance; no real EEG ground truth. Guidance is unnormalized RMS in model units.'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));(OUT/'STATUS.txt').write_text('RUNNING\n')
    import wandb
    run=wandb.init(entity='abr-deconv',project='abr-unet-guidance',name='Wide guidance sweep',config=protocol)
    (OUT/'forge_url.txt').write_text(run.url)
    val,meta,_=data.build('sub-exp302',8,27111,27112)
    (OUT/'validation_sources.json').write_text(json.dumps(meta,indent=2))
    obs=val['real_quiet_native'];st=stats(obs,scale,'cuda');rows=[]
    for g in GRID:
        try:
            pred=estimate(model,st,scale,g,8,881)
            errs=np.sqrt(np.mean((pred-obs['truth'])**2,axis=1))
            value=float(errs.mean()) if np.isfinite(errs).all() else None
        except RuntimeError as exc:
            print('FAILED',g,str(exc),flush=True);value=None
        rows.append({'guidance':g,'validation_rmse_uv':value})
        write(OUT/'validation.csv',rows)
        print('VALIDATION',g,value,flush=True)
        if value is not None:run.log({'guidance':g,'validation_rmse_uv':value})
    valid=[r for r in rows if r['validation_rmse_uv'] is not None]
    selected=min(valid,key=lambda r:r['validation_rmse_uv'])
    (OUT/'selection.json').write_text(json.dumps(selected,indent=2));(OUT/'SELECTION_FROZEN').write_text('Selected before constructing the test set.\n')
    test,meta,_=data.build('sub-exp304',10,27113,27114)
    (OUT/'test_sources.json').write_text(json.dumps(meta,indent=2))
    obs=test['real_quiet_native'];st=stats(obs,scale,'cuda');out=[];preds={'truth':obs['truth']}
    for label,g in [('selected',selected['guidance']),('no_guidance',0.)]:
        pred=estimate(model,st,scale,g,16,991);preds[label]=pred
        for i,e in enumerate(np.sqrt(np.mean((pred-obs['truth'])**2,axis=1))):
            out.append({'method':label,'guidance':g,'record':i,'null_control':i==9,'rmse_uv':float(e)})
    write(OUT/'test.csv',out);np.savez_compressed(OUT/'predictions.npz',**preds)
    positive=[r for r in valid if r['guidance']>0]
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    ax.semilogx([r['guidance'] for r in positive],[r['validation_rmse_uv'] for r in positive],'-o',color='#326e8a',markersize=4)
    baseline=next(r['validation_rmse_uv'] for r in valid if r['guidance']==0)
    ax.axhline(baseline,color='#c8794a',linestyle='--',label='No guidance')
    ax.set(xlabel='Guidance strength (log scale)',ylabel='Validation ABR RMSE (µV)',title='U-Net guidance on recorded EEG background');ax.legend(frameon=False)
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'validation_guidance.{ext}',dpi=180)
    plt.close(fig)
    testmean={k:float(np.mean([r['rmse_uv'] for r in out if r['method']==k])) for k in ('selected','no_guidance')}
    (OUT/'summary.json').write_text(json.dumps({'selection':selected,'test_rmse_uv':testmean,'upper_boundary_selected':selected['guidance']==GRID[-1]},indent=2))
    (OUT/'REPORT.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>U-Net guidance sweep</title><style>body{{font:17px/1.6 system-ui;max-width:950px;margin:50px auto;color:#233649}}img{{max-width:100%}}</style><h1>U-Net guidance sweep</h1><p>Selected guidance: <b>{selected['guidance']}</b>. Validation RMSE: {selected['validation_rmse_uv']:.6f} µV. Test RMSE: {testmean['selected']:.6f} µV; zero-guidance test RMSE: {testmean['no_guidance']:.6f} µV.</p><img src="validation_guidance.png"><p>Known synthetic ABRs combined with recorded pre-playback EEG, 0.5 s, single 4 kHz left pulse train. Validation: 8 cases; test: 10 including one null. These subjects have appeared in earlier work, so results are exploratory. A zero selection ignores EEG. Actual speech EEG and Carney/Verhulst simulations were not evaluated here.</p>''')
    run.log({'selected_guidance':selected['guidance'],'test_selected_rmse_uv':testmean['selected'],'test_zero_rmse_uv':testmean['no_guidance'],'guidance_plot':wandb.Image(str(OUT/'validation_guidance.png'))})
    run.finish();(OUT/'STATUS.txt').write_text('COMPLETE\n')

if __name__=='__main__':main()
