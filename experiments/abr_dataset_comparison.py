"""Compare five ABR priors using held-out recorded EEG background."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('WANDB_BASE_URL', 'https://api.forge.coreweave.com')
import csv
import json
import sys
from pathlib import Path
import copy
import numpy as np
import torch
from scipy.signal import sosfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]
import realistic_eeg as eeg
from deconv.abr_eeg_pipeline import reference_channels_uv, recording_filter_sos
from data.abr_waveforms import generate_responses
from models.abr_denoiser import UNetDenoiser
from diffusion.abr_schedule import cosine_schedule, make_training_pair
from realistic_eeg_study import stats, estimate

OUT = ROOT / 'results/abr_dataset_study'
CACHE = Path('/mnt/sde2/cs163/abr_dataset_study')
NAMES = ('A_current', 'B_calibrated', 'C_richer', 'D_templates', 'E_mixed')


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def reference(subject):
    """Estimate a 4 kHz-left reference from the wizard trials, in µV."""
    dst = CACHE / f'{subject}_reference.npz'
    if dst.exists():
        return np.load(dst)['wave']
    src = eeg.source(subject)
    _, _, _, meta = eeg.pulse_source(src)
    trials = [r for r in src['events'] if r['trial_type'] == 'stimulus_start' and r['stimulus_type'] == 'wizard']
    n = 101000
    xy = np.zeros(n, complex)
    xx = np.zeros(n)
    fxy = np.zeros(n, complex)
    fxx = np.zeros(n)
    weight = 0.
    used = 0
    for tr in trials:
        start = int(tr['sample_corrected'])
        if start < 10000 or start + n > len(src['raw']):
            continue
        path = eeg.DATA / 'stimuli/exp3_f0s2/wizard' / f"wizard_shifted_{int(float(tr['token']))+1:04d}.hdf5"
        if not path.exists():
            continue
        segment = reference_channels_uv(src['raw'][start-10000:start+n], src['resolution'])
        y = sosfilt(recording_filter_sos(), segment)[10000:]
        y -= y.mean()
        with eeg.h5py.File(path) as f:
            d = f['expyfun']
            fs = float(np.asarray(d['key_fs'][()]).reshape(-1)[0])
            trains = []
            for key, count in [('key_pulseinds_true', 10), ('key_pulseinds_fake', 5)]:
                x = np.zeros((count, n))
                for i in range(count):
                    ix = (np.asarray(d[key][f'idx_{i}'][()])/fs/meta['clock_adjust']*10000).astype(int)
                    x[i, ix[(ix >= 0) & (ix < n)]] = 1
                trains.append(np.fft.fft(x, axis=-1))
        X, F = trains
        Y = np.fft.fft(y)
        w = 1 / y.var()
        xy += X[6].conj() * Y * w
        xx += np.mean(abs(X)**2, axis=0)
        fxy += np.mean(F.conj(), axis=0) * Y * w
        fxx += np.mean(abs(F)**2, axis=0)
        weight += w
        used += 1
    if used < 30:
        raise ValueError(f'Insufficient usable trials for {subject}: {used}')
    response = np.fft.ifft(xy / weight / np.maximum(xx / used, 1e-12)).real
    response -= np.fft.ifft(fxy / weight / np.maximum(fxx / used, 1e-12)).real
    wave = response[(np.arange(256)-50) % n]
    np.savez_compressed(dst, wave=wave, trials=used, subject=subject)
    print('REFERENCE', subject, used, flush=True)
    return wave


def augment(template, count, rng):
    time = np.arange(256)
    shifts = rng.uniform(-3, 3, count)
    gains = np.exp(rng.normal(0, .2, count))
    return np.array([np.interp(time-s, time, template, left=0, right=0)*g for s,g in zip(shifts,gains)])


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    import wandb
    protocol = {'architecture':'unet', 'prediction':'v', 'diffusion_steps':200, 'training_reference_subject':'sub-exp301', 'validation_subject':'sub-exp302',
                'test_subject':'sub-exp304', 'updates':20000, 'batch':64, 'lr':.0002,
                'seed':42, 'training_count':20000, 'guidance_grid':[0,.1,.3,1,3,6.25,12],
                'scope':'Initial single-reference-subject, single-band pilot; not the full multi-subject or multi-minute study',
                'reference':'Unpostfiltered 4kHz left paper-style estimate, already acquisition filtered; no extra 150Hz highpass',
                'targets':'Noisy reference estimates used as declared simulation truth. Not noise-free physiological ground truth.'}
    save_json(OUT/'pilot_protocol.json', protocol)
    (OUT/'STATUS.txt').write_text('BUILDING_REFERENCES\n')
    run = wandb.init(entity='abr-deconv', project='abr-deconv-datasets', name='Five ABR datasets: U-Net pilot', config=protocol)
    (OUT/'forge_url.txt').write_text(run.url)
    train_ref = reference('sub-exp301')
    val_ref = reference('sub-exp302')
    test_ref = reference('sub-exp304')
    rng = np.random.default_rng(42)
    a, zeros = generate_responses(20000, 20261039)
    a = a.astype(float) * .1
    peak = np.max(abs(train_ref))
    b = a * peak / max(np.median(np.max(abs(a[~zeros]), axis=1)), 1e-9)
    t = (np.arange(256)-50)/10
    rich = np.zeros_like(a)
    for lat, width, amp in [(1.7,.25,.3),(3.9,.3,.4),(5.8,.45,1),(7.5,.9,-.8),(13,2.5,.4)]:
        rich += rng.normal(amp,.1,(len(a),1))*np.exp(-.5*((t-rng.normal(lat,.25,(len(a),1)))/width)**2)
    rich *= peak
    d = augment(train_ref, len(a), rng)
    mixed = np.concatenate([rich[:10000], d[:10000]])
    datasets = dict(zip(NAMES, [a,b,rich,d,mixed]))
    for name, waves in datasets.items():
        waves[zeros] = 0
        np.savez_compressed(CACHE/f'{name}.npz', responses_uv=waves.astype('float32'), is_zero=zeros)
    save_json(OUT/'dataset_locations.json', {name:str(CACHE/f'{name}.npz') for name in NAMES})
    (OUT/'STATUS.txt').write_text('TRAINING\n')
    validation, _, _ = eeg.build('sub-exp302', 8, 19851, 19852)
    test, _, _ = eeg.build('sub-exp304', 10, 19853, 19854)
    # Each candidate is scored on identical real-reference and independent synthetic targets.
    for observations, ref in [(validation,val_ref),(test,test_ref)]:
        for condition, obs in observations.items():
            truth = augment(ref, len(obs['truth']), np.random.default_rng(318))
            truth[::2] = obs['truth'][::2]
            truth[-1] = 0
            obs['truth'] = truth
            obs['eeg'] = truth @ obs['matrix'].T + obs['noise']
    selection = {}; results=[]; predictions={}
    scale = max(float(np.std(train_ref)), 1e-6)
    for name, waves in datasets.items():
        torch.manual_seed(42)
        model = UNetDenoiser().cuda()
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=0)
        x = torch.tensor(waves/scale, dtype=torch.float32, device='cuda')
        schedule = cosine_schedule().cuda()
        for step in range(1,20001):
            clean = x[torch.randint(len(x),(64,),device='cuda')]
            ts = torch.randint(200,(64,),device='cuda')
            noisy, target = make_training_pair(clean,ts,torch.randn_like(clean),schedule)
            loss = (model(noisy,ts)-target).square().mean()
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
            with torch.no_grad():
                for e,p in zip(ema.parameters(),model.parameters()): e.lerp_(p,.005)
            if step % 1000 == 0:
                run.log({f'{name}/training_v_mse':float(loss),'update':step})
                print('TRAIN',name,step,float(loss),flush=True)
        torch.save({'state':ema.state_dict(),'scale':scale},CACHE/f'{name}.pt')
        val = validation['real_quiet_native']; st = stats(val,scale,'cuda'); scores=[]
        for g in protocol['guidance_grid']:
            p=estimate(ema,st,scale,g,4,88)
            scores.append((float(np.sqrt(np.mean((p-val['truth'])**2,axis=1)).mean()),g))
        selection[name]=min(scores)[1]
        save_json(OUT/'pilot_selection.json',selection)
        for c in ('real_quiet_half','real_quiet_native','real_quiet_double'):
            obs=test[c];p=estimate(ema,stats(obs,scale,'cuda'),scale,selection[name],16,99)
            predictions[name+'_'+c]=p
            for i,err in enumerate(np.sqrt(np.mean((p-obs['truth'])**2,axis=1))):
                results.append({'dataset':name,'condition':c,'record':i,'guidance':selection[name],'rmse_uv':float(err)})
            run.log({f'{name}/{c}/test_rmse_uv':float(np.sqrt(np.mean((p-obs['truth'])**2,axis=1)).mean())})
        with (OUT/'pilot_test_metrics.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    np.savez_compressed(CACHE/'pilot_predictions.npz',truth=test['real_quiet_native']['truth'],**predictions)
    run.finish()
    (OUT/'STATUS.txt').write_text('PILOT_COMPLETE\n')

if __name__ == '__main__':
    main()
