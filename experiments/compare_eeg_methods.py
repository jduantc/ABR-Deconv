"""Run the matched DPS, Wiener and least-squares experiments."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import fftconvolve
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from eeg_comparison_data import (FS, LAGS, SUBJECTS, DURATIONS, add, stats,
                                 no_edge_pulses, prepare, weight_function)
from legacy_phoom.data.synthetic import generate_responses
from diffusion.abr_schedule import cosine_schedule, clean_from_v

from models.abr_architectures import make

OUT = ROOT/'results/eeg_method_comparison'
GRID = [0., .1, .3, 1., 3., 6.25, 10., 30., 100., 300.]
WIENER_GRID = [.01, .1, 1., 10., 100.]
DRAWS = 8


def mean_square(terms, wave):
    A,b,yy,n = terms
    return (yy + wave@A@wave - 2*b@wave)/n


def rmse(a,b):
    return float(np.sqrt(np.mean((a-b)**2)))


def least_squares(A,b):
    return np.linalg.lstsq(A,b,rcond=1e-8)[0]


def marginal(terms):
    A,b,yy,n = terms
    if len(b)==256:
        return terms, lambda h: h
    nuisance = A[256:,256:]
    solved = np.linalg.solve(nuisance + np.eye(len(nuisance))*np.trace(nuisance)/len(nuisance)*1e-3,
                             np.column_stack((A[256:,:256],b[256:])))
    influence, intercept = solved[:,:-1], solved[:,-1]
    core = A[:256,:256] - A[:256,256:]@influence
    return ((core+core.T)*.5,b[:256]-A[:256,256:]@intercept,yy-b[256:]@intercept,n), (
        lambda h: np.r_[h, intercept-influence@h])


class CudaDPS:
    """Replay the same reverse step with fixed buffers and new inputs each step."""
    def __init__(self, model, cases, draws):
        schedule = cosine_schedule().cuda()
        a = schedule[:,None,None]
        previous = torch.cat([torch.ones_like(a[:1]),a[:-1]])
        alpha = a/previous
        beta = 1-alpha
        self.coeffs = torch.stack([previous.sqrt()*beta/(1-a),
                                   alpha.sqrt()*(1-previous)/(1-a),
                                   (beta*(1-previous)/(1-a)).sqrt()])
        self.A = torch.zeros((cases,256,256),device='cuda')
        self.b = torch.zeros((cases,256),device='cuda')
        self.yy = torch.ones(cases,device='cuda')
        self.current = torch.zeros((cases,draws,256),device='cuda')
        self.step = torch.zeros(cases*draws,dtype=torch.long,device='cuda')
        self.noise = torch.zeros_like(self.current)
        self.factors = torch.zeros((3,1,1),device='cuda')
        self.guidance = torch.zeros((),device='cuda')

        def update():
            x = self.current.detach().requires_grad_(True)
            clean = clean_from_v(x.flatten(0,1),model(x.flatten(0,1),self.step),
                                 self.step,schedule).reshape_as(x)
            energy = ((clean@self.A*clean).sum(-1)
                      -2*(clean*self.b[:,None]).sum(-1)+self.yy[:,None])
            grad = torch.autograd.grad(energy.clamp_min(1e-12).sqrt().sum(),x)[0]
            c1,c2,c3 = self.factors
            with torch.no_grad():
                self.current.copy_(c1*clean+c2*x+c3*self.noise-self.guidance*grad)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                update()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            update()

    def run(self, A, b, yy, guidance, seed):
        self.A.copy_(A)
        self.b.copy_(b)
        self.yy.copy_(yy)
        self.guidance.fill_(guidance)
        rng = torch.Generator(device='cuda').manual_seed(seed)
        self.current.normal_(generator=rng)
        for t in range(self.coeffs.shape[1]-1,-1,-1):
            self.step.fill_(t)
            self.factors.copy_(self.coeffs[:,t])
            if t:
                self.noise.normal_(generator=rng)
            self.graph.replay()
        return self.current.detach().cpu().numpy()


def dps(model, scale, cases, guidance, device, draws_per_case=DRAWS, graphs=None):
    waves = []
    schedule = cosine_schedule().to(device)
    def tensor(x):
        return torch.as_tensor(np.asarray(x),dtype=torch.float32,device=device)
    for start in range(0,len(cases),4):
        chunk = cases[start:start+4]
        As,bs,ys = [],[],[]
        for case in chunk:
            A,b,yy,n = case['core']
            As.append(A/n); bs.append(b/(n*scale)); ys.append(yy/(n*scale**2))
        A,b,yy = tensor(As),tensor(bs),tensor(ys)
        if graphs is not None:
            shape = (len(chunk),draws_per_case)
            if shape not in graphs:
                graphs[shape] = CudaDPS(model,*shape)
            result = graphs[shape].run(A,b,yy,guidance,202640+start)*scale
            waves.extend(result)
            continue
        generator = torch.Generator(device=device).manual_seed(202640+start)
        current = torch.randn((len(chunk),draws_per_case,256),generator=generator,device=device)
        for t in range(len(schedule)-1,-1,-1):
            current = current.detach().requires_grad_(guidance!=0)
            step = torch.full((len(chunk)*draws_per_case,),t,dtype=torch.long,device=device)
            clean = clean_from_v(current.flatten(0,1), model(current.flatten(0,1),step),
                                 step,schedule).reshape_as(current)
            gradient = 0
            if guidance:
                energy = ((clean@A*clean).sum(-1)-2*(clean*b[:,None]).sum(-1)+yy[:,None])
                gradient = torch.autograd.grad(energy.clamp_min(1e-12).sqrt().sum(),current)[0]
            a = schedule[t]
            previous = schedule[t-1] if t else torch.ones_like(a)
            alpha = a/previous
            beta = 1-alpha
            mean = previous.sqrt()*beta/(1-a)*clean.detach()
            mean += alpha.sqrt()*(1-previous)/(1-a)*current.detach()
            variance = beta*(1-previous)/(1-a)
            noise = torch.randn(current.shape,generator=generator,device=device) if t else 0
            current = mean+variance.sqrt()*noise-guidance*gradient
        result = current.detach().cpu().numpy()*scale
        waves.extend(result)
    return np.stack(waves)


def case(name, fit, target, noise_var, **fields):
    core, expand = marginal(fit)
    return dict(name=name, fit=fit, core=core, expand=expand, target=target,
                noise_var=noise_var, **fields)


def estimated_white_noise(z, level):
    z = z-z.mean()
    return z*(level/np.sqrt(np.mean(z**2)))


def conv(p,h):
    return fftconvolve(p,h)[50:50+len(p)]


def synthetic(recordings, physiology):
    cases = {}
    isolated = physiology['truth']
    p_all, signal_all = physiology['pulses'],physiology['noiseless']
    p_all = np.stack([no_edge_pulses(p.copy()) for p in p_all])
    effective = least_squares(*add([stats(p,y) for p,y in zip(p_all[:4],signal_all[:4])])[:2])
    for i in range(12):
        split = 'validation' if i<4 else 'test'
        rng = np.random.default_rng(6004+i)
        waves, absent = generate_responses(8,3400+i)
        h = waves[~absent][0].astype(float)*.1
        subject = SUBJECTS[0] if split=='validation' else SUBJECTS[1+i%2]
        quiet = recordings[subject]['quiet']
        for duration in (.5,5,30):
            n = int(FS*duration)
            p = np.zeros(n)
            ix = np.cumsum(rng.integers(65,155,n//60))
            p[ix[ix<n]] = 1
            no_edge_pulses(p)
            clean = conv(p,h)
            z = rng.normal(size=n)
            for sigma in (.05,.2,.5):
                label = f'white_{sigma:g}_{duration:g}'
                y = clean+sigma*z
                cases.setdefault(label,[]).append(case(f'case{i:02d}',stats(p,y),h,sigma**2,
                    split=split, seconds=duration, noise_uv=sigma, y=y, clean=clean, p=p))
            if duration<=5 and n<=min(len(r['quiet']) for r in recordings.values()):
                start = rng.integers(len(quiet)-n+1)
                bg = quiet[start:start+n]-quiet[start:start+n].mean()
                sigma = float(bg.std())
                for label,noise,weights in [('calibrated_white',estimated_white_noise(z,sigma),None),
                    ('recorded_white_model',bg,None),('recorded_colored_model',bg,weight_function(quiet))]:
                    y = clean+noise
                    var = noise_variance(quiet,weights) if weights else sigma**2
                    cases.setdefault(f'{label}_{duration:g}',[]).append(case(f'case{i:02d}',
                        stats(p,y,weights),h,var,split=split,seconds=duration,noise_uv=sigma,y=y,clean=clean,p=p))
        # Two training-only sequences yield tuning cases, distinct from all test trains.
        j = i%4 if split=='validation' else i
        p,y0 = p_all[j],signal_all[j]
        for label in ('noiseless','white','background'):
            background = quiet[:len(p)]-quiet[:len(p)].mean()
            noise = {'noiseless':np.zeros_like(p),'white':.2*rng.normal(size=len(p)),
                     'background':background}[label]
            y = y0+noise
            sigma = float(noise.std())
            cases.setdefault('phys_'+label,[]).append(case(f'case{i:02d}',stats(p,y),
                isolated,max(sigma**2,1e-8),effective=effective,split=split,seconds=.5,
                noise_uv=sigma,y=y,clean=y0,p=p))
    return cases


def noise_variance(quiet,weights):
    if weights is None:
        return float(np.var(quiet))
    m = len(quiet)
    from scipy.fft import rfft, irfft
    return float(irfft(abs(rfft(quiet,m))**2*weights(m),m)[0]/m)


def recording_cases(recordings):
    groups = {}
    for subject, data in recordings.items():
        def terms(key):
            return tuple(data[f'{key}_{k}'] for k in ('A','b','yy','n'))

        ref, _ = marginal(terms('ref'))
        target = least_squares(*ref[:2])
        halves = [least_squares(*marginal(terms(k))[0][:2]) for k in ('half1','half2')]
        for seconds in DURATIONS:
            for design, key in [('single','raw'),('joint','raw'),('joint_colored','color')]:
                fit = terms(f'{key}_{seconds}')
                if design=='single':
                    fit = (fit[0][:256,:256],fit[1][:256],*fit[2:])
                held = terms('held')
                if design=='single':
                    held = (held[0][:256,:256],held[1][:256],*held[2:])
                weights = weight_function(data['quiet']) if key=='color' else None
                var = noise_variance(data['quiet'],weights)
                groups.setdefault(f'real_{design}_{seconds}',[]).append(case(subject,fit,
                    target,var,held=held,halves=halves,seconds=float(fit[3])/FS,
                    split='validation' if subject==SUBJECTS[0] else 'test',
                    noise_uv=float(data['quiet'].std())))
            if seconds==300:
                groups.setdefault('real_shuffle_300',[]).append(case(subject,terms('shuffle_300'),
                    target,noise_variance(data['quiet'],weight_function(data['quiet'])),held=terms('held'),
                    halves=halves,seconds=float(fit[3])/FS,
                    split='validation' if subject==SUBJECTS[0] else 'test',noise_uv=float(data['quiet'].std())))
    return groups


def prediction_score(c,h):
    if 'held' not in c:
        return rmse(h,c['target'])
    return mean_square(c['held'],c['expand'](h))


def write_csv(name, rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    path = ROOT/'results/long_architecture_comparison/diffwave_m_seed0_extended.pt'
    ck = torch.load(path,map_location=device,weights_only=True)
    model = make('diffwave_m').to(device).eval().requires_grad_(False)
    model.load_state_dict(ck['ema'])
    scale = float(ck['scale'])
    bank = generate_responses(4000,17051)[0].astype(float)*.1
    mu = bank.mean(0)
    eig,B = np.linalg.eigh(np.cov(bank.T))
    L = B[:,eig>1e-14]*np.sqrt(eig[eig>1e-14])
    recordings = {subject:prepare(subject,B[:,-4:],OUT) for subject in SUBJECTS}
    phys = dict(np.load(OUT/'physiology.npz'))
    groups = {**recording_cases(recordings),**synthetic(recordings,phys)}
    rows, choices, waves = [], {}, {}
    graphs = {} if device=='cuda' else None
    if all((OUT/file).exists() for file in ('metrics.csv','selection.json','predictions.npz')):
        with (OUT/'metrics.csv').open() as f:
            rows = list(csv.DictReader(f))
        choices = json.loads((OUT/'selection.json').read_text())
        waves = dict(np.load(OUT/'predictions.npz'))
    written = {row['group'] for row in rows}
    incomplete = {row['group'] for row in rows
                  if f"{row['group']}__{row['case']}__{row['method']}" not in waves}
    complete = written-incomplete
    for group in tuple(complete):
        selected = choices.get(group)
        if selected and (selected['guidance']==GRID[-1] or selected['wiener'] in (WIENER_GRID[0],WIENER_GRID[-1])) and not selected.get('expanded'):
            complete.remove(group)
    rows = [dict(row,dps_status=row.get('dps_status','')) for row in rows if row['group'] in complete]
    print('Completed groups loaded:',len(complete),flush=True)

    def wiener(c,penalty):
        A,b,_,_ = c['core']
        return mu+L@np.linalg.solve(L.T@A@L+penalty*c['noise_var']*np.eye(L.shape[1]),
                                   L.T@(b-A@mu))

    for group,cases in groups.items():
        if group in complete:
            continue
        matched = 'real_joint_colored_300' if group=='real_shuffle_300' else group
        validation = [c for c in cases if c['split']=='validation']
        test = [c for c in cases if c['split']=='test']
        if len(validation)==0 or len(test)==0:
            print('Insufficient cases',group,flush=True)
            continue
        if matched==group:
            previous = choices.get(group,{})
            gains = {float(k):v for k,v in previous.get('gains',{}).items()}
            penalties = {float(k):v for k,v in previous.get('penalties',{}).items()}

            def score_guidance(candidates):
                for g in candidates:
                    if g in gains:
                        continue
                    draws = dps(model,scale,validation,g,device,draws_per_case=4,graphs=graphs)
                    gains[g] = (float(np.mean([prediction_score(c,h.mean(0)) for c,h in zip(validation,draws)]))
                                if np.isfinite(draws).all() else 1e99)

            score_guidance(GRID)
            if min(gains,key=gains.get)==GRID[-1]:
                score_guidance([1000.,3000.])
            for penalty in WIENER_GRID:
                if penalty not in penalties:
                    penalties[penalty] = float(np.mean([prediction_score(c,wiener(c,penalty)) for c in validation]))
            boundary = min(penalties,key=penalties.get)
            extensions = {WIENER_GRID[0]:[.0001,.001],WIENER_GRID[-1]:[1000.,10000.]}
            for penalty in extensions.get(boundary,[]):
                penalties[penalty] = float(np.mean([prediction_score(c,wiener(c,penalty)) for c in validation]))
            choices[group] = dict(guidance=min(gains,key=gains.get),wiener=min(penalties,key=penalties.get),
                                  gains=gains,penalties=penalties,expanded=True)
        chosen = choices[matched]
        selected = chosen['guidance']
        guided = dps(model,scale,test,selected,device,graphs=graphs)
        unguided = guided if not selected else dps(model,scale,test,0.,device,graphs=graphs)
        print(group, 'guidance', selected,'Wiener multiplier', chosen['wiener'],flush=True)
        for c,draws,no_guide in zip(test,guided,unguided):
            failed = not np.isfinite(draws).all()
            if failed:
                print('Numerical failure at selected guidance; using unguided fallback:',group,c['name'],flush=True)
                draws = no_guide
            key = group+'__'+c['name']+'__'
            target = c['target']
            waves[key+'target'] = target
            waves[key+'dps_draws'] = draws
            A,b,_,_ = c['core']
            outputs = dict(dps=draws.mean(0),wiener=wiener(c,chosen['wiener']),
                           ls=least_squares(A,b),unguided=no_guide.mean(0),
                           prior_mean=mu,zero=np.zeros(256))
            for k in ('halves','p','y','clean','effective'):
                if k in c and (k not in ('p','y','clean') or group.startswith('phys_')):
                    waves[key+k] = c[k]
            for method,h in outputs.items():
                waves[key+method] = h
                held_gain = ''
                if 'held' in c:
                    base = c['expand'](np.zeros(256))
                    held_gain = (mean_square(c['held'],base)-prediction_score(c,h))*1e6
                rows.append(dict(group=group,case=c['name'],method=method,seconds=c['seconds'],
                    noise_uv=c['noise_uv'],abr_rmse_uv=rmse(h,target),
                    effective_rmse_uv=rmse(h,c['effective']) if 'effective' in c else '',
                    held_gain_nv2=held_gain,pearson=np.corrcoef(h,target)[0,1] if h.std() else '',
                    reference_split_rmse_uv=rmse(*c['halves']) if 'halves' in c else '',
                    dps_status=('unguided fallback' if failed else 'finite') if method=='dps' else ''))
        write_csv('metrics.csv',rows)
        (OUT/'selection.json').write_text(json.dumps(choices,indent=2))
        np.savez_compressed(OUT/'predictions.npz',**waves)
    manifest = {s:dict(fit=d['tokens'][:69].tolist(),held=d['tokens'][69:99].tolist(),
                       reference=d['tokens'][99:].tolist(),quiet_rms_uv=float(d['quiet'].std()),
                       clock_factors=d['clocks'].tolist()) for s,d in recordings.items()}
    (OUT/'protocol.json').write_text(json.dumps(dict(checkpoint=str(path),updates=ck['updates'],
        scale_uv=scale,draws=DRAWS,validation_draws=4,validation=SUBJECTS[:1],test=SUBJECTS[1:],subjects=manifest,
        physiology_gain=float(phys['gain'])),indent=2))
    print('Complete',flush=True)


if __name__=='__main__':
    main()
