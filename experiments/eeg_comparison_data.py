"""Convolution statistics and recording splits for the ABR comparison."""
import csv
from pathlib import Path
import re

import h5py
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.linalg import toeplitz
from scipy.signal import welch

from deconv.abr_eeg_pipeline import reference_channels_uv, filter_recorded_eeg

FS = 10000
LAGS = np.arange(256) - 50
DURATIONS = {30: 4, 120: 14, 300: 35, 600: 69}
TRIAL_SAMPLES = 88000
DATA = Path('/mnt/sde2/cs163/data/ds008065')
SUBJECTS = ('sub-exp302', 'sub-exp301', 'sub-exp304')


def stats(p, y, weights=None, nuisance=None):
    """Raw or spectrally weighted normal equations for [target, nuisance]."""
    m = next_fast_len(len(y)+512)
    P = rfft(p, m)
    Y = rfft(y, m)
    weight = 1 if weights is None else weights(m)
    gram = toeplitz(irfft(P.conj()*P*weight, m)[:256])
    cross = irfft(P.conj()*Y*weight, m)[LAGS]
    yy = float(irfft(Y.conj()*Y*weight, m)[0])
    if nuisance is None:
        return gram, cross, yy, len(y)
    Z = nuisance
    z_cross = irfft(Z.conj()*(Y*weight), m, axis=-1)[:, 0]
    target_z = irfft(Z*(P.conj()*weight), m, axis=-1)[:, LAGS].T
    # Parseval inner product, with non-DC/non-Nyquist bins counted twice.
    norm = np.full(P.size, 2/m)
    norm[0] = 1/m
    if m % 2 == 0:
        norm[-1] = 1/m
    z_gram = ((Z.conj()*(norm*weight)) @ Z.T).real
    return np.block([[gram, target_z], [target_z.T, z_gram]]), np.r_[cross, z_cross], yy, len(y)


def add(items):
    return tuple(map(sum, zip(*items)))


def weight_function(background):
    freq, power = welch(background, fs=FS, nperseg=min(2048, len(background)))
    band = (freq>=80) & (freq<=1500)
    floor = np.quantile(power[band], .15)
    inverse = np.median(power[band])/np.maximum(power, max(floor, 1e-14))

    def weights(size):
        f = np.fft.rfftfreq(size, 1/FS)
        return np.interp(f, freq, inverse)*((f>=80)&(f<=1500))
    return weights


def no_edge_pulses(p):
    p[..., :205] = 0
    p[..., -205:] = 0
    return p


def read_run(header):
    contents = header.read_text(encoding='utf-8-sig')
    columns = re.findall(r'^Ch\d+=([^,]+),[^,]*,([\d.]+),([^\r\n]+)', contents, re.M)
    if [c[0] for c in columns] != ['FCzA1','FCz','A2'] or 'SamplingInterval=100' not in contents:
        raise ValueError(f'Unexpected recording format in {header}')
    resolution = np.array([float(c[1]) for c in columns])
    raw = np.memmap(header.with_suffix('.eeg'), dtype='<f4', mode='r').reshape(-1, 3)
    events = header.with_name(header.name.replace('_eeg.vhdr', '_events.tsv'))
    with events.open() as f:
        events = list(csv.DictReader(f, delimiter='\t'))
    return resolution, raw, events


def extract(raw, resolution, start, stop):
    y = reference_channels_uv(raw[start-FS:stop], resolution)
    return filter_recorded_eeg(y)


def clock_factor(events):
    starts = np.array([int(e['sample']) for e in events if e['trial_type']=='stimulus_start'])
    ends = np.array([int(e['sample']) for e in events if e['trial_type']=='stimulus_end'])
    starts = starts[starts <= ends[-1]]
    offsets = ends[np.searchsorted(ends, starts)]-starts
    return 9.98*FS/np.mean(offsets[(offsets>9*FS)&(offsets<10.5*FS)])


def prepare(subject, basis, cache):
    name = cache/f'{subject}.npz'
    if name.exists():
        return dict(np.load(name))
    rng = np.random.default_rng(202612)
    run_data, eligible, quiet = [], [], []
    for header in sorted((DATA/subject/'eeg').glob('*_eeg.vhdr')):
        if not header.with_suffix('.eeg').exists():
            continue
        resolution, raw, events = read_run(header)
        clock = clock_factor(events)
        run_id = len(run_data)
        run_data.append((resolution, raw, clock))
        starts = [int(e['sample_corrected']) for e in events if e['trial_type']=='stimulus_start']
        if min(starts)>2*FS:
            quiet.append(extract(raw, resolution, FS, min(starts)-FS//2))
        for e in events:
            if e['trial_type']!='stimulus_start' or e['stimulus_type']!='wizard':
                continue
            start = int(e['sample_corrected'])+FS
            token = int(float(e['token']))+1
            if start>=FS and start+TRIAL_SAMPLES<=len(raw):
                eligible.append((run_id, token, start))
    unique = {trial[1]:trial for trial in eligible}
    if len(unique)<160 or not quiet:
        raise ValueError(f'{subject} has {len(unique)} usable tokens and {len(quiet)} quiet segments')
    quiet = max(quiet, key=len)
    weights = weight_function(quiet)
    trials = np.asarray(list(unique.values()))[rng.permutation(len(unique))]
    trials = trials[:199]
    result = {'quiet':quiet, 'tokens':trials[:, 1], 'clocks':np.array([r[2] for r in run_data])}
    m = next_fast_len(TRIAL_SAMPLES+512)
    B = rfft(basis.T, m)*np.exp(2j*np.pi*np.arange(m//2+1)*50/m)
    raw_terms, colored_terms, shuffled = [], [], []
    root = DATA/'stimuli/exp3_f0s2/wizard'
    for i, (run_id, token, start) in enumerate(trials):
        resolution, raw, clock = run_data[run_id]
        with h5py.File(root/f'wizard_shifted_{token:04d}.hdf5') as f:
            d = f['expyfun']
            fs = float(d['key_fs'][()].item())
            positions = [np.asarray(d[f'key_pulseinds_true/idx_{j}'][()])/fs/clock*FS for j in range(10)]
        trains = np.zeros((10,TRIAL_SAMPLES))
        for row,indices in zip(trains,positions):
            indices = indices.astype(int)-FS
            np.add.at(row, indices[(indices>=0)&(indices<TRIAL_SAMPLES)], 1)
        no_edge_pulses(trains)
        y = extract(raw, resolution, start, start+TRIAL_SAMPLES)
        p = trains[6]
        other = np.delete(trains,6,axis=0)
        Z = (rfft(other,m)[:,None,:]*B[None,:,:]).reshape(-1,B.shape[-1])
        raw_terms.append(stats(p,y,nuisance=Z))
        if i<69:
            colored_terms.append(stats(p,y,weights,Z))
            wrong = no_edge_pulses(np.roll(p, rng.integers(FS//2, 4*FS)))
            shuffled.append(stats(wrong,y,weights,Z))
        if i==0:
            result.update(example_y=y, example_p=p)
        if i%40==0:
            print(subject, 'trial', i, flush=True)
    split = {'held':raw_terms[69:99], 'ref':raw_terms[99:],
             'half1':raw_terms[99::2], 'half2':raw_terms[100::2]}
    for seconds,n in DURATIONS.items():
        split[f'raw_{seconds}'] = raw_terms[:n]
        split[f'color_{seconds}'] = colored_terms[:n]
        split[f'shuffle_{seconds}'] = shuffled[:n]
    for key,rows in split.items():
        for label,value in zip(('A','b','yy','n'),add(rows)):
            result[f'{key}_{label}'] = value
    np.savez_compressed(name, **result)
    return result


def example_trial(subject, token):
    """Read one held-out trial and its correctly aligned target pulse train."""
    for header in sorted((DATA/subject/'eeg').glob('*_eeg.vhdr')):
        if not header.with_suffix('.eeg').exists():
            continue
        resolution, raw, events = read_run(header)
        matches = [e for e in events if e['trial_type']=='stimulus_start'
                   and e['stimulus_type']=='wizard' and int(float(e['token']))+1==token]
        if not matches:
            continue
        start = int(matches[0]['sample_corrected'])+FS
        path = DATA/'stimuli/exp3_f0s2/wizard'/f'wizard_shifted_{token:04d}.hdf5'
        with h5py.File(path) as f:
            d = f['expyfun']
            rate = float(d['key_fs'][()].item())
            positions = d['key_pulseinds_true/idx_6'][()]/rate/clock_factor(events)*FS
        positions = positions.astype(int)-FS
        p = np.zeros(TRIAL_SAMPLES)
        np.add.at(p,positions[(positions>=0)&(positions<len(p))],1)
        return no_edge_pulses(p), extract(raw,resolution,start,start+len(p))
    raise ValueError(f'No recording found for {subject}, token {token}')
