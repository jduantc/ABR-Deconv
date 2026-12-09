"""Compare ABR reconstruction across recorded EEG backgrounds."""
import argparse
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('WANDB_BASE_URL', 'https://api.forge.coreweave.com')
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.signal import sosfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results/robust_architecture_comparison'
sys.path[:0] = [str(HERE), str(ROOT)]
import realistic_eeg as data
from deconv.abr_eeg_pipeline import reference_channels_uv, recording_filter_sos
from realistic_eeg_study import stats, estimate
from legacy_phoom.data.synthetic import generate_responses, stimulus_matrix

from models import abr_architectures as archs
VALIDATION = ['sub-exp102', 'sub-exp103', 'sub-exp104']
TEST = ['sub-exp201', 'sub-exp202', 'sub-exp203', 'sub-exp204', 'sub-exp205', 'sub-exp207']
GUIDANCE = [0, .1, 1, 3, 10, 30]
RIDGE = [1e-6, 1e-5, .0001, .001, .01, .1, 1, 10, 100]
DURATIONS = [.5, 5.0]


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def load_background(subject, duration):
    folder = data.DATA / subject / 'eeg'
    headers = sorted(folder.glob('*_eeg.vhdr'))
    header = headers[0]
    text = header.read_text(encoding='utf-8-sig')
    import re
    cols = re.findall(r'^Ch\d+=([^,]+),[^,]*,([\d.]+),([^\r\n]+)', text, re.M)
    if [c[0] for c in cols] != ['FCzA1', 'FCz', 'A2'] or any(c[2] != 'µV' for c in cols) or 'SamplingInterval=100' not in text:
        raise ValueError(f'Unexpected recording format: {header}')
    resolution = np.array([float(c[1]) for c in cols])
    filename = header.with_suffix('.eeg')
    raw = np.memmap(filename, dtype='<f4', mode='r').reshape(-1, 3)
    events_path = Path(str(header).replace('_eeg.vhdr', '_events.tsv'))
    with events_path.open() as f:
        events = list(csv.DictReader(f, delimiter='\t'))
    starts = [int(e['sample_corrected']) for e in events if e['trial_type'] == 'stimulus_start']
    if not starts:
        raise ValueError(f'No playback events for {subject}')
    # Recorded activity from one trial. It includes responses to its own stimulus.
    start = starts[0] + 15000
    length = int(duration * data.FS)
    segment = raw[start-data.GUARD:start+length]
    if len(segment) != length + data.GUARD:
        raise ValueError(f'Segment too short: {subject}')
    y = reference_channels_uv(segment, resolution)
    background = sosfilt(recording_filter_sos(), y)[data.GUARD:]
    background -= background.mean()
    return background, {'subject': subject, 'header': str(header), 'start_sample': start,
                        'seconds': duration, 'kind': 'active EEG from first trial, with unmatched stimulus'}


def make_matrix(duration):
    src = data.source('sub-exp302')
    _, _, _, meta = data.pulse_source(src)
    with data.h5py.File(meta['stimulus_file']) as f:
        h = f['expyfun']
        fs = float(np.asarray(h['key_fs'][()]).reshape(-1)[0])
        indices = np.asarray(h['key_pulseinds_true']['idx_6'][()])
    length = int(duration * data.FS)
    times = (indices / fs / meta['clock_adjust'] * data.FS).astype(int)
    pulses = np.zeros(data.GUARD + length, dtype=np.float32)
    times = times[(times >= 0) & (times < len(pulses))]
    np.add.at(pulses, times, 1)
    raw = stimulus_matrix(pulses).numpy().astype(np.float64)
    matrix = sosfilt(data.filters(), raw, axis=0)[data.GUARD:]
    matrix -= matrix.mean(axis=0, keepdims=True)
    return matrix, int(pulses[data.GUARD:].sum())


def cases(subjects, duration, seed):
    matrix, pulse_count = make_matrix(duration)
    waves, zero = generate_responses(100, seed)
    truth = waves[~zero][:len(subjects)].astype(float) * .1
    backgrounds, source = zip(*(load_background(s, duration) for s in subjects))
    noise = np.stack(backgrounds)
    return {'matrix': matrix, 'truth': truth, 'eeg': truth @ matrix.T + noise}, list(source), pulse_count


def sample(model, obs, scale, guidance, draws, seed):
    output = []
    for i in range(len(obs['truth'])):
        sample_obs = {'matrix': obs['matrix'], 'eeg': obs['eeg'][i:i+1]}
        output.append(estimate(model, stats(sample_obs, scale, 'cuda'), scale,
                               guidance, draws, seed+i)[0])
    return np.stack(output)


def errors(pred, truth):
    return np.sqrt(np.mean((pred - truth) ** 2, axis=1))


def ridge(obs, strength):
    matrix = obs['matrix']
    gram = matrix.T @ matrix / len(matrix)
    cross = obs['eeg'] @ matrix / len(matrix)
    return np.linalg.solve(gram + strength * np.eye(256), cross.T).T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--checkpoint-dir', type=Path, default=ROOT / 'runs/arch_comparison/full',
        help='Directory containing architecture/seedN/best_ema.pt checkpoints.',
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'protocol.json').exists():
        raise FileExistsError('Choose a new results directory')
    torch.set_num_threads(1)
    protocol = {'models': ['unet_t', 'diffwave_m'], 'seeds': [0, 1], 'updates': 12000,
                'validation': VALIDATION, 'test': TEST, 'durations_s': DURATIONS,
                'guidance_grid': GUIDANCE, 'ridge_grid': RIDGE, 'validation_draws': 4,
                'test_draws': 8, 'noise': 'real active-trial EEG with unmatched injected pulse train',
                'target': 'synthetic ABR from existing generator, one 4 kHz-left pulse train',
                'limitations': 'Subject identifiers across experiments may represent the same person. All available participants are previously used or not verified independent. Active EEG includes real evoked responses. One response band; no null targets in this run.'}
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    (OUT / 'STATUS.txt').write_text('RUNNING\n')
    import wandb
    run = wandb.init(entity='abr-deconv', project='abr-robust-architecture',
                     name='DiffWave and time-conditioned U-Net across EEG recordings', config=protocol)
    (OUT / 'forge_url.txt').write_text(run.url)
    validation = {}; sources = {}
    for duration in DURATIONS:
        validation[duration], sources[str(duration)], count = cases(VALIDATION, duration, 65823)
        print('VALIDATION_CASES', duration, count, flush=True)
    (OUT / 'validation_sources.json').write_text(json.dumps(sources, indent=2))
    selections = {}; rows = []; models = {}
    for name in protocol['models']:
        for seed in protocol['seeds']:
            path = args.checkpoint_dir / name / f'seed{seed}' / 'best_ema.pt'
            ck = torch.load(path, map_location='cuda', weights_only=True)
            model = archs.make(name).cuda().eval().requires_grad_(False)
            model.load_state_dict(ck['state']); scale = float(ck['scale'])
            models[(name, seed)] = (model, scale)
            for duration, obs in validation.items():
                candidates = []
                for g in GUIDANCE:
                    pred = sample(model, obs, scale, g, 4, 881)
                    score = float(errors(pred, obs['truth']).mean())
                    row = {'model': name, 'seed': seed, 'duration_s': duration, 'guidance': g, 'rmse_uv': score}
                    rows.append(row); candidates.append(row)
                    save_csv(OUT / 'validation.csv', rows)
                    run.log({f'validation/{name}/seed{seed}/duration{duration}/rmse_uv': score, 'guidance': g})
                    print('VALIDATION', row, flush=True)
                selections[f'{name}_{seed}_{duration}'] = min(candidates, key=lambda x: x['rmse_uv'])
    for duration, obs in validation.items():
        scores = [(float(errors(ridge(obs, strength), obs['truth']).mean()), strength) for strength in RIDGE]
        selections[f'ridge_{duration}'] = {'strength': min(scores)[1], 'rmse_uv': min(scores)[0]}
    (OUT / 'selection.json').write_text(json.dumps(selections, indent=2))
    (OUT / 'SELECTION_FROZEN').write_text('Parameters selected before test generation.\n')
    tests = {}; sources = {}
    for duration in DURATIONS:
        tests[duration], sources[str(duration)], _ = cases(TEST, duration, 65824)
    (OUT / 'test_sources.json').write_text(json.dumps(sources, indent=2))
    results = []; predictions = {}
    for duration, obs in tests.items():
        predictions[f'truth_{duration}'] = obs['truth']
        outputs = [('zero', -1, 0, np.zeros_like(obs['truth'])),
                   ('ridge', -1, selections[f'ridge_{duration}']['strength'], ridge(obs, selections[f'ridge_{duration}']['strength']))]
        for (name, seed), (model, scale) in models.items():
            g = selections[f'{name}_{seed}_{duration}']['guidance']
            outputs.append((name, seed, g, sample(model, obs, scale, g, 8, 991)))
            outputs.append((name + '_unguided', seed, 0, sample(model, obs, scale, 0, 8, 991)))
        for name, seed, strength, pred in outputs:
            predictions[f'{name}_{seed}_{duration}'] = pred
            for i, err in enumerate(errors(pred, obs['truth'])):
                results.append({'method': name, 'seed': seed, 'duration_s': duration, 'parameter': strength,
                                'subject': TEST[i], 'rmse_uv': float(err)})
            run.log({f'test/{duration}/{name}/seed{seed}/rmse_uv': float(errors(pred, obs['truth']).mean())})
        save_csv(OUT / 'test.csv', results)
    np.savez_compressed(OUT / 'predictions.npz', **predictions)
    run.finish(); (OUT / 'STATUS.txt').write_text('COMPLETE\n')
    print('COMPLETE', flush=True)

if __name__ == '__main__':
    main()
