"""Reconstruct each test participant from a second disjoint five-minute set."""
import csv
import json

import numpy as np
import torch

from compare_eeg_methods import OUT, LEO, SUBJECTS, case, dps, make, rmse
from compare_eeg_methods import generate_responses, least_squares, noise_variance, weight_function


def main():
    torch.set_num_threads(1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(LEO/'results/long_architecture_comparison/diffwave_m_seed0_extended.pt',
                    map_location=device,weights_only=True)
    model = make('diffwave_m').to(device).eval().requires_grad_(False)
    model.load_state_dict(ck['ema'])
    scale = float(ck['scale'])
    guesses = np.load(OUT/'predictions.npz')
    selected = json.loads((OUT/'selection.json').read_text())['real_joint_colored_300']
    bank = generate_responses(4000,17051)[0].astype(float)*.1
    mu = bank.mean(0)
    eig,B = np.linalg.eigh(np.cov(bank.T))
    L = B[:,eig>1e-14]*np.sqrt(eig[eig>1e-14])
    cases = []
    for subject in SUBJECTS[1:]:
        data = np.load(OUT/f'{subject}.npz')
        # 34 trials disjoint from the initial 35. Both are within the fit pool.
        terms = tuple(data[f'color_600_{k}']-data[f'color_300_{k}'] for k in ('A','b','yy','n'))
        target = guesses[f'real_joint_colored_300__{subject}__target']
        cases.append(case(subject,terms,target,noise_variance(data['quiet'],weight_function(data['quiet']))))
    wave_sets = dps(model,scale,cases,selected['guidance'],device,graphs={} if device=='cuda' else None)
    rows, waves = [], {}
    for c,draws in zip(cases,wave_sets):
        subject = c['name']
        A,b,_,n = c['core']
        wiener = mu + L @ np.linalg.solve(L.T@A@L + selected['wiener']*c['noise_var']*np.eye(L.shape[1]),
                                         L.T@(b-A@mu))
        for method,second in [('dps',draws.mean(0)),('wiener',wiener),('ls',least_squares(A,b))]:
            first = guesses[f'real_joint_colored_300__{subject}__{method}']
            rows.append(dict(subject=subject,method=method,first_seconds=308,second_seconds=float(n)/10000,
                             between_reconstructions_rmse_uv=rmse(first,second),
                             second_to_reference_rmse_uv=rmse(second,c['target'])))
            waves[f'{subject}__{method}'] = second
    np.savez_compressed(OUT/'repeatability_waveforms.npz',**waves)
    with (OUT/'repeatability.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
