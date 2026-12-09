"""Fit a ridge baseline on the real EEG validation subject and score both tests."""
import csv
import json

import numpy as np

from compare_eeg_methods import OUT, SUBJECTS, recording_cases, prediction_score, mean_square, rmse

GRID = np.logspace(-6,4,21)


def fit(c, relative_penalty):
    A,b,_,_ = c['core']
    penalty = relative_penalty*np.trace(A)/len(A)
    return np.linalg.solve(A+penalty*np.eye(len(A)),b)


def main():
    groups = recording_cases({s:dict(np.load(OUT/f'{s}.npz')) for s in SUBJECTS})
    rows, selected, waves = [], {}, {}
    for group,cases in groups.items():
        validation, *test = cases
        if group=='real_shuffle_300':
            penalty = selected['real_joint_colored_300']
        else:
            penalty = min(GRID,key=lambda strength:prediction_score(validation,fit(validation,strength)))
        selected[group] = float(penalty)
        for c in test:
            h = fit(c,penalty)
            zero = c['expand'](np.zeros(256))
            improvement = (mean_square(c['held'],zero)-prediction_score(c,h))*1e6
            rows.append(dict(group=group,case=c['name'],method='ridge',seconds=c['seconds'],
                             noise_uv=c['noise_uv'],abr_rmse_uv=rmse(h,c['target']),
                             effective_rmse_uv='',held_gain_nv2=improvement,
                             pearson=np.corrcoef(h,c['target'])[0,1] if h.std() else '',
                             reference_split_rmse_uv=rmse(*c['halves']),dps_status=''))
            waves[f"{group}__{c['name']}__ridge"] = h
    with (OUT/'ridge_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(OUT/'ridge_waveforms.npz',**waves)
    (OUT/'ridge_selection.json').write_text(json.dumps(selected,indent=2))


if __name__=='__main__':
    main()
