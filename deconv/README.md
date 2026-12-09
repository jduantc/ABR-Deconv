# Naive FFT deconvolution notebook

`naive_deconvolution_synthetic_real.ipynb` checks the unregularized estimator on simulated EEG, then applies it to five Experiment 2 recordings. These are exploratory single-band estimates, not the complete multi-band method in the original ABR paper.

Download `sub-exp221` through `sub-exp225` from [OpenNeuro ds008065](https://openneuro.org/datasets/ds008065) with the BrainVision files and matching event tables. Also obtain the matching stimulus files in `stimuli/exp2_f0s/wizardofoz_shifted/` from the project dataset/stimulus archive. Keep the original directory layout. See `data_analysis/README.md` for the EEG setup. The team should provide the exact stimulus archive link and dataset snapshot used for the report.

From the repository root with the project environment and `abr-repro` kernel installed:

```bash
python reproduce.py naive --data-root /path/to/ds008065
```

Or set `DATA_ROOT` in the notebook and Run All. Outputs are written to `deconv/naive_results/` (`trial_counts.csv`, `five_participant_naive_estimates.png`, `trial_count_comparison.png` and the executed notebook).
