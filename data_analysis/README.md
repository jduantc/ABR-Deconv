# EEG background noise

Run `eeg_noise_analysis_clean.ipynb` to reproduce the 25-recording noise analysis in the report. Use [OpenNeuro ds008065](https://openneuro.org/datasets/ds008065), the Polonenko and Eisenreich continuous-speech dataset. Download participants `sub-exp221` through `sub-exp230` and `sub-exp301` through `sub-exp315`, including all their BrainVision EEG files (`.vhdr`, `.eeg`, `.vmrk`) and matching `_events.tsv` files. Keep the dataset directory structure intact. The original run included participant 223 in the exploratory baseline analysis; the report should disclose the recording-quality caveat. Absolute EEG amplitude calibration was not verified, so the noise SD used in the DAPS simulations should not be interpreted as fitted from these data.

From the repository root, install `requirements.txt` and register the kernel as described in `diffusion/inversebench/README.md`, then run:

```bash
python reproduce.py noise --data-root /path/to/ds008065
```

Or open the notebook, set `DATA_ROOT`, and Run All. The default `report` mode uses the exact 25-recording cohort. `five` and `all` are for exploratory runs. The report mode raises an error if any of the 25 recordings cannot be analyzed.

The results folder is `data_analysis/noise_results/`. `noise_summary.csv` gives the 1-ms dependence coefficients; `figure3_temporal_correlation.png`, `noise_covariance_examples.png`, and `figure5_gaussian_qq.png` are the report figures. The Gaussianity diagnostic uses participant 221 and seed 2026. The original notebook outputs are retained for comparison. The source dataset's exact snapshot version should be recorded by the team before submission.

For the earlier unregularized FFT experiment, see `deconv/README.md`.
