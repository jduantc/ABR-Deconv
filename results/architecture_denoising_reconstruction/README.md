# Denoising and EEG reconstruction comparison

The figure shows the mean of two training seeds. Dots show individual seed results.

## Shared training settings

- 20,000 synthetic ABRs, with 1,000 validation and 2,000 denoising test ABRs.
- 12,000 optimizer updates per run, batch size 64, learning rate 0.001, AdamW with zero weight decay, 500-step learning-rate warmup, EMA update rate 0.005, gradient clip 1.0.
- Predict v with mean squared error, 200-step cosine diffusion schedule. Waveforms are scaled by training-set standard deviation (about 0.01972 µV).
- Two training seeds, matched training and evaluation waveform seeds. The best validation-denoising checkpoint was selected for each model, and happened to be the 12,000-update checkpoint in all six runs.
- Average training time per seed was 1.9 minutes for MLP, 7.9 minutes for U-Net and 33.1 minutes for DiffWave-M on the original hardware.

## Metrics and reconstruction settings

- Denoising RMSE is the arithmetic mean of clean-ABR RMSE at 20 diffusion steps, 0, 10, ..., 190. At each step RMSE is computed over the held-out waveforms and their samples.
- Reconstruction RMSE is the mean per-waveform ABR RMSE for 48 synthetic test ABRs at each of three white-noise SDs, 0.05, 0.2 and 0.5 µV. The simulated EEG lasts 0.5 s with regular pulses every 10 ms.
- All models use a 200-step reverse diffusion sampler and an EEG residual RMS without noise-SD normalization. The guidance grid was 0, 3, 6.25 and 12, selected on 16 separate validation ABRs. All six models selected 6.25. Four reconstructions were averaged for each test EEG before RMSE was calculated.
- The denoising and reconstruction metrics use different test sets and aggregation methods. Each compares the same metric across models. They are reported together to make the two tasks visible.
- These are previously completed synthetic EEG experiments with two seeds. The recorded-background comparisons are reported elsewhere and do not establish clinical performance.

Raw per-seed values and original file locations are in results.csv.
