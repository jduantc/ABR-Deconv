# DAPS for ABR reconstruction

We adapt Decoupled Annealing Posterior Sampling (DAPS) from InverseBench to the team's ABR model. The comparison uses the same UNet checkpoint, stimulus matrix, synthetic ABRs and EEG observations as DPS. No new training is needed.

## Files

- `adapter.py`: converts additive diffusion noise levels to the existing denoiser's representation.
- `operator.py`: stimulus convolution and its squared-residual gradient.
- `daps.py`: DAPS annealing and Langevin sampling for 1D ABRs.
- `vendor/`: InverseBench sampler and scheduler, with the original license.
- `experiments.ipynb`: checks, validation, white-noise and AR(1) benchmarks, and statistical comparisons.

## Setup

Run commands from the repository root. The reported runs used Python 3.12.10, PyTorch 2.9.1+cu128 and an RTX 4060 Laptop GPU. CUDA is recommended. CPU execution is supported by the notebook's device selection, but was not used for the reported benchmark and may be much slower.

Create and activate a Python environment (Python 3.12 recommended). Install PyTorch appropriate for the machine, then the project dependencies:

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -r diffusion/inversebench/requirements-experiment.txt
python -m ipykernel install --sys-prefix --name abr-repro --display-name "ABR reproduction"
```

The first command is for CUDA 12.8; use the CPU or appropriate GPU build from https://pytorch.org/get-started/locally/ on other machines. The experiment requirements record the non-PyTorch versions available in the environment at the time of this cleanup. See `environment.txt` for details; this is not a lockfile for the original run.

Download `unet_step140000.pt` (the inference checkpoint, not `unet_last.pt`) from the team's shared model-checkpoint folder, DPS subfolder. Place it at `checkpoints/unet_step140000.pt`. Alternatively pass `--checkpoint /path/to/unet_step140000.pt` when running. Checkpoints are not stored in Git. The synthetic generator is included; no real EEG download is needed for these experiments.

The checkpoint must be accessible to the graders for reproduction. See `environment.txt` for the local file checksum, if available. Ask the project team for access to the shared checkpoint if necessary.

## Tutorial

```bash
# Check the adapter, gradient and one DAPS reconstruction.
python reproduce.py inversebench --smoke

# Run all experiments and produce the report figure and CSV tables.
python reproduce.py inversebench
```

Open `experiments.ipynb` with the ABR reproduction kernel and Run All if you prefer working interactively. The runner uses the same notebook and saves an executed copy instead of overwriting the committed notebook. The full experiment requires considerably more computation than the smoke test.

Outputs are written to `diffusion/inversebench/results/`: `white_noise.csv`, `white_noise_summary.csv`, `correlated_noise.csv`, `confirmation.csv`, `confirmation_statistics.csv`, `confirmation_means.csv`, `daps_independent_confirmation.png` and the other comparison plots. `executed.ipynb` contains the displayed tables and plots. The committed notebook also retains results from the original run for reference. The final figure is computed from the actual confirmation results, not hard-coded means.

## Experiment settings

| Stage | Recordings | Samples per recording | Waveform seed | Noise seed |
| --- | ---: | ---: | ---: | ---: |
| Validation | 4 | 8 | 90422 | 2000 |
| White-noise benchmark / initial AR(1) comparison | 12 | 32 | 90421 | 1000 |
| Independent confirmation | 24 | 32 | 90500 | 3000 |

The white-noise SDs are 0.05, 0.2 and 0.5 uV. The AR(1) comparison uses SD 0.5 uV and rho 0.95 at 10 kHz. DAPS uses 20 annealing steps, 20 ODE steps per level, 60 Langevin steps, initial step size 0.020 and minimum step-size ratio 0.1. Annealing uses a poly-7 schedule from sigma 20 to 0.1, then zero. DPS uses the existing `GUIDANCE` values (10, 100, 10**2.5 for the UNet). Seeds are fixed in the notebook; different devices and library versions can give different samples and runtimes. Initial exploratory cells were originally run before the final settings were selected, so their historical outputs may differ from a fresh run.

The reported mean RMSEs are averages of per-recording posterior-mean RMSEs. For the 24-recording confirmation, the original means were 0.008100/0.018133 uV (DPS, white/correlated) and 0.014410/0.014445 uV (DAPS). DAPS had less degradation in 24 of 24 recordings. These are reference values, not assertions that every platform will reproduce them exactly. This experiment tests sensitivity to synthetic temporal dependence; neither method uses the empirical noise covariance, and it does not establish general superiority of DAPS.

## References and attribution

- [InverseBench](https://arxiv.org/abs/2503.11043); [source at commit 1db5932bc2995504491663d1e2c498e7317c5404](https://github.com/devzhk/InverseBench/tree/1db5932bc2995504491663d1e2c498e7317c5404), MIT license in `vendor/LICENSE`.
- [Improving Diffusion Inverse Problem Solving with Decoupled Noise Annealing](https://arxiv.org/abs/2407.01521).
- [Diffusion Posterior Sampling for General Noisy Inverse Problems](https://arxiv.org/abs/2209.14687).

The ABR adaptation changes the sample dimensions, forward operator, noise-level adapter and handling of non-finite samples. The vendored ODE sampler uses a relative import. The reconstruction and noise experiments were developed by Saina Nikmehr with ChatGPT assistance; the original InverseBench code and attribution are retained.
