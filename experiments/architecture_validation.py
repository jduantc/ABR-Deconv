"""Shared validation waveforms and scores for the architecture comparisons."""

import numpy as np
import torch

from data.abr_waveforms import AMPLITUDE_SCALE_UV as UV, generate_responses
from diffusion.abr_schedule import clean_from_v, make_training_pair
from guidance_sweep import errors, sample
from legacy_phoom.data.synthetic import NOISE_UV, stimulus_matrix

T_EVAL = range(0, 200, 10)


def generate(count, seed, latency=(3.0, 7.0)):
    """ABR waveform generator, with a configurable latency range."""
    return generate_responses(count, seed, latency_range=latency)


def waveforms(count, seed, latency=(3.0, 7.0)):
    return generate(count, seed, latency)[0].astype(np.float64) * UV


@torch.no_grad()
def denoise_error(model, x, a_bar, ts, seed):
    """Per-t RMSE (scaled units) of the clean-waveform estimate."""
    gen = torch.Generator(device=x.device).manual_seed(seed)
    out = {}
    for t in ts:
        noise = torch.randn(x.shape, generator=gen, device=x.device)
        step = torch.full((len(x),), t, dtype=torch.long, device=x.device)
        noisy, _ = make_training_pair(x, step, noise, a_bar)
        est = clean_from_v(noisy, model(noisy, step), step, a_bar)
        out[t] = float(((est - x) ** 2).mean().sqrt())
    return out


def mean_rmse(per_t):
    return float(np.mean(list(per_t.values())))


def observations(truth_uv, noise_seed, scale, device):
    """Half-second recordings, one pulse every 10 ms, white noise at each NOISE_UV."""
    pulses = np.zeros(5000, dtype=np.float32)
    pulses[np.arange(200, 5000 - 300, 100)] = 1
    matrix = stimulus_matrix(pulses).numpy().astype(np.float64)
    count = len(truth_uv)
    noise = np.array(
        [np.random.default_rng(noise_seed + i).normal(size=5000) for i in range(count)]
    )
    eeg = np.concatenate([truth_uv @ matrix.T + s * noise for s in NOISE_UV]) / scale
    A = matrix.T @ matrix / len(matrix)
    b = eeg @ matrix / len(matrix)
    return {
        "A": torch.tensor(A, dtype=torch.float32, device=device),
        "b": torch.tensor(b, dtype=torch.float32, device=device),
        "yy": torch.tensor(np.mean(eeg**2, axis=1), dtype=torch.float32, device=device),
        "truth": np.tile(truth_uv, (len(NOISE_UV), 1)),
        "sigmas": np.repeat(NOISE_UV, count),
    }


def reconstruct(model, obs, scale, guidance, draws, seed, device, chunk=24):
    out = []
    for i in range(0, len(obs["truth"]), chunk):
        sub = {"A": obs["A"], "b": obs["b"][i : i + chunk], "yy": obs["yy"][i : i + chunk]}
        out.append(sample(model, sub, guidance, draws, seed + i, device))
    err, pred = errors(np.concatenate(out), obs["truth"], scale)
    return err


def nonzero(count, seed, latency):
    w, z = generate(count * 2, seed, latency)
    return (w[~z][:count]).astype(np.float64) * UV
