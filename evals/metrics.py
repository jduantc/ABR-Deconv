import numpy as np
import torch
from geomloss import SamplesLoss
from scipy.spatial.distance import cdist


def closest_trainwave(draws, train):
    """Return the closest training row index and RMSE for each draw.

    Inputs are shaped (waveforms, timepoints). RMSE is in the input units.
    """
    squared = cdist(draws, train, metric="sqeuclidean")
    closest = squared.argmin(axis=1)
    rmse = np.sqrt(squared[np.arange(len(draws)), closest] / np.shape(train)[1])
    return closest, rmse


def wave_summary(waveforms_uv, time_ms, *, flat_threshold_uv=0.01):
    """Summarize absolute peak magnitude and its latency among non-flat draws."""
    magnitude = np.abs(waveforms_uv)
    peak_index = magnitude.argmax(axis=1)
    peaks = magnitude.max(axis=1)
    non_flat = peaks >= flat_threshold_uv
    if not non_flat.any():
        return 1.0, None, None

    quantiles = [0.1, 0.5, 0.9]
    peak_uv = np.quantile(peaks[non_flat], quantiles)
    latency_ms = np.quantile(time_ms[peak_index[non_flat]], quantiles)
    return (~non_flat).mean(), peak_uv, latency_ms


@torch.no_grad()
def mmd(generated, real, *, blur=None):
    """Return the empirical Gaussian MMD^2 for two (waveforms, timepoints) arrays.

    Pass both arrays in the same units. By default, the kernel bandwidth is
    the median pairwise distance among the first 512 reference waveforms.
    """
    generated = torch.as_tensor(generated, dtype=torch.float64)
    real = torch.as_tensor(real, dtype=torch.float64, device=generated.device)
    
    if blur is None:
        distances = torch.pdist(real[:512])
        blur = distances.median().item()

    loss = SamplesLoss(loss="gaussian", blur=blur, backend="tensorized")
    return 2 * loss(generated, real).item()

