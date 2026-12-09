"""Tweedie Moment Projected Diffusion (TMPD) guidance for ABR deconvolution, next to plain DPS.

Works with any v-prediction denoiser model(noisy (B,256), t (B,)) on the 200-step cosine schedule.
Everything is in model units (waveform / scale, EEG / scale, noise / scale).

Tweedie: x0_hat = E[x0|x_t], and  Cov[x0|x_t] = (1 - a) / sqrt(a) * d x0_hat / d x_t.
Likelihood: y ~ N(A x0_hat, R + A C A^T), so the guidance on x_t is
    g = J^T A^T (R + A C A^T)^-1 (y - A x0_hat),
computed with the Woodbury identity so only 256 x 256 matrices are inverted (R = I sigma^2).
"""

import numpy as np
import torch
from torch.func import jacrev, vmap

from diffusion.schedule import clean_from_v, cosine_schedule


def whitener(chol_inverse=None):
    """Return (y, A) -> whitened (y, A). With noise covariance R = L L^T pass L^-1 as a callable;
    the default is the identity (white noise, as in the synthetic test)."""
    if chol_inverse is None:
        return lambda y, A: (y, A)
    return lambda y, A: (chol_inverse(y), chol_inverse(A))


def _step_terms(alpha_bar, levels, k, device):
    a = alpha_bar[levels[k]]
    previous_a = alpha_bar[levels[k - 1]] if k > 0 else torch.ones((), device=device)
    alpha = a / previous_a
    beta = 1 - alpha
    return a, previous_a, alpha, beta


@torch.no_grad()
def _psd(C):
    C = 0.5 * (C + C.transpose(-1, -2))
    w, V = torch.linalg.eigh(C)
    return (V * w.clamp(min=0)[:, None, :]) @ V.transpose(-1, -2)


def sample(model, eeg, matrix, noise, mode="tmpd", zeta=1.0, samples=16, seed=0,
           jacobian_every=1, whiten=None):
    """eeg (recordings, time), matrix (time, 256), noise: white noise std. Returns (recordings, samples, 256).
    mode: 'dps' (residual-norm gradient, zeta = guidance of dps.py), 'tmpd' (full covariance),
          'tmpd_diag' (diagonal of the same covariance), 'none' (unconditional, for sanity).
    jacobian_every: reuse C (not the vjp) for that many steps to save time (1 = exact every step)."""
    device = next(model.parameters()).device
    alpha_bar = cosine_schedule().to(device)
    levels = torch.arange(len(alpha_bar), device=device)
    A = torch.as_tensor(matrix, dtype=torch.float64, device=device)
    y = torch.as_tensor(eeg, dtype=torch.float64, device=device)
    if whiten is not None:
        y, A = whiten(y, A)
    y = y.repeat_interleave(samples, dim=0)
    n = A.shape[1]
    # noise: scalar std, or one std per recording (white after whitening). Becomes one value per chain.
    sigma = torch.as_tensor(noise, dtype=torch.float64, device=device).reshape(-1)
    sigma = sigma.expand(len(eeg)) if len(sigma) == 1 else sigma
    sigma = sigma.repeat_interleave(samples)
    AtA = A.T @ A
    P = AtA[None] / (sigma ** 2)[:, None, None]    # A^T R^-1 A per chain, (B, 256, 256)
    eye = torch.eye(n, dtype=torch.float64, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    current = torch.randn((len(y), n), device=device, generator=generator)
    C_cached = None

    def clean_fn(x, t):
        return clean_from_v(x[None], model(x[None], t[None]), t[None], alpha_bar)[0]

    for k in range(len(levels) - 1, -1, -1):
        t = levels[k]
        a, previous_a, alpha, beta = _step_terms(alpha_bar, levels, k, device)
        tb = t.expand(len(current))
        current = current.detach()
        correction = 0

        if mode == "dps":
            current.requires_grad_(True)
            clean = clean_from_v(current, model(current, tb), tb, alpha_bar)
            residual = (y - clean.double() @ A.T) / sigma[:, None]
            loss = torch.linalg.vector_norm(residual, dim=1) / np.sqrt(A.shape[0])
            gradient = torch.autograd.grad(loss.sum(), current)[0]
            correction = -zeta * gradient
            clean = clean.detach()
        elif mode == "none":
            with torch.no_grad():
                clean = clean_from_v(current, model(current, tb), tb, alpha_bar)
        else:
            refresh = C_cached is None or (k % jacobian_every == 0)
            if refresh:
                J, clean = vmap(jacrev(lambda x, tt: (lambda c: (c, c))(clean_fn(x, tt)), has_aux=True),
                                in_dims=(0, 0), chunk_size=8)(current, tb)  # small chunks: the GPU is shared
                J = J.double()
                C_cached = _psd(((1 - a) / a.sqrt()).double() * J)
                J_cached = J
                if mode == "tmpd_diag":
                    C_cached = torch.diag_embed(torch.diagonal(C_cached, dim1=-2, dim2=-1))
            else:
                with torch.no_grad():
                    clean = clean_from_v(current, model(current, tb), tb, alpha_bar)
                J = J_cached
            clean = clean.detach()
            r = y - clean.double() @ A.T                                   # (B, time)
            b = (r @ A) / (sigma ** 2)[:, None]                            # A^T R^-1 r
            M = eye + P @ C_cached                                         # I + P C
            w = torch.linalg.solve(M, b[..., None])[..., 0]
            h = b - (P @ (C_cached @ w[..., None]))[..., 0]                # A^T Sigma^-1 r
            g = torch.einsum("bij,bi->bj", J_cached, h)                    # J^T h
            correction = zeta * beta * g.float()

        mean = (previous_a.sqrt() * beta / (1 - a)) * clean
        mean = mean + (alpha.sqrt() * (1 - previous_a) / (1 - a)) * current.detach()
        variance = beta * (1 - previous_a) / (1 - a)
        noise_z = torch.randn(current.shape, device=device, generator=generator) if k > 0 else 0
        current = mean + variance.sqrt() * noise_z + correction

    return current.detach().view(-1, samples, n)
