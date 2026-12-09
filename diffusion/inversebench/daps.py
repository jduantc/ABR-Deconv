"""DAPS for ABR waveforms, adapted from InverseBench (MIT). See README."""

import torch
import tqdm
import numpy as np

from .vendor.base import Algo
from .vendor.scheduler import Scheduler
from .vendor.diffusion import DiffusionSampler



class LangevinDynamics:
    """Langevin updates in clean waveform space."""

    def __init__(self, num_steps, lr, tau=0.01, lr_min_ratio=0.01):
        """tau is the EEG noise SD in microvolts."""
        super().__init__()
        self.num_steps = num_steps
        self.lr = lr
        self.tau = tau
        self.lr_min_ratio = lr_min_ratio

    def sample(self, x0hat, operator, measurement, sigma, ratio, verbose=False):
        """Sample around the ODE estimate using the EEG residual."""
        pbar = tqdm.trange(self.num_steps) if verbose else range(self.num_steps)
        lr = self.get_lr(ratio)
        x0hat = x0hat.detach()
        x = x0hat.clone()
        optimizer = torch.optim.SGD([x], lr)
        for _ in pbar:
            optimizer.zero_grad()

            gradient = operator.gradient(x, measurement) / (2 * self.tau ** 2)
            gradient += (x - x0hat) / sigma ** 2
            x.grad = gradient.detach()

            optimizer.step()
            with torch.no_grad():
                epsilon = torch.randn_like(x)
                x.data = x.data + np.sqrt(2 * lr) * epsilon

            # Fail rather than return an invalid sample.
            if not torch.isfinite(x).all():
                raise FloatingPointError(
                    "Non-finite values during Langevin dynamics."
                )


        out = x.detach()
        x.grad = None
        return out
    
    def get_lr(self, ratio):
        """Decay the step size across annealing levels."""
        p = 1
        multiplier = (1 ** (1 / p) + ratio * (self.lr_min_ratio ** (1 / p) - 1 ** (1 / p))) ** p
        return multiplier * self.lr
    
    
class DAPS(Algo):
    """Alternate denoising, measurement conditioning and re-noising."""

    def __init__(self, net, forward_op, annealing_scheduler_config={}, diffusion_scheduler_config={}, lgvd_config={}):
        """Set up the annealing schedule and Langevin sampler."""
        super(DAPS, self).__init__(net, forward_op)
        self.net = net
        self.net.eval().requires_grad_(False)
        self.forward_op = forward_op

        self.annealing_scheduler = Scheduler(**annealing_scheduler_config)
        self.diffusion_scheduler_config = diffusion_scheduler_config
        self.lgvd = LangevinDynamics(**lgvd_config)

    
    def inference(self, observation, num_samples=1, verbose=True):
        """Recover num_samples normalized ABRs from one EEG observation."""
        if num_samples > 1:
            observation = observation.repeat(num_samples, 1)  # One EEG observation per sample.
        device = self.forward_op.device
        pbar = tqdm.trange(self.annealing_scheduler.num_steps) if verbose else range(self.annealing_scheduler.num_steps)
        # Start from noisy ABR waveforms.
        xt = torch.randn(
            num_samples, self.forward_op.matrix.shape[1], device=device
        ) * self.annealing_scheduler.sigma_max
        
        for step in pbar:
            sigma = self.annealing_scheduler.sigma_steps[step]
            # 1. reverse diffusion
            diffusion_scheduler = Scheduler(**self.diffusion_scheduler_config, sigma_max=sigma)
            sampler = DiffusionSampler(diffusion_scheduler)
            x0hat = sampler.sample(self.net, xt, SDE=False, verbose=False)

            # 2. langevin dynamics
            x0y = self.lgvd.sample(x0hat, self.forward_op, observation, sigma, step / self.annealing_scheduler.num_steps)

            # 3. forward diffusion
            xt = x0y + torch.randn_like(x0y) * self.annealing_scheduler.sigma_steps[step + 1]

        return xt
