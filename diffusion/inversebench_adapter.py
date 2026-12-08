# ABR adaptation for InverseBench DAPS
# InverseBench: https://github.com/devzhk/InverseBench
# Commit: 1db5932bc2995504491663d1e2c498e7317c5404
# Reuses the team's existing diffusion schedule and denoiser

import torch
from diffusion.schedule import schedule, predict_clean


class ABRDiffusionAdapter(torch.nn.Module):

    def __init__(self, network, model):
        super().__init__()

        self.network = network
        self.model = model

        device = next(model.parameters()).device

        alpha_bar, _ = schedule(network)
        alpha_bar = alpha_bar.to(device)

        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer(
            "sigmas",
            torch.sqrt((1 - alpha_bar) / alpha_bar)
        )

    @torch.no_grad()
    def forward(self, z, sigma):

        sigma = torch.as_tensor(
            sigma, device=z.device, dtype=z.dtype
        )

        # Closest discrete training timestep.
        t = torch.argmin(
            (self.sigmas.log() - sigma.log()).abs()
        )

        timesteps = t.expand(z.shape[0])

        alpha = 1 / (1 + sigma**2)
        noisy = alpha.sqrt() * z

        if self.network == "unet":
            epsilon = self.model(
                noisy[:, None, :], timesteps
            )[:, 0]

            return z - sigma * epsilon

        # MLP uses v-prediction instead.
        v = self.model(noisy, timesteps)

        return alpha.sqrt() * noisy - (1 - alpha).sqrt() * v
