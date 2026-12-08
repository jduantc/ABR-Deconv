# ABR forward operator for InverseBench DAPS
# Interface based on InverseBench inverse_problems/base.py
# Uses the existing ABR-Deconv convolution model

import torch


class ABROperator:

    def __init__(self, matrix, scale, device):
        self.device = device
        self.scale = scale

        self.matrix = torch.as_tensor(
            matrix, dtype=torch.float64, device=device
        )

    def forward(self, x):
        # Convert normalized ABR to predicted EEG in uV.
        return self.scale * x.double() @ self.matrix.T

    def loss(self, x, observation):
        residual = self.forward(x) - observation
        return residual.square().sum(dim=-1)

    def gradient(self, x, observation):
        # Analytical gradient of the squared residual.
        residual = self.forward(x) - observation

        grad = 2 * self.scale * residual @ self.matrix

        return grad.to(x.dtype)
