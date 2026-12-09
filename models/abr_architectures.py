"""Denoiser architectures for ABR diffusion experiments."""
import math
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.abr_denoiser import ConvDenoiser, Denoiser, UNetDenoiser

LENGTH = 256
ONSET = 50  # samples before stimulus onset in the 256-sample window


def time_coordinate():
    """Time relative to stimulus onset, 0 at onset, +1 at 100 samples (10 ms)."""
    return (torch.arange(LENGTH, dtype=torch.float32) - ONSET) / 100.0


class CoordInput(nn.Module):
    """Conv that sees the waveform and its time coordinate."""

    def __init__(self, out_channels, kernel_size, padding):
        super().__init__()
        self.conv = nn.Conv1d(2, out_channels, kernel_size, padding=padding)
        self.register_buffer("coord", time_coordinate())

    def forward(self, x):
        coord = self.coord.expand(x.shape[0], 1, -1)
        return self.conv(torch.cat([x, coord], dim=1))


class UNetTime(UNetDenoiser):
    def __init__(self):
        super().__init__()
        self.input = CoordInput(16, 3, 1)


class TapConv(nn.Module):
    """Three-tap dilated convolution."""

    def __init__(self, cin, cout, dilation):
        super().__init__()
        self.dilation = dilation
        self.mix = nn.Conv1d(3 * cin, cout, 1)

    def forward(self, x):
        d, n = self.dilation, x.shape[-1]
        padded = nn.functional.pad(x, (d, d))
        return self.mix(torch.cat([padded[..., :n], x, padded[..., 2 * d : 2 * d + n]], 1))


class DiffWaveLayer(nn.Module):
    def __init__(self, channels, dilation, embed_dim):
        super().__init__()
        self.time = nn.Linear(embed_dim, channels)
        self.dilated = TapConv(channels, 2 * channels, dilation)
        self.project = nn.Conv1d(channels, 2 * channels, 1)

    def forward(self, x, time):
        h = self.dilated(x + self.time(time)[:, :, None])
        a, b = h.chunk(2, dim=1)
        h = self.project(torch.tanh(a) * torch.sigmoid(b))
        residual, skip = h.chunk(2, dim=1)
        return (x + residual) / math.sqrt(2), skip


class DiffWave(nn.Module):
    def __init__(self, channels=64, layers=12, cycle=6, embed_dim=128):
        super().__init__()
        self.register_buffer(
            "freq", torch.exp(-math.log(10_000) * torch.arange(32) / 31)
        )
        self.embed = nn.Sequential(
            nn.Linear(64, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim)
        )
        self.input = CoordInput(channels, 1, 0)
        self.layers = nn.ModuleList(
            [DiffWaveLayer(channels, 2 ** (i % cycle), embed_dim) for i in range(layers)]
        )
        self.skip_scale = 1 / math.sqrt(layers)
        self.output = nn.Sequential(
            nn.Conv1d(channels, channels, 1), nn.SiLU(), nn.Conv1d(channels, 1, 1)
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, noisy, timesteps):
        angles = timesteps.float()[:, None] * self.freq[None]
        time = self.embed(torch.cat([angles.sin(), angles.cos()], -1))
        h = torch.relu(self.input(noisy[:, None]))
        total = 0
        for layer in self.layers:
            h, skip = layer(h, time)
            total = total + skip
        return self.output(total * self.skip_scale)[:, 0]

    def receptive_field(self):
        return 1 + sum(2 * layer.dilated.dilation for layer in self.layers)


ARCHITECTURES = {
    "mlp": Denoiser,
    "cnn": ConvDenoiser,
    "unet": UNetDenoiser,
    "unet_t": UNetTime,
    "diffwave_s": lambda: DiffWave(channels=40, layers=12),
    "diffwave_m": lambda: DiffWave(channels=64, layers=12),
}


def make(name):
    return ARCHITECTURES[name]()


if __name__ == "__main__":
    for name in ARCHITECTURES:
        m = make(name)
        n = sum(p.numel() for p in m.parameters())
        out = m(torch.randn(3, LENGTH), torch.tensor([0, 100, 199]))
        assert out.shape == (3, LENGTH), out.shape
        extra = f" receptive field {m.receptive_field()}" if hasattr(m, "receptive_field") else ""
        print(f"{name:11s} {n:8,d} parameters{extra}")
