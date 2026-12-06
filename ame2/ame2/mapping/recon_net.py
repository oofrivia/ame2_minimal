"""Per-frame lidar mapping networks.

``ReconstructionNet`` matches the bundled TorchScript model: full-resolution
dilated convolutions, 35395 parameters, three mode logits. Mode 0 keeps the
measurement, mode 1 is a 3×3 trimmed mean, mode 2 is the hole sentinel.

Training calls the network and gets logits. ``ExportReconstruction`` is what
``LivoxNeuralMapSensor`` loads: it returns ``(mean, logv)``. The height is the
argmax candidate, not the mixture. ``logv`` is the log variance of that mixture
after ``softmax(logits / temperature)``.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

HOLE = -3.0
VALID_ABOVE = -2.9


def mode_candidates(x: torch.Tensor) -> torch.Tensor:
    """Three height candidates, shape ``(B, 3, H, W)``, from a ``(B, 1, H, W)`` grid.

    The trimmed mean drops the min and max in the 3×3 window. It is kept only
    when at least three cells are valid and the valid range is at most 0.30 m.
    """
    # Literals, not module globals: TorchScript rejects closed-over Python floats.
    valid = (x > -2.9).to(dtype=x.dtype)
    count = F.avg_pool2d(valid, 3, stride=1, padding=1) * 9.0
    total = F.avg_pool2d(x * valid, 3, stride=1, padding=1) * 9.0
    absent = torch.full_like(x, -1.0e9)
    present = valid > 0
    highest = F.max_pool2d(torch.where(present, x, absent), 3, stride=1, padding=1)
    lowest = -F.max_pool2d(torch.where(present, -x, absent), 3, stride=1, padding=1)
    trimmed = (total - highest - lowest) / (count - 2.0).clamp_min(1.0)
    keep = (count >= 3.0) & ((highest - lowest) <= 0.3)
    trimmed = torch.where(keep, trimmed, torch.full_like(trimmed, -3.0))
    hole = torch.full_like(x, -3.0)
    return torch.cat([x, trimmed, hole], dim=1)


class ReconstructionNet(nn.Module):
    """Training module. ``forward`` returns mode logits ``(B, 3, H, W)``."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(1, 16, 5, padding=2)
        self.skip = nn.Conv2d(16, 16, 5, padding=2)
        self.d2_a = nn.Conv2d(16, 16, 3, padding=2, dilation=2)
        self.d2_b = nn.Conv2d(16, 16, 3, padding=2, dilation=2)
        self.d4_a = nn.Conv2d(16, 16, 3, padding=4, dilation=4)
        self.d4_b = nn.Conv2d(16, 16, 3, padding=4, dilation=4)
        self.fuse_a = nn.Conv2d(32, 16, 5, padding=2)
        self.fuse_b = nn.Conv2d(16, 16, 5, padding=2)
        self.head = nn.Conv2d(16, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.stem(x))
        skip = F.relu(self.skip(hidden))
        hidden = F.relu(self.d2_a(skip))
        hidden = F.relu(self.d2_b(hidden))
        hidden = F.relu(self.d4_a(hidden))
        context = F.relu(self.d4_b(hidden))
        hidden = F.relu(self.fuse_a(torch.cat([context, skip], dim=1)))
        hidden = F.relu(self.fuse_b(hidden))
        return self.head(hidden)


def decode_modes(
    logits: torch.Tensor,
    x: torch.Tensor,
    temperature: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Argmax candidate plus the log variance of the tempered mixture."""
    cand = mode_candidates(x)
    prob = torch.softmax(logits / temperature, dim=1)
    mix = torch.sum(prob * cand, dim=1, keepdim=True)
    second = torch.sum(prob * cand * cand, dim=1, keepdim=True)
    var = (second - mix * mix).clamp_min(0.0)
    logv = torch.log(var + 1.0e-4)
    index = torch.argmax(logits, dim=1, keepdim=True)
    mean = torch.gather(cand, 1, index)
    return mean, logv


class ExportReconstruction(nn.Module):
    """Sensor contract: input ``(B, 1, H, W)`` returns ``(mean, logv)``."""

    def __init__(self, temperature: float = 0.1) -> None:
        super().__init__()
        self.net = ReconstructionNet()
        self.register_buffer("temperature", torch.tensor(float(temperature)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return decode_modes(self.net(x), x, self.temperature)


class _GatedResidual(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.gate = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.conv2(F.relu(self.conv1(x)))
        return x + torch.sigmoid(self.gate(x)) * residual


class GatedResidualUNet(nn.Module):
    """AME-2 style regression baseline. Not the sensor export.

    Returns ``(height, logv)``, each ``(B, 1, H, W)``. Channel count is kept in
    the same tens of thousands of parameters as ``ReconstructionNet``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), _GatedResidual(8))
        self.down1 = nn.Conv2d(8, 16, 3, stride=2, padding=1)
        self.enc2 = nn.Sequential(nn.ReLU(), _GatedResidual(16))
        self.down2 = nn.Conv2d(16, 16, 3, stride=2, padding=1)
        self.mid = nn.Sequential(nn.ReLU(), _GatedResidual(16))
        self.up2 = nn.ConvTranspose2d(16, 16, 2, stride=2)
        self.fuse2 = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(), _GatedResidual(16))
        self.up1 = nn.ConvTranspose2d(16, 8, 2, stride=2)
        self.fuse1 = nn.Sequential(nn.Conv2d(16, 8, 3, padding=1), nn.ReLU(), _GatedResidual(8))
        self.head = nn.Conv2d(8, 2, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        skip1 = self.enc1(x)
        skip2 = self.enc2(self.down1(skip1))
        hidden = self.mid(self.down2(skip2))
        hidden = self.up2(hidden)
        hidden = F.interpolate(hidden, size=skip2.shape[-2:], mode="nearest")
        hidden = self.fuse2(torch.cat([hidden, skip2], dim=1))
        hidden = self.up1(hidden)
        hidden = F.interpolate(hidden, size=skip1.shape[-2:], mode="nearest")
        hidden = self.fuse1(torch.cat([hidden, skip1], dim=1))
        out = self.head(hidden)
        return out[:, :1], out[:, 1:]


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
