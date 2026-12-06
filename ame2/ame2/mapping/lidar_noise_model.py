"""Mid-360 scan artifacts shared by offline sampling and ``mid360_lidar.add_noise``.

The model is a per-sample draw, not a fixed sensor:

* range noise grows slightly with distance, plus a small angular jitter
* adjacent rays whose ranges jump by more than ~0.15 m can mix or drop
* a fraction of returns become flying points
* a random azimuth sector or a scan-order border can go missing

Misses stay at +inf. Turning the master switch off returns the hits unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LidarNoiseCfg:
    """Per-scan noise draws. Leading shape broadcasts over the ray dimension."""

    range_std_m: torch.Tensor
    range_growth: torch.Tensor
    angle_std_rad: torch.Tensor
    jump_m: torch.Tensor
    mix_prob: torch.Tensor
    drop_prob: torch.Tensor
    fly_ratio: torch.Tensor
    sector_center: torch.Tensor
    sector_half_rad: torch.Tensor
    border_frac: torch.Tensor
    fly_range_max_m: float = 8.0
    min_range_m: float = 0.05


def sample_noise_cfg(
    batch: int,
    generator: torch.Generator | None,
    device: torch.device | str,
) -> LidarNoiseCfg:
    """Draw one noise level per scan. Ranges follow the phase-1 plan."""

    def u(lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(batch, 1, generator=generator, device=device)

    sector_on = torch.rand(batch, 1, generator=generator, device=device) < 0.5
    half = u(0.5 * 0.17, 0.5 * 0.70)  # 10–40 deg full width
    return LidarNoiseCfg(
        range_std_m=u(0.015, 0.030),
        range_growth=u(0.0, 0.004),
        angle_std_rad=u(0.001, 0.004),
        jump_m=torch.full((batch, 1), 0.15, device=device),
        mix_prob=u(0.20, 0.50),
        drop_prob=u(0.15, 0.40),
        fly_ratio=u(0.005, 0.020),
        sector_center=(torch.rand(batch, 1, generator=generator, device=device) * 2 - 1) * torch.pi,
        sector_half_rad=torch.where(sector_on, half, torch.zeros_like(half)),
        border_frac=torch.where(sector_on, torch.zeros_like(half), u(0.02, 0.08)),
    )


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def apply_lidar_noise(
    ray_hits_w: torch.Tensor,
    sensor_pos_w: torch.Tensor,
    ray_dirs_w: torch.Tensor,
    cfg: LidarNoiseCfg,
    generator: torch.Generator | None = None,
    enable: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return noisy hit points. ``ray_hits_w`` is (B, R, 3); misses are non-finite.

    ``enable`` is an optional (B,) mask. Disabled rows are copied through.
    """
    hits = ray_hits_w
    origin = sensor_pos_w.unsqueeze(1)
    dirs = _unit(ray_dirs_w)
    B, R, _ = hits.shape
    device = hits.device
    if enable is None:
        enable = torch.ones(B, dtype=torch.bool, device=device)
    else:
        enable = enable.to(device=device, dtype=torch.bool)

    rel = hits - origin
    rng = rel.norm(dim=-1)
    finite = torch.isfinite(hits).all(-1) & torch.isfinite(rng) & (rng > 0)

    std = cfg.range_std_m + cfg.range_growth * rng
    new_rng = rng + torch.randn(B, R, generator=generator, device=device) * std

    tangent = torch.randn(B, R, 3, generator=generator, device=device)
    tangent = tangent - (tangent * dirs).sum(-1, keepdim=True) * dirs
    tangent = _unit(tangent)
    angle = torch.randn(B, R, 1, generator=generator, device=device) * cfg.angle_std_rad.unsqueeze(-1)
    new_dir = _unit(dirs + tangent * angle)

    # Mixed pixels and dropouts along scan order.
    jump = finite[:, :-1] & finite[:, 1:] & ((rng[:, 1:] - rng[:, :-1]).abs() > cfg.jump_m)
    coin = torch.rand(B, R - 1, generator=generator, device=device)
    mix = jump & (coin < cfg.mix_prob)
    drop_edge = jump & ~mix & (coin < (cfg.mix_prob + cfg.drop_prob))
    alpha = 0.3 + 0.4 * torch.rand(B, R - 1, generator=generator, device=device)
    mixed = alpha * rng[:, :-1] + (1.0 - alpha) * rng[:, 1:]
    new_rng = new_rng.clone()
    new_rng[:, 1:] = torch.where(mix, mixed, new_rng[:, 1:])

    # Ghosts on misses and range spikes on real hits share the same draw.
    fly = torch.rand(B, R, generator=generator, device=device) < cfg.fly_ratio
    fly_rng = cfg.min_range_m + (cfg.fly_range_max_m - cfg.min_range_m) * torch.rand(
        B, R, generator=generator, device=device
    )
    new_rng = torch.where(fly, fly_rng, new_rng)

    azimuth = torch.atan2(dirs[..., 1], dirs[..., 0])
    delta = torch.atan2(
        torch.sin(azimuth - cfg.sector_center),
        torch.cos(azimuth - cfg.sector_center),
    )
    sector = delta.abs() < cfg.sector_half_rad
    index = torch.arange(R, device=device).view(1, R)
    border = (cfg.border_frac * R).round().clamp(0, R // 4)
    edge = (index < border) | (index >= (R - border))

    # Original misses stay misses unless a flying point replaced them.
    kill = (~finite & ~fly) | (new_rng < cfg.min_range_m)
    kill = kill.clone()
    kill[:, 1:] = kill[:, 1:] | drop_edge
    kill = kill | sector | edge | ~torch.isfinite(new_rng)

    noisy = origin + new_dir * new_rng.unsqueeze(-1)
    out = torch.where(kill.unsqueeze(-1), torch.full_like(hits, float("inf")), noisy)
    return torch.where(enable.view(B, 1, 1), out, hits)
