"""Mode labels and the two training losses.

Labels use a 5 cm tolerance. A tie keeps the raw measurement so a step or a
pole is not replaced by a smoothed neighbor. Mode 2 is the hole: the ground
truth is missing, or neither the measurement nor the trimmed mean is within
tolerance. Mode 0 is a valid measurement that is not worse than the trimmed
mean. Everything else is mode 1.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ame2.mapping.recon_net import HOLE, VALID_ABOVE, mode_candidates

TOLERANCE_M = 0.05
FOCAL_GAMMA = 1.0
SPIKE_WEIGHT = 1.5
EDGE_GAIN = 4.0


def edge_weight(gt: torch.Tensor, gain: float = EDGE_GAIN) -> torch.Tensor:
    """``1 + gain * |gradient|`` on finite ground truth. Missing cells stay at 1."""
    finite = torch.isfinite(gt)
    filled = torch.where(finite, gt, torch.zeros_like(gt))
    dx = (filled[:, :, 1:] - filled[:, :, :-1]).abs()
    dx = dx * (finite[:, :, 1:] & finite[:, :, :-1]).to(dx.dtype)
    dy = (filled[:, 1:, :] - filled[:, :-1, :]).abs()
    dy = dy * (finite[:, 1:, :] & finite[:, :-1, :]).to(dy.dtype)
    wx = torch.zeros_like(filled)
    wy = torch.zeros_like(filled)
    wx[:, :, :-1] = torch.maximum(wx[:, :, :-1], dx)
    wx[:, :, 1:] = torch.maximum(wx[:, :, 1:], dx)
    wy[:, :-1, :] = torch.maximum(wy[:, :-1, :], dy)
    wy[:, 1:, :] = torch.maximum(wy[:, 1:, :], dy)
    return 1.0 + gain * torch.maximum(wx, wy)


def make_labels(
    measurement: torch.Tensor,
    gt: torch.Tensor,
    tolerance: float = TOLERANCE_M,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(target, weight)`` with shapes ``(B, H, W)``.

    ``measurement`` uses the hole sentinel. ``gt`` uses NaN for a miss.
    """
    cand = mode_candidates(measurement.unsqueeze(1))
    meas = cand[:, 0]
    trimmed = cand[:, 1]
    meas_valid = meas > VALID_ABOVE
    trim_valid = trimmed > VALID_ABOVE
    gt_valid = torch.isfinite(gt)
    err_m = (meas - gt).abs()
    err_b = (trimmed - gt).abs()
    meas_ok = meas_valid & gt_valid & (err_m <= tolerance)
    trim_ok = trim_valid & gt_valid & (err_b <= tolerance)
    both_bad = ~meas_ok & ~trim_ok
    mode2 = ~gt_valid | both_bad
    err_b_cmp = torch.where(trim_valid, err_b, torch.full_like(err_b, 1.0e6))
    prefer_raw = meas_valid & (err_m <= err_b_cmp + 1.0e-4)
    target = torch.ones(meas.shape, dtype=torch.long, device=meas.device)
    target = torch.where(prefer_raw, torch.zeros_like(target), target)
    target = torch.where(mode2, torch.full_like(target, 2), target)

    counts = torch.bincount(target.reshape(-1), minlength=3).to(meas.dtype).clamp_min(1.0)
    class_w = counts.sum() / counts
    class_w = (class_w / class_w.mean()).clamp(0.25, 4.0)
    edges = edge_weight(gt)
    weight = class_w[target] * edges
    # A measured cell that should be a hole outweighs keeping the raw return on
    # flat ground, without multiplying on top of the edge weight and suppressing
    # real step or pole returns.
    spike = mode2 & meas_valid
    weight = torch.where(spike, torch.maximum(weight, class_w[0] * SPIKE_WEIGHT), weight)
    return target, weight


def focal_mode_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    gamma: float = FOCAL_GAMMA,
) -> torch.Tensor:
    """Class-balanced focal loss. ``logits`` is ``(B, 3, H, W)``."""
    log_prob = F.log_softmax(logits.float(), dim=1)
    chosen = log_prob.gather(1, target.unsqueeze(1)).squeeze(1)
    focal = (1.0 - chosen.exp()).pow(gamma) * (-chosen)
    return (focal * weight).sum() / weight.sum().clamp_min(1.0)


def beta_nll_loss(
    pred: torch.Tensor,
    logv: torch.Tensor,
    gt: torch.Tensor,
    beta: float = 0.5,
) -> torch.Tensor:
    """β-NLL on finite ground truth, weighted by the ground-truth gradient.

    ``pred`` and ``logv`` are ``(B, 1, H, W)`` or ``(B, H, W)``.
    """
    pred = pred.squeeze(1).float()
    logv = logv.squeeze(1).float().clamp(-9.0, 4.0)
    finite = torch.isfinite(gt)
    safe_gt = torch.where(finite, gt, torch.zeros_like(gt))
    var = logv.exp().clamp(1.0e-4, 1.0e2)
    nll = 0.5 * (logv + (pred - safe_gt).pow(2) / var)
    nll = torch.where(finite, nll, torch.zeros_like(nll))
    scale = var.detach().clamp_min(1.0e-4).pow(beta)
    weight = scale * edge_weight(gt) * finite.to(pred.dtype)
    return (nll * weight).sum() / weight.sum().clamp_min(1.0)
