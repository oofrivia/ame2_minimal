"""Single-frame scores for a mapping batch. No simulator."""

from __future__ import annotations

import torch

from ame2.mapping.recon_net import HOLE, VALID_ABOVE

WITHIN_M = 0.05


def _flat(t: torch.Tensor) -> torch.Tensor:
    return t.detach().float().reshape(-1)


def summarize_prediction(
    measurement: torch.Tensor,
    mean: torch.Tensor,
    logv: torch.Tensor,
    gt: torch.Tensor,
    target: torch.Tensor | None = None,
    logits: torch.Tensor | None = None,
) -> dict[str, float]:
    """Aggregate one batch. Heights may be ``(B, H, W)`` or ``(B, 1, H, W)``."""
    meas = measurement.squeeze(1)
    pred = mean.squeeze(1)
    lv = logv.squeeze(1)
    gt_ok = torch.isfinite(gt)
    pred_ok = pred > VALID_ABOVE
    meas_ok = meas > VALID_ABOVE
    both = gt_ok & pred_ok
    err = (pred - gt).abs()
    out: dict[str, float] = {
        "gt_valid_frac": float(gt_ok.float().mean()),
        "pred_valid_frac": float(pred_ok.float().mean()),
        "meas_valid_frac": float(meas_ok.float().mean()),
    }
    if int(gt_ok.sum()) > 0:
        covered = err[gt_ok]
        out["gt_covered_5cm"] = float((covered <= WITHIN_M).float().mean())
    else:
        out["gt_covered_5cm"] = float("nan")
    if int(both.sum()) > 0:
        e = err[both]
        out["mae_m"] = float(e.mean())
        out["median_m"] = float(e.median())
        out["within_5cm"] = float((e <= WITHIN_M).float().mean())
        out["p90_m"] = float(torch.quantile(e, 0.9))
    else:
        out["mae_m"] = float("nan")
        out["median_m"] = float("nan")
        out["within_5cm"] = float("nan")
        out["p90_m"] = float("nan")

    copy_both = gt_ok & meas_ok
    if int(gt_ok.sum()) > 0:
        copied = torch.where(meas_ok, meas, torch.full_like(meas, HOLE))
        copy_err = (copied - gt).abs()
        out["copy_gt_covered_5cm"] = float((copy_err[gt_ok] <= WITHIN_M).float().mean())
    else:
        out["copy_gt_covered_5cm"] = float("nan")
    if int(copy_both.sum()) > 0:
        ce = (meas - gt).abs()[copy_both]
        out["copy_median_m"] = float(ce.median())
        out["copy_within_5cm"] = float((ce <= WITHIN_M).float().mean())
    else:
        out["copy_median_m"] = float("nan")
        out["copy_within_5cm"] = float("nan")

    filled = gt_ok & ~meas_ok & pred_ok
    out["hole_fill_frac"] = float(filled.float().mean())
    if int(filled.sum()) > 0:
        fe = err[filled]
        out["hole_fill_within_5cm"] = float((fe <= WITHIN_M).float().mean())
    else:
        out["hole_fill_within_5cm"] = float("nan")

    grad = _gradient(gt)
    edge = gt_ok & (grad > 0.10)
    if int(edge.sum()) > 0:
        out["edge_recall_5cm"] = float((err[edge] <= WITHIN_M).float().mean())
    else:
        out["edge_recall_5cm"] = float("nan")

    conf = both & torch.isfinite(lv)
    if int(conf.sum()) > 20:
        std = (0.5 * lv).exp()[conf]
        ae = err[conf]
        out["std_median_m"] = float(std.median())
        out["err_std_corr"] = _corr(_flat(std), _flat(ae))
    else:
        out["std_median_m"] = float("nan")
        out["err_std_corr"] = float("nan")

    if target is not None and logits is not None:
        pred_cls = logits.argmax(dim=1)
        match = pred_cls == target
        out["mode_acc"] = float(match.float().mean())
        for k in range(3):
            sel = target == k
            out[f"mode_{k}_recall"] = float(match[sel].float().mean()) if int(sel.sum()) else float("nan")
        spike = (target == 2) & meas_ok
        out["spike_reject"] = float((pred_cls[spike] == 2).float().mean()) if int(spike.sum()) else float("nan")
    return out


def _gradient(gt: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(gt)
    filled = torch.where(finite, gt, torch.zeros_like(gt))
    dx = (filled[:, :, 1:] - filled[:, :, :-1]).abs()
    dy = (filled[:, 1:, :] - filled[:, :-1, :]).abs()
    dx = dx * (finite[:, :, 1:] & finite[:, :, :-1]).to(dx.dtype)
    dy = dy * (finite[:, 1:, :] & finite[:, :-1, :]).to(dy.dtype)
    gx = torch.zeros_like(filled)
    gy = torch.zeros_like(filled)
    gx[:, :, :-1] = torch.maximum(gx[:, :, :-1], dx)
    gx[:, :, 1:] = torch.maximum(gx[:, :, 1:], dx)
    gy[:, :-1, :] = torch.maximum(gy[:, :-1, :], dy)
    gy[:, 1:, :] = torch.maximum(gy[:, 1:, :], dy)
    return torch.maximum(gx, gy)


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = a.std().clamp_min(1e-8) * b.std().clamp_min(1e-8)
    return float((a * b).mean() / denom)


def temperature_scale_gap(
    logits: torch.Tensor,
    measurement: torch.Tensor,
    gt: torch.Tensor,
    temperature: float,
) -> float:
    """Mean |log std - log error| on non-hole predictions. Lower is a better scale."""
    from ame2.mapping.recon_net import mode_candidates

    cand = mode_candidates(measurement.unsqueeze(1))
    prob = torch.softmax(logits.float() / temperature, dim=1)
    mix = torch.sum(prob * cand, dim=1)
    second = torch.sum(prob * cand * cand, dim=1)
    std = (second - mix * mix).clamp_min(0.0).add(1e-4).sqrt()
    index = logits.argmax(dim=1)
    mean = cand.gather(1, index.unsqueeze(1)).squeeze(1)
    ok = torch.isfinite(gt) & (mean > VALID_ABOVE) & (mean > HOLE + 0.1)
    if int(ok.sum()) < 20:
        return float("inf")
    err = (mean - gt).abs().clamp_min(1e-3)
    return float((std[ok].clamp_min(1e-3).log() - err[ok].log()).abs().mean())
