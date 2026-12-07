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


def predicted_modes(measurement: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """Recover the selected candidate from a frozen ``(mean, logv)`` export.

    The export writes the argmax candidate, so the nearest of the three
    candidates is the mode. A hole height is mode 2 even when the measurement
    is also the hole sentinel.
    """
    from ame2.mapping.recon_net import mode_candidates

    grid = measurement if measurement.dim() == 4 else measurement.unsqueeze(1)
    pred = mean if mean.dim() == 4 else mean.unsqueeze(1)
    nearest = (mode_candidates(grid) - pred).abs().argmin(dim=1)
    hole = pred[:, 0] <= VALID_ABOVE
    return torch.where(hole, torch.full_like(nearest, 2), nearest)


def confusion_counts(target: torch.Tensor, predicted: torch.Tensor) -> torch.Tensor:
    """3×3 counts, rows are the label and columns are the prediction."""
    flat = (target.reshape(-1) * 3 + predicted.reshape(-1)).to(torch.long)
    return torch.bincount(flat, minlength=9).reshape(3, 3)


def temperature_nll(
    logits: torch.Tensor,
    measurement: torch.Tensor,
    gt: torch.Tensor,
    temperature: float,
) -> float:
    """Gaussian NLL of non-hole prediction errors under the tempered mixture variance."""
    from ame2.mapping.recon_net import decode_modes

    x = measurement.unsqueeze(1)
    temp = torch.tensor(float(temperature), device=logits.device, dtype=logits.dtype)
    mean, logv = decode_modes(logits.float(), x.float(), temp)
    pred = mean[:, 0]
    lv = logv[:, 0]
    ok = torch.isfinite(gt) & (pred > VALID_ABOVE) & (pred > HOLE + 0.1)
    if int(ok.sum()) < 20:
        return float("inf")
    err2 = (pred[ok] - gt[ok]).pow(2)
    var = lv[ok].exp()
    return float(0.5 * (lv[ok] + err2 / var).mean())
