"""Phase-2 checks that do not start Isaac Sim.

Run from ``ame2/``:

    python scripts/neural_mapping/test_phase2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline_imports

offline_imports.prepare()

import torch

from ame2.mapping.label_and_loss import beta_nll_loss, focal_mode_loss, make_labels
from ame2.mapping.recon_net import (
    HOLE,
    ExportReconstruction,
    GatedResidualUNet,
    ReconstructionNet,
    count_parameters,
    mode_candidates,
)


def test_parameter_count_matches_the_bundled_model() -> None:
    n = count_parameters(ReconstructionNet())
    print(f"  recon params {n}")
    assert n == 35395
    unet = GatedResidualUNet()
    n_unet = count_parameters(unet)
    print(f"  unet params {n_unet}")
    assert 20000 <= n_unet <= 80000
    height, logv = unet(torch.zeros(1, 1, 201, 101))
    assert height.shape == (1, 1, 201, 101)
    assert logv.shape == height.shape


def test_spatial_size_and_argmax_candidate() -> None:
    net = ExportReconstruction().eval()
    x = torch.full((2, 1, 201, 101), -0.4)
    x[:, :, 0, 0] = HOLE
    mean, logv = net(x)
    assert mean.shape == (2, 1, 201, 101)
    assert logv.shape == mean.shape
    cand = mode_candidates(x)
    logits = net.net(x)
    expect = cand.gather(1, logits.argmax(dim=1, keepdim=True))
    assert torch.allclose(mean, expect)
    assert torch.isfinite(logv).all()


def test_trimmed_mean_rejects_a_spike() -> None:
    x = torch.full((1, 1, 7, 7), 0.0)
    x[0, 0, 3, 3] = 1.0
    cand = mode_candidates(x)
    # The spike's 3x3 spans 0 and 1, so the range gate drops the trimmed mean.
    assert float(cand[0, 1, 3, 3]) == HOLE
    # A flat patch keeps the value. Corner of the constant field, inset by one.
    assert abs(float(cand[0, 1, 1, 1]) - 0.0) < 1e-5


def test_labels_prefer_the_measurement_on_a_tie() -> None:
    meas = torch.full((1, 5, 5), -0.5)
    gt = torch.full((1, 5, 5), -0.5)
    meas[0, 2, 2] = 1.0  # flying point
    meas[0, 0, 0] = HOLE
    gt[0, 4, 4] = float("nan")
    target, weight = make_labels(meas, gt, tolerance=0.05)
    assert int(target[0, 1, 1]) == 0
    assert int(target[0, 2, 2]) == 2
    assert int(target[0, 4, 4]) == 2
    assert weight.shape == target.shape
    assert float(weight[0, 2, 2]) > float(weight[0, 1, 1])


def test_labels_pick_the_trimmed_mean_when_it_is_closer() -> None:
    meas = torch.zeros(1, 5, 5)
    # One bad hit. Neighbors are 0, which matches gt, so the trim wins.
    meas[0, 2, 2] = 0.2
    gt = torch.zeros(1, 5, 5)
    target, _ = make_labels(meas, gt, tolerance=0.05)
    assert int(target[0, 2, 2]) == 1


def test_focal_loss_overfits_a_spike() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    meas = torch.full((2, 32, 32), -0.7, device=device)
    gt = torch.full((2, 32, 32), -0.7, device=device)
    meas[:, 7:10, 7:10] = 1.2
    meas[:, 4::9, 5::7] = HOLE
    target, weight = make_labels(meas, gt)
    net = ReconstructionNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    x = meas.unsqueeze(1)
    first = None
    last = None
    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        loss = focal_mode_loss(net(x), target, weight)
        loss.backward()
        opt.step()
        last = float(loss)
        if first is None:
            first = last
    pred = net(x).argmax(dim=1)
    print(f"  overfit loss {first:.3f} -> {last:.3f} spike class {int(pred[0, 8, 8])} flat {int(pred[0, 1, 1])}")
    assert last < first * 0.7
    assert int(pred[0, 8, 8]) == 2
    assert int(pred[0, 1, 1]) == 0


def test_beta_nll_is_finite() -> None:
    pred = torch.zeros(2, 1, 16, 16)
    logv = torch.full((2, 1, 16, 16), -4.0)
    gt = torch.zeros(2, 16, 16)
    gt[:, 0, 0] = float("nan")
    loss = beta_nll_loss(pred, logv, gt)
    assert torch.isfinite(loss)


def test_script_matches_eager_on_several_batches() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ExportReconstruction().to(device).eval()
    scripted = torch.jit.script(model)
    frozen = torch.jit.freeze(scripted)
    batches = [1, 2, 3, 4, 8, 64]
    if device.type == "cuda":
        batches.extend([512, 2048])
    for batch in batches:
        x = torch.full((batch, 1, 201, 101), -0.5, device=device)
        x[:, :, ::11, ::7] = HOLE
        x[:, :, 20:24, 30:34] = 0.4
        with torch.inference_mode():
            eager = model(x)
            live = frozen(x)
        for a, b in zip(eager, live):
            assert a.shape == b.shape == (batch, 1, 201, 101)
            assert torch.allclose(a, b, atol=1e-5, rtol=1e-5), (batch, (a - b).abs().max())
        print(f"  batch {batch} max abs {float((eager[0] - live[0]).abs().max()):.3e}")
        del x, eager, live
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    tests = [
        test_parameter_count_matches_the_bundled_model,
        test_spatial_size_and_argmax_candidate,
        test_trimmed_mean_rejects_a_spike,
        test_labels_prefer_the_measurement_on_a_tie,
        test_labels_pick_the_trimmed_mean_when_it_is_closer,
        test_focal_loss_overfits_a_spike,
        test_beta_nll_is_finite,
        test_script_matches_eager_on_several_batches,
    ]
    for test in tests:
        print(f"RUN {test.__name__}", flush=True)
        test()
        print(f"OK  {test.__name__}", flush=True)
    print("phase2 tests passed")


if __name__ == "__main__":
    main()
