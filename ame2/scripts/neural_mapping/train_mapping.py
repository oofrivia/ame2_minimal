"""Train the per-frame lidar mapper on Warp samples. No Isaac Sim.

Run from ``ame2/`` with the ame2-mapping interpreter:

    python scripts/neural_mapping/train_mapping.py --steps 20000 --batch 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline_imports

offline_imports.prepare()

import torch

from ame2.mapping.label_and_loss import beta_nll_loss, focal_mode_loss, make_labels
from ame2.mapping.metrics import summarize_prediction, temperature_nll
from ame2.mapping.recon_net import (
    ExportReconstruction,
    GatedResidualUNet,
    ReconstructionNet,
    count_parameters,
    decode_modes,
)
from ame2.mapping.terrains_gen import build_mesh_library
from ame2.mapping.warp_lidar_sampler import LidarSampler

ARTIFACTS = Path("/run/user/1000/cursor_agent_stores/bc-b439dcfc-c792-4afb-a96d-02b7d7fbff1f/files/artifacts")
NN_MODELS = Path(__file__).resolve().parents[2] / "ame2" / "NN_models"
EXPORT_PATH = NN_MODELS / "g1LivoxMapping_perframe_phase2.pt"
OFFICIAL_PATH = NN_MODELS / "g1LivoxMapping_perframe.pt"


def _samplers(seed: int, difficulties: tuple[float, ...]) -> tuple[LidarSampler, LidarSampler]:
    library = build_mesh_library(
        seed=seed,
        difficulties=difficulties,
        include_procedural=True,
        include_holdout=True,
    )
    train_v, train_f = library.mesh_arrays("train")
    hold_v, hold_f = library.mesh_arrays("holdout")
    print(
        f"mesh train tiles {len(library.tiles_for('train'))} verts {train_v.shape[0]} "
        f"holdout tiles {len(library.tiles_for('holdout'))} verts {hold_v.shape[0]}",
        flush=True,
    )
    return (
        LidarSampler(train_v, train_f, library.tiles_for("train")),
        LidarSampler(hold_v, hold_f, library.tiles_for("holdout")),
    )


def _generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def _take(sampler: LidarSampler, n: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    batch = sampler.sample(n, generator)
    meas = batch["measurement"]
    gt = batch["gt"]
    return {"measurement": meas, "gt": gt, "x": meas.unsqueeze(1)}


@torch.no_grad()
def _eval_recon(net: ReconstructionNet, batch: dict[str, torch.Tensor], temperature: float) -> dict[str, float]:
    net.eval()
    logits = net(batch["x"])
    temp = torch.tensor(temperature, device=logits.device)
    mean, logv = decode_modes(logits, batch["x"], temp)
    target, _ = make_labels(batch["measurement"], batch["gt"])
    return summarize_prediction(batch["measurement"], mean, logv, batch["gt"], target, logits)


@torch.no_grad()
def _eval_unet(net: GatedResidualUNet, batch: dict[str, torch.Tensor]) -> dict[str, float]:
    net.eval()
    mean, logv = net(batch["x"])
    return summarize_prediction(batch["measurement"], mean, logv, batch["gt"])


@torch.no_grad()
def _eval_script(path: Path, batch: dict[str, torch.Tensor]) -> dict[str, float]:
    model = torch.jit.load(str(path), map_location=batch["x"].device).eval()
    mean, logv = model(batch["x"])
    return summarize_prediction(batch["measurement"], mean, logv, batch["gt"])


def _train_recon(
    sampler: LidarSampler,
    val: dict[str, torch.Tensor],
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[ReconstructionNet, list[dict]]:
    device = sampler.device
    net = ReconstructionNet().to(device)
    print(f"recon params {count_parameters(net)}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)
    generator = _generator(device, seed)
    history = []
    best_state = None
    best_score = -1.0
    t0 = time.perf_counter()
    eval_every = max(200, steps // 50)
    for step in range(1, steps + 1):
        net.train()
        batch = _take(sampler, batch_size, generator)
        target, weight = make_labels(batch["measurement"], batch["gt"])
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = net(batch["x"])
        else:
            logits = net(batch["x"])
        loss = focal_mode_loss(logits, target, weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % eval_every == 0 or step == steps:
            stats = _eval_recon(net, val, 0.1)
            stats["step"] = step
            stats["loss"] = float(loss.detach())
            stats["lr"] = float(sched.get_last_lr()[0])
            stats["seconds"] = time.perf_counter() - t0
            history.append(stats)
            # Balance coverage and precision so an early checkpoint that keeps
            # flying points does not beat a converged one.
            score = stats["gt_covered_5cm"] * stats["within_5cm"]
            score = -1.0 if score != score else score
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(
                f"recon {step:6d} loss {stats['loss']:.4f} "
                f"cover5 {stats['gt_covered_5cm']:.3f} within5 {stats['within_5cm']:.3f} "
                f"median {stats['median_m']:.4f} copy {stats['copy_gt_covered_5cm']:.3f} "
                f"acc {stats['mode_acc']:.3f} "
                f"m0 {stats['mode_0_recall']:.3f} spike {stats['spike_reject']:.3f} "
                f"edge {stats['edge_recall_5cm']:.3f}",
                flush=True,
            )
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, history


def _train_unet(
    sampler: LidarSampler,
    val: dict[str, torch.Tensor],
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[GatedResidualUNet, list[dict]]:
    device = sampler.device
    net = GatedResidualUNet().to(device)
    print(f"unet params {count_parameters(net)}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)
    generator = _generator(device, seed)
    history = []
    best_state = None
    best_score = -1.0
    t0 = time.perf_counter()
    eval_every = max(200, steps // 40)
    for step in range(1, steps + 1):
        net.train()
        batch = _take(sampler, batch_size, generator)
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred, logv = net(batch["x"])
        else:
            pred, logv = net(batch["x"])
        loss = beta_nll_loss(pred, logv, batch["gt"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % eval_every == 0 or step == steps:
            stats = _eval_unet(net, val)
            stats["step"] = step
            stats["loss"] = float(loss.detach())
            stats["lr"] = float(sched.get_last_lr()[0])
            stats["seconds"] = time.perf_counter() - t0
            history.append(stats)
            score = stats["gt_covered_5cm"]
            score = -1.0 if score != score else score
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(
                f"unet  {step:6d} loss {stats['loss']:.4f} "
                f"cover5 {stats['gt_covered_5cm']:.3f} within5 {stats['within_5cm']:.3f} "
                f"median {stats['median_m']:.4f} fill {stats['hole_fill_within_5cm']:.3f}",
                flush=True,
            )
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, history


@torch.no_grad()
def _calibrate(net: ReconstructionNet, sampler: LidarSampler, batches: int, batch_size: int, seed: int) -> float:
    device = sampler.device
    generator = _generator(device, seed)
    packed = []
    for _ in range(batches):
        batch = _take(sampler, batch_size, generator)
        packed.append((net(batch["x"]), batch["x"], batch["gt"]))
    best_t = 0.1
    best = float("inf")
    for temperature in torch.logspace(-1.5, 0.3, 32).tolist():
        nlls = [temperature_nll(logits, x[:, 0], gt, temperature) for logits, x, gt in packed]
        score = float(sum(nlls) / len(nlls))
        if score < best:
            best = score
            best_t = float(temperature)
    print(f"temperature {best_t:.4f} val_nll {best:.4f} (official start 0.1)", flush=True)
    return best_t


def _export(net: ReconstructionNet, temperature: float, path: Path) -> None:
    device = next(net.parameters()).device
    export = ExportReconstruction(temperature).to(device).eval()
    export.net.load_state_dict(net.state_dict())
    export.temperature.fill_(temperature)
    scripted = torch.jit.script(export)
    frozen = torch.jit.freeze(scripted)
    for batch in (1, 2, 4, 8, 64, 512, 2048):
        x = torch.full((batch, 1, 201, 101), -0.6, device=device)
        x[:, :, ::13, ::9] = -3.0
        with torch.inference_mode():
            eager_mean, eager_logv = export(x)
            live_mean, live_logv = frozen(x)
        mean_err = float((eager_mean - live_mean).abs().max())
        logv_err = float((eager_logv - live_logv).abs().max())
        print(f"export batch {batch:4d} mean {mean_err:.3e} logv {logv_err:.3e}", flush=True)
        # Freeze may reorder the variance reduction. The height has to match;
        # log-variance only has to stay on the same scale.
        if mean_err > 1e-5 or logv_err > 1e-3:
            raise RuntimeError(f"script mismatch at batch {batch}")
        del x
        if device.type == "cuda":
            torch.cuda.empty_cache()
    path.parent.mkdir(parents=True, exist_ok=True)
    frozen.save(str(path))
    # Reload and freeze again just like LivoxNeuralMapSensor does, checking a non-power-of-2 batch.
    loaded = torch.jit.freeze(torch.jit.load(str(path), map_location=device).eval())
    probe = torch.full((3, 1, 201, 101), -0.2, device=device)
    with torch.inference_mode():
        a = export(probe)
        b = loaded(probe)
    assert torch.allclose(a[0], b[0], atol=1e-5, rtol=1e-5)
    print(f"saved frozen {path}", flush=True)


def _preview(net: ReconstructionNet, batch: dict[str, torch.Tensor], temperature: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    stats_batch = _eval_recon(net, batch, temperature)
    logits = net(batch["x"])
    mean, _ = decode_modes(logits, batch["x"], torch.tensor(temperature, device=logits.device))
    meas = batch["measurement"][:4].detach().cpu().numpy()
    gt = batch["gt"][:4].detach().cpu().numpy()
    pred = mean[:4, 0].detach().cpu().numpy()
    fig, axes = plt.subplots(3, 4, figsize=(14, 8), constrained_layout=True)
    for i in range(4):
        show_m = np.ma.masked_where(meas[i] <= -2.9, meas[i])
        show_g = np.ma.masked_invalid(gt[i])
        show_p = np.ma.masked_where(pred[i] <= -2.9, pred[i])
        axes[0, i].imshow(show_m.T, origin="lower", cmap="terrain", vmin=-1.5, vmax=1.0)
        axes[1, i].imshow(show_g.T, origin="lower", cmap="terrain", vmin=-1.5, vmax=1.0)
        axes[2, i].imshow(show_p.T, origin="lower", cmap="terrain", vmin=-1.5, vmax=1.0)
        for ax in axes[:, i]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("meas")
    axes[1, 0].set_ylabel("gt")
    axes[2, 0].set_ylabel("pred")
    fig.savefig(path, dpi=120)
    print(f"wrote {path}", flush=True)
    print("preview stats", {k: round(v, 4) if isinstance(v, float) else v for k, v in stats_batch.items()}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--unet-steps", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arch", choices=("recon", "unet", "both"), default="both")
    parser.add_argument("--difficulties", type=str, default="0.1,0.4,0.7,1.0")
    parser.add_argument("--out", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    difficulties = tuple(float(x) for x in args.difficulties.split(",") if x)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    train_sampler, hold_sampler = _samplers(args.seed, difficulties)
    val = _take(hold_sampler, 32, _generator(hold_sampler.device, args.seed + 50))
    report: dict = {"steps": args.steps, "unet_steps": args.unet_steps, "batch": args.batch, "lr": args.lr}
    if OFFICIAL_PATH.is_file():
        official_stats = _eval_script(OFFICIAL_PATH, val)
        report["official"] = official_stats
        print(
            "official val "
            f"cover5 {official_stats['gt_covered_5cm']:.3f} within5 {official_stats['within_5cm']:.3f} "
            f"median {official_stats['median_m']:.4f} edge {official_stats['edge_recall_5cm']:.3f} "
            f"corr {official_stats['err_std_corr']:.3f}",
            flush=True,
        )
    recon = None
    temperature = 0.1
    if args.arch in ("recon", "both"):
        recon, history = _train_recon(train_sampler, val, args.steps, args.batch, args.lr, args.seed + 1)
        torch.save(recon.state_dict(), args.out / "phase2_recon_state.pt")
        temperature = _calibrate(recon, hold_sampler, batches=8, batch_size=args.batch, seed=args.seed + 90)
        final = _eval_recon(recon, val, temperature)
        final["temperature"] = temperature
        report["recon"] = {"history": history, "final": final}
    if args.arch in ("unet", "both"):
        unet, history = _train_unet(train_sampler, val, args.unet_steps, args.batch, args.lr, args.seed + 2)
        final = _eval_unet(unet, val)
        report["unet"] = {"history": history, "final": final, "params": count_parameters(unet)}
    if recon is not None:
        _export(recon, temperature, EXPORT_PATH)
        _preview(recon, val, temperature, args.out / "phase2_preview.png")
    path = args.out / "phase2_train.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
