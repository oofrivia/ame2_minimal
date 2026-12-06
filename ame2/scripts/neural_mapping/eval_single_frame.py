"""Compare frozen mapping weights on the held-out mesh. No Isaac Sim.

Run from ``ame2/`` with the ame2-mapping interpreter:

    python scripts/neural_mapping/eval_single_frame.py --frames 64
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline_imports

offline_imports.prepare()

import torch

from ame2.mapping.label_and_loss import make_labels
from ame2.mapping.metrics import VALID_ABOVE, confusion_counts, predicted_modes, summarize_prediction
from ame2.mapping.terrains_gen import build_mesh_library
from ame2.mapping.warp_lidar_sampler import LidarSampler

NN_MODELS = Path(__file__).resolve().parents[2] / "ame2" / "NN_models"
OFFICIAL = NN_MODELS / "g1LivoxMapping_perframe.pt"
PHASE2 = NN_MODELS / "g1LivoxMapping_perframe_phase2.pt"


def _accumulate(model, batches: list[dict[str, torch.Tensor]]) -> dict:
    totals = None
    conf = torch.zeros(3, 3, dtype=torch.long)
    spike_hits = 0
    spike_ok = 0
    keys = None
    for batch in batches:
        mean, logv = model(batch["x"])
        target, _ = make_labels(batch["measurement"], batch["gt"])
        stats = summarize_prediction(batch["measurement"], mean, logv, batch["gt"])
        modes = predicted_modes(batch["measurement"], mean)
        conf += confusion_counts(target, modes).cpu()
        spike = (target == 2) & (batch["measurement"] > VALID_ABOVE)
        spike_hits += int(spike.sum())
        spike_ok += int((modes[spike] == 2).sum())
        if totals is None:
            keys = list(stats)
            totals = {k: [] for k in keys}
        for key in keys:
            totals[key].append(stats[key])
    # Pixel-weighted metrics are already means over each batch. Batches share a size,
    # so a plain mean matches pooling the frames.
    out = {key: float(torch.tensor(vals).nanmean()) for key, vals in totals.items()}
    out["confusion"] = conf.tolist()
    labels = conf.sum(dim=1).clamp_min(1)
    out["mode_recall"] = (conf.diag().float() / labels.float()).tolist()
    out["mode_acc"] = float(conf.diag().sum().float() / conf.sum().clamp_min(1).float())
    out["spike_reject"] = float(spike_ok) / float(spike_hits) if spike_hits else float("nan")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--mesh-seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    library = build_mesh_library(seed=args.mesh_seed, include_procedural=True, include_holdout=True, holdout_only=True)
    verts, faces = library.mesh_arrays("holdout")
    print(
        f"holdout tiles {len(library.tiles_for('holdout'))} verts {verts.shape[0]} faces {faces.shape[0]}",
        flush=True,
    )
    sampler = LidarSampler(verts, faces, library.tiles_for("holdout"))
    generator = torch.Generator(device=sampler.device)
    generator.manual_seed(args.seed)
    batches = []
    remaining = args.frames
    while remaining > 0:
        n = min(args.batch, remaining)
        batch = sampler.sample(n, generator)
        meas = batch["measurement"]
        batches.append({"measurement": meas, "gt": batch["gt"], "x": meas.unsqueeze(1)})
        remaining -= n
        print(f"sampled {args.frames - remaining}/{args.frames}", flush=True)

    device = batches[0]["x"].device
    report = {"frames": args.frames, "seed": args.seed, "mesh_seed": args.mesh_seed, "models": {}}
    for name, path in ("official", OFFICIAL), ("phase2", PHASE2):
        model = torch.jit.load(str(path), map_location=device).eval()
        report["models"][name] = _accumulate(model, batches)
        stats = report["models"][name]
        print(
            f"{name} cover5 {100 * stats['gt_covered_5cm']:.2f}% "
            f"mae {100 * stats['mae_m']:.2f} cm median {100 * stats['median_m']:.2f} cm "
            f"within5 {100 * stats['within_5cm']:.2f}% edge {100 * stats['edge_recall_5cm']:.2f}% "
            f"corr {stats['err_std_corr']:.3f} mode_acc {100 * stats['mode_acc']:.2f}% "
            f"spike {100 * stats['spike_reject']:.2f}%",
            flush=True,
        )
        print(f"  confusion rows=label cols=pred {stats['confusion']}", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
