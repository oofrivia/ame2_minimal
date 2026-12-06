"""Save a few offline scans so the phase-1 sampler can be looked at.

Run from ``ame2/``:

    python scripts/neural_mapping/preview_samples.py --out <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline_imports

offline_imports.prepare()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ame2.mapping.terrains_gen import build_mesh_library
from ame2.mapping.warp_lidar_sampler import HOLE, LidarSampler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/run/user/1000/cursor_agent_stores/bc-b439dcfc-c792-4afb-a96d-02b7d7fbff1f/files/artifacts"),
    )
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    library = build_mesh_library(
        seed=args.seed,
        difficulties=(0.7,),
        locomotion_names=("rough", "stair_up"),
        include_procedural=True,
        include_holdout=False,
    )
    verts, faces = library.mesh_arrays("train")
    sampler = LidarSampler(verts, faces, library.tiles_for("train"))
    generator = torch.Generator(device=sampler.device).manual_seed(args.seed)
    batch = sampler.sample(4, generator, clean_probability=0.25)
    meas = batch["measurement"].detach().cpu().numpy()
    gt = batch["gt"].detach().cpu().numpy()
    np.savez_compressed(
        args.out / "phase1_preview.npz",
        measurement=meas,
        gt=gt,
        sensor_pos_w=batch["sensor_pos_w"].detach().cpu().numpy(),
        yaw=batch["yaw"].detach().cpu().numpy(),
        noise_enabled=batch["noise_enabled"].detach().cpu().numpy(),
        tile_names=np.array(batch["tile_names"]),
    )

    fig, axes = plt.subplots(2, 4, figsize=(14, 6), constrained_layout=True)
    for i, name in enumerate(batch["tile_names"]):
        show_m = np.ma.masked_where(meas[i] <= HOLE + 0.1, meas[i])
        show_g = np.ma.masked_invalid(gt[i])
        axes[0, i].imshow(show_m.T, origin="lower", cmap="terrain", vmin=-1.5, vmax=1.0)
        axes[0, i].set_title(f"{name}\nmeas", fontsize=9)
        axes[1, i].imshow(show_g.T, origin="lower", cmap="terrain", vmin=-1.5, vmax=1.0)
        axes[1, i].set_title("gt", fontsize=9)
        for ax in (axes[0, i], axes[1, i]):
            ax.set_xticks([])
            ax.set_yticks([])
    fig.savefig(args.out / "phase1_preview.png", dpi=120)
    print(f"wrote {args.out / 'phase1_preview.png'}")
    print("tiles", batch["tile_names"])
    print("noise", batch["noise_enabled"].detach().cpu().tolist())


if __name__ == "__main__":
    main()
