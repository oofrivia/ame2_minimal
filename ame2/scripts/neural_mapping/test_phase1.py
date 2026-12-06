"""Phase-1 checks that do not start Isaac Sim.

Run from ``ame2/`` with the ame2-mapping interpreter:

    python scripts/neural_mapping/test_phase1.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline_imports

offline_imports.prepare()

import numpy as np
import torch
import trimesh

from ame2.mapping.lidar_noise_model import LidarNoiseCfg, apply_lidar_noise, sample_noise_cfg
from ame2.mapping.terrains_gen import HOLDOUT_NAMES, Tile, build_mesh_library
from ame2.mapping.warp_lidar_sampler import (
    GRID_L,
    GRID_W,
    HOLE,
    LidarSampler,
    drop_near_and_body,
    scatter_measurement,
)


def _cfg(batch: int, device, **overrides) -> LidarNoiseCfg:
    zeros = torch.zeros(batch, 1, device=device)
    cfg = LidarNoiseCfg(
        range_std_m=zeros.clone(),
        range_growth=zeros.clone(),
        angle_std_rad=zeros.clone(),
        jump_m=torch.full((batch, 1), 0.15, device=device),
        mix_prob=zeros.clone(),
        drop_prob=zeros.clone(),
        fly_ratio=zeros.clone(),
        sector_center=zeros.clone(),
        sector_half_rad=zeros.clone(),
        border_frac=zeros.clone(),
    )
    for key, value in overrides.items():
        setattr(cfg, key, value if torch.is_tensor(value) else torch.full((batch, 1), float(value), device=device))
    return cfg


def test_noise_row_can_stay_clean() -> None:
    device = "cpu"
    origin = torch.tensor([[0.0, 0.0, 0.0]])
    dirs = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    hits = origin + dirs * torch.tensor([1.0, 2.0]).view(1, 2, 1)
    cfg = _cfg(1, device, range_std_m=1.0)
    gen = torch.Generator(device=device).manual_seed(0)
    out = apply_lidar_noise(hits, origin, dirs, cfg, gen, enable=torch.tensor([False]))
    assert torch.equal(out, hits), "disabled row must be copied through"


def test_noise_moves_a_hit() -> None:
    device = "cpu"
    origin = torch.zeros(1, 3)
    dirs = torch.tensor([[[1.0, 0.0, 0.0]]])
    hits = torch.tensor([[[4.0, 0.0, 0.0]]])
    cfg = _cfg(1, device, range_std_m=0.5)
    gen = torch.Generator(device=device).manual_seed(1)
    out = apply_lidar_noise(hits, origin, dirs, cfg, gen)
    assert torch.isfinite(out).all()
    assert abs(float(out[0, 0, 0]) - 4.0) > 1e-3


def test_depth_jump_can_drop() -> None:
    device = "cpu"
    origin = torch.zeros(1, 3)
    dirs = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    hits = torch.tensor([[[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]])
    cfg = _cfg(1, device, drop_prob=1.0)
    gen = torch.Generator(device=device).manual_seed(0)
    out = apply_lidar_noise(hits, origin, dirs, cfg, gen)
    assert torch.isfinite(out[0, 0]).all()
    assert not torch.isfinite(out[0, 1]).any()


def test_sector_dropout() -> None:
    device = "cpu"
    origin = torch.zeros(1, 3)
    dirs = torch.tensor([[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]])
    hits = origin + dirs * 2
    cfg = _cfg(1, device, sector_center=0.0, sector_half_rad=0.4)
    gen = torch.Generator(device=device).manual_seed(0)
    out = apply_lidar_noise(hits, origin, dirs, cfg, gen)
    assert not torch.isfinite(out[0, 0]).any()
    assert torch.isfinite(out[0, 1]).all()


def test_scatter_keeps_highest_hit() -> None:
    # Both points fall in the cell around the origin. The higher one wins.
    hits = torch.tensor([[[0.0, 0.0, -0.4], [0.005, 0.005, -0.2], [10.0, 0.0, 0.0]]])
    pos = torch.zeros(1, 3)
    meas = scatter_measurement(hits, pos, torch.zeros(1))
    assert meas.shape == (1, GRID_L, GRID_W)
    filled = meas > HOLE + 0.1
    assert int(filled.sum()) == 1
    assert abs(float(meas[filled][0]) - (-0.2)) < 1e-5
    assert float(meas[~filled].max()) == HOLE


def test_torso_blocks_down_not_forward() -> None:
    origin = torch.tensor([[0.0, 0.0, 1.0]])
    dirs = torch.tensor([[[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]])
    hits = origin + dirs * torch.tensor([1.0, 2.0]).view(1, 2, 1)
    out = drop_near_and_body(hits, origin, dirs, torch.zeros(1), torch.zeros(1))
    assert not torch.isfinite(out[0, 0]).any(), "straight down should meet the torso"
    assert torch.isfinite(out[0, 1]).all(), "forward ray should clear the torso"


def _plane_sampler() -> LidarSampler:
    mesh = trimesh.creation.box((30.0, 30.0, 0.2))
    mesh.apply_translation([0.0, 0.0, -0.1])
    tile = Tile("plane", "train", "procedural", None, np.zeros(2), (30.0, 30.0), mesh)
    return LidarSampler(np.asarray(mesh.vertices), np.asarray(mesh.faces), [tile])


def test_overhang_keeps_only_the_near_surface() -> None:
    ground = trimesh.creation.box((20.0, 20.0, 0.1))
    ground.apply_translation([0.0, 0.0, -0.05])
    high = trimesh.creation.box((1.2, 1.2, 0.4))
    high.apply_translation([-1.0, 0.0, 2.6])  # bottom 2.4, above the ray start
    low = trimesh.creation.box((1.2, 1.2, 0.3))
    low.apply_translation([1.0, 0.0, 1.35])  # top 1.5, inside the band
    mesh = trimesh.util.concatenate([ground, high, low])
    tile = Tile("over", "train", "procedural", None, np.zeros(2), (20.0, 20.0), mesh)
    sampler = LidarSampler(np.asarray(mesh.vertices), np.asarray(mesh.faces), [tile])
    pos = torch.tensor([[-1.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
    zeros = torch.zeros(2)
    out = sampler.measure(pos, zeros, zeros, zeros, sampler._ray_table[:64], ground_z=torch.full((2,), -2.0))
    # Cell (0, 0) is index (100, 50): x0 + 100*0.03 = 0.
    under_high = float(out["gt"][0, 100, 50])
    on_low = float(out["gt"][1, 100, 50])
    print(f"  overhang gt under-high={under_high:.3f} on-low={on_low:.3f}")
    assert abs(under_high - (-1.0)) < 0.02
    assert abs(on_low - 0.5) < 0.02


def test_plane_ground_truth_follows_yaw_not_pitch() -> None:
    sampler = _plane_sampler()
    table = sampler._ray_table[:20000]
    pos = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    yaw = torch.tensor([0.0, 1.2])
    pitch = torch.tensor([0.0, math_radians(20)])
    roll = torch.zeros(2)
    # The torso sits under the origin and would eat the near ground. Shift the
    # sensor sideways in x by using a yaw that still looks at the plane, and
    # raise the reported ground so the box is not under a 1 m lidar... The
    # box is under the lidar by construction. Measure without treating that
    # as a failure of the height: ground truth does not use the torso.
    out = sampler.measure(pos, yaw, pitch, roll, table, ground_z=torch.full((2,), -1.0))
    err = (out["gt"] - (-1.0)).abs()
    assert torch.isfinite(out["gt"]).all()
    print(f"  plane gt max abs error {float(err.max()):.4f} m")
    assert float(err.max()) < 0.02, float(err.max())
    valid = out["measurement"] > HOLE + 0.1
    assert int(valid[0].sum()) > 100
    med = float(out["measurement"][0][valid[0]].median())
    assert abs(med + 1.0) < 0.05, med


def math_radians(deg: float) -> float:
    return deg * np.pi / 180.0


def test_library_keeps_holdout_off_the_training_mesh() -> None:
    library = build_mesh_library(
        seed=0,
        difficulties=(0.5,),
        locomotion_names=("rough",),
        include_procedural=True,
        include_holdout=True,
    )
    train_names = {t.name for t in library.tiles_for("train")}
    hold_names = {t.name for t in library.tiles_for("holdout")}
    assert "rough" in train_names
    for name in ("stacked_boxes", "heightfield", "overhang_poles", "ladder", "walls_pillars"):
        assert name in train_names, name
    for name in HOLDOUT_NAMES:
        assert name in hold_names
    assert "ladder_holdout" in hold_names and "rubble_holdout" in hold_names
    assert train_names.isdisjoint(hold_names)
    train_v, train_f = library.mesh_arrays("train")
    hold_v, hold_f = library.mesh_arrays("holdout")
    assert train_v.shape[0] > 0 and hold_v.shape[0] > 0
    assert train_f.shape[0] > 0 and hold_f.shape[0] > 0
    assert float(train_v[:, 1].max()) < 200.0
    assert float(hold_v[:, 1].min()) > 200.0
    # A training ray of 6 m cannot land on the holdout grid.
    gap = float(hold_v[:, 1].min() - train_v[:, 1].max())
    print(
        f"  train verts {train_v.shape[0]} faces {train_f.shape[0]} "
        f"holdout verts {hold_v.shape[0]} faces {hold_f.shape[0]} y-gap {gap:.1f} m"
    )
    assert gap > 6.0, gap

    sampler = LidarSampler(train_v, train_f, library.tiles_for("train"))
    gen = torch.Generator(device=sampler.device).manual_seed(2)
    batch = sampler.sample(2, gen, clean_probability=1.0, thin_probability=0.0, apply_noise=False)
    assert batch["measurement"].shape == (2, GRID_L, GRID_W)
    assert batch["gt"].shape == (2, GRID_L, GRID_W)
    finite = torch.isfinite(batch["gt"])
    assert int(finite.sum()) > 1000
    assert set(batch["tile_names"]).issubset(train_names)


def test_noise_default_rng_advances() -> None:
    device = "cpu"
    origin = torch.zeros(2, 3)
    dirs = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]).expand(2, 2, 3)
    hits = origin.unsqueeze(1) + dirs * 2.0
    cfg1 = sample_noise_cfg(2, None, device)
    cfg2 = sample_noise_cfg(2, None, device)
    assert not torch.equal(cfg1.range_std_m, cfg2.range_std_m), "default RNG must advance"
    out1 = apply_lidar_noise(hits, origin, dirs, cfg1, None)
    out2 = apply_lidar_noise(hits, origin, dirs, cfg2, None)
    assert not torch.equal(out1, out2)


def test_sampler_never_spawns_inside_solid() -> None:
    library = build_mesh_library(
        seed=0,
        difficulties=(0.7,),
        locomotion_names=("stair_down", "climb_down", "pallets"),
        include_procedural=True,
        include_holdout=False,
        procedural_per_class=2,
    )
    train_v, train_f = library.mesh_arrays("train")
    sampler = LidarSampler(train_v, train_f, library.tiles_for("train"))
    gen = torch.Generator(device=sampler.device).manual_seed(7)
    batch = sampler.sample(128, gen, clean_probability=1.0, thin_probability=0.0, apply_noise=False)
    pos = batch["sensor_pos_w"]
    up = torch.zeros_like(pos)
    up[:, 2] = 1.0
    up_hits, up_nz = sampler.caster.cast_with_normal_z(pos, up, 10.0)
    above = torch.isfinite(up_hits).all(-1)
    # Any surface directly above the sensor must be the underside of an overhang,
    # never the inside of a solid stair or box, and at least 12 cm clear.
    if bool(above.any()):
        dz = up_hits[above, 2] - pos[above, 2]
        assert bool((up_nz[above] < -0.1).all()), up_nz[above].tolist()
        assert float(dz.min()) >= 0.12, float(dz.min())
    print(f"  128 poses checked: {int(above.sum())} under real overhangs, 0 inside solids")


def main() -> None:
    tests = [
        test_noise_row_can_stay_clean,
        test_noise_moves_a_hit,
        test_noise_default_rng_advances,
        test_depth_jump_can_drop,
        test_sector_dropout,
        test_scatter_keeps_highest_hit,
        test_torso_blocks_down_not_forward,
        test_overhang_keeps_only_the_near_surface,
        test_plane_ground_truth_follows_yaw_not_pitch,
        test_library_keeps_holdout_off_the_training_mesh,
        test_sampler_never_spawns_inside_solid,
    ]
    for test in tests:
        print(f"RUN {test.__name__}", flush=True)
        test()
        print(f"OK  {test.__name__}", flush=True)
    print("phase1 tests passed")


if __name__ == "__main__":
    main()
