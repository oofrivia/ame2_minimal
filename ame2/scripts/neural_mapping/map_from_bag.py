"""Replay a recorded Mid-360 ROS 1 .bag through the trained neural mapping network.

Reads ONLY the recorded ``.bag`` file (``/livox/lidar`` single-frame ``PointCloud2`` and
``/tf`` transforms ``world -> base -> mid360_link``) and runs:
  1. Single-frame rasterization into the 201x101 @ 0.03 m local grid (same as ``LivoxNeuralMapSensor``)
  2. Trained per-frame TorchScript mapping network (default: ``g1LivoxMapping_perframe_phase2.pt``)
  3. Global probabilistic winner-take-all fusion (``LivoxGlobalProbWinnerPipeline``)

Exports the stitched 3D point cloud as ``.ply``, a 4-panel static comparison figure, and an
optional real-time 3D build-up video with a fixed camera.

Example:
    python scripts/neural_mapping/map_from_bag.py \
        --bag /path/to/g1_stair_up_20s_lidar.bag \
        --out_ply /path/to/stair_up_map.ply \
        --out_png /path/to/stair_up_views.png \
        --out_mp4 /path/to/stair_up_map_3d.mp4
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

# Import LivoxGlobalProbWinnerPipeline directly without pulling Isaac Lab.
_REPO_AME2 = Path(__file__).resolve().parents[2]
_SENSORS_DIR = _REPO_AME2 / "ame2" / "sensors"
if str(_SENSORS_DIR) not in sys.path:
    sys.path.insert(0, str(_SENSORS_DIR))
from neural_mapping_utils import LIVOX_HOLE, LivoxGlobalProbWinnerPipeline  # noqa: E402


def _build_typestore():
    ts = get_typestore(Stores.ROS1_NOETIC)
    ts.register(get_types_from_msg("geometry_msgs/TransformStamped[] transforms", "tf2_msgs/msg/TFMessage"))
    return ts


def _quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _yaw_from_xyzw(q: np.ndarray) -> float:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rel_delta_in_curr_frame(curr: np.ndarray, last: np.ndarray) -> np.ndarray:
    dx = curr[0] - last[0]
    dy = curr[1] - last[1]
    dz = curr[2] - last[2]
    dyaw = (curr[3] - last[3] + math.pi) % (2.0 * math.pi) - math.pi
    c, s = math.cos(-curr[3]), math.sin(-curr[3])
    dx_b = c * dx - s * dy
    dy_b = s * dx + c * dy
    return np.array([dx_b, dy_b, dz, dyaw], dtype=np.float32)


def _read_bag(bag_path: str):
    """Read /tf and /livox/lidar from a ROS 1 .bag and align each scan to its world pose."""
    ts = _build_typestore()
    tf_world_base: list[tuple[int, np.ndarray, np.ndarray]] = []
    tf_base_lidar: list[tuple[int, np.ndarray, np.ndarray]] = []
    raw_scans: list[tuple[int, np.ndarray]] = []

    with Reader(bag_path) as reader:
        for conn, t_ns, raw in reader.messages():
            if conn.topic == "/tf":
                msg = ts.deserialize_ros1(raw, conn.msgtype)
                for tf in msg.transforms:
                    tr = tf.transform.translation
                    rot = tf.transform.rotation
                    p = np.array([tr.x, tr.y, tr.z], dtype=np.float64)
                    q = np.array([rot.x, rot.y, rot.z, rot.w], dtype=np.float64)
                    if tf.header.frame_id == "world" and tf.child_frame_id == "base":
                        tf_world_base.append((t_ns, p, q))
                    elif tf.header.frame_id == "base" and tf.child_frame_id == "mid360_link":
                        tf_base_lidar.append((t_ns, p, q))
            elif conn.topic == "/livox/lidar":
                msg = ts.deserialize_ros1(raw, conn.msgtype)
                n_pts = int(msg.width) * int(msg.height)
                if n_pts == 0:
                    pts = np.zeros((0, 3), dtype=np.float32)
                else:
                    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
                    pts = np.frombuffer(buf.tobytes(), dtype=np.float32).reshape(n_pts, msg.point_step // 4)[:, :3].copy()
                raw_scans.append((t_ns, pts))

    if not tf_world_base or not tf_base_lidar or not raw_scans:
        raise RuntimeError(
            f"Incomplete bag {bag_path}: tf_world_base={len(tf_world_base)}, "
            f"tf_base_lidar={len(tf_base_lidar)}, scans={len(raw_scans)}"
        )

    tb_ns = np.array([x[0] for x in tf_world_base], dtype=np.int64)
    tl_ns = np.array([x[0] for x in tf_base_lidar], dtype=np.int64)
    base_traj_t = (tb_ns - tb_ns[0]) * 1e-9
    base_traj_pos = np.stack([x[1] for x in tf_world_base], axis=0)

    scans = []
    max_dt_ms = 0.0
    t0_ns = tb_ns[0]
    for t_ns, pts_local in raw_scans:
        ib = int(np.argmin(np.abs(tb_ns - t_ns)))
        il = int(np.argmin(np.abs(tl_ns - t_ns)))
        dt_ms = max(abs(tb_ns[ib] - t_ns), abs(tl_ns[il] - t_ns)) * 1e-6
        max_dt_ms = max(max_dt_ms, dt_ms)
        if dt_ms > 25.0:
            raise RuntimeError(f"TF timestamp mismatch {dt_ms:.1f} ms at scan t={t_ns}")

        _, bp, bq = tf_world_base[ib]
        _, lp_rel, lq_rel = tf_base_lidar[il]
        R_wb = _quat_xyzw_to_rotmat(bq)
        R_bl = _quat_xyzw_to_rotmat(lq_rel)
        R_wl = R_wb @ R_bl
        lidar_pos_w = bp + R_wb @ lp_rel
        base_yaw = _yaw_from_xyzw(bq)

        hits_w = (pts_local.astype(np.float64) @ R_wl.T + lidar_pos_w[None, :]).astype(np.float32)
        scans.append(
            dict(
                t=float((t_ns - t0_ns) * 1e-9),
                base_pos=bp.astype(np.float32),
                base_yaw=float(base_yaw),
                lidar_pos=lidar_pos_w.astype(np.float32),
                hits_w=hits_w,
            )
        )

    print(
        f"[BAG->MAP] loaded {len(scans)} scans ({scans[-1]['t']:.2f} s), "
        f"{len(tf_world_base)} poses, max TF align dt = {max_dt_ms:.3f} ms",
        flush=True,
    )
    return scans, base_traj_t, base_traj_pos


def _build_em(hits_w: torch.Tensor, lidar_pos_w: torch.Tensor, base_yaw: float,
              x_range=(-3.0, 3.0), y_range=(-1.5, 1.5), res=0.03) -> torch.Tensor:
    """Exact match to LivoxNeuralMapSensor._build_em_from_lidar for a single scan."""
    rel = hits_w - lidar_pos_w.unsqueeze(0)
    c, s = math.cos(base_yaw), math.sin(base_yaw)
    lx = c * rel[:, 0] + s * rel[:, 1]
    ly = -s * rel[:, 0] + c * rel[:, 1]
    zr = rel[:, 2]

    x0, x1 = x_range
    y0, y1 = y_range
    L = int(round((x1 - x0) / res)) + 1
    W = int(round((y1 - y0) / res)) + 1
    valid = (lx >= x0) & (lx <= x1) & (ly >= y0) & (ly <= y1) & torch.isfinite(zr)

    ix = torch.round((lx - x0) / res).long().clamp(0, L - 1)
    iy = torch.round((ly - y0) / res).long().clamp(0, W - 1)
    cell = ix * W + iy
    grid = torch.full((L * W,), float("-inf"), device=hits_w.device)
    grid.scatter_reduce_(0, cell[valid], zr[valid], reduce="amax", include_self=True)
    grid = grid.view(L, W)
    filled = grid > float("-inf")
    return torch.where(filled, grid.clamp(LIVOX_HOLE, 2.0), torch.full_like(grid, LIVOX_HOLE))


def _write_ply(path: str, xyz: np.ndarray, rgb: np.ndarray | None = None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = len(xyz)
    with open(path, "wb") as f:
        header = [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {n}",
            "property float x",
            "property float y",
            "property float z",
        ]
        if rgb is not None:
            header += ["property uchar red", "property uchar green", "property uchar blue"]
        header.append("end_header\n")
        f.write("\n".join(header).encode("ascii"))
        if rgb is None:
            np.ascontiguousarray(xyz, dtype="<f4").tofile(f)
        else:
            dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
            arr = np.empty(n, dtype=dtype)
            arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
            arr["r"], arr["g"], arr["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
            arr.tofile(f)


def _height_to_rgb(z: np.ndarray, zlo: float, zhi: float) -> np.ndarray:
    from matplotlib import colormaps, colors

    norm = colors.Normalize(vmin=zlo, vmax=zhi, clip=True)
    rgba = colormaps["viridis"](norm(z))
    return (rgba[:, :3] * 255.0).astype(np.uint8)


def _extract_grid_cloud(pipeline: LivoxGlobalProbWinnerPipeline, std_max: float = 2.5):
    mean = pipeline.grid.mean[0, 0].detach().cpu().numpy()  # (Ny, Nx)
    var = pipeline.grid.var[0, 0].detach().cpu().numpy()
    std = np.sqrt(np.maximum(var, 0.0))
    res = pipeline.grid.res
    x_min = float(pipeline.grid.x_min[0].item())
    y_min = float(pipeline.grid.y_min[0].item())
    valid = (std < std_max) & (mean > LIVOX_HOLE + 0.1)
    iy, ix = np.nonzero(valid)
    if len(ix) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    xw = x_min + ix.astype(np.float32) * res
    yw = y_min + iy.astype(np.float32) * res
    zw = mean[iy, ix].astype(np.float32)
    return np.column_stack([xw, yw, zw]), std[iy, ix].astype(np.float32)


def _eval_against_nmap(pipeline: LivoxGlobalProbWinnerPipeline, nmap_npz: str, std_max: float = 2.5):
    """Evaluate the offline global map against ground-truth raycast heights from a companion npz."""
    z = np.load(nmap_npz)
    res_rec = float(z["res"])
    x0, x1 = z["x_range"]
    y0, y1 = z["y_range"]
    xs = np.arange(x0, x1 + 1e-6, res_rec)
    ys = np.arange(y0, y1 + 1e-6, res_rec)
    xl, yl = np.meshgrid(xs, ys, indexing="ij")

    mean = pipeline.grid.mean[0, 0].detach().cpu().numpy()  # (Ny, Nx)
    var = pipeline.grid.var[0, 0].detach().cpu().numpy()
    std = np.sqrt(np.maximum(var, 0.0))
    res = pipeline.grid.res
    x_min = float(pipeline.grid.x_min[0].item())
    y_min = float(pipeline.grid.y_min[0].item())
    Ny, Nx = mean.shape

    # Build a unique world-cell GT lookup from the companion npz (only for evaluation).
    gt_cells: dict[tuple[int, int], float] = {}
    for k in range(0, len(z["t"]), 2):
        bp = z["base_pos"][k]
        yaw = float(z["base_yaw"][k])
        c, s = math.cos(yaw), math.sin(yaw)
        xw = c * xl - s * yl + bp[0]
        yw = s * xl + c * yl + bp[1]
        gt = z["gt"][k]
        fin = np.isfinite(gt) & (gt > -50.0)
        ix = np.rint((xw[fin] - x_min) / res).astype(np.int64)
        iy = np.rint((yw[fin] - y_min) / res).astype(np.int64)
        inb = (ix >= 0) & (ix < Nx) & (iy >= 0) & (iy < Ny)
        for a, b, g in zip(ix[inb].tolist(), iy[inb].tolist(), gt[fin][inb].tolist()):
            gt_cells[(b, a)] = g

    errs = []
    for (iy, ix), g in gt_cells.items():
        if std[iy, ix] < std_max and mean[iy, ix] > LIVOX_HOLE + 0.1:
            errs.append(abs(float(mean[iy, ix]) - g))
    errs = np.array(errs, dtype=np.float32)
    print(
        f"[EVAL vs GT] matched_cells={len(errs)}/{len(gt_cells)} ({100*len(errs)/max(len(gt_cells),1):.1f}%)  "
        f"median={np.median(errs)*100:.2f} cm  mae={errs.mean()*100:.2f} cm  "
        f"p90={np.percentile(errs,90)*100:.2f} cm  within5cm={(errs<0.05).mean()*100:.1f}%  "
        f"within10cm={(errs<0.10).mean()*100:.1f}%",
        flush=True,
    )


def _render_static_views(
    out_png: str,
    map_xyz: np.ndarray,
    raw_xyz: np.ndarray,
    traj_pos: np.ndarray,
    pipeline: LivoxGlobalProbWinnerPipeline,
    std_max: float = 2.5,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps, colors

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    zlo, zhi = np.percentile(map_xyz[:, 2], [1, 99.5])
    norm = colors.Normalize(vmin=float(zlo), vmax=float(zhi))
    cmap = colormaps["viridis"]

    # Subsample raw lidar cleanly for visual clarity in 3D
    if len(raw_xyz) > 45000:
        rng = np.random.default_rng(0)
        raw_vis = raw_xyz[rng.choice(len(raw_xyz), 45000, replace=False)]
    else:
        raw_vis = raw_xyz

    # Bounding box around the stitched map + trajectory
    lo = np.minimum(map_xyz.min(0), traj_pos.min(0))
    hi = np.maximum(map_xyz.max(0), traj_pos.max(0))
    # Crop extreme far outlier hits so both 3D panels share the exact same staircase view
    xlo, xhi = float(traj_pos[:, 0].min() - 2.2), float(traj_pos[:, 0].max() + 2.2)
    ylo, yhi = float(traj_pos[:, 1].min() - 2.6), float(traj_pos[:, 1].max() + 2.6)
    z_min_v, z_max_v = float(zlo - 0.15), float(max(zhi, traj_pos[:, 2].max()) + 0.25)

    m_in = (map_xyz[:, 0] >= xlo) & (map_xyz[:, 0] <= xhi) & (map_xyz[:, 1] >= ylo) & (map_xyz[:, 1] <= yhi)
    r_in = (raw_vis[:, 0] >= xlo) & (raw_vis[:, 0] <= xhi) & (raw_vis[:, 1] >= ylo) & (raw_vis[:, 1] <= yhi)
    m_sub = map_xyz[m_in]
    r_sub = raw_vis[r_in]

    span = np.array([xhi - xlo, yhi - ylo, (z_max_v - z_min_v) * 1.25], dtype=float)

    fig = plt.figure(figsize=(18, 12), dpi=130)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 0.95], hspace=0.22, wspace=0.14,
                          left=0.04, right=0.92, top=0.92, bottom=0.06)

    # Panel 1: 3D stitched neural-map point cloud
    ax1 = fig.add_subplot(gs[0, 0], projection="3d", computed_zorder=False)
    sc = ax1.scatter(m_sub[:, 0], m_sub[:, 1], m_sub[:, 2], c=m_sub[:, 2], cmap=cmap, norm=norm,
                     s=3.5, marker="s", linewidths=0, depthshade=False, alpha=0.95)
    ax1.plot(traj_pos[:, 0], traj_pos[:, 1], traj_pos[:, 2], color="k", lw=2.2, label="G1 base path")
    ax1.scatter([traj_pos[0, 0]], [traj_pos[0, 1]], [traj_pos[0, 2]], c="#2ca02c", s=60, edgecolors="k", zorder=5)
    ax1.scatter([traj_pos[-1, 0]], [traj_pos[-1, 1]], [traj_pos[-1, 2]], c="#d62728", s=70, marker="*", edgecolors="k", zorder=5)
    ax1.set_xlim(xlo, xhi); ax1.set_ylim(ylo, yhi); ax1.set_zlim(z_min_v, z_max_v)
    ax1.set_box_aspect(tuple(span), zoom=1.08)
    ax1.view_init(elev=30, azim=-125)
    ax1.set_xlabel("X [m]"); ax1.set_ylabel("Y [m]"); ax1.set_zlabel("Z [m]")
    ax1.set_title(f"Stitched Neural Map 3D Point Cloud ({len(m_sub):,} cells @ 3 cm)", fontsize=12)

    # Panel 2: 3D raw accumulated lidar point cloud (for comparison)
    ax2 = fig.add_subplot(gs[0, 1], projection="3d", computed_zorder=False)
    ax2.scatter(r_sub[:, 0], r_sub[:, 1], r_sub[:, 2], c=r_sub[:, 2], cmap=cmap, norm=norm,
                s=1.2, linewidths=0, depthshade=False, alpha=0.55)
    ax2.plot(traj_pos[:, 0], traj_pos[:, 1], traj_pos[:, 2], color="k", lw=2.2)
    ax2.set_xlim(xlo, xhi); ax2.set_ylim(ylo, yhi); ax2.set_zlim(z_min_v, z_max_v)
    ax2.set_box_aspect(tuple(span), zoom=1.08)
    ax2.view_init(elev=30, azim=-125)
    ax2.set_xlabel("X [m]"); ax2.set_ylabel("Y [m]"); ax2.set_zlabel("Z [m]")
    ax2.set_title(f"Raw Accumulated Single-Frame Lidar ({len(raw_xyz):,} pts total, subsampled)", fontsize=12)

    # Panel 3: Side elevation slice along the walking centerline
    ax3 = fig.add_subplot(gs[1, 0])
    y_mid = float(np.median(traj_pos[:, 1]))
    slice_raw = raw_xyz[np.abs(raw_xyz[:, 1] - y_mid) < 0.08]
    if len(slice_raw) > 8000:
        slice_raw = slice_raw[:: max(1, len(slice_raw) // 8000)]
    slice_map = map_xyz[np.abs(map_xyz[:, 1] - y_mid) < 0.045]
    order = np.argsort(slice_map[:, 0])
    slice_map = slice_map[order]
    ax3.scatter(slice_raw[:, 0], slice_raw[:, 2], s=3, c="#d62728", alpha=0.25, label="raw lidar (|y-y0| < 8 cm)")
    ax3.plot(slice_map[:, 0], slice_map[:, 2], color="#1f77b4", lw=2.0, label="neural map (|y-y0| < 4.5 cm)")
    ax3.plot(traj_pos[:, 0], traj_pos[:, 2], color="k", lw=1.8, ls="--", label="G1 base height")
    ax3.set_xlim(xlo, xhi)
    ax3.set_ylim(z_min_v, z_max_v)
    ax3.set_xlabel("World X [m]"); ax3.set_ylabel("World Z [m]")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper left", fontsize=9)
    ax3.set_title(f"Stair Climb Side Cross-Section (y = {y_mid:.2f} m)", fontsize=12)

    # Panel 4: Top-down 3 cm neural height map
    ax4 = fig.add_subplot(gs[1, 1])
    mean = pipeline.grid.mean[0, 0].detach().cpu().numpy()
    var = pipeline.grid.var[0, 0].detach().cpu().numpy()
    std = np.sqrt(np.maximum(var, 0.0))
    res = pipeline.grid.res
    x_min = float(pipeline.grid.x_min[0].item())
    y_min = float(pipeline.grid.y_min[0].item())
    Ny, Nx = mean.shape
    img = np.where((std < std_max) & (mean > LIVOX_HOLE + 0.1), mean, np.nan)
    ext = [x_min, x_min + Nx * res, y_min, y_min + Ny * res]
    im = ax4.imshow(img, origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
    ax4.plot(traj_pos[:, 0], traj_pos[:, 1], color="k", lw=2.0, label="G1 path")
    ax4.scatter([traj_pos[0, 0]], [traj_pos[0, 1]], c="#2ca02c", s=60, edgecolors="k", zorder=5, label="start")
    ax4.scatter([traj_pos[-1, 0]], [traj_pos[-1, 1]], c="#d62728", s=80, marker="*", edgecolors="k", zorder=5, label="end")
    ax4.set_xlim(xlo, xhi); ax4.set_ylim(ylo, yhi)
    ax4.set_aspect("equal")
    ax4.set_xlabel("World X [m]"); ax4.set_ylabel("World Y [m]")
    ax4.legend(loc="upper right", fontsize=9)
    ax4.set_title("Top-Down Stitched Neural Height Map (3 cm grid)", fontsize=12)

    cax = fig.add_axes([0.935, 0.12, 0.015, 0.76])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("World height Z [m]", fontsize=11)

    dz = float(traj_pos[-1, 2] - traj_pos[0, 2])
    xy_path = float(np.linalg.norm(np.diff(traj_pos[:, :2], axis=0), axis=1).sum())
    fig.suptitle(
        f"G1 20s Stair-Up Rollout: Offline Bag -> Phase-2 Neural Mapping (xy={xy_path:.2f} m, climb={dz:+.2f} m)",
        fontsize=14,
    )
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[BAG->MAP] wrote multi-view figure {out_png}", flush=True)


def _render_video(
    out_mp4: str,
    snapshots: list[dict],
    traj_t: np.ndarray,
    traj_pos: np.ndarray,
    final_xyz: np.ndarray,
    dpi: int = 95,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps, colors

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    zlo, zhi = np.percentile(final_xyz[:, 2], [1, 99.5])
    norm = colors.Normalize(vmin=float(zlo), vmax=float(zhi))
    cmap = colormaps["viridis"]

    # Fixed 3D camera box across all frames -> zero camera jitter.
    xlo, xhi = float(traj_pos[:, 0].min() - 2.0), float(traj_pos[:, 0].max() + 2.0)
    ylo, yhi = float(traj_pos[:, 1].min() - 2.4), float(traj_pos[:, 1].max() + 2.4)
    z_min_v, z_max_v = float(zlo - 0.15), float(max(zhi, traj_pos[:, 2].max()) + 0.25)
    span = np.array([xhi - xlo, yhi - ylo, (z_max_v - z_min_v) * 1.25], dtype=float)
    y_mid = float(np.median(traj_pos[:, 1]))

    tmp = tempfile.mkdtemp(prefix="bag_map_frames_")
    n = len(snapshots)
    for k, s in enumerate(snapshots):
        fig = plt.figure(figsize=(16, 9), dpi=dpi)
        fig.patch.set_facecolor("white")
        gs = fig.add_gridspec(3, 3, width_ratios=[1.75, 0.55, 0.55], height_ratios=[1.0, 1.0, 0.9],
                              hspace=0.35, wspace=0.14, left=0.02, right=0.93, top=0.90, bottom=0.07)

        # Left: fixed-camera 3D stitched neural-map point cloud
        ax = fig.add_subplot(gs[:, 0], projection="3d", computed_zorder=False)
        pts = s["cloud"]
        if len(pts):
            inb = (pts[:, 0] >= xlo) & (pts[:, 0] <= xhi) & (pts[:, 1] >= ylo) & (pts[:, 1] <= yhi)
            p = pts[inb]
            if len(p):
                ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=p[:, 2], cmap=cmap, norm=norm,
                           s=4.5, marker="s", linewidths=0, depthshade=False, alpha=0.95)
        hits = s["hits_w"]
        if len(hits):
            inb_h = (hits[:, 0] >= xlo) & (hits[:, 0] <= xhi) & (hits[:, 1] >= ylo) & (hits[:, 1] <= yhi)
            hh = hits[inb_h]
            if len(hh) > 1500:
                hh = hh[:: max(1, len(hh) // 1500)]
            if len(hh):
                ax.scatter(hh[:, 0], hh[:, 1], hh[:, 2], s=2.0, c="#d62728", depthshade=False, alpha=0.28)

        upto = traj_pos[traj_t <= s["t"] + 1e-6]
        if len(upto):
            ax.plot(upto[:, 0], upto[:, 1], upto[:, 2], color="k", lw=2.0)
            ax.scatter([upto[-1, 0]], [upto[-1, 1]], [upto[-1, 2]], c="k", s=55, depthshade=False)

        ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi); ax.set_zlim(z_min_v, z_max_v)
        ax.set_box_aspect(tuple(span), zoom=1.10)
        ax.view_init(elev=30, azim=-125)
        ax.set_xlabel("X [m]", fontsize=9); ax.set_ylabel("Y [m]", fontsize=9); ax.set_zlabel("Z [m]", fontsize=9)
        ax.set_title("Stitched Neural Map (3 cm fixed grid), Current Lidar (red), G1 Path (black)", fontsize=11)

        # Right top: single-frame input grid vs single-frame neural-network prediction (in world Z)
        lz = float(s["lidar_pos"][2])
        em_w = np.where(s["em"] > LIVOX_HOLE + 0.1, s["em"] + lz, np.nan)
        pr_w = np.where(s["pred"] > LIVOX_HOLE + 0.1, s["pred"] + lz, np.nan)
        ext = [1.5, -1.5, -3.0, 3.0]
        top_axes = []
        for col, (img, name) in enumerate([(em_w, "single-frame lidar input"), (pr_w, "phase-2 network output")]):
            a = fig.add_subplot(gs[0:2, 1 + col])
            im = a.imshow(img, origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
            a.plot(0, 0, marker="^", ms=9, color="w", mec="k")
            a.set_title(name, fontsize=10)
            a.set_xticks([]); a.set_yticks([])
            a.set_facecolor("0.88")
            top_axes.append(a)
        cb = fig.colorbar(im, ax=top_axes, location="right", fraction=0.045, pad=0.02)
        cb.set_label("z [m]", fontsize=9); cb.ax.tick_params(labelsize=8)

        # Right bottom: side elevation profile along the stair climb
        a = fig.add_subplot(gs[2, 1:])
        if len(pts):
            sl = pts[np.abs(pts[:, 1] - y_mid) < 0.045]
            if len(sl):
                sl = sl[np.argsort(sl[:, 0])]
                a.plot(sl[:, 0], sl[:, 2], color="#1f77b4", lw=2.0, label="neural map")
        if len(hits):
            hl = hits[np.abs(hits[:, 1] - y_mid) < 0.08]
            if len(hl):
                a.scatter(hl[:, 0], hl[:, 2], s=4, c="#d62728", alpha=0.5, label="current lidar")
        if len(upto):
            a.plot(upto[:, 0], upto[:, 2], color="k", lw=1.4, ls="--", label="G1 base")
            a.scatter([upto[-1, 0]], [upto[-1, 2]], c="k", s=24, zorder=4)
        a.set_xlim(xlo, xhi); a.set_ylim(z_min_v, z_max_v)
        a.set_xlabel("World X [m]", fontsize=9); a.set_ylabel("Z [m]", fontsize=9)
        a.tick_params(labelsize=8); a.grid(True, alpha=0.25)
        a.legend(fontsize=8, loc="upper left", ncol=3, framealpha=0.85)
        a.set_title(f"Stair Side Profile (y = {y_mid:.2f} m)", fontsize=10)

        bp = s["base_pos"]
        fig.suptitle(
            f"G1 20s Stair-Up Bag -> Phase-2 Neural Map    t = {s['t']:4.1f} s    "
            f"base z = {bp[2]:+.2f} m    mapped cells = {len(pts):,}",
            fontsize=13,
        )
        fig.savefig(os.path.join(tmp, f"f{k:05d}.png"))
        plt.close(fig)
        if k % 25 == 0 or k + 1 == n:
            print(f"[BAG->MAP] video frame {k + 1}/{n}", flush=True)

    duration = max(snapshots[-1]["t"] - snapshots[0]["t"], 1.0)
    fps = n / duration
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", f"{fps:.3f}",
            "-i", os.path.join(tmp, "f%05d.png"),
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            out_mp4,
        ],
        check=True,
    )
    shutil.rmtree(tmp)
    print(f"[BAG->MAP] wrote video {out_mp4} ({n} frames @ {fps:.2f} fps, {duration:.2f} s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bag", required=True, help="Input ROS 1 .bag with /livox/lidar and /tf.")
    p.add_argument(
        "--model",
        default=str(_REPO_AME2 / "ame2" / "NN_models" / "g1LivoxMapping_perframe_phase2.pt"),
        help="Trained per-frame TorchScript mapping checkpoint.",
    )
    p.add_argument("--overwrite_drop", type=float, default=0.15)
    p.add_argument("--map_size_m", type=float, default=14.0)
    p.add_argument("--std_max", type=float, default=2.5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out_ply", default=None, help="Output .ply for the stitched neural-map point cloud.")
    p.add_argument("--out_raw_ply", default=None, help="Output .ply for accumulated raw lidar points.")
    p.add_argument("--out_png", default=None, help="Output multi-view comparison PNG.")
    p.add_argument("--out_mp4", default=None, help="Output fixed-camera 3D build-up MP4.")
    p.add_argument("--dpi", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval_nmap_npz", default=None, help="Optional companion --record_nmap npz for GT accuracy check.")
    args = p.parse_args()

    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    model = torch.jit.load(args.model, map_location=device).eval()
    try:
        model = torch.jit.freeze(model)
    except RuntimeError:
        pass
    print(f"[BAG->MAP] loaded model {args.model} on {device}", flush=True)

    scans, traj_t, traj_pos = _read_bag(args.bag)

    res = 0.03
    xs_s = torch.arange(-3.0, 3.0 + 1e-9, res, dtype=torch.float32, device=device)
    ys_s = torch.arange(-1.5, 1.5 + 1e-9, res, dtype=torch.float32, device=device)
    Xs, Ys = torch.meshgrid(xs_s, ys_s, indexing="ij")

    pipeline = LivoxGlobalProbWinnerPipeline(
        Xs_local=Xs,
        Ys_local=Ys,
        batch_size=1,
        res=res,
        size_m=args.map_size_m,
        init_var=10.0,
        tau_min=0.5,
        overwrite_drop_m=args.overwrite_drop,
        overwrite_std_max=0.2,
        ground_reject_slope=0.8,
        device=device,
    )

    void_logv = math.log(2.7 ** 2)
    last_xyzyaw: np.ndarray | None = None
    all_raw_hits = []
    snapshots = []
    idx0 = torch.tensor([0], dtype=torch.long, device=device)

    with torch.inference_mode():
        for k, s in enumerate(scans):
            hits_w_np = s["hits_w"]
            all_raw_hits.append(hits_w_np)
            hits_w = torch.from_numpy(hits_w_np).to(device)
            lpos = torch.from_numpy(s["lidar_pos"]).to(device)
            yaw = float(s["base_yaw"])

            em = _build_em(hits_w, lpos, yaw, res=res)
            pred, logv = model(em.unsqueeze(0).unsqueeze(0))
            pred = pred.squeeze(0).squeeze(0).clone()
            logv = logv.squeeze(0).squeeze(0).clone()

            is_void = pred <= (LIVOX_HOLE + 0.1)
            logv = torch.where(is_void, torch.full_like(logv, void_logv), logv)

            curr_xyzyaw = np.array([s["lidar_pos"][0], s["lidar_pos"][1], s["lidar_pos"][2], yaw], dtype=np.float32)
            if last_xyzyaw is None:
                pipeline.seed_episode(
                    idx0,
                    torch.tensor([curr_xyzyaw[0]], device=device),
                    torch.tensor([curr_xyzyaw[1]], device=device),
                    torch.tensor([curr_xyzyaw[2]], device=device),
                    torch.tensor([curr_xyzyaw[3]], device=device),
                )
                last_xyzyaw = curr_xyzyaw.copy()

            d_tf = _rel_delta_in_curr_frame(curr_xyzyaw, last_xyzyaw)
            pipeline.set_pose(
                torch.tensor([last_xyzyaw[0]], device=device),
                torch.tensor([last_xyzyaw[1]], device=device),
                torch.tensor([last_xyzyaw[2]], device=device),
                torch.tensor([last_xyzyaw[3]], device=device),
                indices=idx0,
            )
            pipeline.step(
                torch.tensor([d_tf[0]], device=device),
                torch.tensor([d_tf[1]], device=device),
                torch.tensor([d_tf[2]], device=device),
                torch.tensor([d_tf[3]], device=device),
                pred.unsqueeze(0),
                logv.unsqueeze(0),
                ids=idx0,
            )
            last_xyzyaw = curr_xyzyaw

            if args.out_mp4:
                cloud, _ = _extract_grid_cloud(pipeline, args.std_max)
                snapshots.append(
                    dict(
                        t=s["t"],
                        base_pos=s["base_pos"],
                        lidar_pos=s["lidar_pos"],
                        hits_w=hits_w_np,
                        em=em.detach().cpu().numpy(),
                        pred=pred.detach().cpu().numpy(),
                        cloud=cloud,
                    )
                )

    final_xyz, final_std = _extract_grid_cloud(pipeline, args.std_max)
    raw_xyz = np.concatenate(all_raw_hits, axis=0) if all_raw_hits else np.zeros((0, 3), dtype=np.float32)
    print(
        f"[BAG->MAP] fused {len(scans)} scans -> {len(final_xyz):,} mapped 3 cm cells "
        f"(z range {final_xyz[:,2].min():+.2f} .. {final_xyz[:,2].max():+.2f} m, "
        f"median std {np.median(final_std):.3f}), raw hits = {len(raw_xyz):,}",
        flush=True,
    )

    if args.eval_nmap_npz:
        _eval_against_nmap(pipeline, args.eval_nmap_npz, args.std_max)

    zlo, zhi = np.percentile(final_xyz[:, 2], [1, 99.5])
    if args.out_ply:
        _write_ply(args.out_ply, final_xyz, _height_to_rgb(final_xyz[:, 2], float(zlo), float(zhi)))
        print(f"[BAG->MAP] wrote PLY {args.out_ply} ({len(final_xyz):,} points)", flush=True)
    if args.out_raw_ply:
        _write_ply(args.out_raw_ply, raw_xyz, _height_to_rgb(raw_xyz[:, 2], float(zlo), float(zhi)))
        print(f"[BAG->MAP] wrote raw PLY {args.out_raw_ply} ({len(raw_xyz):,} points)", flush=True)
    if args.out_png:
        _render_static_views(args.out_png, final_xyz, raw_xyz, traj_pos, pipeline, args.std_max)
    if args.out_mp4:
        _render_video(args.out_mp4, snapshots, traj_t, traj_pos, final_xyz, dpi=args.dpi)


if __name__ == "__main__":
    main()
