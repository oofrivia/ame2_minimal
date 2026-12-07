"""Render a neural-map recording (``play.py --record_nmap``) into an mp4: true terrain vs. the lidar neural map.

    python render_neural_map.py clip.npz --out clip.mp4 [--title "stairs up"] [--std_max 0.25] [--workers 8]

Layout: left, a 3D view of the cloud stitched so far (colour is height), the current lidar scan in red,
the true surface in grey, and the robot in black; right, top-down true height, top-down neural-map height,
and the elevation profile along the robot's heading. The 3D panel is drawn in-process: a forked matplotlib
worker pool can spin forever on some frames.
Cells never fused (std at its initial value) are left blank; the map's std is a fusion weight, not metres. Needs numpy, matplotlib and ffmpeg.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from multiprocessing import Pool

import numpy as np

D: dict = {}
A: argparse.Namespace


def _load(path):
    z = np.load(path)
    d = {k: z[k] for k in z.files}
    d["hits_off"] = np.concatenate([[0], np.cumsum(d["hits_len"])])
    return d


def _world_points(d, k: int, height: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Cells of one recorded frame that pass ``keep``, in world xyz."""
    res = float(d["res"])
    x0, x1 = d["x_range"]
    y0, y1 = d["y_range"]
    xs = np.arange(x0, x1 + 1e-6, res)
    ys = np.arange(y0, y1 + 1e-6, res)
    xl, yl = np.meshgrid(xs, ys, indexing="ij")
    bp = d["base_pos"][k]
    yaw = float(d["base_yaw"][k])
    c, s = np.cos(yaw), np.sin(yaw)
    xw = c * xl - s * yl + bp[0]
    yw = s * xl + c * yl + bp[1]
    pts = np.column_stack([xw[keep], yw[keep], height[keep]])
    return pts.astype(np.float32)


def _accumulate(d, clouds: list[np.ndarray]) -> list[np.ndarray]:
    """One marker per world cell, pinned to the cell centre.

    The recording grid is attached to the robot, so the same world cell is queried at a
    different xy every frame. Drawing that raw xy makes the cloud crawl, and a cell on a
    step edge then changes height by decimetres. Keep the sample closest to the centre.
    """
    res = float(d["res"])
    acc: dict[tuple[int, int], tuple[float, float]] = {}
    trails = []
    for pts in clouds:
        if len(pts):
            ix = np.rint(pts[:, 0] / res).astype(np.int64)
            iy = np.rint(pts[:, 1] / res).astype(np.int64)
            dist2 = (pts[:, 0] - ix * res) ** 2 + (pts[:, 1] - iy * res) ** 2
            order = np.argsort(dist2, kind="stable")
            key = (ix[order] << 32) ^ (iy[order] & np.int64(0xFFFFFFFF))
            _, first = np.unique(key, return_index=True)
            for i in first:
                j = int(order[i])
                slot = (int(ix[j]), int(iy[j]))
                dist = float(dist2[j])
                old = acc.get(slot)
                if old is None or dist < old[0]:
                    acc[slot] = (dist, float(pts[j, 2]))
        if not acc:
            trails.append(np.zeros((0, 3), np.float32))
            continue
        items = list(acc.items())
        xy = np.array([[k[0], k[1]] for k, _ in items], np.float64) * res
        zz = np.array([v[1] for _, v in items], np.float32)
        trails.append(np.column_stack([xy, zz]).astype(np.float32))
    return trails


def _trails(d, std_max: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Fused map and true surface, each accumulated in world frame up to every frame."""
    fused, truth = [], []
    for k in range(len(d["t"])):
        std = np.sqrt(np.maximum(d["var"][k], 0.0))
        gt = d["gt"][k].astype(np.float32)
        finite = np.isfinite(gt) & (gt > -50.0)
        fused.append(_world_points(d, k, d["est"][k], std < std_max))
        truth.append(_world_points(d, k, gt, finite))
    return _accumulate(d, fused), _accumulate(d, truth)


def _frame(k: int) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps, colors

    d = D
    x0, x1 = d["x_range"]; y0, y1 = d["y_range"]; res = float(d["res"])
    xs = np.arange(x0, x1 + 1e-6, res); ys = np.arange(y0, y1 + 1e-6, res)
    ix = (xs >= A.crop_x[0] - 1e-6) & (xs <= A.crop_x[1] + 1e-6)
    iy = (ys >= A.crop_y[0] - 1e-6) & (ys <= A.crop_y[1] + 1e-6)
    xs, ys = xs[ix], ys[iy]
    cx0, cx1, cy0, cy1 = xs[0], xs[-1], ys[0], ys[-1]
    Xl, Yl = np.meshgrid(xs, ys, indexing="ij")
    bp, yaw = d["base_pos"][k], float(d["base_yaw"][k])
    c, s = np.cos(yaw), np.sin(yaw)
    Xw, Yw = c * Xl - s * Yl + bp[0], s * Xl + c * Yl + bp[1]
    crop = np.ix_(ix, iy)
    gt = d["gt"][k][crop].astype(float)
    gt[~np.isfinite(gt) | (gt < -50)] = np.nan  # ray missed the terrain mesh (void)
    est, std = d["est"][k][crop], np.sqrt(np.maximum(d["var"][k][crop], 0.0))
    seen = std < A.std_max  # fused at least once (never-observed cells keep the initial std)
    est_m = np.where(seen, est, np.nan)
    both = seen & np.isfinite(gt)
    err = np.abs(est - gt)[both]
    hits = d["hits"][d["hits_off"][k]:d["hits_off"][k + 1]]
    r = hits[:, :2] - bp[:2]
    hx, hy = c * r[:, 0] + s * r[:, 1], -s * r[:, 0] + c * r[:, 1]
    hits_in = (hx > cx0) & (hx < cx1) & (hy > cy0) & (hy < cy1)

    ground = bp[2] - A.base_height  # nominal ground under the robot
    zlo, zhi = ground - A.zspan / 2, ground + A.zspan / 2  # per-frame window that follows the robot
    norm = colors.Normalize(*A.clim)  # one colour scale for the whole clip
    cmap = colormaps["viridis"]

    fig = plt.figure(figsize=(14, 8) if A.no3d else (16, 9), dpi=A.dpi)
    fig.patch.set_facecolor("white")
    if A.no3d:
        # Top-down panels only. The stitched cloud is the left 3D panel.
        gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 0.75], hspace=0.28, wspace=0.08,
                              left=0.04, right=0.92, top=0.88, bottom=0.08)
        profile_spec = gs[1, :]
    else:
        gs = fig.add_gridspec(3, 3, width_ratios=[1.7, 0.5, 0.5], height_ratios=[1, 1, 0.9], hspace=0.35, wspace=0.12,
                              left=0.01, right=0.94, top=0.9, bottom=0.07)
        profile_spec = gs[2, 1:]

        ax = fig.add_subplot(gs[:, 0], projection="3d", computed_zorder=False)
        truth = d["truth"][k]
        if len(truth):
            ax.scatter(truth[:, 0], truth[:, 1], truth[:, 2], s=4, c="0.72", depthshade=False, alpha=0.55)
        trail = d["trail"][k]
        if len(trail):
            ax.scatter(trail[:, 0], trail[:, 1], trail[:, 2], c=trail[:, 2], cmap=cmap, norm=norm,
                       s=8, marker="s", linewidths=0, depthshade=False, alpha=0.95)
        if len(hits):
            step = max(1, len(hits) // 1800)
            h = hits[::step]
            # A new non-repeating scan every frame. Keep it light so it is not read as the map shaking.
            ax.scatter(h[:, 0], h[:, 1], h[:, 2], s=2, c="#d62728", depthshade=False, alpha=0.28)
        body = d["body_pos"][k]
        ax.scatter(body[:, 0], body[:, 1], body[:, 2], s=18, c="k", depthshade=False)
        path = d["base_pos"][: k + 1]
        ax.plot(path[:, 0], path[:, 1], path[:, 2], color="k", lw=1.0)
        focus = trail if len(trail) else bp.reshape(1, 3)
        lo = np.minimum(focus.min(0), bp - 1.6)
        hi = np.maximum(focus.max(0), bp + 1.6)
        lo[2] = min(float(lo[2]), zlo)
        hi[2] = max(float(hi[2]), zhi)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        span = np.maximum(hi - lo, 0.5)
        # The flight is many metres long and only about a metre tall; stretch z so the stones read as 3D.
        span[2] = max(span[2] * 2.4, 0.42 * max(span[0], span[1]))
        ax.set_box_aspect(tuple(span), zoom=1.15)
        # From behind the heading, so the stitched trail stays in view as the robot flies forward.
        ax.view_init(elev=28, azim=np.degrees(yaw) + 55)
        ax.set_axis_off()
        ax.set_title("stitched map (colour = height), current scan (red),\ntrue surface (grey), robot links (black)",
                     fontsize=12)

    # --- top-down truth / estimate (robot frame: forward = up, left = left) ---
    ext = [cy1, cy0, cx0, cx1]
    top_axes = []
    for col, (img, name) in enumerate([(gt, "true terrain height"), (est_m, "neural map height")]):
        if A.no3d:
            a = fig.add_subplot(gs[0, col])
        else:
            a = fig.add_subplot(gs[0:2, 1 + col])
        im = a.imshow(img, origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
        a.plot(0, 0, marker="^", ms=10, color="w", mec="k")
        a.set_title(name, fontsize=11); a.set_xticks([]); a.set_yticks([])
        a.set_facecolor("0.88")
        top_axes.append(a)
    cb = fig.colorbar(im, ax=top_axes, location="right", fraction=0.04, pad=0.02)
    cb.set_label("z [m]", fontsize=9); cb.ax.tick_params(labelsize=8)

    # --- elevation profile along the heading (centre row) ---
    a = fig.add_subplot(profile_spec)
    j = int(np.argmin(np.abs(ys)))
    a.plot(xs, gt[:, j], color="0.2", lw=2.2, label="true terrain")
    a.plot(xs, est_m[:, j], color="#1f77b4", lw=1.8, marker=".", ms=3, label="neural map")
    mp = hits_in & (np.abs(hy) < 0.06)
    a.scatter(hx[mp], hits[mp, 2], s=4, c="#d62728", alpha=0.7, label="lidar (|y| < 6 cm)", zorder=3)
    a.axvline(0, color="k", lw=0.8, ls=":")
    a.set_xlim(cx0, cx1); a.set_ylim(zlo, zhi)
    a.set_xlabel("distance ahead of the robot [m]", fontsize=9); a.set_ylabel("z [m]", fontsize=9)
    a.tick_params(labelsize=8); a.legend(fontsize=8, loc="upper left", ncol=3, framealpha=0.8)
    a.set_title("elevation profile along the heading", fontsize=11)

    stats = (f"map vs. truth on observed cells: {100 * float(np.median(err)):.1f} cm median, "
             f"{100 * float((err < 0.05).mean()):.0f}% within 5 cm" if err.size else "map: no cells observed yet")
    fig.suptitle(f"{A.title}    t = {d['t'][k]:4.1f} s    {stats}", fontsize=14)
    out = os.path.join(A.tmp, f"f{k:05d}.png")
    fig.savefig(out); plt.close(fig)
    return out


def main():
    global D, A
    p = argparse.ArgumentParser()
    p.add_argument("npz"); p.add_argument("--out", required=True); p.add_argument("--title", default="")
    p.add_argument("--std_max", type=float, default=2.5,
                   help="cells with std below this count as observed (never-fused cells keep the initial std 3.16)")
    p.add_argument("--zspan", type=float, default=2.6, help="height range shown, centred on the ground under the robot")
    p.add_argument("--base_height", type=float, default=0.74, help="nominal base height over the ground")
    p.add_argument("--crop_x", type=float, nargs=2, default=(-1.0, 2.5)); p.add_argument("--crop_y", type=float, nargs=2, default=(-1.2, 1.2))
    p.add_argument("--dpi", type=int, default=120); p.add_argument("--workers", type=int, default=8)
    p.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    p.add_argument("--no3d", action="store_true", help="Skip the 3D stitched-cloud panel and keep only the top-down views.")
    A = p.parse_args()
    D = _load(A.npz)
    # clip-wide colour scale: robust range of the true terrain inside the crop
    x0, x1 = D["x_range"]; y0, y1 = D["y_range"]; res = float(D["res"])
    xs = np.arange(x0, x1 + 1e-6, res); ys = np.arange(y0, y1 + 1e-6, res)
    ix = (xs >= A.crop_x[0] - 1e-6) & (xs <= A.crop_x[1] + 1e-6); iy = (ys >= A.crop_y[0] - 1e-6) & (ys <= A.crop_y[1] + 1e-6)
    g = D["gt"][:, ix][:, :, iy]
    g = g[np.isfinite(g) & (g > -50)]
    A.clim = tuple(np.percentile(g, [1, 99])) if g.size else (-1.0, 1.0)
    if not A.no3d:
        print(f"[NMAP] stitching {len(D['t'])} frames into a world cloud", flush=True)
        D["trail"], D["truth"] = _trails(D, A.std_max)
    A.tmp = tempfile.mkdtemp(prefix="nmap_frames_")
    n = len(D["t"])
    # Matplotlib's 3D axis and a forked worker pool leave some frames spinning forever.
    # The 2D panels are safe to farm out; the 3D clip is drawn in this process.
    if A.no3d and A.workers > 1:
        with Pool(A.workers) as pool:
            pool.map(_frame, range(n))
    else:
        for k in range(n):
            _frame(k)
            if k % 25 == 0 or k + 1 == n:
                print(f"[NMAP] frame {k + 1}/{n}", flush=True)
    fps = A.speed / float(D["dt"])
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:.3f}", "-i", os.path.join(A.tmp, "f%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", A.out], check=True)
    shutil.rmtree(A.tmp)
    print(f"[NMAP] wrote {A.out} ({n} frames @ {fps:.1f} fps)")


if __name__ == "__main__":
    main()
