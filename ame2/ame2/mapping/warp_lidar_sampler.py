"""Warp raycasts on a static mesh. No PhysX step.

Each sample uses one Mid-360 scan window. The measurement grid matches
``LivoxNeuralMapSensor._build_em_from_lidar``: axes follow base yaw, heights are
relative to the lidar, empty cells are -3. The ground-truth grid is the same
201×101 lattice, filled by a vertical ray that starts a short distance above
the lidar so an overhang outside that band is ignored.

The robot body is not available offline. Rays that enter an upright torso box
in the yaw frame, or that return inside 0.5 m, are dropped the same way the
student sensor drops them. The head struts sit inside that near range.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import warp as wp

from ame2.mapping.lidar_noise_model import apply_lidar_noise, sample_noise_cfg

X0, X1 = -3.0, 3.0
Y0, Y1 = -1.5, 1.5
RES = 0.03
GRID_L = 201
GRID_W = 101
HOLE = -3.0
RAYS_PER_SCAN = 20000
MAX_RANGE_M = 6.0
MIN_RANGE_M = 0.5
# Highest contactable surface kept above the lidar. Taller ceilings are missed
# because the ground-truth ray starts below them.
OVERHANG_ABOVE_M = 0.9
GT_MAX_RANGE_M = OVERHANG_ABOVE_M + 6.0
# Upright torso, yaw frame. The lidar sits just above the box, so a straight
# down ray is blocked and a horizontal forward ray is not.
TORSO_BACK_M = 0.02
TORSO_CENTER_Z_M = 0.36
TORSO_HALF_M = (0.14, 0.16, 0.22)
_RAYDIR_PATH = Path(__file__).resolve().parents[1] / "sensors" / "mid360_raydirs.npy"
_CAST_CHUNK = 1_000_000


@wp.kernel
def _raycast_kernel(
    mesh_id: wp.uint64,
    starts: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    max_dist: float,
    hits: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    query = wp.mesh_query_ray(mesh_id, starts[tid], dirs[tid], max_dist)
    if query.result:
        hits[tid] = starts[tid] + query.t * dirs[tid]
    else:
        hits[tid] = wp.vec3(1.0e10, 1.0e10, 1.0e10)


@wp.kernel
def _raycast_normal_kernel(
    mesh_id: wp.uint64,
    starts: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    max_dist: float,
    hits: wp.array(dtype=wp.vec3),
    normal_z: wp.array(dtype=float),
):
    tid = wp.tid()
    query = wp.mesh_query_ray(mesh_id, starts[tid], dirs[tid], max_dist)
    if query.result:
        hits[tid] = starts[tid] + query.t * dirs[tid]
        normal_z[tid] = query.normal[2]
    else:
        hits[tid] = wp.vec3(1.0e10, 1.0e10, 1.0e10)
        normal_z[tid] = 0.0


def _as_wp_vec3(tensor: torch.Tensor, device: str):
    flat = tensor.detach().contiguous().reshape(-1, 3).to(dtype=torch.float32)
    return wp.from_torch(flat, dtype=wp.vec3), flat.shape[0]


class WarpRaycaster:
    """One static triangle mesh. Misses come back as +inf."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, device: str | None = None):
        wp.init()
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.torch_device = torch.device(device)
        verts = np.ascontiguousarray(vertices, dtype=np.float32)
        tris = np.ascontiguousarray(faces.reshape(-1), dtype=np.int32)
        self.mesh = wp.Mesh(
            points=wp.array(verts, dtype=wp.vec3, device=device),
            indices=wp.array(tris, dtype=wp.int32, device=device),
        )

    def cast(self, starts: torch.Tensor, dirs: torch.Tensor, max_dist: float) -> torch.Tensor:
        shape = starts.shape
        starts = starts.reshape(-1, 3).to(self.torch_device, dtype=torch.float32)
        dirs = dirs.reshape(-1, 3).to(self.torch_device, dtype=torch.float32)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        hits = torch.empty_like(starts)
        for offset in range(0, starts.shape[0], _CAST_CHUNK):
            sl = slice(offset, offset + _CAST_CHUNK)
            wp_starts, n = _as_wp_vec3(starts[sl], self.device)
            wp_dirs, _ = _as_wp_vec3(dirs[sl], self.device)
            wp_hits, _ = _as_wp_vec3(hits[sl], self.device)
            wp.launch(
                _raycast_kernel,
                dim=n,
                inputs=[self.mesh.id, wp_starts, wp_dirs, float(max_dist), wp_hits],
                device=self.device,
            )
        hits = torch.where(hits.abs().amax(-1, keepdim=True) > 1.0e6, torch.full_like(hits, float("inf")), hits)
        return hits.reshape(shape)

    def cast_with_normal_z(
        self,
        starts: torch.Tensor,
        dirs: torch.Tensor,
        max_dist: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = starts.shape
        starts = starts.reshape(-1, 3).to(self.torch_device, dtype=torch.float32)
        dirs = dirs.reshape(-1, 3).to(self.torch_device, dtype=torch.float32)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        hits = torch.empty_like(starts)
        nz = torch.empty(starts.shape[0], dtype=torch.float32, device=self.torch_device)
        for offset in range(0, starts.shape[0], _CAST_CHUNK):
            sl = slice(offset, offset + _CAST_CHUNK)
            wp_starts, n = _as_wp_vec3(starts[sl], self.device)
            wp_dirs, _ = _as_wp_vec3(dirs[sl], self.device)
            wp_hits, _ = _as_wp_vec3(hits[sl], self.device)
            wp_nz = wp.from_torch(nz[sl].contiguous(), dtype=wp.float32)
            wp.launch(
                _raycast_normal_kernel,
                dim=n,
                inputs=[self.mesh.id, wp_starts, wp_dirs, float(max_dist), wp_hits, wp_nz],
                device=self.device,
            )
        miss = hits.abs().amax(-1) > 1.0e6
        hits = torch.where(miss.unsqueeze(-1), torch.full_like(hits, float("inf")), hits)
        nz = torch.where(miss, torch.zeros_like(nz), nz)
        return hits.reshape(shape), nz.reshape(shape[:-1])


def rpy_matrix(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rz(yaw) @ Ry(pitch) @ Rx(roll). Maps sensor-frame columns into the world."""
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    r00 = cy * cp
    r01 = cy * sp * sr - sy * cr
    r02 = cy * sp * cr + sy * sr
    r10 = sy * cp
    r11 = sy * sp * sr + cy * cr
    r12 = sy * sp * cr - cy * sr
    r20 = -sp
    r21 = cp * sr
    r22 = cp * cr
    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def scatter_measurement(hits_w: torch.Tensor, sensor_pos_w: torch.Tensor, base_yaw: torch.Tensor) -> torch.Tensor:
    """Same reduction as ``LivoxNeuralMapSensor._build_em_from_lidar``."""
    n, r = hits_w.shape[0], hits_w.shape[1]
    rel = hits_w - sensor_pos_w.unsqueeze(1)
    c = torch.cos(base_yaw).unsqueeze(1)
    s = torch.sin(base_yaw).unsqueeze(1)
    lx = c * rel[..., 0] + s * rel[..., 1]
    ly = -s * rel[..., 0] + c * rel[..., 1]
    zr = rel[..., 2]
    valid = (lx >= X0) & (lx <= X1) & (ly >= Y0) & (ly <= Y1) & torch.isfinite(zr)
    ix = torch.round((lx - X0) / RES).long().clamp(0, GRID_L - 1)
    iy = torch.round((ly - Y0) / RES).long().clamp(0, GRID_W - 1)
    cell = ix * GRID_W + iy
    benv = torch.arange(n, device=hits_w.device).unsqueeze(1).expand(n, r)
    gidx = (benv * (GRID_L * GRID_W) + cell)[valid]
    grid = torch.full((n * GRID_L * GRID_W,), float("-inf"), device=hits_w.device)
    grid.scatter_reduce_(0, gidx, zr[valid], reduce="amax", include_self=True)
    grid = grid.view(n, GRID_L, GRID_W)
    filled = grid > float("-inf")
    return torch.where(filled, grid.clamp(HOLE, 2.0), torch.full_like(grid, HOLE))


def drop_near_and_body(
    hits: torch.Tensor,
    origin: torch.Tensor,
    dirs: torch.Tensor,
    yaw: torch.Tensor,
    ground_z: torch.Tensor,
    min_range: float = MIN_RANGE_M,
) -> torch.Tensor:
    """Drop returns closer than ``min_range`` or blocked by the torso box."""
    rng = (hits - origin.unsqueeze(1)).norm(dim=-1)
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    center = torch.stack(
        [
            origin[:, 0] - TORSO_BACK_M * c,
            origin[:, 1] - TORSO_BACK_M * s,
            ground_z + TORSO_CENTER_Z_M,
        ],
        dim=-1,
    )
    rel = origin.unsqueeze(1) - center.unsqueeze(1)
    o = torch.stack(
        [
            c[:, None] * rel[..., 0] + s[:, None] * rel[..., 1],
            -s[:, None] * rel[..., 0] + c[:, None] * rel[..., 1],
            rel[..., 2],
        ],
        dim=-1,
    )
    d = torch.stack(
        [
            c[:, None] * dirs[..., 0] + s[:, None] * dirs[..., 1],
            -s[:, None] * dirs[..., 0] + c[:, None] * dirs[..., 1],
            dirs[..., 2],
        ],
        dim=-1,
    )
    half = hits.new_tensor(TORSO_HALF_M)
    inv = torch.where(d.abs() < 1e-8, torch.full_like(d, 1e8), 1.0 / d)
    t0 = (-half - o) * inv
    t1 = (half - o) * inv
    tmin = torch.minimum(t0, t1).amax(-1)
    tmax = torch.maximum(t0, t1).amin(-1)
    blocked = (tmax >= tmin) & (tmax > 0) & (tmin > 1e-3) & (tmin < rng.clamp(max=MAX_RANGE_M))
    drop = (rng < min_range) | blocked
    out = hits.clone()
    out[drop] = float("inf")
    return out


def _load_ray_table(device: torch.device) -> torch.Tensor:
    """Device-frame directions, then Rx(pi) so +z points at the ground.

    The table is the Mid-360's own frame: +z is the top of the unit, and the
    field of view sits mostly above the unit's horizon (about -7° to +52°).
    On the robot the unit hangs upside down, which is the Rx(pi) part of the
    mount. The extra pitch that cancels the USD joint is not applied here,
    because these rays are not parented to ``mid360_link``.
    """
    dirs = torch.from_numpy(np.load(_RAYDIR_PATH).astype(np.float32))
    dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    dirs = torch.stack([dirs[:, 0], -dirs[:, 1], -dirs[:, 2]], dim=-1)
    return dirs.to(device)


class LidarSampler:
    """Draw scan windows, ground truth, and optional noise on one mesh."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, tiles, device: str | None = None):
        self.caster = WarpRaycaster(vertices, faces, device=device)
        self.device = self.caster.torch_device
        self.tiles = list(tiles)
        if not self.tiles:
            raise ValueError("LidarSampler needs at least one tile")
        mins, maxs = [], []
        for tile in self.tiles:
            local = np.asarray(tile.mesh.vertices, dtype=np.float64)
            origin = np.asarray(tile.origin_xy, dtype=np.float64)
            mins.append(local[:, :2].min(axis=0) + origin)
            maxs.append(local[:, :2].max(axis=0) + origin)
        self._xy_min = torch.tensor(np.stack(mins), dtype=torch.float32, device=self.device)
        self._xy_max = torch.tensor(np.stack(maxs), dtype=torch.float32, device=self.device)
        self._ray_table = _load_ray_table(self.device)

    def _u(self, generator: torch.Generator, *shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=generator, device=self.device)

    def sample(
        self,
        batch: int,
        generator: torch.Generator,
        clean_probability: float = 0.15,
        thin_probability: float = 0.30,
        apply_noise: bool = True,
    ) -> dict[str, torch.Tensor | list[str]]:
        b = batch
        choice = torch.randint(0, len(self.tiles), (b,), generator=generator, device=self.device)
        span = self._xy_max[choice] - self._xy_min[choice]
        margin = torch.minimum(span * 0.45, span.new_full(span.shape, 3.2))
        lo = self._xy_min[choice] + margin
        hi = self._xy_max[choice] - margin
        xy = lo + (hi - lo) * self._u(generator, b, 2)
        center = 0.5 * (self._xy_min[choice] + self._xy_max[choice])
        high, _ = self._down_with_normal(xy, 30.0, 40.0)
        miss = ~torch.isfinite(high[:, 2])
        if bool(miss.any()):
            xy = torch.where(miss.unsqueeze(-1), center, xy)
            high, _ = self._down_with_normal(xy, 30.0, 40.0)
        # Only spawn below an overhang when a true walkable air gap exists:
        # hit the underside of the top surface (normal_z < 0), then a floor below
        # it (normal_z > 0) with >= 0.90 m clearance so solid stairs are never entered.
        probe_top = torch.where(torch.isfinite(high[:, 2]), high[:, 2] - 0.05, torch.full_like(high[:, 2], -10.0))
        under, under_nz = self._down_with_normal(xy, probe_top, 5.0)
        has_under = torch.isfinite(under[:, 2]) & (under_nz < -0.1)
        probe_under = torch.where(has_under, under[:, 2] - 0.05, torch.full_like(under[:, 2], -10.0))
        floor, floor_nz = self._down_with_normal(xy, probe_under, 5.0)
        clearance = under[:, 2] - floor[:, 2]
        can_stand_under = (
            has_under
            & torch.isfinite(floor[:, 2])
            & (floor_nz > 0.1)
            & (clearance >= 0.90)
        )
        use_low = can_stand_under & (self._u(generator, b) < 0.5)
        ground_z = torch.where(use_low, floor[:, 2], high[:, 2])
        ground_z = torch.where(torch.isfinite(ground_z), ground_z, torch.zeros_like(ground_z))

        height = 0.65 + 0.90 * self._u(generator, b)
        max_under_h = (clearance - 0.15).clamp(min=0.65, max=1.55)
        under_height = 0.65 + (max_under_h - 0.65) * self._u(generator, b)
        height = torch.where(use_low, under_height, height)

        yaw = (self._u(generator, b) * 2 - 1) * math.pi
        pitch = (self._u(generator, b) * 2 - 1) * math.radians(25.0)
        roll = (self._u(generator, b) * 2 - 1) * math.radians(25.0)
        pos_nom = torch.stack([xy[:, 0], xy[:, 1], ground_z + height], dim=-1)

        noise_on = (self._u(generator, b) >= clean_probability) if apply_noise else torch.zeros(
            b, dtype=torch.bool, device=self.device
        )
        # Small sensor-to-body extrinsic mismatch on noisy samples: rays are cast
        # from the perturbed pose, then projected back into the nominal frame.
        dp = torch.stack(
            [
                (self._u(generator, b) * 2 - 1) * 0.01,
                (self._u(generator, b) * 2 - 1) * 0.01,
                (self._u(generator, b) * 2 - 1) * 0.005,
            ],
            dim=-1,
        )
        dyaw = (self._u(generator, b) * 2 - 1) * math.radians(1.0)
        dpitch = (self._u(generator, b) * 2 - 1) * math.radians(0.5)
        droll = (self._u(generator, b) * 2 - 1) * math.radians(0.5)
        mask_f = noise_on.to(dtype=pos_nom.dtype)
        pos_true = pos_nom + dp * mask_f.unsqueeze(-1)
        yaw_true = yaw + dyaw * mask_f
        pitch_true = pitch + dpitch * mask_f
        roll_true = roll + droll * mask_f

        table = self._ray_table
        n_total = table.shape[0]
        starts = torch.randint(0, n_total - RAYS_PER_SCAN + 1, (b,), generator=generator, device=self.device)
        # One window per sample. Gather stays on the scan-order axis.
        offset = torch.arange(RAYS_PER_SCAN, device=self.device).view(1, -1)
        dirs_s = table[(starts.unsqueeze(1) + offset).clamp(max=n_total - 1)]
        rot_true = rpy_matrix(roll_true, pitch_true, yaw_true)
        rot_nom = rpy_matrix(roll, pitch, yaw)
        dirs_w = torch.einsum("bij,brj->bri", rot_true, dirs_s)
        origins = pos_true.unsqueeze(1).expand(b, RAYS_PER_SCAN, 3)
        hits = self.caster.cast(origins, dirs_w, MAX_RANGE_M)

        if apply_noise and bool(noise_on.any()):
            cfg = sample_noise_cfg(b, generator, self.device)
            hits = apply_lidar_noise(hits, pos_true, dirs_w, cfg, generator, enable=noise_on)
        thin = self._u(generator, b) < thin_probability
        if bool(thin.any()):
            hits = hits.clone()
            hits[thin, 1::2] = float("inf")
        hits = drop_near_and_body(hits, pos_true, dirs_w, yaw, ground_z)

        # Re-express sensor-frame returns through the nominal calibration so
        # extrinsic error shows up between measurement and ground truth.
        finite = torch.isfinite(hits).all(-1)
        rel_true = torch.where(finite.unsqueeze(-1), hits - pos_true.unsqueeze(1), torch.zeros_like(hits))
        rot_err = torch.bmm(rot_nom, rot_true.transpose(-1, -2))
        hits_nom = pos_nom.unsqueeze(1) + torch.einsum("bij,brj->bri", rot_err, rel_true)
        hits_nom = torch.where(finite.unsqueeze(-1), hits_nom, torch.full_like(hits_nom, float("inf")))

        measurement = scatter_measurement(hits_nom, pos_nom, yaw)
        gt = self.ground_truth(pos_nom, yaw)
        names = [self.tiles[int(i)].name for i in choice.tolist()]
        return {
            "hits_w": hits_nom,
            "sensor_pos_w": pos_nom,
            "ray_dirs_w": dirs_w,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "ground_z": ground_z,
            "measurement": measurement,
            "gt": gt,
            "noise_enabled": noise_on,
            "tile_names": names,
        }

    def measure(
        self,
        pos: torch.Tensor,
        yaw: torch.Tensor,
        pitch: torch.Tensor,
        roll: torch.Tensor,
        dirs_s: torch.Tensor,
        ground_z: torch.Tensor | None = None,
        apply_noise: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Cast one shared sensor-frame pattern for an explicit pose batch."""
        pos = pos.to(self.device, dtype=torch.float32)
        yaw = yaw.to(self.device)
        pitch = pitch.to(self.device)
        roll = roll.to(self.device)
        dirs_s = dirs_s.to(self.device, dtype=torch.float32)
        b, r, _ = pos.shape[0], dirs_s.shape[-2], 3
        if dirs_s.ndim == 2:
            dirs_s = dirs_s.unsqueeze(0).expand(b, r, 3)
        rot = rpy_matrix(roll, pitch, yaw)
        dirs_w = torch.einsum("bij,brj->bri", rot, dirs_s)
        origins = pos.unsqueeze(1).expand(b, r, 3)
        hits = self.caster.cast(origins, dirs_w, MAX_RANGE_M)
        if apply_noise:
            cfg = sample_noise_cfg(b, generator, self.device)
            hits = apply_lidar_noise(hits, pos, dirs_w, cfg, generator)
        if ground_z is None:
            ground_z = pos[:, 2] - 1.0
        ground_z = ground_z.to(self.device)
        hits = drop_near_and_body(hits, pos, dirs_w, yaw, ground_z)
        return {
            "hits_w": hits,
            "ray_dirs_w": dirs_w,
            "measurement": scatter_measurement(hits, pos, yaw),
            "gt": self.ground_truth(pos, yaw),
        }

    def ground_truth(self, pos: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        """Vertical rays on the yaw-aligned grid. Misses are NaN, not the hole sentinel."""
        b = pos.shape[0]
        xs = X0 + torch.arange(GRID_L, device=self.device) * RES
        ys = Y0 + torch.arange(GRID_W, device=self.device) * RES
        lx = xs.view(1, GRID_L, 1).expand(b, GRID_L, GRID_W)
        ly = ys.view(1, 1, GRID_W).expand(b, GRID_L, GRID_W)
        c = torch.cos(yaw).view(b, 1, 1)
        s = torch.sin(yaw).view(b, 1, 1)
        wx = pos[:, 0].view(b, 1, 1) + c * lx - s * ly
        wy = pos[:, 1].view(b, 1, 1) + s * lx + c * ly
        wz = (pos[:, 2] + OVERHANG_ABOVE_M).view(b, 1, 1).expand_as(wx)
        starts = torch.stack([wx, wy, wz], dim=-1).reshape(-1, 3)
        dirs = torch.zeros_like(starts)
        dirs[:, 2] = -1.0
        hits = self.caster.cast(starts, dirs, GT_MAX_RANGE_M).view(b, GRID_L, GRID_W, 3)
        rel_z = hits[..., 2] - pos[:, 2].view(b, 1, 1)
        valid = torch.isfinite(hits).all(-1) & (rel_z <= OVERHANG_ABOVE_M + 1e-3)
        return torch.where(valid, rel_z, torch.full_like(rel_z, float("nan")))

    def _down_with_normal(
        self,
        xy: torch.Tensor,
        z: float | torch.Tensor,
        max_dist: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_t = z if torch.is_tensor(z) else torch.full_like(xy[:, 0], float(z))
        starts = torch.stack([xy[:, 0], xy[:, 1], z_t], dim=-1)
        dirs = torch.zeros_like(starts)
        dirs[:, 2] = -1.0
        return self.caster.cast_with_normal_z(starts, dirs, max_dist)
