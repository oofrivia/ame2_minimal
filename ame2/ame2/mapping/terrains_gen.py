"""Static triangle tiles for offline lidar mapping. No PhysX step.

Locomotion tiles come from ``ame2.tasks.custom_terrains`` at the same sizes and
height-field scales as ``AME2_TERRAINS_CFG_G1``. ``test_1``, ``test_2``, ``pit``
and ``peak`` stay out of the training mesh, as do a ladder and a rubble field
drawn from a separate seed.
"""

from __future__ import annotations

import copy
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh


HOLDOUT_NAMES = ("test_1", "test_2", "pit", "peak")
TILE_SIZE = (12.0, 12.0)
TILE_GAP_M = 8.0
# Horizontal reach of a 6 m ray. Samples stay this far inside a tile so the
# 201x101 window cannot land on a neighbouring tile.
SAMPLE_MARGIN_M = 3.2


def prefer_isaaclab_python_source() -> Path:
    """Put the Isaac Lab Python tree ahead of the Kit bootstrap package.

    ``import isaaclab`` otherwise loads the Omniverse bootstrap, which only
    exposes ``isaaclab.app`` after SimulationApp starts. The terrain functions
    themselves are plain numpy and trimesh.
    """
    for entry in list(sys.path):
        src = Path(entry) / "isaaclab" / "source" / "isaaclab"
        marker = src / "isaaclab" / "terrains" / "sub_terrain_cfg.py"
        if marker.is_file():
            text = str(src)
            if text in sys.path:
                sys.path.remove(text)
            sys.path.insert(0, text)
            return src
    raise ModuleNotFoundError(
        "Isaac Lab sources were not found on sys.path. Use the ame2-mapping "
        "interpreter, which has them under site-packages/isaaclab/source."
    )


def _load_terrain_cfg():
    """Import AME-2 terrain configs without starting Isaac Sim."""
    if "ame2.tasks.terrains" in sys.modules:
        return sys.modules["ame2.tasks.terrains"]

    src = prefer_isaaclab_python_source()
    import isaaclab

    utils = sys.modules.get("isaaclab.utils")
    if utils is None or not hasattr(utils, "configclass"):
        utils = types.ModuleType("isaaclab.utils")
        utils.__path__ = [str(src / "isaaclab" / "utils")]
        utils.__package__ = "isaaclab.utils"
        sys.modules["isaaclab.utils"] = utils
        import isaaclab.utils.configclass as configclass_mod

        utils.configclass = configclass_mod.configclass

    terr = sys.modules.get("isaaclab.terrains")
    if terr is None or not hasattr(terr, "TerrainGeneratorCfg"):
        terr = types.ModuleType("isaaclab.terrains")
        terr.__path__ = [str(src / "isaaclab" / "terrains")]
        terr.__package__ = "isaaclab.terrains"
        sys.modules["isaaclab.terrains"] = terr
        # terrain_generator_cfg imports TerrainGenerator, which pulls Warp and
        # the simulator. The config class only stores the symbol.
        stub = types.ModuleType("isaaclab.terrains.terrain_generator")

        class TerrainGenerator:
            pass

        stub.TerrainGenerator = TerrainGenerator
        sys.modules["isaaclab.terrains.terrain_generator"] = stub
        from isaaclab.terrains.sub_terrain_cfg import FlatPatchSamplingCfg, SubTerrainBaseCfg
        from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg

        terr.SubTerrainBaseCfg = SubTerrainBaseCfg
        terr.FlatPatchSamplingCfg = FlatPatchSamplingCfg
        terr.TerrainGeneratorCfg = TerrainGeneratorCfg

    import ame2.tasks.terrains as terrains

    return terrains


def _as_mesh(pieces: list[trimesh.Trimesh] | trimesh.Trimesh) -> trimesh.Trimesh:
    if isinstance(pieces, trimesh.Trimesh):
        mesh = pieces
    else:
        parts = [m for m in pieces if len(m.faces)]
        if not parts:
            raise RuntimeError("terrain function returned no triangles")
        mesh = parts[0] if len(parts) == 1 else trimesh.util.concatenate(parts)
    if mesh.faces.shape[1] != 3:
        mesh = mesh.triangulate()
    return mesh


def _apply_generator_scales(sub_cfg, generator_cfg):
    from isaaclab.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg

    sub_cfg = copy.deepcopy(sub_cfg)
    sub_cfg.size = tuple(generator_cfg.size)
    if isinstance(sub_cfg, HfTerrainBaseCfg):
        sub_cfg.horizontal_scale = generator_cfg.horizontal_scale
        sub_cfg.vertical_scale = generator_cfg.vertical_scale
        sub_cfg.slope_threshold = generator_cfg.slope_threshold
    return sub_cfg


@dataclass
class Tile:
    name: str
    split: str
    kind: str
    difficulty: float | None
    origin_xy: np.ndarray
    size: tuple[float, float]
    mesh: trimesh.Trimesh


@dataclass
class MeshLibrary:
    """One concatenated mesh per split. Training rays never see holdout tiles."""

    tiles: list[Tile] = field(default_factory=list)
    train_vertices: np.ndarray | None = None
    train_faces: np.ndarray | None = None
    holdout_vertices: np.ndarray | None = None
    holdout_faces: np.ndarray | None = None

    def tiles_for(self, split: str) -> list[Tile]:
        return [t for t in self.tiles if t.split == split]

    def mesh_arrays(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        if split == "train":
            return self.train_vertices, self.train_faces
        if split == "holdout":
            return self.holdout_vertices, self.holdout_faces
        raise KeyError(split)


def _pack(tiles: list[Tile]) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    offset = 0
    for tile in tiles:
        v = np.asarray(tile.mesh.vertices, dtype=np.float64).copy()
        v[:, 0] += tile.origin_xy[0]
        v[:, 1] += tile.origin_xy[1]
        f = np.asarray(tile.mesh.faces, dtype=np.int32) + offset
        verts.append(v)
        faces.append(f)
        offset += len(v)
    if not verts:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
    return np.concatenate(verts).astype(np.float32), np.concatenate(faces).astype(np.int32)


def _place(tiles: list[Tile]) -> None:
    cols = 8
    sx, sy = TILE_SIZE
    for i, tile in enumerate(tiles):
        col, row = i % cols, i // cols
        tile.origin_xy = np.array(
            [col * (sx + TILE_GAP_M), row * (sy + TILE_GAP_M)], dtype=np.float64
        )
        tile.size = TILE_SIZE


def _locomotion_tiles(difficulties: tuple[float, ...], seed: int) -> list[Tile]:
    terrains = _load_terrain_cfg()
    gen = terrains.AME2_TERRAINS_CFG_G1
    tiles = []
    index = 0
    for name, sub in gen.sub_terrains.items():
        if sub.proportion <= 0.0 or name in HOLDOUT_NAMES:
            continue
        for difficulty in difficulties:
            state = np.random.get_state()
            np.random.seed(seed + index)
            try:
                cfg = _apply_generator_scales(sub, gen)
                pieces, _origin = sub.function(float(difficulty), cfg)
                mesh = _as_mesh(pieces)
            finally:
                np.random.set_state(state)
            tiles.append(Tile(name, "train", "locomotion", float(difficulty), np.zeros(2), TILE_SIZE, mesh))
            index += 1
    return tiles


def _holdout_locomotion_tiles(seed: int) -> list[Tile]:
    terrains = _load_terrain_cfg()
    gen = terrains.AME2_TERRAINS_CFG_G1
    tiles = []
    index = 0
    for name in HOLDOUT_NAMES:
        sub = gen.sub_terrains[name]
        for difficulty in (0.5, 1.0):
            state = np.random.get_state()
            np.random.seed(seed + 50_000 + index)
            try:
                cfg = _apply_generator_scales(sub, gen)
                pieces, _origin = sub.function(float(difficulty), cfg)
                mesh = _as_mesh(pieces)
            finally:
                np.random.set_state(state)
            tiles.append(Tile(name, "holdout", "locomotion", float(difficulty), np.zeros(2), TILE_SIZE, mesh))
            index += 1
    return tiles


def _ground(size: tuple[float, float], thickness: float = 0.1) -> trimesh.Trimesh:
    return trimesh.creation.box((size[0], size[1], thickness), trimesh.transformations.translation_matrix(
        [size[0] / 2, size[1] / 2, -thickness / 2]
    ))


def _box(center, size, yaw: float = 0.0, tilt: float = 0.0, tilt_axis: str = "y") -> trimesh.Trimesh:
    transform = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    transform[:2, :2] = [[c, -s], [s, c]]
    if tilt:
        ct, st = np.cos(tilt), np.sin(tilt)
        if tilt_axis == "y":
            rot = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
        else:
            rot = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
        transform[:3, :3] = transform[:3, :3] @ rot
    transform[:3, 3] = center
    return trimesh.creation.box(size, transform)


def _cylinder(center_xy, radius: float, z0: float, height: float) -> trimesh.Trimesh:
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=12)
    mesh.apply_translation([center_xy[0], center_xy[1], z0 + height / 2])
    return mesh


def stacked_boxes(rng: np.random.Generator, size=TILE_SIZE) -> trimesh.Trimesh:
    parts = [_ground(size)]
    for _ in range(int(rng.integers(5, 9))):
        dims = rng.uniform(0.45, 1.4, size=3)
        dims[2] = rng.uniform(0.18, 0.75)
        cx = float(rng.uniform(1.5, size[0] - 1.5))
        cy = float(rng.uniform(1.5, size[1] - 1.5))
        yaw = float(rng.uniform(-np.pi, np.pi))
        tilt = float(rng.uniform(-0.22, 0.22))
        parts.append(_box([cx, cy, dims[2] / 2], dims, yaw=yaw, tilt=tilt))
        if rng.random() < 0.6:
            top_dims = rng.uniform(0.25, 0.85, size=3) * np.minimum(dims, 1.0)
            top_dims[2] = rng.uniform(0.15, 0.55)
            dx = float(rng.uniform(-0.2, 0.2))
            dy = float(rng.uniform(-0.2, 0.2))
            cz = dims[2] + top_dims[2] / 2 - 0.02
            parts.append(
                _box(
                    [cx + dx, cy + dy, cz],
                    top_dims,
                    yaw=float(rng.uniform(-np.pi, np.pi)),
                    tilt=float(rng.uniform(-0.25, 0.25)),
                )
            )
    return _as_mesh(parts)


def multiscale_heightfield(rng: np.random.Generator, size=TILE_SIZE, res: float = 0.1) -> trimesh.Trimesh:
    nx = int(size[0] / res) + 1
    ny = int(size[1] / res) + 1
    low = _resize(rng.normal(size=(max(3, ny // 10), max(3, nx // 10))), ny, nx)
    fine = rng.normal(size=(ny, nx))
    z = 0.25 * low + 0.04 * fine
    z -= z.min()
    return _grid_mesh(size, z)


def _resize(src: np.ndarray, ny: int, nx: int) -> np.ndarray:
    ys = np.linspace(0, src.shape[0] - 1, ny)
    xs = np.linspace(0, src.shape[1] - 1, nx)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.clip(y0 + 1, 0, src.shape[0] - 1)
    x1 = np.clip(x0 + 1, 0, src.shape[1] - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    y0 = y0[:, None]
    return (
        src[y0, x0] * (1 - wy) * (1 - wx)
        + src[y0, x1] * (1 - wy) * wx
        + src[y1, x0] * wy * (1 - wx)
        + src[y1, x1] * wy * wx
    )


def _grid_mesh(size: tuple[float, float], z: np.ndarray) -> trimesh.Trimesh:
    ny, nx = z.shape
    xs = np.linspace(0, size[0], nx)
    ys = np.linspace(0, size[1], ny)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    # z is (ny, nx) with row = y
    if z.shape != yy.shape:
        z = z.T
    verts = np.stack([xx, yy, z], axis=-1).reshape(-1, 3)
    faces = []
    for iy in range(ny - 1):
        for ix in range(nx - 1):
            a = iy * nx + ix
            b = a + 1
            c = a + nx
            d = c + 1
            faces.append((a, c, b))
            faces.append((b, c, d))
    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, np.int32), process=False)


def overhangs_and_poles(rng: np.random.Generator, size=TILE_SIZE) -> trimesh.Trimesh:
    parts = [_ground(size)]
    for _ in range(int(rng.integers(2, 5))):
        dims = [rng.uniform(0.6, 1.6), rng.uniform(0.6, 1.6), rng.uniform(0.2, 0.45)]
        bottom = rng.uniform(0.45, 1.55)
        center = [rng.uniform(2.0, size[0] - 2.0), rng.uniform(2.0, size[1] - 2.0), bottom + dims[2] / 2]
        parts.append(_box(center, dims, yaw=rng.uniform(-np.pi, np.pi)))
    for _ in range(int(rng.integers(6, 13))):
        radius = 0.5 * rng.uniform(0.03, 0.10)
        height = rng.uniform(0.4, 1.6)
        xy = [rng.uniform(1.0, size[0] - 1.0), rng.uniform(1.0, size[1] - 1.0)]
        parts.append(_cylinder(xy, radius, 0.0, height))
    return _as_mesh(parts)


def leaning_ladder(rng: np.random.Generator, size=TILE_SIZE) -> trimesh.Trimesh:
    """A box with a plank ladder leaning on its near face. The ground stays under the rungs."""
    parts = [_ground(size)]
    box_h = float(rng.uniform(0.6, 1.3))
    box_d = float(rng.uniform(0.8, 1.4))
    cx, cy = size[0] * 0.62, size[1] * 0.5
    parts.append(_box([cx, cy, box_h / 2], [box_d, box_d, box_h]))
    foot_x = cx - box_d / 2 - float(rng.uniform(0.7, 1.3))
    top = np.array([cx - box_d / 2 + 0.05, cy, box_h])
    foot_l = np.array([foot_x, cy - 0.28, 0.02])
    foot_r = np.array([foot_x, cy + 0.28, 0.02])
    top_l = top + np.array([0.0, -0.28, 0.0])
    top_r = top + np.array([0.0, 0.28, 0.0])
    parts.append(_rail(foot_l, top_l, 0.04))
    parts.append(_rail(foot_r, top_r, 0.04))
    for t in np.linspace(0.15, 0.9, 6):
        a = foot_l * (1 - t) + top_l * t
        b = foot_r * (1 - t) + top_r * t
        parts.append(_rail(a, b, 0.025))
    return _as_mesh(parts)


def _rail(a: np.ndarray, b: np.ndarray, radius: float) -> trimesh.Trimesh:
    length = float(np.linalg.norm(b - a))
    mesh = trimesh.creation.cylinder(radius=radius, height=max(length, 1e-3), sections=8)
    direction = (b - a) / max(length, 1e-8)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, direction)
    norm = np.linalg.norm(axis)
    transform = np.eye(4)
    if norm > 1e-6:
        axis /= norm
        angle = np.arccos(np.clip(np.dot(z, direction), -1.0, 1.0))
        transform[:3, :3] = trimesh.transformations.rotation_matrix(angle, axis)[:3, :3]
    elif direction[2] < 0:
        transform[:3, :3] = np.diag([1.0, -1.0, -1.0])
    transform[:3, 3] = 0.5 * (a + b)
    mesh.apply_transform(transform)
    return mesh


def flat_walls_pillars(rng: np.random.Generator, size=TILE_SIZE) -> trimesh.Trimesh:
    parts = [_ground(size, thickness=0.1)]
    for _ in range(3):
        tall = float(rng.uniform(1.2, 2.2))
        if rng.random() < 0.5:
            dims = [0.12, float(rng.uniform(1.5, 3.5)), tall]
        else:
            dims = [float(rng.uniform(1.5, 3.5)), 0.12, tall]
        center = [rng.uniform(2.0, size[0] - 2.0), rng.uniform(2.0, size[1] - 2.0), tall / 2]
        parts.append(_box(center, dims, yaw=rng.uniform(-0.2, 0.2)))
    for _ in range(5):
        radius = float(rng.uniform(0.12, 0.28))
        height = float(rng.uniform(0.8, 2.0))
        xy = [rng.uniform(1.5, size[0] - 1.5), rng.uniform(1.5, size[1] - 1.5)]
        parts.append(_cylinder(xy, radius, 0.0, height))
    return _as_mesh(parts)


def rubble(rng: np.random.Generator, size=TILE_SIZE) -> trimesh.Trimesh:
    parts = [_ground(size)]
    for _ in range(40):
        dims = rng.uniform(0.08, 0.35, size=3)
        center = [
            rng.uniform(1.0, size[0] - 1.0),
            rng.uniform(1.0, size[1] - 1.0),
            dims[2] / 2,
        ]
        parts.append(_box(center, dims, yaw=rng.uniform(-np.pi, np.pi), tilt=rng.uniform(-0.4, 0.4)))
    return _as_mesh(parts)


_PROCEDURAL = (
    ("stacked_boxes", "train", stacked_boxes),
    ("heightfield", "train", multiscale_heightfield),
    ("overhang_poles", "train", overhangs_and_poles),
    ("ladder", "train", leaning_ladder),
    ("walls_pillars", "train", flat_walls_pillars),
)


def _procedural_tiles(seed: int, per_class: int = 4) -> list[Tile]:
    tiles = []
    for i, (name, split, fn) in enumerate(_PROCEDURAL):
        for k in range(per_class):
            rng = np.random.default_rng(seed + 10_000 + i * 100 + k)
            tiles.append(Tile(name, split, "procedural", None, np.zeros(2), TILE_SIZE, fn(rng)))
    # Independent seeds, not the training ladder or the locomotion stones.
    hold_base = seed + 1_000_003
    tiles.append(Tile("ladder_holdout", "holdout", "procedural", None, np.zeros(2), TILE_SIZE,
                      leaning_ladder(np.random.default_rng(hold_base))))
    tiles.append(Tile("rubble_holdout", "holdout", "procedural", None, np.zeros(2), TILE_SIZE,
                      rubble(np.random.default_rng(hold_base + 17))))
    return tiles


def build_mesh_library(
    seed: int = 0,
    difficulties: tuple[float, ...] = (0.1, 0.4, 0.7, 1.0),
    locomotion_names: tuple[str, ...] | None = None,
    include_procedural: bool = True,
    include_holdout: bool = True,
    procedural_per_class: int = 4,
    holdout_only: bool = False,
) -> MeshLibrary:
    """Build the training mesh and, separately, the held-out mesh.

    ``holdout_only`` skips the training tiles. The holdout seeds match a full
    library built with the same ``seed``.
    """
    if holdout_only:
        train = []
        hold = _holdout_locomotion_tiles(seed) if include_holdout else []
        if include_procedural and include_holdout:
            hold_base = seed + 1_000_003
            hold.append(Tile("ladder_holdout", "holdout", "procedural", None, np.zeros(2), TILE_SIZE,
                             leaning_ladder(np.random.default_rng(hold_base))))
            hold.append(Tile("rubble_holdout", "holdout", "procedural", None, np.zeros(2), TILE_SIZE,
                             rubble(np.random.default_rng(hold_base + 17))))
        _place(train)
        _place(hold)
        if hold:
            shift = np.array([0.0, 400.0])
            for tile in hold:
                tile.origin_xy = tile.origin_xy + shift
        library = MeshLibrary(tiles=train + hold)
        library.train_vertices, library.train_faces = _pack(train)
        library.holdout_vertices, library.holdout_faces = _pack(hold)
        return library
    train = _locomotion_tiles(difficulties, seed)
    if locomotion_names is not None:
        allowed = set(locomotion_names)
        train = [t for t in train if t.name in allowed]
    if include_procedural:
        procedural = _procedural_tiles(seed, per_class=procedural_per_class)
        train.extend(t for t in procedural if t.split == "train")
        hold_extra = [t for t in procedural if t.split == "holdout"]
    else:
        hold_extra = []
    hold = _holdout_locomotion_tiles(seed) if include_holdout else []
    hold.extend(hold_extra if include_holdout else [])
    _place(train)
    _place(hold)
    # Park the holdout grid far from the training grid.
    if hold:
        shift = np.array([0.0, 400.0])
        for tile in hold:
            tile.origin_xy = tile.origin_xy + shift
    library = MeshLibrary(tiles=train + hold)
    library.train_vertices, library.train_faces = _pack(train)
    library.holdout_vertices, library.holdout_faces = _pack(hold)
    return library
