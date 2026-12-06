"""Record env 0's raw single-frame Mid-360 lidar scans and robot poses into a ROS 1 .bag file.

Used by ``play.py --record_bag OUT.bag``; replay offline into a neural map with
``scripts/neural_mapping/map_from_bag.py``.

Topics written (standard ROS 1 Noetic message types):
- ``/livox/lidar`` (``sensor_msgs/PointCloud2``, frame ``mid360_link``, 10 Hz):
  every fresh lidar scan's valid finite returns in the lidar sensor frame.
- ``/odom`` (``nav_msgs/Odometry``, frame ``world`` -> ``base``, 50 Hz):
  robot base pose and body-frame twist at every policy step.
- ``/tf`` (``tf2_msgs/TFMessage``, 50 Hz):
  ``world -> base`` and ``base -> mid360_link`` so standard ROS tools and offline
  mapping recover the exact world-frame scan and base yaw.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_types_from_msg, get_typestore


def _build_typestore():
    ts = get_typestore(Stores.ROS1_NOETIC)
    ts.register(get_types_from_msg("geometry_msgs/TransformStamped[] transforms", "tf2_msgs/msg/TFMessage"))
    return ts


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    w2, x2, y2, z2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


class LidarBagRecorder:
    def __init__(self, env, path: str, env_idx: int = 0):
        self.env = env.unwrapped
        self.path = Path(path)
        self.env_idx = int(env_idx)
        self.sensor = self.env.scene.sensors["neural_map"]
        self.lidar = self.env.scene.sensors[self.sensor.cfg.lidar_sensor_name]
        self.robot = self.env.scene["robot"]

        os.makedirs(self.path.parent, exist_ok=True)
        if self.path.exists():
            self.path.unlink()

        self.ts = _build_typestore()
        self.writer = Writer(self.path)
        self.writer.open()
        self._conn_lidar = self.writer.add_connection(
            "/livox/lidar", "sensor_msgs/msg/PointCloud2", typestore=self.ts
        )
        self._conn_odom = self.writer.add_connection(
            "/odom", "nav_msgs/msg/Odometry", typestore=self.ts
        )
        self._conn_tf = self.writer.add_connection(
            "/tf", "tf2_msgs/msg/TFMessage", typestore=self.ts
        )

        self._Header = self.ts.types["std_msgs/msg/Header"]
        self._Time = self.ts.types["builtin_interfaces/msg/Time"]
        self._PointField = self.ts.types["sensor_msgs/msg/PointField"]
        self._PointCloud2 = self.ts.types["sensor_msgs/msg/PointCloud2"]
        self._Vector3 = self.ts.types["geometry_msgs/msg/Vector3"]
        self._Point = self.ts.types["geometry_msgs/msg/Point"]
        self._Quaternion = self.ts.types["geometry_msgs/msg/Quaternion"]
        self._Pose = self.ts.types["geometry_msgs/msg/Pose"]
        self._PoseWithCovariance = self.ts.types["geometry_msgs/msg/PoseWithCovariance"]
        self._Twist = self.ts.types["geometry_msgs/msg/Twist"]
        self._TwistWithCovariance = self.ts.types["geometry_msgs/msg/TwistWithCovariance"]
        self._Odometry = self.ts.types["nav_msgs/msg/Odometry"]
        self._Transform = self.ts.types["geometry_msgs/msg/Transform"]
        self._TransformStamped = self.ts.types["geometry_msgs/msg/TransformStamped"]
        self._TFMessage = self.ts.types["tf2_msgs/msg/TFMessage"]

        self._fields = [
            self._PointField(name="x", offset=0, datatype=7, count=1),
            self._PointField(name="y", offset=4, datatype=7, count=1),
            self._PointField(name="z", offset=8, datatype=7, count=1),
        ]
        self._cov36 = np.zeros(36, dtype=np.float64)

        self._step = 0
        self._seq_odom = 0
        self._seq_lidar = 0
        self._last_lidar_ts: float | None = None
        self._scan_count = 0
        self._total_points = 0
        self._base_positions: list[np.ndarray] = []
        self._resets = 0
        self._closed = False

    def _stamp(self, t_sec: float):
        ns = int(round(t_sec * 1e9))
        sec = ns // 1_000_000_000
        nsec = ns % 1_000_000_000
        return ns, self._Time(sec=sec, nanosec=nsec)

    @torch.inference_mode()
    def step(self, dones: torch.Tensor):
        if self._closed:
            return
        self._step += 1
        i = self.env_idx
        t_sec = self._step * float(self.env.step_dt)
        stamp_ns, ros_time = self._stamp(t_sec)

        if bool(dones.reshape(-1)[i].item()):
            self._resets += 1

        _ = self.lidar.data
        base_pos = self.robot.data.body_pos_w[i, self.sensor._body_idx].detach().cpu().numpy().astype(np.float64)
        base_quat = self.robot.data.body_quat_w[i, self.sensor._body_idx].detach().cpu().numpy().astype(np.float64)
        lin_vel = self.robot.data.root_lin_vel_b[i].detach().cpu().numpy().astype(np.float64)
        ang_vel = self.robot.data.root_ang_vel_b[i].detach().cpu().numpy().astype(np.float64)

        lidar_pos = self.lidar.data.pos_w[i].detach().cpu().numpy().astype(np.float64)
        lidar_quat = self.lidar.data.quat_w[i].detach().cpu().numpy().astype(np.float64)

        self._base_positions.append(base_pos.copy())

        # /odom (world -> base)
        self._seq_odom += 1
        odom_msg = self._Odometry(
            header=self._Header(seq=self._seq_odom, stamp=ros_time, frame_id="world"),
            child_frame_id="base",
            pose=self._PoseWithCovariance(
                pose=self._Pose(
                    position=self._Point(x=base_pos[0], y=base_pos[1], z=base_pos[2]),
                    orientation=self._Quaternion(x=base_quat[1], y=base_quat[2], z=base_quat[3], w=base_quat[0]),
                ),
                covariance=self._cov36,
            ),
            twist=self._TwistWithCovariance(
                twist=self._Twist(
                    linear=self._Vector3(x=lin_vel[0], y=lin_vel[1], z=lin_vel[2]),
                    angular=self._Vector3(x=ang_vel[0], y=ang_vel[1], z=ang_vel[2]),
                ),
                covariance=self._cov36,
            ),
        )
        self.writer.write(
            self._conn_odom,
            stamp_ns,
            self.ts.serialize_ros1(odom_msg, "nav_msgs/msg/Odometry"),
        )

        # /tf (world -> base, base -> mid360_link)
        R_base = _quat_wxyz_to_rotmat(base_quat)
        t_rel = R_base.T @ (lidar_pos - base_pos)
        q_rel = _quat_mul_wxyz(_quat_conj_wxyz(base_quat), lidar_quat)
        tf_world_base = self._TransformStamped(
            header=self._Header(seq=self._seq_odom, stamp=ros_time, frame_id="world"),
            child_frame_id="base",
            transform=self._Transform(
                translation=self._Vector3(x=base_pos[0], y=base_pos[1], z=base_pos[2]),
                rotation=self._Quaternion(x=base_quat[1], y=base_quat[2], z=base_quat[3], w=base_quat[0]),
            ),
        )
        tf_base_lidar = self._TransformStamped(
            header=self._Header(seq=self._seq_odom, stamp=ros_time, frame_id="base"),
            child_frame_id="mid360_link",
            transform=self._Transform(
                translation=self._Vector3(x=t_rel[0], y=t_rel[1], z=t_rel[2]),
                rotation=self._Quaternion(x=q_rel[1], y=q_rel[2], z=q_rel[3], w=q_rel[0]),
            ),
        )
        tf_msg = self._TFMessage(transforms=[tf_world_base, tf_base_lidar])
        self.writer.write(
            self._conn_tf,
            stamp_ns,
            self.ts.serialize_ros1(tf_msg, "tf2_msgs/msg/TFMessage"),
        )

        # /livox/lidar: write only on fresh lidar scans (10 Hz)
        lidar_ts = float(self.lidar._timestamp_last_update[i].item())
        if self._last_lidar_ts is None or lidar_ts > self._last_lidar_ts + 1e-6:
            self._last_lidar_ts = lidar_ts
            hits_w = self.lidar.data.ray_hits_w[i].detach().cpu().numpy()
            valid = np.isfinite(hits_w).all(axis=-1)
            hits_w = hits_w[valid].astype(np.float64)
            R_lidar = _quat_wxyz_to_rotmat(lidar_quat)
            pts_local = ((hits_w - lidar_pos[None, :]) @ R_lidar).astype(np.float32)
            pts_local = np.ascontiguousarray(pts_local)
            n_pts = int(pts_local.shape[0])

            self._seq_lidar += 1
            pc_msg = self._PointCloud2(
                header=self._Header(seq=self._seq_lidar, stamp=ros_time, frame_id="mid360_link"),
                height=1,
                width=n_pts,
                fields=self._fields,
                is_bigendian=False,
                point_step=12,
                row_step=12 * n_pts,
                data=np.frombuffer(pts_local.tobytes(), dtype=np.uint8),
                is_dense=True,
            )
            self.writer.write(
                self._conn_lidar,
                stamp_ns,
                self.ts.serialize_ros1(pc_msg, "sensor_msgs/msg/PointCloud2"),
            )
            self._scan_count += 1
            self._total_points += n_pts

    def save(self):
        if self._closed:
            return
        self.writer.close()
        self._closed = True
        pos = np.stack(self._base_positions) if self._base_positions else np.zeros((1, 3))
        xy_path = float(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1).sum()) if len(pos) > 1 else 0.0
        dz_net = float(pos[-1, 2] - pos[0, 2])
        dz_span = float(pos[:, 2].max() - pos[:, 2].min())
        dur = self._step * float(self.env.step_dt)
        print(
            f"[BAG] saved {self.path} ({dur:.2f} s, {self._step} odom/tf msgs, "
            f"{self._scan_count} lidar scans, {self._total_points} pts, "
            f"xy_path={xy_path:.2f} m, dz_net={dz_net:+.2f} m, dz_span={dz_span:.2f} m, resets={self._resets})",
            flush=True,
        )
