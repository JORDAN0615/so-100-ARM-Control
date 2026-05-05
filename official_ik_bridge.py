"""
Official LeRobot IK bridge for SO-100.

This module keeps the IK path isolated from the visual-servo demo code:
- SO100Controller owns the robot connection and motion execution.
- RobotKinematics owns FK / IK.
- The bridge keeps joint naming, URDF selection, and action stabilization
  in one place.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Iterable

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - import-time fallback for help/inspection
    np = None

from so100_control import (
    DEFAULT_EASING,
    DEFAULT_MOVE_RATE_HZ,
    DEFAULT_PORT,
    DEFAULT_ROBOT_ID,
    SO100Controller,
    clamp_joint,
)


DEFAULT_TARGET_FRAME_NAME = "gripper_frame_link"
DEFAULT_JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]


def _candidate_urdf_paths() -> list[str]:
    env_path = os.environ.get("SO100_URDF_PATH")
    candidates = []
    if env_path:
        candidates.append(env_path)
    candidates.extend(
        [
            "/Users/jordan/Desktop/hand_eye_calibration/so-100/urdf_test/so101.urdf",
            "/Users/jordan/Desktop/hand_eye_calibration/so-100/urdf_test/so100.urdf",
            "/Users/jordan/Desktop/hand_eye_calibration/so-100/Simulation/SO100/so100.urdf",
        ]
    )
    return candidates


def find_default_urdf_path() -> str:
    for path in _candidate_urdf_paths():
        if path and os.path.exists(path):
            return path
    raise FileNotFoundError(
        "SO-100 URDF not found. Set SO100_URDF_PATH or pass --urdf-path explicitly."
    )


@dataclass
class OfficialIKConfig:
    urdf_path: str | None = None
    target_frame_name: str = DEFAULT_TARGET_FRAME_NAME
    joint_names: list[str] = field(default_factory=lambda: list(DEFAULT_JOINT_NAMES))
    port: str = DEFAULT_PORT
    robot_id: str = DEFAULT_ROBOT_ID
    move_duration: float = 3.0
    move_rate_hz: float = DEFAULT_MOVE_RATE_HZ
    easing: str = DEFAULT_EASING
    max_wrist_flex_delta_deg: float = 45.0
    orientation_weight: float = 0.2


class OfficialIKBridge:
    """
    Thin bridge around official LeRobot RobotKinematics.

    The bridge works in degrees for joint targets, matching the existing SO-100
    controller interface in this repository.
    """

    def __init__(self, config: OfficialIKConfig | None = None):
        self.config = config or OfficialIKConfig()
        self.config.joint_names = list(self.config.joint_names)
        self.robot = SO100Controller(port=self.config.port, robot_id=self.config.robot_id)
        self._kin = None
        self._lock = threading.Lock()

    @property
    def urdf_path(self) -> str:
        if self.config.urdf_path:
            return self.config.urdf_path
        return find_default_urdf_path()

    def connect(self) -> None:
        self.get_kinematics()
        self.robot.connect()

    def disconnect(self) -> None:
        self.robot.disconnect()

    def get_kinematics(self):
        with self._lock:
            if self._kin is None:
                try:
                    from lerobot.model.kinematics import RobotKinematics
                except Exception as exc:  # pragma: no cover - runtime dependency
                    raise RuntimeError(
                        "lerobot is not available in this environment. "
                        "Run inside the lerobot conda env."
                    ) from exc

                self._kin = RobotKinematics(
                    urdf_path=self.urdf_path,
                    target_frame_name=self.config.target_frame_name,
                    joint_names=self.config.joint_names,
                )
                print(
                    f"[ik] loaded RobotKinematics "
                    f"urdf={self.urdf_path} target_frame={self.config.target_frame_name}"
                )
            return self._kin

    def get_observation(self) -> dict:
        return self.robot.get_observation()

    def _current_joint_array(self, obs: dict) -> np.ndarray:
        keys = [f"{name}.pos" for name in self.config.joint_names]
        missing = [key for key in keys if key not in obs]
        if missing:
            raise RuntimeError(f"missing joints in observation: {missing}")
        return np.array([float(obs[key]) for key in keys], dtype=float)

    def _joint_array_from_action(self, action: dict, fallback_obs: dict | None = None) -> np.ndarray:
        values = []
        missing = []
        for name in self.config.joint_names:
            key = f"{name}.pos"
            if key in action:
                values.append(float(action[key]))
            elif fallback_obs is not None and key in fallback_obs:
                values.append(float(fallback_obs[key]))
            else:
                missing.append(key)
        if missing:
            raise RuntimeError(f"missing joints for FK prediction: {missing}")
        return np.array(values, dtype=float)

    def _stabilize_action(
        self,
        action: dict,
        current_obs: dict,
        roll: float | None = None,
        pitch: float | None = None,
        yaw: float | None = None,
    ) -> dict:
        """
        Keep the solver from wandering when only a position target is provided.
        """
        stabilized = dict(action)

        if "gripper.pos" in current_obs:
            stabilized["gripper.pos"] = float(current_obs["gripper.pos"])

        if yaw in (None, 0.0) and roll in (None, 0.0) and "wrist_roll.pos" in current_obs:
            stabilized["wrist_roll.pos"] = float(current_obs["wrist_roll.pos"])

        if pitch in (None, 0.0) and "wrist_flex.pos" in stabilized and "wrist_flex.pos" in current_obs:
            current = float(current_obs["wrist_flex.pos"])
            delta = float(stabilized["wrist_flex.pos"]) - current
            max_delta = float(self.config.max_wrist_flex_delta_deg)
            if abs(delta) > max_delta:
                stabilized["wrist_flex.pos"] = current + np.sign(delta) * max_delta

        for joint, value in list(stabilized.items()):
            stabilized[joint] = clamp_joint(joint, value)
        return stabilized

    def solve_xyz(
        self,
        x: float,
        y: float,
        z: float,
        *,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
        orientation_weight: float | None = None,
        keep_current_orientation: bool = True,
        current_obs: dict | None = None,
    ) -> dict:
        kin = self.get_kinematics()
        obs = current_obs or self.get_observation()
        current_joint_pos = self._current_joint_array(obs)

        target_pose = np.eye(4, dtype=float)
        target_pose[:3, 3] = [float(x), float(y), float(z)]
        if keep_current_orientation:
            current_pose = kin.forward_kinematics(current_joint_pos)
            target_pose[:3, :3] = current_pose[:3, :3]

        joints = kin.inverse_kinematics(
            current_joint_pos=current_joint_pos,
            desired_ee_pose=target_pose,
            orientation_weight=(
                self.config.orientation_weight
                if orientation_weight is None
                else float(orientation_weight)
            ),
        )

        action = {
            f"{joint}.pos": round(float(joints[idx]), 2)
            for idx, joint in enumerate(self.config.joint_names)
        }
        action = self._stabilize_action(action, obs, roll=roll, pitch=pitch, yaw=yaw)
        return action

    def move_xyz(
        self,
        x: float,
        y: float,
        z: float,
        *,
        duration: float | None = None,
        gripper: float | None = None,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
        orientation_weight: float | None = None,
        keep_current_orientation: bool = True,
        current_obs: dict | None = None,
    ) -> dict:
        action = self.solve_xyz(
            x,
            y,
            z,
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            orientation_weight=orientation_weight,
            keep_current_orientation=keep_current_orientation,
            current_obs=current_obs,
        )
        if gripper is not None:
            action["gripper.pos"] = clamp_joint("gripper.pos", gripper)

        move_duration = self.config.move_duration if duration is None else float(duration)
        return self.robot.move_to_action(
            action,
            duration=move_duration,
            hz=self.config.move_rate_hz,
            easing=self.config.easing,
        )

    def fk(self, current_obs: dict | None = None) -> np.ndarray:
        kin = self.get_kinematics()
        obs = current_obs or self.get_observation()
        current_joint_pos = self._current_joint_array(obs)
        return kin.forward_kinematics(current_joint_pos)

    def fk_xyz(self, current_obs: dict | None = None) -> np.ndarray:
        pose = self.fk(current_obs=current_obs)
        return np.asarray(pose[:3, 3], dtype=float)

    def fk_for_action(self, action: dict, fallback_obs: dict | None = None) -> np.ndarray:
        kin = self.get_kinematics()
        joint_pos = self._joint_array_from_action(action, fallback_obs=fallback_obs)
        return kin.forward_kinematics(joint_pos)

    def fk_xyz_for_action(self, action: dict, fallback_obs: dict | None = None) -> np.ndarray:
        pose = self.fk_for_action(action, fallback_obs=fallback_obs)
        return np.asarray(pose[:3, 3], dtype=float)
