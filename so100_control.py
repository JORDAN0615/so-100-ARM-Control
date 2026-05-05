"""
SO-100 direct control helpers for integrated visual servoing.

This module does not start any HTTP server and does not connect on import.
"""

import threading
import time


DEFAULT_PORT = "/dev/cu.usbmodem5AE70453851"
DEFAULT_ROBOT_ID = "my_follower_arm"
DEFAULT_MOVE_RATE_HZ = 70.0
DEFAULT_EASING = "smoothstep"

ARM_JOINTS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]

SERVO_JOINTS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
]

HOME_ACTION = {
    "shoulder_pan.pos": 0.0,
    "shoulder_lift.pos": 0.0,
    "elbow_flex.pos": 0.0,
    "wrist_flex.pos": 0.0,
    "wrist_roll.pos": 0.0,
    "gripper.pos": 0.0,
}

JOINT_LIMITS_DEG = {
    "shoulder_pan.pos": (-110.0, 110.0),
    "shoulder_lift.pos": (-100.0, 100.0),
    "elbow_flex.pos": (-96.83, 96.83),
    "wrist_flex.pos": (-95.0, 95.0),
    "wrist_roll.pos": (-157.21, 162.79),
    "gripper.pos": (-10.0, 100.0),
}


def clamp_joint(joint, value):
    lower, upper = JOINT_LIMITS_DEG.get(joint, (-180.0, 180.0))
    return round(max(lower, min(upper, float(value))), 2)


def easing_value(t, mode=DEFAULT_EASING):
    t = max(0.0, min(1.0, float(t)))
    if mode == "linear":
        return t
    if mode == "smoothstep":
        return t * t * (3.0 - 2.0 * t)
    raise ValueError(f"unknown easing: {mode}")


class SO100Controller:
    def __init__(self, port=DEFAULT_PORT, robot_id=DEFAULT_ROBOT_ID):
        self.port = port
        self.robot_id = robot_id
        self.robot = None
        self.lock = threading.Lock()

    def connect(self):
        if self.robot is not None:
            return
        from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

        config = SO100FollowerConfig(port=self.port, id=self.robot_id)
        robot = SO100Follower(config)
        robot.connect()
        self.robot = robot
        print(f"[so100] connected: {self.port}")

    def disconnect(self):
        if self.robot is None:
            return
        with self.lock:
            self.robot.disconnect()
            self.robot = None
        print("[so100] disconnected")

    def get_observation(self):
        with self.lock:
            obs = self.robot.get_observation()
        return {k: round(float(v), 2) for k, v in obs.items()}

    def send_action(self, action):
        with self.lock:
            self.robot.send_action(action)

    def build_action(self, obs, updates=None):
        action = {joint: float(obs[joint]) for joint in ARM_JOINTS if joint in obs}
        if updates:
            for joint, value in updates.items():
                action[joint] = clamp_joint(joint, value)
        return action

    def move_to_action(self, target_updates, duration=0.5, hz=DEFAULT_MOVE_RATE_HZ, easing=DEFAULT_EASING):
        duration = max(float(duration), 0.0)
        hz = max(1.0, min(float(hz), 100.0))

        obs = self.get_observation()
        start = self.build_action(obs)
        target = self.build_action(obs, target_updates)

        if duration == 0.0:
            self.send_action(target)
            return self.get_observation()

        steps = max(1, int(duration * hz))
        step_duration = duration / steps
        start_time = time.monotonic()

        for step in range(1, steps + 1):
            t = step / steps
            eased_t = easing_value(t, easing)
            interp = {}
            for joint in target:
                interp[joint] = round(start[joint] + (target[joint] - start[joint]) * eased_t, 2)
            self.send_action(interp)

            sleep_time = start_time + step * step_duration - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)

        self.send_action(target)
        return self.get_observation()

    def move_delta(self, deltas, duration=0.5, hz=DEFAULT_MOVE_RATE_HZ, easing=DEFAULT_EASING):
        obs = self.get_observation()
        updates = {}
        for joint, delta in deltas.items():
            if joint in obs:
                updates[joint] = float(obs[joint]) + float(delta)
        return self.move_to_action(updates, duration=duration, hz=hz, easing=easing)

    def home(self, duration=3.0, hz=DEFAULT_MOVE_RATE_HZ, easing=DEFAULT_EASING):
        return self.move_to_action(HOME_ACTION, duration=duration, hz=hz, easing=easing)
