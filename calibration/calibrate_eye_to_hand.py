#!/usr/bin/env python3
"""
Manual eye-to-hand point calibration.

Collect paired points:
- p_cam: AprilTag center in camera frame from pose_t
- p_base: the same tag center measured in robot base frame

Then solve:
    p_base = R @ p_cam + t
and save the homogeneous transform as calibration.npy.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

from camera import RealSenseCamera
from detector import AprilTagDetector
from config import (
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CAMERA_FPS,
    TAG_FAMILY,
    TAG_SIZE,
    TAG_SIZE_BY_KEY,
    ARM_TAG_ID,
    CALIBRATION_FILE,
    TAG_DETECTION_TIMEOUT,
)
from official_ik_bridge import OfficialIKBridge, OfficialIKConfig
from so100_control import DEFAULT_PORT, DEFAULT_ROBOT_ID


CALIBRATION_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CALIBRATION_DIR)
SAMPLES_FILE = os.path.join(CALIBRATION_DIR, "calibration_samples.jsonl")
CALIBRATION_PATH = os.path.join(ROOT_DIR, CALIBRATION_FILE)


def vec3_dict(v):
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def read_samples(path=SAMPLES_FILE):
    if not os.path.exists(path):
        return []
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def append_sample(sample, path=SAMPLES_FILE):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")


def start_detector():
    camera = RealSenseCamera(width=CAMERA_WIDTH, height=CAMERA_HEIGHT, fps=CAMERA_FPS)
    camera.start()
    intr = camera.get_intrinsics()
    camera_params = [intr["fx"], intr["fy"], intr["cx"], intr["cy"]]
    detector = AprilTagDetector(TAG_FAMILY, TAG_SIZE, camera_params, tag_size_by_id=TAG_SIZE_BY_KEY)
    return camera, detector


def detect_tag_pose(camera, detector, tag_id, timeout=TAG_DETECTION_TIMEOUT):
    deadline = time.monotonic() + max(float(timeout), 0.0)
    last_seen = set()
    while True:
        color_image, _, _ = camera.get_frames()
        if color_image is not None:
            detections = detector.detect(color_image)
            det_map = {det["id"]: det for det in detections}
            last_seen = set(det_map.keys())
            det = det_map.get(tag_id)
            if det is not None:
                if "pose_t" not in det:
                    raise RuntimeError("tag pose unavailable; check camera params and TAG_SIZE")
                return np.array(det["pose_t"], dtype=float)
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Tag ID={tag_id} not detected, last_seen={sorted(last_seen)}")


def estimate_rigid_transform(cam_points, base_points):
    if cam_points.shape != base_points.shape:
        raise ValueError("cam_points and base_points shape mismatch")
    if cam_points.shape[0] < 3:
        raise ValueError("need at least 3 samples")

    cam_centroid = cam_points.mean(axis=0)
    base_centroid = base_points.mean(axis=0)

    x = cam_points - cam_centroid
    y = base_points - base_centroid
    h = x.T @ y
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T

    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T

    t = base_centroid - r @ cam_centroid
    transform = np.eye(4)
    transform[:3, :3] = r
    transform[:3, 3] = t
    return transform


def apply_transform(transform, p_cam):
    p = np.append(np.asarray(p_cam, dtype=float), 1.0)
    return (transform @ p)[:3]


def cmd_collect(args):
    base_point = np.array([args.base_x, args.base_y, args.base_z], dtype=float)
    camera, detector = start_detector()
    try:
        p_cam = detect_tag_pose(camera, detector, args.tag_id, args.timeout)
    finally:
        camera.stop()

    sample = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tag_id": int(args.tag_id),
        "tag_size": float(TAG_SIZE),
        "camera_point": vec3_dict(p_cam),
        "base_point": vec3_dict(base_point),
        "note": args.note or "",
    }
    append_sample(sample, args.samples)
    print(json.dumps({"success": True, "sample": sample, "samples_file": args.samples}, indent=2))


def cmd_collect_fk(args):
    bridge = OfficialIKBridge(
        OfficialIKConfig(
            urdf_path=args.urdf_path or None,
            target_frame_name=args.target_frame,
            port=args.port,
            robot_id=args.robot_id,
        )
    )
    camera = None
    try:
        bridge.connect()
        fk_xyz = bridge.fk_xyz()
        base_point = np.array(fk_xyz, dtype=float)
        print(
            "[collect-fk] fk_xyz="
            f"({base_point[0]:+.4f}, {base_point[1]:+.4f}, {base_point[2]:+.4f})"
        )

        camera, detector = start_detector()
        p_cam = detect_tag_pose(camera, detector, args.tag_id, args.timeout)

        sample = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "tag_id": int(args.tag_id),
            "tag_size": float(TAG_SIZE),
            "camera_point": vec3_dict(p_cam),
            "base_point": vec3_dict(base_point),
            "note": args.note or "",
            "source": "fk",
            "target_frame": args.target_frame,
            "urdf_path": bridge.urdf_path,
        }
        append_sample(sample, args.samples)
        print(json.dumps({"success": True, "sample": sample, "samples_file": args.samples}, indent=2))
    finally:
        if camera is not None:
            camera.stop()
        bridge.disconnect()


def cmd_list(args):
    samples = read_samples(args.samples)
    print(f"samples: {len(samples)}")
    for idx, sample in enumerate(samples, start=1):
        print(f"{idx:02d} cam={sample['camera_point']} base={sample['base_point']} note={sample.get('note', '')}")


def cmd_clear(args):
    if os.path.exists(args.samples):
        os.remove(args.samples)
    print(json.dumps({"success": True, "cleared": args.samples}, indent=2))


def cmd_solve(args):
    samples = read_samples(args.samples)
    if len(samples) < 3:
        raise RuntimeError(f"need at least 3 samples, got {len(samples)}")

    cam_points = np.array([[s["camera_point"][k] for k in ("x", "y", "z")] for s in samples], dtype=float)
    base_points = np.array([[s["base_point"][k] for k in ("x", "y", "z")] for s in samples], dtype=float)

    transform = estimate_rigid_transform(cam_points, base_points)
    predicted = np.array([apply_transform(transform, p) for p in cam_points])
    errors = predicted - base_points
    norms = np.linalg.norm(errors, axis=1)

    np.save(args.output, transform)

    report = {
        "success": True,
        "samples": len(samples),
        "output": args.output,
        "mean_error_m": float(norms.mean()),
        "max_error_m": float(norms.max()),
        "rmse_m": float(np.sqrt(np.mean(norms ** 2))),
        "transform": transform.tolist(),
        "per_sample": [
            {
                "index": idx + 1,
                "predicted_base": vec3_dict(predicted[idx]),
                "measured_base": vec3_dict(base_points[idx]),
                "error": vec3_dict(errors[idx]),
                "error_norm_m": float(norms[idx]),
                "note": samples[idx].get("note", ""),
            }
            for idx in range(len(samples))
        ],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_test(args):
    if not os.path.exists(args.calibration):
        raise RuntimeError(f"calibration file not found: {args.calibration}")
    transform = np.load(args.calibration)
    camera, detector = start_detector()
    try:
        p_cam = detect_tag_pose(camera, detector, args.tag_id, args.timeout)
    finally:
        camera.stop()
    p_base = apply_transform(transform, p_cam)
    print(json.dumps({
        "success": True,
        "tag_id": args.tag_id,
        "camera_point": vec3_dict(p_cam),
        "base_point_estimated": vec3_dict(p_base),
        "calibration": args.calibration,
    }, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description="Manual eye-to-hand point calibration")
    parser.add_argument("--samples", default=SAMPLES_FILE)

    sub = parser.add_subparsers(dest="cmd", required=True)

    collect = sub.add_parser("collect")
    collect.add_argument("--base-x", required=True, type=float)
    collect.add_argument("--base-y", required=True, type=float)
    collect.add_argument("--base-z", required=True, type=float)
    collect.add_argument("--tag-id", default=ARM_TAG_ID, type=int)
    collect.add_argument("--timeout", default=TAG_DETECTION_TIMEOUT, type=float)
    collect.add_argument("--note", default="")
    collect.set_defaults(func=cmd_collect)

    collect_fk = sub.add_parser("collect-fk")
    collect_fk.add_argument("--tag-id", default=ARM_TAG_ID, type=int)
    collect_fk.add_argument("--timeout", default=TAG_DETECTION_TIMEOUT, type=float)
    collect_fk.add_argument("--note", default="")
    collect_fk.add_argument("--port", default=DEFAULT_PORT)
    collect_fk.add_argument("--robot-id", default=DEFAULT_ROBOT_ID)
    collect_fk.add_argument("--urdf-path", default=None)
    collect_fk.add_argument("--target-frame", default="gripper_frame_link")
    collect_fk.set_defaults(func=cmd_collect_fk)

    list_cmd = sub.add_parser("list")
    list_cmd.set_defaults(func=cmd_list)

    clear = sub.add_parser("clear")
    clear.set_defaults(func=cmd_clear)

    solve = sub.add_parser("solve")
    solve.add_argument("--output", default=CALIBRATION_PATH)
    solve.set_defaults(func=cmd_solve)

    test = sub.add_parser("test")
    test.add_argument("--calibration", default=CALIBRATION_PATH)
    test.add_argument("--tag-id", default=ARM_TAG_ID, type=int)
    test.add_argument("--timeout", default=TAG_DETECTION_TIMEOUT, type=float)
    test.set_defaults(func=cmd_test)

    return parser


if __name__ == "__main__":
    try:
        args = build_parser().parse_args()
        args.func(args)
    except KeyboardInterrupt:
        print("\n取消")
        sys.exit(130)
    except Exception as e:
        print(json.dumps({"success": False, "error": str(e)}, ensure_ascii=False, indent=2))
        sys.exit(1)
