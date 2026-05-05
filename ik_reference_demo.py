#!/usr/bin/env python3
"""
Official IK reference bridge demo for SO-100.

This script keeps the plan minimal and explicit:
1. Load the camera->base calibration matrix from calibration.npy.
2. Detect AprilTags.
3. Convert the detected tag pose into a base-frame target.
4. Solve IK through the official LeRobot RobotKinematics bridge.
5. Send the joint command to SO-100.

Commands:
  python ik_reference_demo.py inspect
  python ik_reference_demo.py move-xyz --x 0.25 --y -0.10 --z 0.18
  python ik_reference_demo.py move-tag --object-id 2 --offset-z 0.08
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import os
import signal
import sys
import time

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - import-time fallback for help/inspection
    np = None

from config import (
    ARM_TAG_ID,
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    CALIBRATION_FILE,
    OBJECT_TAG_ID,
    REFERENCE_TAG_ID,
    TAG_DETECTION_TIMEOUT,
    TAG_FAMILY,
    TAG_SIZE,
    TAG_SIZE_BY_KEY,
)
from official_ik_bridge import (
    DEFAULT_TARGET_FRAME_NAME,
    OfficialIKBridge,
    OfficialIKConfig,
)
from so100_control import DEFAULT_PORT, DEFAULT_ROBOT_ID
from so100_control import DEFAULT_EASING, DEFAULT_MOVE_RATE_HZ


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CALIBRATION = os.path.join(ROOT_DIR, CALIBRATION_FILE)
DEFAULT_OBJECTS_FILE = os.path.join(ROOT_DIR, "objects.json")
_ACTIVE_CLEANUPS = []
READY_POSE = {
    "shoulder_pan.pos": -1.14,
    "shoulder_lift.pos": -68.92,
    "elbow_flex.pos": 51.43,
    "wrist_flex.pos": 88.22,
    "wrist_roll.pos": 81.19,
    "gripper.pos": 1.3,
}


def register_cleanup(callback):
    _ACTIVE_CLEANUPS.append(callback)


def unregister_cleanup(callback):
    try:
        _ACTIVE_CLEANUPS.remove(callback)
    except ValueError:
        pass


def run_active_cleanups():
    while _ACTIVE_CLEANUPS:
        callback = _ACTIVE_CLEANUPS.pop()
        try:
            callback()
        except Exception as exc:
            print(f"[cleanup] warning: {exc}")


def _handle_signal(signum, _frame):
    print(f"\n[cleanup] received signal {signum}; releasing hardware")
    run_active_cleanups()
    raise KeyboardInterrupt


def vec3_dict(v):
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def tag_key(family: str, tag_id: int) -> str:
    return f"{family}:{int(tag_id)}"


def default_offset_dict():
    return {"x": 0.0, "y": 0.0, "z": 0.08}


def default_tolerance_dict():
    return {"x": 0.03, "y": 0.03, "z": 0.03}


def load_objects(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"objects file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        objects = json.load(f)
    if not isinstance(objects, dict):
        raise RuntimeError("objects file must contain a JSON object")

    seen_tag_keys = {}
    for name, spec in objects.items():
        if not isinstance(spec, dict):
            raise RuntimeError(f"object '{name}' must be a JSON object")
        if "tag_id" not in spec:
            raise RuntimeError(f"object '{name}' missing tag_id")
        tag_id = int(spec["tag_id"])
        family = spec.get("tag_family", "tag36h11")
        key = tag_key(family, tag_id)
        if key in seen_tag_keys:
            raise RuntimeError(
                f"tag {key} is used by both '{seen_tag_keys[key]}' and '{name}'"
            )
        seen_tag_keys[key] = name
    return objects


def resolve_object(objects: dict, query: str) -> tuple[str, dict]:
    query_norm = str(query).strip().casefold()
    for name, spec in objects.items():
        if query_norm == str(name).casefold():
            return name, spec
        display_name = spec.get("display_name")
        if display_name is not None and query_norm == str(display_name).casefold():
            return name, spec
        for alias in spec.get("aliases", []):
            if query_norm == str(alias).casefold():
                return name, spec
    available = sorted(objects.keys())
    raise RuntimeError(f"unknown object '{query}'. available_objects={available}")


def object_by_tag_id(objects: dict) -> dict[int, tuple[str, dict]]:
    return {
        tag_key(spec.get("tag_family", "tag36h11"), int(spec["tag_id"])): (name, spec)
        for name, spec in objects.items()
    }


def spec_vec(spec: dict, key: str, fallback: dict) -> dict:
    value = spec.get(key, {})
    if not isinstance(value, dict):
        value = {}
    return {
        "x": float(value.get("x", fallback["x"])),
        "y": float(value.get("y", fallback["y"])),
        "z": float(value.get("z", fallback["z"])),
    }


def build_offset_from_args(args, spec: dict | None = None) -> np.ndarray:
    base = spec_vec(spec or {}, "offset", default_offset_dict())
    return np.array(
        [
            base["x"] if args.offset_x is None else args.offset_x,
            base["y"] if args.offset_y is None else args.offset_y,
            base["z"] if args.offset_z is None else args.offset_z,
        ],
        dtype=float,
    )


def build_tolerance_from_args(args, spec: dict | None = None) -> np.ndarray:
    base = spec_vec(spec or {}, "tolerance", default_tolerance_dict())
    return np.array(
        [
            base["x"] if args.tolerance_x is None else args.tolerance_x,
            base["y"] if args.tolerance_y is None else args.tolerance_y,
            base["z"] if args.tolerance_z is None else args.tolerance_z,
        ],
        dtype=float,
    )


def cam_to_base_point(T_cam2base: np.ndarray, p_cam) -> np.ndarray:
    if np is None:
        raise RuntimeError("numpy is required for IK reference bridge commands")
    p_cam_h = np.append(np.asarray(p_cam, dtype=float), 1.0)
    return (np.asarray(T_cam2base, dtype=float) @ p_cam_h)[:3]


def load_calibration(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"calibration file not found: {path}. "
            "Run calibrate_eye_to_hand.py solve first."
        )
    T = np.load(path)
    if T.shape != (4, 4):
        raise RuntimeError(f"invalid calibration shape: {T.shape}; expected (4, 4)")
    return np.asarray(T, dtype=float)


def start_camera():
    from camera import RealSenseCamera
    from detector import AprilTagDetector

    camera = RealSenseCamera(width=CAMERA_WIDTH, height=CAMERA_HEIGHT, fps=CAMERA_FPS)
    camera.start()
    intrinsics = camera.get_intrinsics()
    params = [intrinsics["fx"], intrinsics["fy"], intrinsics["cx"], intrinsics["cy"]]
    detector = AprilTagDetector(TAG_FAMILY, TAG_SIZE, params, tag_size_by_id=TAG_SIZE_BY_KEY)
    return camera, detector


def detect_tags(camera, detector, wanted_ids, timeout):
    deadline = time.monotonic() + max(float(timeout), 0.0)
    wanted_ids = list(wanted_ids)
    last_seen = set()
    saw_frame = False

    while time.monotonic() <= deadline:
        color_image, _, _ = camera.get_frames()
        if color_image is None:
            continue
        saw_frame = True
        detections = detector.detect(color_image)
        det_map = {det["id"]: det for det in detections}
        det_map.update({det["key"]: det for det in detections})
        last_seen = set(det_map.keys())
        if all(tag_id in det_map for tag_id in wanted_ids):
            return det_map, None

    if not saw_frame:
        return None, "no camera frame"
    missing = [tag_id for tag_id in wanted_ids if tag_id not in last_seen]
    return None, (
        "required tags not detected together; "
        f"missing={missing}, last_seen={sorted(last_seen, key=str)}"
    )


def detect_visible_tags(camera, detector, timeout):
    deadline = time.monotonic() + max(float(timeout), 0.0)
    saw_frame = False
    last_det_map = {}

    while time.monotonic() <= deadline:
        color_image, _, _ = camera.get_frames()
        if color_image is None:
            continue
        saw_frame = True
        detections = detector.detect(color_image)
        last_det_map = {det["key"]: det for det in detections}
        if last_det_map:
            return last_det_map, None

    if not saw_frame:
        return None, "no camera frame"
    return last_det_map, None


def print_detection_report(det_map, tag_specs, calibration=None):
    for tag_id, name in tag_specs:
        det = det_map.get(tag_id)
        if det is None:
            continue
        pose_t = np.asarray(det["pose_t"], dtype=float) if "pose_t" in det else None
        center = np.asarray(det["center"], dtype=float)
        print(
            f"[{name}] id={tag_id} center=({center[0]:.1f}, {center[1]:.1f}) "
            + (f"pose_t=({pose_t[0]:+.4f}, {pose_t[1]:+.4f}, {pose_t[2]:+.4f})" if pose_t is not None else "pose_t=unavailable")
        )
        if calibration is not None and pose_t is not None:
            p_base = cam_to_base_point(calibration, pose_t)
            print(
                f"        base=({p_base[0]:+.4f}, {p_base[1]:+.4f}, {p_base[2]:+.4f})"
            )


def build_bridge(args) -> OfficialIKBridge:
    config = OfficialIKConfig(
        urdf_path=args.urdf_path or None,
        target_frame_name=args.target_frame,
        port=args.port or DEFAULT_PORT,
        robot_id=args.robot_id or DEFAULT_ROBOT_ID,
        move_duration=getattr(args, "duration", 3.0),
        move_rate_hz=getattr(args, "move_rate_hz", DEFAULT_MOVE_RATE_HZ),
        easing=getattr(args, "easing", DEFAULT_EASING),
        orientation_weight=getattr(args, "orientation_weight", 0.2),
    )
    return OfficialIKBridge(config)


def cmd_inspect(args) -> int:
    calibration = load_calibration(args.calibration)
    camera, detector = start_camera()
    register_cleanup(camera.stop)
    try:
        wanted = [tag_id for tag_id in args.tag_ids if tag_id is not None]
        det_map, error = detect_tags(camera, detector, wanted, args.timeout)
        if error:
            raise RuntimeError(error)

        print(f"[inspect] calibration={args.calibration}")
        known_names = {
            args.reference_id: "reference",
            args.arm_id: "arm",
            args.object_id: "object",
        }
        print_detection_report(
            det_map,
            [
                (tag_id, known_names.get(tag_id, "tag"))
                for tag_id in args.tag_ids
            ],
            calibration=calibration,
        )

        ref = det_map.get(args.reference_id)
        arm = det_map.get(args.arm_id)
        obj = det_map.get(args.object_id)
        if ref is not None and arm is not None and obj is not None:
            t_ref = np.array(ref["pose_t"], dtype=float)
            t_arm = np.array(arm["pose_t"], dtype=float)
            t_obj = np.array(obj["pose_t"], dtype=float)
            t_cam_ref = cam_to_base_point(calibration, t_ref)
            t_cam_arm = cam_to_base_point(calibration, t_arm)
            t_cam_obj = cam_to_base_point(calibration, t_obj)
            print(
                "[inspect] delta_reference="
                f"({t_cam_arm[0]-t_cam_obj[0]:+.4f}, {t_cam_arm[1]-t_cam_obj[1]:+.4f}, {t_cam_arm[2]-t_cam_obj[2]:+.4f})"
            )
            print(
                "[inspect] delta_camera="
                f"({t_arm[0]-t_obj[0]:+.4f}, {t_arm[1]-t_obj[1]:+.4f}, {t_arm[2]-t_obj[2]:+.4f})"
            )
            print(
                "[inspect] reference_base="
                f"({t_cam_ref[0]:+.4f}, {t_cam_ref[1]:+.4f}, {t_cam_ref[2]:+.4f})"
            )
        return 0
    finally:
        unregister_cleanup(camera.stop)
        camera.stop()


def cmd_validate_calibration(args) -> int:
    calibration = load_calibration(args.calibration)
    known_base = np.array([args.known_x, args.known_y, args.known_z], dtype=float)
    camera, detector = start_camera()
    register_cleanup(camera.stop)
    try:
        det_map, error = detect_tags(camera, detector, [args.object_id], args.timeout)
        if error:
            raise RuntimeError(error)

        obj = det_map[args.object_id]
        if "pose_t" not in obj:
            raise RuntimeError("object tag pose unavailable; check camera params and TAG_SIZE")

        object_cam = np.array(obj["pose_t"], dtype=float)
        estimated_base = cam_to_base_point(calibration, object_cam)
        error_vec = estimated_base - known_base
        error_norm_m = float(np.linalg.norm(error_vec))

        print(json.dumps({
            "success": True,
            "object_id": int(args.object_id),
            "calibration": args.calibration,
            "camera_pose_t": vec3_dict(object_cam),
            "estimated_base": vec3_dict(estimated_base),
            "known_base": vec3_dict(known_base),
            "error": vec3_dict(error_vec),
            "error_norm_m": error_norm_m,
            "error_norm_mm": error_norm_m * 1000.0,
        }, ensure_ascii=False, indent=2))
        return 0
    finally:
        unregister_cleanup(camera.stop)
        camera.stop()


def cmd_move_xyz(args) -> int:
    bridge = build_bridge(args)
    bridge.connect()
    register_cleanup(bridge.disconnect)
    try:
        current_obs = bridge.get_observation()
        action = bridge.solve_xyz(
            args.x,
            args.y,
            args.z,
            roll=args.roll,
            pitch=args.pitch,
            yaw=args.yaw,
            orientation_weight=args.orientation_weight,
            keep_current_orientation=not args.free_orientation,
            current_obs=current_obs,
        )
        print(json.dumps({
            "target_xyz": {"x": args.x, "y": args.y, "z": args.z},
            "joints": action,
            "dry_run": bool(args.dry_run),
            "urdf_path": bridge.urdf_path,
            "target_frame": bridge.config.target_frame_name,
        }, ensure_ascii=False, indent=2))

        if args.dry_run:
            return 0

        obs_after = bridge.robot.move_to_action(
            action,
            duration=args.duration,
            hz=args.move_rate_hz,
            easing=args.easing,
        )
        print(json.dumps({
            "success": True,
            "observation_after": obs_after,
        }, ensure_ascii=False, indent=2))
        return 0
    finally:
        unregister_cleanup(bridge.disconnect)
        bridge.disconnect()


def return_to_ready_pose(bridge: OfficialIKBridge, args, log=print) -> dict | None:
    if args.dry_run or args.no_return_pose:
        return None
    log("[move-tag] returning to ready pose")
    return bridge.robot.move_to_action(
        READY_POSE,
        duration=args.return_duration,
        hz=args.move_rate_hz,
        easing=args.easing,
    )


def run_move_tag_flow(args, object_id: int, offset: np.ndarray, tolerances: np.ndarray, log=print) -> dict:
    calibration = load_calibration(args.calibration)
    camera, detector = start_camera()
    register_cleanup(camera.stop)
    bridge = build_bridge(args)
    bridge.connect()
    register_cleanup(bridge.disconnect)
    try:
        log(f"[move-tag] urdf={bridge.urdf_path} frame={bridge.config.target_frame_name}")
        log("[move-tag] offset_base=" + json.dumps(vec3_dict(offset), ensure_ascii=False))
        log("[move-tag] tolerance=" + json.dumps(vec3_dict(tolerances), ensure_ascii=False))

        last_report = None
        for iteration in range(1, int(args.iterations) + 1):
            det_map, error = detect_tags(camera, detector, [object_id], args.timeout)
            if error:
                raise RuntimeError(error)

            obj = det_map[object_id]
            if "pose_t" not in obj:
                raise RuntimeError("object tag pose unavailable; check camera params and TAG_SIZE")

            object_cam = np.array(obj["pose_t"], dtype=float)
            object_base = cam_to_base_point(calibration, object_cam)
            target_base = object_base + offset
            current_obs = bridge.get_observation()

            action = bridge.solve_xyz(
                float(target_base[0]),
                float(target_base[1]),
                float(target_base[2]),
                roll=args.roll,
                pitch=args.pitch,
                yaw=args.yaw,
                orientation_weight=args.orientation_weight,
                keep_current_orientation=not args.free_orientation,
                current_obs=current_obs,
            )
            predicted_xyz = bridge.fk_xyz_for_action(action, fallback_obs=current_obs)
            predicted_error = predicted_xyz - target_base
            predicted_error_norm = float(np.linalg.norm(predicted_error))

            log(f"[move-tag] iter={iteration}")
            log("  object_cam=" + json.dumps(vec3_dict(object_cam), ensure_ascii=False))
            log("  object_base=" + json.dumps(vec3_dict(object_base), ensure_ascii=False))
            log("  target_base=" + json.dumps(vec3_dict(target_base), ensure_ascii=False))
            log("  predicted_fk=" + json.dumps(vec3_dict(predicted_xyz), ensure_ascii=False))
            log("  predicted_error=" + json.dumps(vec3_dict(predicted_error), ensure_ascii=False))
            log(f"  predicted_error_norm_mm={predicted_error_norm * 1000.0:.1f}")
            log(json.dumps({"joints": action, "dry_run": bool(args.dry_run)}, ensure_ascii=False, indent=2))

            last_report = {
                "iteration": iteration,
                "object_cam": vec3_dict(object_cam),
                "object_base": vec3_dict(object_base),
                "target_base": vec3_dict(target_base),
                "predicted_fk": vec3_dict(predicted_xyz),
                "predicted_error": vec3_dict(predicted_error),
                "predicted_error_norm_m": predicted_error_norm,
                "joints": action,
                "success": False,
            }

            if args.dry_run:
                return last_report

            if predicted_error_norm > args.max_predicted_error and not args.allow_bad_prediction:
                raise RuntimeError(
                    f"IK predicted FK is {predicted_error_norm * 1000.0:.1f}mm from target; "
                    "refusing to move. Use --allow-bad-prediction to override."
                )

            obs_after = bridge.robot.move_to_action(
                action,
                duration=args.duration,
                hz=args.move_rate_hz,
                easing=args.easing,
            )
            actual_xyz = bridge.fk_xyz(current_obs=obs_after)
            actual_error = actual_xyz - target_base
            actual_error_norm = float(np.linalg.norm(actual_error))
            success = bool(np.all(np.abs(actual_error) <= tolerances))

            log("  actual_fk=" + json.dumps(vec3_dict(actual_xyz), ensure_ascii=False))
            log("  actual_error=" + json.dumps(vec3_dict(actual_error), ensure_ascii=False))
            log(f"  actual_error_norm_mm={actual_error_norm * 1000.0:.1f}")

            last_report.update({
                "actual_fk": vec3_dict(actual_xyz),
                "actual_error": vec3_dict(actual_error),
                "actual_error_norm_m": actual_error_norm,
                "observation_after": obs_after,
                "success": success,
            })

            if success:
                return_obs = return_to_ready_pose(bridge, args, log=log)
                if return_obs is not None:
                    last_report["return_pose"] = READY_POSE
                    last_report["observation_after_return"] = return_obs
                return last_report

        if last_report is None:
            raise RuntimeError("move loop did not run")
        return_obs = return_to_ready_pose(bridge, args, log=log)
        if return_obs is not None:
            last_report["return_pose"] = READY_POSE
            last_report["observation_after_return"] = return_obs
        return last_report
    finally:
        unregister_cleanup(bridge.disconnect)
        unregister_cleanup(camera.stop)
        camera.stop()
        bridge.disconnect()


def cmd_move_tag(args) -> int:
    offset = build_offset_from_args(args)
    tolerances = build_tolerance_from_args(args)
    report = run_move_tag_flow(args, args.object_id, offset, tolerances, log=print)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.dry_run or report.get("success"):
        return 0
    raise RuntimeError(f"max iterations reached: {args.iterations}")


def cmd_fk(args) -> int:
    bridge = build_bridge(args)
    bridge.connect()
    register_cleanup(bridge.disconnect)
    try:
        pose = bridge.fk()
        xyz = pose[:3, 3]
        print(json.dumps({
            "success": True,
            "urdf_path": bridge.urdf_path,
            "target_frame": bridge.config.target_frame_name,
            "xyz": vec3_dict(xyz),
            "pose": pose.tolist(),
        }, ensure_ascii=False, indent=2))
        return 0
    finally:
        unregister_cleanup(bridge.disconnect)
        bridge.disconnect()


def cmd_list_objects(args) -> int:
    objects = load_objects(args.objects)
    by_tag = object_by_tag_id(objects)
    calibration = load_calibration(args.calibration)

    result = {
        "success": True,
        "objects_file": args.objects,
        "visible_objects": [],
        "unknown_tags": [],
    }

    camera = None
    with redirect_stdout(sys.stderr):
        camera, detector = start_camera()
    register_cleanup(camera.stop)
    try:
        with redirect_stdout(sys.stderr):
            det_map, error = detect_visible_tags(camera, detector, args.timeout)
        if error:
            raise RuntimeError(error)

        for key in sorted(det_map.keys()):
            det = det_map[key]
            tag_id = int(det["id"])
            family = det.get("family", "")
            if "pose_t" not in det:
                continue
            pose_t = np.array(det["pose_t"], dtype=float)
            base = cam_to_base_point(calibration, pose_t)
            center = np.array(det["center"], dtype=float)

            if key in by_tag:
                name, spec = by_tag[key]
                result["visible_objects"].append({
                    "name": name,
                    "display_name": spec.get("display_name", name),
                    "tag_family": family,
                    "tag_id": int(tag_id),
                    "tag_size": float(spec.get("tag_size", det.get("tag_size", TAG_SIZE))),
                    "aliases": list(spec.get("aliases", [])),
                    "center": {"x": float(center[0]), "y": float(center[1])},
                    "camera_pose_t": vec3_dict(pose_t),
                    "base": vec3_dict(base),
                    "offset": spec_vec(spec, "offset", default_offset_dict()),
                    "tolerance": spec_vec(spec, "tolerance", default_tolerance_dict()),
                })
            else:
                result["unknown_tags"].append({
                    "tag_family": family,
                    "tag_id": int(tag_id),
                    "center": {"x": float(center[0]), "y": float(center[1])},
                    "camera_pose_t": vec3_dict(pose_t),
                    "base": vec3_dict(base),
                })

        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        unregister_cleanup(camera.stop)
        with redirect_stdout(sys.stderr):
            camera.stop()


def compact_move_object_report(name: str, spec: dict, report: dict) -> dict:
    compact = {
        "success": bool(report.get("success")),
        "name": name,
        "display_name": spec.get("display_name", name),
        "tag_family": spec.get("tag_family", "tag36h11"),
        "tag_id": int(spec["tag_id"]),
        "iterations_used": int(report.get("iteration", 0)),
        "object_base": report.get("object_base"),
        "target_base": report.get("target_base"),
    }
    if "actual_error" in report:
        compact["final_error_m"] = report["actual_error"]
        compact["final_error_norm_mm"] = float(report.get("actual_error_norm_m", 0.0)) * 1000.0
    elif "predicted_error" in report:
        compact["predicted_error_m"] = report["predicted_error"]
        compact["predicted_error_norm_mm"] = float(report.get("predicted_error_norm_m", 0.0)) * 1000.0
    return compact


def cmd_move_object(args) -> int:
    objects = load_objects(args.objects)
    name, spec = resolve_object(objects, args.name)
    object_id = tag_key(spec.get("tag_family", "tag36h11"), int(spec["tag_id"]))
    offset = build_offset_from_args(args, spec)
    tolerances = build_tolerance_from_args(args, spec)

    def log(message):
        if args.verbose:
            print(message, file=sys.stderr)

    with redirect_stdout(sys.stderr):
        report = run_move_tag_flow(args, object_id, offset, tolerances, log=log)

    if args.verbose:
        result = {
            "success": bool(report.get("success")),
            "name": name,
            "display_name": spec.get("display_name", name),
            "tag_family": spec.get("tag_family", "tag36h11"),
            "tag_id": int(spec["tag_id"]),
            "report": report,
        }
    else:
        result = compact_move_object_report(name, spec, report)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.dry_run or report.get("success"):
        return 0
    return 1


def build_parser():
    parser = argparse.ArgumentParser(description="Official SO-100 IK reference bridge")
    parser.add_argument("--port", default=DEFAULT_PORT, help="SO-100 serial port")
    parser.add_argument("--robot-id", default=DEFAULT_ROBOT_ID, help="SO-100 follower robot id")
    parser.add_argument("--urdf-path", default=None, help="Path to SO-100 URDF")
    parser.add_argument(
        "--target-frame",
        default=DEFAULT_TARGET_FRAME_NAME,
        help="End-effector frame name inside the URDF",
    )
    parser.add_argument(
        "--calibration",
        default=DEFAULT_CALIBRATION,
        help="calibration.npy containing T_cam2base",
    )
    parser.add_argument(
        "--objects",
        default=DEFAULT_OBJECTS_FILE,
        help="objects.json mapping object names and aliases to AprilTag IDs",
    )

    sub = parser.add_subparsers(dest="cmd", required=True)

    inspect = sub.add_parser("inspect", help="Detect reference / arm / object tags and print base-frame positions")
    inspect.add_argument("--reference-id", type=int, default=REFERENCE_TAG_ID)
    inspect.add_argument("--arm-id", type=int, default=ARM_TAG_ID)
    inspect.add_argument("--object-id", type=int, default=OBJECT_TAG_ID)
    inspect.add_argument(
        "--tag-ids",
        type=int,
        nargs="+",
        default=[OBJECT_TAG_ID],
        help="Tag IDs to require and print. Defaults to object tag only.",
    )
    inspect.add_argument("--timeout", type=float, default=TAG_DETECTION_TIMEOUT)
    inspect.set_defaults(func=cmd_inspect)

    validate = sub.add_parser(
        "validate-calibration",
        help="Compare one detected tag's calibrated base position against a known measured base position",
    )
    validate.add_argument("--object-id", type=int, default=OBJECT_TAG_ID)
    validate.add_argument("--known-x", required=True, type=float)
    validate.add_argument("--known-y", required=True, type=float)
    validate.add_argument("--known-z", required=True, type=float)
    validate.add_argument("--timeout", type=float, default=TAG_DETECTION_TIMEOUT)
    validate.set_defaults(func=cmd_validate_calibration)

    move_xyz = sub.add_parser("move-xyz", help="Move the arm to a base-frame XYZ target through official IK")
    move_xyz.add_argument("--x", required=True, type=float)
    move_xyz.add_argument("--y", required=True, type=float)
    move_xyz.add_argument("--z", required=True, type=float)
    move_xyz.add_argument("--roll", type=float, default=0.0)
    move_xyz.add_argument("--pitch", type=float, default=0.0)
    move_xyz.add_argument("--yaw", type=float, default=0.0)
    move_xyz.add_argument("--duration", type=float, default=3.0)
    move_xyz.add_argument("--move-rate-hz", type=float, default=DEFAULT_MOVE_RATE_HZ)
    move_xyz.add_argument("--easing", choices=["smoothstep", "linear"], default=DEFAULT_EASING)
    move_xyz.add_argument("--orientation-weight", type=float, default=0.2)
    move_xyz.add_argument("--free-orientation", action="store_true")
    move_xyz.add_argument("--dry-run", action="store_true")
    move_xyz.set_defaults(func=cmd_move_xyz)

    move_tag = sub.add_parser(
        "move-tag",
        help="Detect an AprilTag, transform it to base frame, and move to it through official IK",
    )
    move_tag.add_argument("--object-id", type=int, default=OBJECT_TAG_ID)
    move_tag.add_argument("--offset-x", type=float, default=None)
    move_tag.add_argument("--offset-y", type=float, default=None)
    move_tag.add_argument("--offset-z", type=float, default=None)
    move_tag.add_argument("--roll", type=float, default=0.0)
    move_tag.add_argument("--pitch", type=float, default=0.0)
    move_tag.add_argument("--yaw", type=float, default=0.0)
    move_tag.add_argument("--timeout", type=float, default=TAG_DETECTION_TIMEOUT)
    move_tag.add_argument("--duration", type=float, default=3.0)
    move_tag.add_argument("--move-rate-hz", type=float, default=DEFAULT_MOVE_RATE_HZ)
    move_tag.add_argument("--easing", choices=["smoothstep", "linear"], default=DEFAULT_EASING)
    move_tag.add_argument("--iterations", type=int, default=1)
    move_tag.add_argument("--tolerance-x", type=float, default=None)
    move_tag.add_argument("--tolerance-y", type=float, default=None)
    move_tag.add_argument("--tolerance-z", type=float, default=None)
    move_tag.add_argument("--max-predicted-error", type=float, default=0.03)
    move_tag.add_argument("--allow-bad-prediction", action="store_true")
    move_tag.add_argument("--orientation-weight", type=float, default=0.2)
    move_tag.add_argument("--free-orientation", action="store_true")
    move_tag.add_argument("--dry-run", action="store_true")
    move_tag.add_argument("--return-duration", type=float, default=3.0)
    move_tag.add_argument("--no-return-pose", action="store_true")
    move_tag.set_defaults(func=cmd_move_tag)

    list_objects = sub.add_parser(
        "list-objects",
        help="Print visible known objects as JSON for agent use",
    )
    list_objects.add_argument("--timeout", type=float, default=TAG_DETECTION_TIMEOUT)
    list_objects.set_defaults(func=cmd_list_objects)

    move_object = sub.add_parser(
        "move-object",
        help="Resolve an object name or alias, then move to its configured tag",
    )
    move_object.add_argument("--name", required=True)
    move_object.add_argument("--offset-x", type=float, default=None)
    move_object.add_argument("--offset-y", type=float, default=None)
    move_object.add_argument("--offset-z", type=float, default=None)
    move_object.add_argument("--roll", type=float, default=0.0)
    move_object.add_argument("--pitch", type=float, default=0.0)
    move_object.add_argument("--yaw", type=float, default=0.0)
    move_object.add_argument("--timeout", type=float, default=TAG_DETECTION_TIMEOUT)
    move_object.add_argument("--duration", type=float, default=3.0)
    move_object.add_argument("--move-rate-hz", type=float, default=DEFAULT_MOVE_RATE_HZ)
    move_object.add_argument("--easing", choices=["smoothstep", "linear"], default=DEFAULT_EASING)
    move_object.add_argument("--iterations", type=int, default=1)
    move_object.add_argument("--tolerance-x", type=float, default=None)
    move_object.add_argument("--tolerance-y", type=float, default=None)
    move_object.add_argument("--tolerance-z", type=float, default=None)
    move_object.add_argument("--max-predicted-error", type=float, default=0.03)
    move_object.add_argument("--allow-bad-prediction", action="store_true")
    move_object.add_argument("--orientation-weight", type=float, default=0.2)
    move_object.add_argument("--free-orientation", action="store_true")
    move_object.add_argument("--dry-run", action="store_true")
    move_object.add_argument("--return-duration", type=float, default=3.0)
    move_object.add_argument("--no-return-pose", action="store_true")
    move_object.add_argument("--verbose", action="store_true")
    move_object.set_defaults(func=cmd_move_object)

    fk = sub.add_parser("fk", help="Print the current forward kinematics pose")
    fk.set_defaults(func=cmd_fk)

    return parser


def main():
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    args = build_parser().parse_args()
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        run_active_cleanups()
        print("\ncancelled")
        return 130
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
