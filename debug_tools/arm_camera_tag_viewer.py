#!/usr/bin/env python3
"""
Arm-camera AprilTag viewer.

Camera-in-hand first gate:
- Open the arm-mounted USB camera at OpenCV index 0.
- Detect the object AprilTag.
- Show pixel-center error and an initial SUCCESS / NOT YET status.

This does not connect to SO-100 and does not move the robot.
"""

import argparse
import sys
from collections import deque

import cv2
import numpy as np

from config import OBJECT_TAG_ID, TAG_FAMILY, TAG_SIZE


DEFAULT_CAMERA_INDEX = 0
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30
DEFAULT_CENTER_TOLERANCE_PX = 40
DEFAULT_MIN_Z = 0.13
DEFAULT_MAX_Z = 0.15


def open_capture(index, width, height, fps):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        raise RuntimeError(f"could not open camera index {index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    cap.set(cv2.CAP_PROP_FPS, float(fps))
    return cap


def estimate_camera_params(frame_width, frame_height, fov_deg):
    focal = frame_width / (2.0 * np.tan(np.deg2rad(fov_deg) / 2.0))
    return [float(focal), float(focal), frame_width / 2.0, frame_height / 2.0]


def draw_center_target(frame, tolerance_px):
    height, width = frame.shape[:2]
    center = np.array([width // 2, height // 2])
    top_left = tuple((center - tolerance_px).astype(int))
    bottom_right = tuple((center + tolerance_px).astype(int))
    cv2.line(frame, (center[0] - 30, center[1]), (center[0] + 30, center[1]), (255, 255, 255), 1)
    cv2.line(frame, (center[0], center[1] - 30), (center[0], center[1] + 30), (255, 255, 255), 1)
    cv2.rectangle(frame, top_left, bottom_right, (255, 255, 255), 1)
    return center


def draw_detection(frame, det, object_tag_id):
    color = (0, 255, 0) if det["id"] == object_tag_id else (255, 255, 0)
    pts = det["corners"].astype(np.int32)
    cv2.polylines(frame, [pts], True, color, 2)
    center = det["center"].astype(np.int32)
    cv2.circle(frame, tuple(center), 5, color, -1)
    cv2.putText(
        frame,
        f"ID:{det['id']}",
        tuple(center + np.array([10, -10])),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
    )


def draw_motion_trail(frame, trail, image_center, tolerance_px):
    if len(trail) < 2:
        return
    overlay = frame.copy()
    pts = np.array(trail, dtype=np.int32)
    cv2.polylines(overlay, [pts], False, (0, 180, 255), 2)
    for pt in pts[:: max(1, len(pts) // 10)]:
        cv2.circle(overlay, tuple(pt), 2, (0, 180, 255), -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

    bar_w = 360
    bar_h = 16
    x0 = 10
    y0 = frame.shape[0] - 34
    x_min = image_center[0] - tolerance_px
    x_max = image_center[0] + tolerance_px
    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h), (255, 255, 255), 1)
    cv2.line(frame, (x0 + bar_w // 2, y0), (x0 + bar_w // 2, y0 + bar_h), (255, 255, 255), 1)
    cv2.line(frame, (x0 + 10, y0 + bar_h // 2), (x0 + bar_w - 10, y0 + bar_h // 2), (80, 80, 80), 1)
    if x_min < x_max:
        scale = bar_w / float(frame.shape[1])
        left = int(x0 + (x_min / frame.shape[1]) * bar_w)
        right = int(x0 + (x_max / frame.shape[1]) * bar_w)
        cv2.rectangle(frame, (left, y0), (right, y0 + bar_h), (60, 120, 255), 1)


def center_text(frame, text, y, color, scale=0.55, thickness=2):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def parse_args():
    parser = argparse.ArgumentParser(description="View object tag from arm-mounted camera")
    parser.add_argument("--index", type=int, default=DEFAULT_CAMERA_INDEX)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--object-id", type=int, default=OBJECT_TAG_ID)
    parser.add_argument("--center-tolerance-px", type=int, default=DEFAULT_CENTER_TOLERANCE_PX)
    parser.add_argument("--min-z", type=float, default=DEFAULT_MIN_Z)
    parser.add_argument("--max-z", type=float, default=DEFAULT_MAX_Z)
    parser.add_argument(
        "--fov-deg",
        type=float,
        default=70.0,
        help="Approximate horizontal FOV for pose_t estimation on the USB camera",
    )
    parser.add_argument("--mirror", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    from detector import AprilTagDetector

    cap = open_capture(args.index, args.width, args.height, args.fps)
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    camera_params = estimate_camera_params(actual_width, actual_height, args.fov_deg)
    detector = AprilTagDetector(TAG_FAMILY, TAG_SIZE, camera_params)

    print(f"[arm-tag] opened index={args.index} {actual_width}x{actual_height}")
    print(f"[arm-tag] object tag ID={args.object_id}")
    print(
        f"[arm-tag] success: center ±{args.center_tolerance_px}px, "
        f"z={args.min_z:.3f}..{args.max_z:.3f}m"
    )
    print("[arm-tag] press q to quit")

    trail = deque(maxlen=120)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[arm-tag] failed to read frame")
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)

            detections = detector.detect(frame)
            det_map = {det["id"]: det for det in detections}

            image_center = draw_center_target(frame, args.center_tolerance_px)
            for det in detections:
                draw_detection(frame, det, args.object_id)

            obj = det_map.get(args.object_id)
            if obj is None:
                status = "TAG LOST"
                status_color = (0, 0, 255)
                detail = f"seen={sorted(det_map.keys())}"
            else:
                tag_center = obj["center"]
                pixel_error = tag_center - image_center
                trail.append(tag_center.astype(int))
                center_ok = (
                    abs(pixel_error[0]) <= args.center_tolerance_px
                    and abs(pixel_error[1]) <= args.center_tolerance_px
                )
                z_ok = False
                pose_detail = "pose_t unavailable"
                if "pose_t" in obj:
                    pose_t = obj["pose_t"]
                    z_ok = args.min_z <= float(pose_t[2]) <= args.max_z
                    pose_detail = f"pose=({pose_t[0]:+.3f}, {pose_t[1]:+.3f}, {pose_t[2]:+.3f})m"

                success = center_ok and z_ok
                status = "SUCCESS" if success else "NOT YET"
                status_color = (0, 255, 0) if success else (0, 0, 255)
                detail = (
                    f"err_px=({pixel_error[0]:+.0f}, {pixel_error[1]:+.0f}) "
                    f"center_ok={center_ok} z_ok={z_ok} {pose_detail}"
                )

            draw_motion_trail(frame, trail, image_center, args.center_tolerance_px)
            center_text(frame, status, 35, status_color, scale=1.0, thickness=3)
            center_text(frame, detail, 70, (255, 255, 255), scale=0.55, thickness=2)
            center_text(
                frame,
                f"trail={len(trail)} center=({image_center[0]:.0f},{image_center[1]:.0f})",
                100,
                (200, 200, 200),
                scale=0.55,
                thickness=2,
            )
            cv2.imshow("Arm Camera Object Tag", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[arm-tag] closed")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
