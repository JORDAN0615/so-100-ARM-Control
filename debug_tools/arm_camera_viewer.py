#!/usr/bin/env python3
"""
OpenCV viewer for the arm-mounted USB camera.

This is for regular UVC cameras, such as the detected Sonix USB 2.0 Camera.
It does not use RealSense or SO-100 code.
"""

import argparse
import os
import sys
import time


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INDEX_FILE = os.path.join(ROOT_DIR, ".arm_camera_index")


def read_saved_index(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return int(f.read().strip())
    except (FileNotFoundError, ValueError):
        return None


def write_saved_index(path, index):
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(int(index)) + "\n")


def open_capture(cv2, index, width, height, fps):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        raise RuntimeError(f"could not open camera index {index}")

    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    if fps:
        cap.set(cv2.CAP_PROP_FPS, float(fps))
    return cap


def pick_camera(max_index, width, height, fps, index_file):
    import cv2

    print("[arm-camera] probing indices; press y to select, n/space to skip, q to quit")
    for index in range(max_index + 1):
        try:
            cap = open_capture(cv2, index, width, height, fps)
        except RuntimeError:
            continue

        selected = False
        skipped = False
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                cv2.putText(
                    frame,
                    f"index={index}  y=select  n/space=skip  q=quit",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Pick Arm USB Camera", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("y"):
                    selected = True
                    break
                if key in (ord("n"), ord(" "), 13):
                    skipped = True
                    break
                if key == ord("q"):
                    return None
            if selected:
                write_saved_index(index_file, index)
                print(f"[arm-camera] saved index={index} to {index_file}")
                return index
            if skipped:
                print(f"[arm-camera] skipped index={index}")
        finally:
            cap.release()

    cv2.destroyAllWindows()
    print("[arm-camera] no camera selected")
    return None


def list_cameras(max_index, width, height, fps):
    import cv2

    found = []
    for index in range(max_index + 1):
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            continue

        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        if height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        if fps:
            cap.set(cv2.CAP_PROP_FPS, float(fps))

        ok, frame = cap.read()
        if ok and frame is not None:
            found.append((index, frame.shape[1], frame.shape[0]))
        cap.release()

    if not found:
        print("No OpenCV cameras opened.")
        return

    print("OpenCV camera indices:")
    for index, frame_width, frame_height in found:
        print(f"  index={index} frame={frame_width}x{frame_height}")


def view_camera(index, width, height, fps, mirror):
    import cv2

    cap = open_capture(cv2, index, width, height, fps)
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[arm-camera] opened index={index} {actual_width}x{actual_height} fps={actual_fps:.1f}")
    print("[arm-camera] press q to quit")

    frames = 0
    started = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[arm-camera] failed to read frame")
                break

            if mirror:
                frame = cv2.flip(frame, 1)

            frames += 1
            elapsed = max(time.monotonic() - started, 1e-6)
            measured_fps = frames / elapsed
            cv2.putText(
                frame,
                f"index={index} {frame.shape[1]}x{frame.shape[0]} fps={measured_fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Arm USB Camera", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[arm-camera] closed")


def parse_args():
    parser = argparse.ArgumentParser(description="View arm-mounted USB camera")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--list", action="store_true", help="Probe OpenCV camera indices")
    parser.add_argument("--pick", action="store_true", help="Interactively choose and save the arm camera index")
    parser.add_argument("--index-file", default=DEFAULT_INDEX_FILE)
    parser.add_argument("--max-index", type=int, default=5)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.list:
        list_cameras(args.max_index, args.width, args.height, args.fps)
        return
    if args.pick:
        index = pick_camera(args.max_index, args.width, args.height, args.fps, args.index_file)
        if index is None:
            return
        view_camera(index, args.width, args.height, args.fps, args.mirror)
        return

    index = args.index
    view_camera(index, args.width, args.height, args.fps, args.mirror)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
