#!/usr/bin/env python3
"""
Test dual AprilTag detection with RealSense Camera
Detects two tags simultaneously and shows their relative positions
"""

import sys
import argparse
import numpy as np
import cv2

from camera import RealSenseCamera
from detector import AprilTagDetector
from config import CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS, TAG_FAMILY, TAG_SIZE, TAG_SIZE_BY_KEY, ARM_TAG_ID, OBJECT_TAG_ID


SUCCESS_RANGE_LOW_ARM_OBJECT = np.array([-0.03, -0.25, -0.04], dtype=float)
SUCCESS_RANGE_HIGH_ARM_OBJECT = np.array([0.03, 0.0, 0.01], dtype=float)
AXIS_NAMES = ("X", "Y", "Z")


def axis_status_text(delta, within_axis):
    parts = []
    for idx, name in enumerate(AXIS_NAMES):
        state = "OK" if within_axis[idx] else "NO"
        parts.append(f"{name}:{state} delta={delta[idx]:+.3f}")
    return " ".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Test AprilTag detection with RealSense Camera")
    parser.add_argument("--tag-family", default=TAG_FAMILY)
    parser.add_argument("--tag-size", type=float, default=TAG_SIZE)
    args = parser.parse_args()

    print("啟動 D435i 相機...")
    camera = RealSenseCamera(width=CAMERA_WIDTH, height=CAMERA_HEIGHT, fps=CAMERA_FPS)
    try:
        camera.start()
    except Exception as e:
        print(f"相機啟動失敗：{e}")
        print("提示：需要 sudo 執行")
        sys.exit(1)

    intrinsics = camera.get_intrinsics()
    camera_params = [intrinsics["fx"], intrinsics["fy"], intrinsics["cx"], intrinsics["cy"]]
    print(f"相機內參：fx={intrinsics['fx']:.2f} fy={intrinsics['fy']:.2f} cx={intrinsics['cx']:.2f} cy={intrinsics['cy']:.2f}")

    detector = AprilTagDetector(
        tag_family=args.tag_family,
        tag_size=args.tag_size,
        camera_params=camera_params,
        tag_size_by_id=TAG_SIZE_BY_KEY,
    )

    print(f"AprilTag family={args.tag_family} default_size={args.tag_size:.4f}m")
    print(f"偵測目標：Arm Tag ID={ARM_TAG_ID}, Object Tag ID={OBJECT_TAG_ID}")
    print(
        "成功條件 Arm-Obj: "
        f"X in [{SUCCESS_RANGE_LOW_ARM_OBJECT[0]:+.3f}, {SUCCESS_RANGE_HIGH_ARM_OBJECT[0]:+.3f}]m "
        f"Y in [{SUCCESS_RANGE_LOW_ARM_OBJECT[1]:+.3f}, {SUCCESS_RANGE_HIGH_ARM_OBJECT[1]:+.3f}]m "
        f"Z in [{SUCCESS_RANGE_LOW_ARM_OBJECT[2]:+.3f}, {SUCCESS_RANGE_HIGH_ARM_OBJECT[2]:+.3f}]m"
    )
    print("按 'q' 離開")
    print("-" * 40)

    while True:
        color_image, depth_frame, _ = camera.get_frames()
        if color_image is None:
            print("讀取失敗")
            break

        detections = detector.detect(color_image)
        det_map = {det["id"]: det for det in detections}
        seen_ids = sorted(det_map.keys())

        arm_det = det_map.get(ARM_TAG_ID)
        obj_det = det_map.get(OBJECT_TAG_ID)

        # 繪製結果
        for det in detections:
            if det["id"] == ARM_TAG_ID:
                color = (0, 255, 0)
                label = f"Arm #{det['id']}"
            elif det["id"] == OBJECT_TAG_ID:
                color = (0, 0, 255)
                label = f"Obj #{det['id']}"
            else:
                color = (255, 255, 0)
                label = f"#{det['id']}"

            pts = det["corners"].astype(np.int32)
            cv2.polylines(color_image, [pts], True, color, 2)
            center = det["center"].astype(np.int32)
            cv2.circle(color_image, tuple(center), 5, color, -1)
            cv2.putText(color_image, label, tuple(center + np.array([10, -10])),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # 顯示狀態列
        status = []
        if arm_det:
            if "pose_t" in arm_det:
                t = arm_det["pose_t"]
                status.append(f"Arm: XYZ=({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f})m")
            else:
                status.append(f"Arm: ({arm_det['center'][0]:.0f}, {arm_det['center'][1]:.0f})px")
        else:
            status.append("Arm: 未偵測")

        if obj_det:
            if "pose_t" in obj_det:
                t = obj_det["pose_t"]
                status.append(f"Obj: XYZ=({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f})m")
            else:
                status.append(f"Obj: ({obj_det['center'][0]:.0f}, {obj_det['center'][1]:.0f})px")
        else:
            status.append("Obj: 未偵測")

        success = False
        if arm_det and obj_det and "pose_t" in arm_det and "pose_t" in obj_det:
            delta = arm_det["pose_t"] - obj_det["pose_t"]
            within_axis = (SUCCESS_RANGE_LOW_ARM_OBJECT <= delta) & (delta <= SUCCESS_RANGE_HIGH_ARM_OBJECT)
            success = bool(np.all(within_axis))
            dist = np.linalg.norm(delta)
            status.append(
                f"Arm-Obj=({delta[0]:+.3f}, {delta[1]:+.3f}, {delta[2]:+.3f}) "
                f"{axis_status_text(delta, within_axis)} "
                f"dist={dist:.3f}m"
            )

            y = 110
            for idx, name in enumerate(AXIS_NAMES):
                axis_color = (0, 255, 0) if within_axis[idx] else (0, 0, 255)
                cv2.putText(
                    color_image,
                    (
                        f"{name} delta={delta[idx]:+.3f} "
                        f"ok=[{SUCCESS_RANGE_LOW_ARM_OBJECT[idx]:+.3f}, "
                        f"{SUCCESS_RANGE_HIGH_ARM_OBJECT[idx]:+.3f}]"
                    ),
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    axis_color,
                    2,
                )
                y += 28

        if success:
            cv2.putText(color_image, "SUCCESS", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        else:
            cv2.putText(color_image, "NOT YET", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        status.insert(0, f"Seen IDs={seen_ids}")
        status_text = " | ".join(status)
        cv2.putText(color_image, status_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        cv2.imshow("Dual AprilTag Detection", color_image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.stop()
    cv2.destroyAllWindows()
    print("已關閉")


if __name__ == "__main__":
    main()
