"""
AprilTag 偵測模組
使用 pupil_apriltags library
"""

import numpy as np
import cv2
import pupil_apriltags as apriltag


class AprilTagDetector:
    def __init__(self, tag_family="tag36h11", tag_size=0.08, camera_params=None, tag_size_by_id=None):
        """
        Args:
            tag_family: AprilTag family（預設 tag36h11）
            tag_size: 預設 Tag 外框邊長（公尺）
            camera_params: [fx, fy, cx, cy] 相機內參
            tag_size_by_id: optional per-tag actual sizes in meters
        """
        self.tag_family = tag_family
        self.tag_size = float(tag_size)
        self.tag_size_by_id = {}
        for key, value in (tag_size_by_id or {}).items():
            try:
                normalized_key = int(key)
            except (TypeError, ValueError):
                normalized_key = str(key)
            self.tag_size_by_id[normalized_key] = float(value)
        self.camera_params = camera_params
        self.detector = apriltag.Detector(
            families=tag_family,
            nthreads=2,
            quad_decimate=1.0,
            refine_edges=1,
        )

    def detect(self, color_image):
        """
        偵測畫面中的所有 AprilTag
        Returns:
            list[dict]: 每個偵測到的 tag 為一個 dict
            - id: Tag ID
            - family: Tag family
            - key: family:id
            - corners: (4, 2) 像素座標
            - center: (2,) 中心像素
            - pose_t: (3,) translation（公尺）
            - pose_R: (3, 3) rotation
        """
        gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)

        if self.camera_params is not None:
            dets = self.detector.detect(
                gray,
                estimate_tag_pose=True,
                camera_params=self.camera_params,
                tag_size=self.tag_size,
            )
        else:
            dets = self.detector.detect(gray, estimate_tag_pose=False)

        results = []
        for det in dets:
            family = det.tag_family.decode() if isinstance(det.tag_family, bytes) else det.tag_family
            key = f"{family}:{int(det.tag_id)}"
            info = {
                "id": det.tag_id,
                "family": family,
                "key": key,
                "corners": det.corners,
                "center": det.center,
            }
            if hasattr(det, "pose_t"):
                pose_t = np.array(det.pose_t).flatten()
                actual_size = self.tag_size_by_id.get(key, self.tag_size_by_id.get(int(det.tag_id), self.tag_size))
                if actual_size != self.tag_size:
                    pose_t = pose_t * (actual_size / self.tag_size)
                info["pose_t"] = pose_t
                info["pose_R"] = np.array(det.pose_R)
                info["tag_size"] = actual_size
            results.append(info)

        return results

    def draw_detections(self, color_image, detections):
        """在影像上畫出偵測結果"""
        vis = color_image.copy()
        for det in detections:
            pts = det["corners"].astype(int)
            for i in range(4):
                cv2.line(vis, tuple(pts[i]), tuple(pts[(i+1) % 4]), (0, 255, 0), 2)
            cx, cy = int(det["center"][0]), int(det["center"][1])
            cv2.circle(vis, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(vis, f"ID:{det['id']}", (cx+10, cy-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        return vis
