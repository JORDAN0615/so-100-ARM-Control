"""
D435i 相機取像模組
需要 sudo 執行（macOS USB 權限）
"""

import numpy as np
import pyrealsense2 as rs
import time


class RealSenseCamera:
    def __init__(self, width=640, height=480, fps=30):
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = None
        self.align = None
        self.started = False

    def start(self):
        """啟動相機，取彩色+深度串流"""
        last_error = None
        for attempt in range(1, 4):
            try:
                self.pipeline = rs.pipeline()
                config = rs.config()
                config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
                config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
                self.pipeline.start(config)
                self.started = True
                break
            except Exception as exc:
                last_error = exc
                self.stop()
                if attempt < 3:
                    print(f"[camera] start failed, retrying ({attempt}/3): {exc}")
                    time.sleep(2.0)
        else:
            raise RuntimeError(f"failed to start D435i after retries: {last_error}")

        # 等待相機預熱
        for _ in range(30):
            self.pipeline.wait_for_frames()

        align_to = rs.stream.color
        self.align = rs.align(align_to)
        print(f"[camera] D435i 啟動：{self.width}x{self.height} @{self.fps}fps")
        return True

    def get_frames(self):
        """取一組彩色+深度 frame（已對齊）"""
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()
        if not color_frame or not depth_frame:
            return None, None, None
        color_image = np.asanyarray(color_frame.get_data())
        return color_image, depth_frame, depth_frame

    def get_intrinsics(self):
        """取相機內參，回傳 dict（fx, fy, cx, cy）"""
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        intr = color_frame.profile.as_video_stream_profile().intrinsics
        return {
            "fx": intr.fx,
            "fy": intr.fy,
            "cx": intr.ppx,
            "cy": intr.ppy,
        }

    def get_rs2_intrinsics(self):
        """取 pyrealsense2 原生 intrinsics 物件"""
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        return color_frame.profile.as_video_stream_profile().intrinsics

    def stop(self):
        if self.pipeline and self.started:
            try:
                self.pipeline.stop()
                print("[camera] D435i 已停止")
            except Exception as exc:
                print(f"[camera] D435i stop warning: {exc}")
            finally:
                self.started = False
                self.align = None
                self.pipeline = None
                time.sleep(1.0)
