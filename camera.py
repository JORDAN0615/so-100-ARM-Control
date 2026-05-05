"""
D435i 相機取像模組
需要 sudo 執行（macOS USB 權限）
"""

import numpy as np
import pyrealsense2 as rs
import time


FRAME_TIMEOUT_MS = 5000
START_RETRIES = 3
WARMUP_FRAMES = 30
RESTART_DELAY_SEC = 2.0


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
        for attempt in range(1, START_RETRIES + 1):
            try:
                self.stop()
                self.pipeline = rs.pipeline()
                config = rs.config()
                config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
                config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
                self.pipeline.start(config)
                self.started = True
                for _ in range(WARMUP_FRAMES):
                    self._wait_for_frames()

                align_to = rs.stream.color
                self.align = rs.align(align_to)
                print(f"[camera] D435i 啟動：{self.width}x{self.height} @{self.fps}fps")
                return True
            except Exception as exc:
                last_error = exc
                self.stop()
                if attempt < START_RETRIES:
                    print(f"[camera] start failed, retrying ({attempt}/{START_RETRIES}): {exc}")
                    time.sleep(RESTART_DELAY_SEC)
        raise RuntimeError(f"failed to start D435i after retries: {last_error}")

    def _wait_for_frames(self, timeout_ms=FRAME_TIMEOUT_MS):
        ok, frames = self.pipeline.try_wait_for_frames(timeout_ms)
        if not ok:
            raise RuntimeError(f"Frame didn't arrive within {timeout_ms}")
        return frames

    def restart(self):
        self.stop()
        time.sleep(RESTART_DELAY_SEC)
        return self.start()

    def get_frames(self):
        """取一組彩色+深度 frame（已對齊）"""
        for attempt in range(1, 3):
            try:
                frames = self._wait_for_frames()
                aligned_frames = self.align.process(frames)
                color_frame = aligned_frames.get_color_frame()
                depth_frame = aligned_frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    return None, None, None
                color_image = np.asanyarray(color_frame.get_data())
                return color_image, depth_frame, depth_frame
            except RuntimeError as exc:
                if "Frame didn't arrive" not in str(exc) or attempt == 2:
                    raise
                print(f"[camera] frame timeout, restarting pipeline: {exc}")
                self.restart()

    def get_intrinsics(self):
        """取相機內參，回傳 dict（fx, fy, cx, cy）"""
        for attempt in range(1, 3):
            try:
                frames = self._wait_for_frames()
                aligned_frames = self.align.process(frames)
                color_frame = aligned_frames.get_color_frame()
                intr = color_frame.profile.as_video_stream_profile().intrinsics
                return {
                    "fx": intr.fx,
                    "fy": intr.fy,
                    "cx": intr.ppx,
                    "cy": intr.ppy,
                }
            except RuntimeError as exc:
                if "Frame didn't arrive" not in str(exc) or attempt == 2:
                    raise
                print(f"[camera] intrinsics timeout, restarting pipeline: {exc}")
                self.restart()

    def get_rs2_intrinsics(self):
        """取 pyrealsense2 原生 intrinsics 物件"""
        for attempt in range(1, 3):
            try:
                frames = self._wait_for_frames()
                aligned_frames = self.align.process(frames)
                color_frame = aligned_frames.get_color_frame()
                return color_frame.profile.as_video_stream_profile().intrinsics
            except RuntimeError as exc:
                if "Frame didn't arrive" not in str(exc) or attempt == 2:
                    raise
                print(f"[camera] intrinsics timeout, restarting pipeline: {exc}")
                self.restart()

    def stop(self):
        pipeline = self.pipeline
        was_started = self.started
        try:
            if pipeline and was_started:
                pipeline.stop()
                print("[camera] D435i 已停止")
        except Exception as exc:
            print(f"[camera] D435i stop warning: {exc}")
        finally:
            self.started = False
            self.align = None
            self.pipeline = None
            if pipeline or was_started:
                time.sleep(1.0)
