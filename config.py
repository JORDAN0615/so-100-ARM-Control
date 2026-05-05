# ============================================================
# Dual AprilTag Visual Servoing — 設定檔
# ============================================================

import os

# --- 相機設定（D435i）---
CAMERA_WIDTH = 1280 
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

# --- AprilTag 設定 ---
TAG_FAMILY = "tag25h9"
TAG_SIZE = 0.0117                   # 預設 Tag 外框邊長（公尺）
TAG_SIZE_BY_KEY = {
    "tag25h9:3": 0.0117,
    "tag25h9:4": 0.0117,
    "tag25h9:5": 0.0117,
}
                  # 校準用 Tag（固定在工作台）
ARM_TAG_ID = 1                     # 手臂上的 Tag（貼在夾爪）
OBJECT_TAG_ID = 2                  # 物體上的 Tag
REFERENCE_TAG_ID = 0               # 固定在桌面/工作區的參考 Tag

# --- 雙 Tag 接近目標（camera frame，公尺）---
# OpenCV camera frame: X=畫面左右, Y=畫面上下（往下為正）, Z=相機前方深度。
# 目標：Arm tag 在 Object tag 畫面上方 15-20cm，且更後面 1-3cm。
SERVO_TARGET_DX = 0.0
SERVO_TARGET_DY = -0.17
SERVO_TARGET_DZ = 0.02
SERVO_CONTROL_X = True

# --- Reference-frame 接近目標（ID=0 tag frame，公尺）---
# ID=0 貼在桌面時，實測 reference z 負方向是「往上」。
REFERENCE_TARGET_DX = 0.0
REFERENCE_TARGET_DY = 0.0
REFERENCE_TARGET_DZ = -0.10

# --- T_tag2base（從 calibration.npy 載入）---
# Phase 1 完成後，calibration.npy 會存在這個目錄
CALIBRATION_FILE = "calibration.npy"

# --- T_gripper2arm_tag（手動測量 Phase 1 完成後填入）---
# 從 gripper tip 到 arm tag 的固定 offset（公尺）
# 測量方式：把 arm_tag 移到 calibration tag 位置，計算差值
GRIPPER_TO_ARM_TAG_X = 0.0
GRIPPER_TO_ARM_TAG_Y = 0.0
GRIPPER_TO_ARM_TAG_Z = 0.0

# --- Server 設定 ---
APRILTAG_SERVER_PORT = 7790
ROBOT_SERVER_PORT = 7788

# --- 夾取設定 ---
APPROACH_HEIGHT_OFFSET = 0.08      # 物體上方 8cm（公尺）
GRIPPER_OPEN = 1.0
GRIPPER_CLOSE = -1.0

# --- 移動設定 ---
MOVE_DURATION_APPROACH = 2.0      # 接近移動（秒）
MOVE_DURATION_DESCEND = 1.5       # 下降移動（秒）
MOVE_DURATION_LIFT = 1.5          # 提起移動（秒）

# --- 安全設定 ---
TAG_DETECTION_TIMEOUT = 2.0        # Tag 偵測超時（秒）
CALIBRATION_DIR = os.path.dirname(os.path.abspath(__file__))
