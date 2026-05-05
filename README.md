# SO-100 AprilTag IK Demo

![SO-100 AprilTag IK demo](assets/so100-apriltag-ik-demo.gif)

## Hermes Agent 控制手臂

![Hermes Age 控制手臂](assets/hermes-age-controls-so100.gif)

This project moves a SO-100 arm toward an AprilTag-marked object using:

- Intel RealSense D435i as a fixed eye-to-hand camera
- AprilTag object detection
- a saved camera-to-robot-base calibration
- LeRobot official `RobotKinematics` IK
- direct SO-100 joint commands

The current target is not grasping yet. The working demo moves the robot's `gripper_frame_link` toward a configured `tag25h9` object tag, usually to a point above the tag.

The project also supports an agent-facing object layer:

- `objects.json` maps object names / aliases to AprilTag IDs.
- `list-objects` returns visible known objects as JSON.
- `move-object --name ...` resolves a name or alias and moves to that object's tag.

## Current Runtime Files

The core runtime path uses:

```text
ik_reference_demo.py
official_ik_bridge.py
so100_control.py
camera.py
detector.py
config.py
calibration.npy
objects.json
```

Auxiliary tools are kept in:

```text
calibration/
debug_tools/
```

Old visual-servo/server experiments are archived in:

```text
archived_unused/
```

The archived folder is intentionally ignored by git.

## Hardware Assumptions

- SO-100 / SO-101 follower arm connected over USB.
- RealSense D435i connected and visible to `pyrealsense2`.
- Current object tags use the `tag25h9` family.
- Object names and aliases are configured in `objects.json`.
- AprilTag detection currently uses `tag25h9`.
- Tag size is configured in `config.py` as `TAG_SIZE`.
- `calibration.npy` exists in the project root and maps RealSense camera frame to robot base frame.

## Environment

Run commands inside the `lerobot` environment:

```bash
conda activate lerobot
cd /Users/jordan/Desktop/dual-apriltag-so100
```

Most hardware commands are run with `sudo` on macOS because the RealSense / SO-100 USB stack is more reliable that way.

## Main Demo Command

Move toward object tag ID `3`, targeting 5 cm above the tag:

```bash
sudo python ik_reference_demo.py move-tag \
  --object-id 3 \
  --offset-z 0.05 \
  --iterations 10 \
  --duration 3 \
  --tolerance-x 0.02 \
  --tolerance-y 0.02 \
  --tolerance-z 0.02 \
  --allow-bad-prediction
```

Current behavior:

- Each iteration detects the tag, solves IK, moves once, then checks FK error.
- `--duration 3` means each movement step takes 3 seconds.
- `--move-rate-hz 50` sends smoother interpolated joint actions.
- `--easing smoothstep` eases in/out instead of moving linearly.
- `--iterations 10` means it can retry up to 10 detect -> IK -> move cycles.
- The script stops early when FK error is inside the tolerance.
- After success or max iterations, the arm returns to the configured ready pose.
- `--allow-bad-prediction` forces motion even when predicted FK error is large. Use it only while watching the robot.

Current ready pose:

```json
{
  "shoulder_pan.pos": -1.14,
  "shoulder_lift.pos": -68.92,
  "elbow_flex.pos": 51.43,
  "wrist_flex.pos": 88.22,
  "wrist_roll.pos": 81.19,
  "gripper.pos": 1.3
}
```

Use `--no-return-pose` to skip returning, or `--return-duration` to change the return movement duration.

Movement smoothing defaults:

```text
--move-rate-hz 50
--easing smoothstep
```

For debugging, linear motion is still available:

```bash
sudo python ik_reference_demo.py move-object \
  --name 美工刀 \
  --easing linear
```

## Agent Object Commands

List visible known objects:

```bash
sudo python ik_reference_demo.py list-objects
```

This command is designed for agent use: stdout is JSON-only.

Example output:

```json
{
  "success": true,
  "visible_objects": [
    {
      "name": "utility_knife",
      "display_name": "美工刀",
      "tag_family": "tag25h9",
      "tag_id": 3,
      "base": {"x": 0.21, "y": -0.04, "z": 0.02},
      "offset": {"x": 0.0, "y": 0.0, "z": 0.05},
      "tolerance": {"x": 0.02, "y": 0.02, "z": 0.02}
    }
  ],
  "unknown_tags": []
}
```

Move to an object by name or alias:

```bash
sudo python ik_reference_demo.py move-object \
  --name 美工刀 \
  --iterations 10 \
  --duration 3 \
  --allow-bad-prediction
```

`move-object` resolves the name through `objects.json`, then uses the same IK path as `move-tag`.

Supported initial aliases:

```text
utility_knife, 美工刀, 刀子, 美工刀片, tag3 -> tag25h9 ID 3
scissors, 剪刀, 剪子, tag4 -> tag25h9 ID 4
box, 紙箱, 箱子, 紙盒, tag5 -> tag25h9 ID 5
```

The output is JSON-only by default. Add `--verbose` to send detailed move logs to stderr while keeping stdout parseable.

CLI values override object settings. For example:

```bash
sudo python ik_reference_demo.py move-object \
  --name 美工刀 \
  --offset-z 0.08 \
  --tolerance-x 0.04 \
  --tolerance-y 0.04 \
  --tolerance-z 0.04 \
  --iterations 10 \
  --allow-bad-prediction
```

## Inspect Tag Position

Check that RealSense sees an object tag and can convert it to base coordinates:

```bash
sudo python ik_reference_demo.py inspect
```

Useful output:

```text
[object] id=2 ... base=(x, y, z)
```

## Dry Run

Dry-run the same target without moving the robot:

```bash
sudo python ik_reference_demo.py move-tag \
  --object-id 2 \
  --offset-z 0.05 \
  --iterations 1 \
  --duration 3 \
  --tolerance-x 0.02 \
  --tolerance-y 0.02 \
  --tolerance-z 0.02 \
  --dry-run
```

Check:

```text
target_base
predicted_fk
predicted_error
predicted_error_norm_mm
joints
```

If `predicted_error_norm_mm` is very large, the IK solution is not expected to land near the target.

## Forward Kinematics Check

After a move, inspect the tag and the current gripper frame:

```bash
sudo python ik_reference_demo.py inspect
sudo python ik_reference_demo.py fk
```

Compare:

```text
fk xyz - object base
```

For `--offset-z 0.05`, the ideal result is approximately:

```text
x ~= 0
y ~= 0
z ~= +0.05
```

## Calibration

The active calibration output is:

```text
calibration.npy
```

To collect a calibration sample using current FK as the base point:

```bash
sudo python calibration/calibrate_eye_to_hand.py collect-fk --tag-id 2 --note p1
```

List samples:

```bash
python calibration/calibrate_eye_to_hand.py list
```

Solve calibration:

```bash
python calibration/calibrate_eye_to_hand.py solve
```

The solve command writes the resulting transform to:

```text
calibration.npy
```

Root compatibility wrappers also exist, so this still works:

```bash
python calibrate_eye_to_hand.py solve
```

## Robot Debug Commands

Observe current joint state:

```bash
sudo python debug_tools/robot_smoke_test.py observe
```

Move one joint by a small delta:

```bash
sudo python debug_tools/robot_smoke_test.py move-joint shoulder_pan.pos 2 --duration 0.5
```

Move home:

```bash
sudo python debug_tools/robot_smoke_test.py home --duration 3
```

Root compatibility wrappers also exist, so this still works:

```bash
sudo python robot_smoke_test.py observe
```

## Camera / Tag Debug Commands

RealSense AprilTag viewer:

```bash
python debug_tools/test_dual_tag.py
```

This tool is not part of the current IK runtime path, but it is useful for checking tag detection.

## Ctrl+C Cleanup

`ik_reference_demo.py` now catches Ctrl+C and attempts to release hardware before exiting:

```text
camera.stop()
bridge.disconnect()
```

`camera.py` also retries RealSense startup and waits briefly after stopping the pipeline. This reduces repeated `failed to set power state` errors after interrupted runs.

## Known Limitations

- Success is currently about 3 out of 5 runs in the latest manual testing.
- Motion is iterative and can still look abrupt.
- Gripper open/close is not controlled by the IK move command yet; it preserves the current gripper angle.
- If IK predicts a large FK error and `--allow-bad-prediction` is used, the arm may still move into a bad or overloaded posture.
- `Overload error` from a motor means the robot is mechanically overloaded or near a bad posture; stop and recover the arm before retrying.

## Git Policy

Tracked:

- current runtime source
- calibration/debug tool source
- `calibration.npy`
- `README.md`

Ignored:

- `archived_unused/`
- `.agents/`, `.agent/`, `.claude/`
- `skills/`, `skills-lock.json`
- `logs/`
- `__pycache__/`
- local notes other than `README.md`
