#!/usr/bin/env python3
"""
SO-100 smoke test.

Use this before visual servoing to verify direct joint control works without
camera, tags, or HTTP server code in the loop.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from so100_control import (
    DEFAULT_EASING,
    DEFAULT_MOVE_RATE_HZ,
    DEFAULT_PORT,
    DEFAULT_ROBOT_ID,
    JOINT_LIMITS_DEG,
    SO100Controller,
)


def print_json(data):
    print(json.dumps(data, ensure_ascii=False, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="SO-100 direct-control smoke test")
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--robot-id", default=DEFAULT_ROBOT_ID)

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("observe", help="Print current robot observation")

    home = subparsers.add_parser("home", help="Move robot to HOME_ACTION")
    home.add_argument("--duration", type=float, default=3.0)
    home.add_argument("--move-rate-hz", type=float, default=DEFAULT_MOVE_RATE_HZ)
    home.add_argument("--easing", choices=["smoothstep", "linear"], default=DEFAULT_EASING)

    move_joint = subparsers.add_parser("move-joint", help="Move one joint by a small delta in degrees")
    move_joint.add_argument("joint", choices=sorted(JOINT_LIMITS_DEG.keys()))
    move_joint.add_argument("delta_deg", type=float)
    move_joint.add_argument("--duration", type=float, default=0.5)
    move_joint.add_argument("--move-rate-hz", type=float, default=DEFAULT_MOVE_RATE_HZ)
    move_joint.add_argument("--easing", choices=["smoothstep", "linear"], default=DEFAULT_EASING)
    move_joint.add_argument(
        "--max-delta",
        type=float,
        default=3.0,
        help="Safety limit for absolute delta degrees",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    controller = SO100Controller(port=args.port, robot_id=args.robot_id)

    try:
        controller.connect()

        if args.command == "observe":
            print_json(controller.get_observation())
            return

        if args.command == "home":
            print_json(controller.home(duration=args.duration, hz=args.move_rate_hz, easing=args.easing))
            return

        if args.command == "move-joint":
            if abs(args.delta_deg) > abs(args.max_delta):
                raise ValueError(
                    f"delta {args.delta_deg} exceeds safety limit ±{abs(args.max_delta)} deg; "
                    "pass a smaller delta or raise --max-delta explicitly"
                )

            before = controller.get_observation()
            after = controller.move_delta(
                {args.joint: args.delta_deg},
                duration=args.duration,
                hz=args.move_rate_hz,
                easing=args.easing,
            )
            print_json({
                "joint": args.joint,
                "delta_deg": args.delta_deg,
                "before": before,
                "after": after,
            })
            return

        raise ValueError(f"unknown command: {args.command}")
    finally:
        controller.disconnect()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
