#!/usr/bin/env python3
"""Turn the S10 body by a target angle, closed-loop on the IMU heading.

The motion API only takes a *normalised* yaw velocity (-1..1), not rad/s, so a
precise 90 degree turn cannot be commanded open-loop.  This script sends short
yaw pulses and reads the heading back from /IMU (or /ODOM, whichever publishes)
until the accumulated angle is inside the tolerance.

Requires ROS 2 jazzy to be sourced (rclpy + nav_msgs) and the robot to be in
the walkable RL stance (MotionState 17) -- the caller stands it up first.

Usage:
    python3 turn_deg.py 90          # 90 deg to the left  (counter-clockwise)
    python3 turn_deg.py -90         # 90 deg to the right (clockwise)
    python3 turn_deg.py 180 --speed 0.5
    python3 turn_deg.py --read      # print the current yaw and exit
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import motion_client as mc                      # noqa: E402

ROBOT_IP = os.environ.get("ROBOT_IP", "192.0.2.10")  # set ROBOT_IP
TOL_DEG = float(os.environ.get("TURN_TOL", "6"))
TIMEOUT = float(os.environ.get("TURN_TIMEOUT", "20"))
WALKABLE = mc.MOTION_RL                         # 17

EXIT_OK = 0
EXIT_NOT_STANDING = 3
EXIT_NO_ROTATION = 4
EXIT_TIMEOUT = 5


def wrap(rad: float) -> float:
    """Shortest signed representation of an angle, in (-pi, pi]."""
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


class YawSource:
    """Heading from /IMU, or /ODOM when that is the one publishing.

    /ODOM only streams while the localisation stack is running (it is silent
    when the robot is idle), whereas /IMU runs at 200 Hz all the time, so the
    first topic to deliver a message wins and is used for the whole run.  Both
    carry the same gravity-aligned body heading, and only a delta is used.
    """

    def __init__(self) -> None:
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Imu

        self._rclpy = rclpy
        rclpy.init()
        self.node = rclpy.create_node("s10_turn_deg")
        self.yaw: float | None = None
        self.topic: str | None = None
        # The vendor publishes best-effort; a reliable subscriber would match
        # the topic but receive nothing.
        qos = qos_profile_sensor_data
        self.node.create_subscription(Imu, "/IMU", self._on_imu, qos)
        self.node.create_subscription(Odometry, "/ODOM", self._on_odom, qos)

    def _accept(self, msg, topic: str, q) -> None:
        if self.topic is None:
            self.topic = topic
            print("[turn] yaw source = %s" % topic, flush=True)
        if self.topic != topic:
            return
        self.yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

    def _on_imu(self, msg) -> None:
        self._accept(msg, "/IMU", msg.orientation)

    def _on_odom(self, msg) -> None:
        self._accept(msg, "/ODOM", msg.pose.pose.orientation)

    def spin(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self._rclpy.spin_once(self.node, timeout_sec=0.02)

    def wait(self, timeout: float = 10.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.spin(0.05)
            if self.yaw is not None:
                return True
        return False

    def close(self) -> None:
        try:
            self.node.destroy_node()
            self._rclpy.shutdown()
        except Exception:
            pass


def pulse(client, yaw_src: YawSource, command: float, seconds: float) -> float:
    """Send one yaw pulse, settle, and return the signed heading change (deg)."""
    before = yaw_src.yaw
    client.move(0.0, 0.0, command, seconds)
    yaw_src.spin(0.35)                          # let the estimate settle
    after = yaw_src.yaw
    if before is None or after is None:
        return 0.0
    return math.degrees(wrap(after - before))


def turn(client, yaw_src: YawSource, target_deg: float, speed: float) -> int:
    start = yaw_src.yaw
    target = start + math.radians(target_deg)
    print("[turn] start=%.1f deg target=%+.0f deg"
          % (math.degrees(start), target_deg), flush=True)

    deadline = time.monotonic() + TIMEOUT
    moved = 0.0
    zero_pulses = 0
    while time.monotonic() < deadline:
        yaw_src.spin(0.05)
        err = wrap(target - yaw_src.yaw)         # positive = turn left
        if abs(math.degrees(err)) <= TOL_DEG:
            print("[turn] done residual=%.1f deg" % math.degrees(err), flush=True)
            return EXIT_OK
        # Slow down and shorten the pulse near the target so we cannot
        # overshoot by more than a couple of degrees.
        command = math.copysign(min(speed, max(0.25, abs(err) * 1.2)), err)
        seconds = min(0.40, max(0.12, abs(err) * 0.9))
        delta = pulse(client, yaw_src, command, seconds)
        moved += delta
        print("[turn] err=%+6.1f cmd=%+.2f %.2fs -> %+5.1f deg"
              % (math.degrees(err), command, seconds, delta), flush=True)
        if abs(delta) < 0.5:
            zero_pulses += 1
            if zero_pulses >= 4:
                print("[turn] no rotation despite yaw commands "
                      "(%d pulses, total %+.1f deg)" % (zero_pulses, moved),
                      flush=True)
                return EXIT_NO_ROTATION
        else:
            zero_pulses = 0
    print("[turn] timeout, moved %+.1f of %+.0f deg" % (moved, target_deg),
          flush=True)
    return EXIT_TIMEOUT


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("degrees", nargs="?", type=float, default=0.0,
                    help="signed angle; positive turns left (CCW)")
    ap.add_argument("--speed", type=float, default=0.6,
                    help="maximum normalized yaw command (default 0.6)")
    ap.add_argument("--read", action="store_true",
                    help="print the current heading and exit")
    args = ap.parse_args(argv)

    yaw_src = YawSource()
    try:
        if not yaw_src.wait(10.0):
            print("[turn] no /IMU or /ODOM message within 10 s", flush=True)
            return EXIT_TIMEOUT
        if args.read:
            print("[turn] yaw=%.1f deg" % math.degrees(yaw_src.yaw), flush=True)
            return EXIT_OK

        client = mc.MotionClient(ip=ROBOT_IP)
        try:
            if not client.connect() or not client.wait_registered(6):
                print("[turn] motion link down: %s" % client.state.error,
                      flush=True)
                return EXIT_NOT_STANDING
            client.settle(1.0)
            # Poll for WALKABLE (17) — the caller may have just issued a stand
            # command and state transitions arrive asynchronously on a new UDP
            # subscription.  Wait up to 10 s before giving up.
            deadline = time.time() + 10.0
            while time.time() < deadline:
                if client.state.motion_state == WALKABLE:
                    break
                time.sleep(0.3)
            else:
                # A second MotionClient can briefly subscribe with state 0 even
                # while the persistent caller session already sees state 17.
                if os.environ.get("S10_CONFIRMED_STATE") == str(WALKABLE):
                    print("[turn] fresh session state=%s; persistent session "
                          "confirmed state=%d, proceeding"
                          % (client.state.motion_state, WALKABLE), flush=True)
                else:
                    print("[turn] refusing: motion_state=%s (need %d)"
                          % (client.state.motion_state, WALKABLE), flush=True)
                    return EXIT_NOT_STANDING
            return turn(client, yaw_src, args.degrees, args.speed)
        finally:
            client.close()
    finally:
        yaw_src.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
