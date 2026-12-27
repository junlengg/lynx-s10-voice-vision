#!/usr/bin/env python3
"""Conservative front-camera person following with an independent LiDAR veto.

Normal following keeps the person in the obstacle cloud and takes distance and
collision decisions from /LIDAR/POINTS. Bounding-box geometry is also estimated
for calibration and comparison. A separate vision-only diagnostic can log that
geometry without LiDAR, but is hard-restricted to dry-run and never sends motion.

Run the normal sensing-only check on the robot:
    source /opt/ros/jazzy/setup.bash
    python3 person_follower.py --dry-run --seconds 20

Run the vision-only diagnostic when LiDAR is unavailable:
    python3 person_follower.py --dry-run --vision-only --seconds 20
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


@dataclass(frozen=True)
class FollowConfig:
    desired_range: float = env_float("FOLLOW_DISTANCE", 1.6)
    start_range: float = env_float("FOLLOW_START_DISTANCE", 1.9)
    min_target_range: float = env_float("FOLLOW_MIN_TARGET_DISTANCE", 1.2)
    lidar_stale: float = env_float("FOLLOW_LIDAR_STALE", 0.45)
    lidar_boot_grace: float = env_float("FOLLOW_LIDAR_BOOT_GRACE", 2.0)
    target_stale: float = env_float("FOLLOW_TARGET_STALE", 0.7)
    camera_boot_grace: float = env_float("FOLLOW_CAMERA_BOOT_GRACE", 6.0)
    target_loss_timeout: float = env_float("FOLLOW_TARGET_LOSS", 1.0)
    camera_hfov: float = math.radians(env_float("FOLLOW_CAMERA_HFOV", 70.0))
    association_tolerance: float = math.radians(
        env_float("FOLLOW_ASSOCIATION_DEG", 10.0))
    max_bearing: float = math.radians(env_float("FOLLOW_MAX_BEARING_DEG", 24.0))
    max_x: float = env_float("FOLLOW_MAX_X", 0.20)
    max_yaw: float = env_float("FOLLOW_MAX_YAW", 0.22)
    stop_distance: float = env_float("FOLLOW_STOP_DISTANCE", 0.95)
    slow_distance: float = env_float("FOLLOW_SLOW_DISTANCE", 2.1)
    near_distance: float = env_float("FOLLOW_NEAR_DISTANCE", 0.70)
    corridor_half_width: float = env_float("FOLLOW_CORRIDOR_WIDTH", 0.42)
    ground_clearance: float = env_float("FOLLOW_GROUND_CLEARANCE", 0.08)
    max_obstacle_height: float = env_float("FOLLOW_OBSTACLE_HEIGHT", 1.8)
    person_height: float = env_float("FOLLOW_PERSON_HEIGHT", 1.65)
    # Zero derives scale from focal length and person height. A measured scale
    # can be supplied as FOLLOW_BOX_SCALE = known_range * box_height_pixels.
    box_range_scale: float = env_float("FOLLOW_BOX_SCALE", 0.0)
    min_box_height: float = env_float("FOLLOW_MIN_BOX_HEIGHT", 40.0)
    max_box_range: float = env_float("FOLLOW_MAX_BOX_RANGE", 8.0)


@dataclass(frozen=True)
class TargetObservation:
    stamp: float
    bearing: float | None = None
    confidence: float = 0.0
    box: tuple[float, float, float, float] | None = None
    ambiguous: bool = False
    box_range: float | None = None
    lateral_offset: float | None = None
    distance_to_move: float | None = None
    box_range_reason: str = "no_box"


@dataclass(frozen=True)
class LidarFrame:
    stamp: float
    points: np.ndarray


@dataclass(frozen=True)
class LidarAssessment:
    stamp: float
    target_range: float | None = None
    target_bearing: float | None = None
    forward_clearance: float = math.inf
    near_clearance: float = math.inf
    reason: str = ""


@dataclass(frozen=True)
class FollowDecision:
    x: float = 0.0
    yaw: float = 0.0
    reason: str = "stop"
    end: bool = False


@dataclass(frozen=True)
class BoxGeometry:
    bearing: float
    estimated_range: float | None = None
    lateral_offset: float | None = None
    distance_to_move: float | None = None
    reason: str = ""


def estimate_box_geometry(box, width: int, height: int,
                          config: FollowConfig) -> BoxGeometry:
    """Estimate relative position from a full, untruncated person box."""
    values = tuple(map(float, box))
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        raise ValueError("box must contain four finite coordinates")
    x1, y1, x2, y2 = values
    focal = width / (2.0 * math.tan(config.camera_hfov / 2.0))
    center_x = (x1 + x2) / 2.0
    bearing = -math.atan((center_x - width / 2.0) / focal)
    box_height = y2 - y1
    reason = ""
    if x2 <= x1 or box_height <= 0:
        reason = "box_invalid"
    elif (x1 <= 1.0 or y1 <= 1.0 or
          x2 >= width - 1.0 or y2 >= height - 1.0):
        reason = "box_truncated"
    elif box_height < config.min_box_height:
        reason = "box_too_small"
    if reason:
        return BoxGeometry(bearing=bearing, reason=reason)

    scale = config.box_range_scale
    if scale <= 0:
        scale = focal * config.person_height
    estimated_range = scale / box_height
    if not 0.2 <= estimated_range <= config.max_box_range:
        return BoxGeometry(bearing=bearing, reason="box_range_implausible")
    lateral_offset = estimated_range * math.tan(bearing)
    distance_to_move = max(0.0, estimated_range - config.desired_range)
    return BoxGeometry(bearing=bearing, estimated_range=estimated_range,
                       lateral_offset=lateral_offset,
                       distance_to_move=distance_to_move)


class TargetTracker:
    """Small motion-only tracker; ambiguous identity always produces a stop."""

    def __init__(self, config: FollowConfig):
        self.config = config
        self.previous: tuple[float, float, float, float] | None = None

    @staticmethod
    def iou(a, b) -> float:
        left, top = max(a[0], b[0]), max(a[1], b[1])
        right, bottom = min(a[2], b[2]), min(a[3], b[3])
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    def update(self, persons, width: int, height: int, stamp: float) -> TargetObservation:
        boxes = [tuple(map(float, p[1:5])) for p in persons]
        selected = None
        ambiguous = len(boxes) > 1
        if self.previous is None:
            if len(boxes) == 1:
                selected = 0
                ambiguous = False
        else:
            plausible = []
            for index, box in enumerate(boxes):
                overlap = self.iou(self.previous, box)
                old_cx = (self.previous[0] + self.previous[2]) / 2
                old_cy = (self.previous[1] + self.previous[3]) / 2
                new_cx = (box[0] + box[2]) / 2
                new_cy = (box[1] + box[3]) / 2
                close = (abs(new_cx - old_cx) < width * 0.22 and
                         abs(new_cy - old_cy) < height * 0.35)
                if overlap >= 0.03 or close:
                    plausible.append(index)
            if len(plausible) == 1:
                selected = plausible[0]
                ambiguous = False
            else:
                ambiguous = len(plausible) > 1
        if selected is None:
            return TargetObservation(stamp=stamp, ambiguous=ambiguous)
        box = boxes[selected]
        self.previous = box
        geometry = estimate_box_geometry(box, width, height, self.config)
        return TargetObservation(
            stamp=stamp, bearing=geometry.bearing,
            confidence=float(persons[selected][0]), box=box,
            box_range=geometry.estimated_range,
            lateral_offset=geometry.lateral_offset,
            distance_to_move=geometry.distance_to_move,
            box_range_reason=geometry.reason)


def obstacle_points(frame: LidarFrame, config: FollowConfig) -> np.ndarray:
    """Remove the locally estimated ground and high ceiling, not people."""
    points = frame.points
    if points.size == 0:
        return points.reshape(0, 3)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    horizontal = np.hypot(x, y)
    ground_sample = (x > 0) & (horizontal > 0.5) & (horizontal < 3.0)
    if np.count_nonzero(ground_sample) < 20:
        return points.reshape(0, 3)
    ground_z = float(np.percentile(z[ground_sample], 5))
    keep = ((z > ground_z + config.ground_clearance) &
            (z < ground_z + config.max_obstacle_height))
    return points[keep]


def assess_lidar(frame: LidarFrame | None, bearing: float | None,
                 config: FollowConfig) -> LidarAssessment:
    """Measure target range and safety clearances from the same complete cloud."""
    if frame is None:
        return LidarAssessment(stamp=0.0, reason="no_lidar")
    points = obstacle_points(frame, config)
    if points.size == 0:
        return LidarAssessment(stamp=frame.stamp, reason="no_obstacle_returns")
    x, y = points[:, 0], points[:, 1]
    ranges = np.hypot(x, y)
    angles = np.arctan2(y, x)
    forward = ((x > 0) &
               (np.abs(y) < config.corridor_half_width + np.maximum(x, 0) * 0.35))
    near = ranges < config.near_distance
    forward_clearance = (float(np.min(ranges[forward])) if np.any(forward)
                         else math.inf)
    near_clearance = float(np.min(ranges[near])) if np.any(near) else math.inf
    reason = ""
    if forward_clearance <= config.stop_distance:
        reason = "obstacle_stop"
    elif near_clearance <= config.near_distance:
        reason = "near_obstacle_stop"

    target_range = None
    target_bearing = None
    if bearing is not None:
        delta = (angles - bearing + math.pi) % (2 * math.pi) - math.pi
        wedge = ((np.abs(delta) <= config.association_tolerance) &
                 (x > 0) & (ranges > 0.35) & (ranges < 6.0))
        target_ranges = ranges[wedge]
        if np.count_nonzero(target_ranges) >= 3:
            nearest = float(np.min(target_ranges))
            cluster = wedge & (ranges <= nearest + 0.35)
            if np.count_nonzero(cluster) >= 3:
                # A second nearby cluster in the same wedge makes association
                # ambiguous. We stop rather than guessing which one is the person.
                beyond = target_ranges[target_ranges > nearest + 0.60]
                if beyond.size and float(np.min(beyond)) < nearest + 1.20:
                    reason = reason or "range_association_ambiguous"
                else:
                    cluster_ranges = ranges[cluster]
                    target_range = float(np.percentile(cluster_ranges, 10))
                    target_bearing = float(np.median(angles[cluster]))
    return LidarAssessment(stamp=frame.stamp, target_range=target_range,
                           target_bearing=target_bearing,
                           forward_clearance=forward_clearance,
                           near_clearance=near_clearance, reason=reason)


class FollowPolicy:
    def __init__(self, config: FollowConfig, started_at: float):
        self.config = config
        self.started_at = started_at
        self.last_good: float | None = None

    def _lost(self, now: float, reason: str) -> FollowDecision:
        last = self.last_good if self.last_good is not None else self.started_at
        return FollowDecision(reason=reason, end=now - last > self.config.target_loss_timeout)

    def decide(self, target: TargetObservation | None, lidar: LidarAssessment,
               now: float) -> FollowDecision:
        cfg = self.config
        if not lidar.stamp:
            # The first cloud takes a moment to arrive; stay still while
            # waiting, but abandon follow promptly if it never shows up.
            waiting = now - self.started_at <= cfg.lidar_boot_grace
            return FollowDecision(reason="lidar_waiting" if waiting else "lidar_missing",
                                  end=not waiting)
        if now - lidar.stamp > cfg.lidar_stale:
            return FollowDecision(reason="lidar_stale", end=True)
        if lidar.reason in ("obstacle_stop", "near_obstacle_stop"):
            return FollowDecision(reason=lidar.reason)
        if target is None or now - target.stamp > cfg.target_stale:
            return FollowDecision(reason="camera_stale", end=True)
        if target.bearing is None:
            return self._lost(now, "target_ambiguous" if target.ambiguous else "target_lost")
        if lidar.reason == "range_association_ambiguous":
            return self._lost(now, lidar.reason)
        if lidar.target_range is None or lidar.target_bearing is None:
            return self._lost(now, "target_range_unavailable")

        self.last_good = now
        bearing = lidar.target_bearing
        distance = lidar.target_range
        if abs(bearing) > cfg.max_bearing:
            return FollowDecision(reason="target_off_axis")
        if distance < cfg.min_target_range:
            return FollowDecision(reason="target_too_close")
        if distance <= cfg.start_range:
            return FollowDecision(reason="holding_distance")

        x = min(cfg.max_x, max(0.06, (distance - cfg.desired_range) * 0.20))
        if lidar.forward_clearance < cfg.slow_distance:
            scale = ((lidar.forward_clearance - cfg.stop_distance) /
                     (cfg.slow_distance - cfg.stop_distance))
            x *= max(0.0, min(1.0, scale))
        if x < 0.02:
            return FollowDecision(reason="obstacle_slow_stop")
        yaw = max(-cfg.max_yaw, min(cfg.max_yaw, bearing * 0.8))
        return FollowDecision(x=x, yaw=yaw, reason="following")

    def decide_vision_only(self, target: TargetObservation | None,
                           now: float) -> FollowDecision:
        """Diagnostic states only; every return value has zero velocity."""
        cfg = self.config
        if target is None:
            waiting = now - self.started_at <= cfg.camera_boot_grace
            return FollowDecision(reason="camera_starting" if waiting else "camera_stale",
                                  end=not waiting)
        if now - target.stamp > cfg.target_stale:
            return FollowDecision(reason="camera_stale", end=True)
        if target.bearing is None:
            return FollowDecision(
                reason="target_ambiguous" if target.ambiguous else "target_lost")
        if target.box_range is None:
            return FollowDecision(reason=target.box_range_reason or "box_range_unavailable")
        if abs(target.bearing) > cfg.max_bearing:
            return FollowDecision(reason="target_off_axis")
        if target.box_range < cfg.min_target_range:
            return FollowDecision(reason="target_too_close")
        reason = ("vision_only_holding" if target.box_range <= cfg.desired_range
                  else "vision_only_estimate")
        return FollowDecision(reason=reason)


class LidarMonitor:
    """Fast PointCloud2 parser; repeated sensor headers do not refresh freshness."""

    def __init__(self, node, topic: str):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2

        self.lock = threading.Lock()
        self.latest: LidarFrame | None = None
        self.last_header = None
        self.subscription = node.create_subscription(
            PointCloud2, topic, self._on_points, qos_profile_sensor_data)

    def _on_points(self, msg) -> None:
        header = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if header == self.last_header:
            return
        offsets = {}
        for field in msg.fields:
            if field.name in ("x", "y", "z"):
                if field.datatype != 7 or field.count != 1:
                    raise ValueError("LiDAR xyz fields must be float32")
                offsets[field.name] = field.offset
        if set(offsets) != {"x", "y", "z"}:
            raise ValueError("LiDAR cloud has no xyz fields")
        dtype = np.dtype({"names": ["x", "y", "z"],
                          "formats": ["<f4", "<f4", "<f4"],
                          "offsets": [offsets["x"], offsets["y"], offsets["z"]],
                          "itemsize": msg.point_step})
        raw = np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)
        finite = np.isfinite(raw["x"]) & np.isfinite(raw["y"]) & np.isfinite(raw["z"])
        points = np.column_stack((raw["x"][finite], raw["y"][finite],
                                  raw["z"][finite])).copy()
        self.last_header = header
        with self.lock:
            self.latest = LidarFrame(stamp=time.monotonic(), points=points)

    def frame(self) -> LidarFrame | None:
        with self.lock:
            return self.latest


class PersonFollower:
    """Asynchronous camera, LiDAR and 20 Hz motion-control workers."""

    def __init__(self, motion_provider=None, scanner=None, dry_run: bool = True,
                 config: FollowConfig | None = None, vision_only: bool = False):
        if vision_only and not dry_run:
            raise ValueError("vision-only mode is restricted to dry-run")
        self.motion_provider = motion_provider
        self.scanner = scanner
        self._owns_scanner = scanner is None
        self.dry_run = dry_run
        self.vision_only = vision_only
        self.config = config or FollowConfig()
        self.motion = None
        self.camera = None
        self.node = None
        self.context = None
        self.executor = None
        self.lidar = None
        self.tracker = None
        self.policy = None
        self.observation = None
        self.observation_lock = threading.Lock()
        self.motion_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.active = False
        self.reason = "idle"
        self.control_thread = None
        self.vision_thread = None
        self.spin_thread = None
        self.last_log = 0.0
        self.enable_at = 0.0

    def start(self, enable_at: float = 0.0) -> None:
        with self.state_lock:
            if self.active:
                raise RuntimeError("follower is already active or stopping")
            self.active = True
        try:
            self.enable_at = enable_at
            self._start()
        except Exception:
            self.active = False
            self.stop_event.set()
            self._cleanup()
            raise

    def _start(self) -> None:
        if not self.dry_run:
            if self.motion_provider is None:
                raise RuntimeError("no motion session provider")
            self.motion = self.motion_provider()
            if self.motion is None:
                raise RuntimeError("motion link unavailable")
            if self.motion.state.motion_state != 17:
                raise RuntimeError("robot must be standing in walkable mode first")
        now = time.monotonic()
        self.stop_event.clear()
        self.reason = "starting"
        self.tracker = TargetTracker(self.config)
        with self.observation_lock:
            self.observation = None

        if self.scanner is None:
            sys.path.insert(0, str(HERE))
            import scan_cameras as sc
            self.scanner = sc.Scanner(order=[sc.CAMERAS[0]]).start()
        self.camera = self.scanner.front

        if not self.vision_only:
            import rclpy
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            self._rclpy = rclpy
            self.context = Context()
            rclpy.init(context=self.context)
            self.node = Node("s10_person_follower", context=self.context)
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(self.node)
            self.lidar = LidarMonitor(self.node, os.environ.get(
                "FOLLOW_LIDAR_TOPIC", "/LIDAR/POINTS"))
            # Camera/ONNX startup can hold the GIL long enough to miss the boot
            # grace window. Confirm the safety sensor is live before any worker
            # starts, so a slow camera can never masquerade as a missing LiDAR.
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and self.lidar.frame() is None:
                self.executor.spin_once(timeout_sec=0.1)
            if self.lidar.frame() is None:
                raise RuntimeError("LiDAR not publishing; check the sensor board")
            self.spin_thread = threading.Thread(target=self._spin, daemon=True)
        self.policy = FollowPolicy(self.config, time.monotonic())
        self.control_thread = threading.Thread(target=self._control, daemon=True)
        self.vision_thread = threading.Thread(target=self._vision, daemon=True)
        self.camera.start()
        if self.spin_thread is not None:
            self.spin_thread.start()
        self.control_thread.start()
        self.vision_thread.start()
        print(f"[follow] started dry_run={self.dry_run} "
              f"vision_only={self.vision_only} (no in-place rotation)", flush=True)

    def _spin(self) -> None:
        try:
            while not self.stop_event.is_set():
                self.executor.spin_once(timeout_sec=0.05)
        except Exception as exc:
            if not self.stop_event.is_set():
                self.reason = f"lidar_error:{type(exc).__name__}"
                print(f"[follow] LiDAR worker failed: {exc}", flush=True)
                self.stop_event.set()

    def _vision(self) -> None:
        import vision_detect as vd
        last_frame = None
        try:
            while not self.stop_event.is_set():
                frame = self.camera.latest()
                if frame is None or frame is last_frame:
                    self.stop_event.wait(0.03)
                    continue
                last_frame = frame
                out, r, left, top = self.scanner.backend.infer(frame)
                detections = vd.postprocess(out, r, left, top, frame.shape,
                                            vd.CONF_THRES, vd.IOU_THRES)
                persons = [(score, x1, y1, x2, y2) for name, score, x1, y1, x2, y2
                           in detections if name == "person"]
                observation = self.tracker.update(persons, frame.shape[1], frame.shape[0],
                                                  time.monotonic())
                with self.observation_lock:
                    self.observation = observation
        except Exception as exc:
            self.reason = f"vision_error:{type(exc).__name__}"
            print(f"[follow] vision worker failed: {exc}", flush=True)
            self.stop_event.set()

    def _control(self) -> None:
        try:
            while not self.stop_event.wait(0.05):
                with self.observation_lock:
                    target = self.observation
                now = time.monotonic()
                if self.vision_only:
                    assessment = LidarAssessment(stamp=now, reason="vision_only")
                    decision = self.policy.decide_vision_only(target, now)
                else:
                    assessment = assess_lidar(self.lidar.frame(),
                                              target.bearing if target else None,
                                              self.config)
                    decision = self.policy.decide(target, assessment, now)
                if now - self.last_log >= 1.0 or decision.reason != self.reason:
                    self.last_log = now
                    self.reason = decision.reason
                    box_range = target.box_range if target else None
                    if self.vision_only:
                        bearing = (math.degrees(target.bearing)
                                   if target and target.bearing is not None else None)
                        box_height = (target.box[3] - target.box[1]
                                      if target and target.box else None)
                        print(f"[follow] {decision.reason} x=0.00 yaw=0.00 "
                              f"box={_fmt(box_range)} box_h={_fmt(box_height)} "
                              f"move={_fmt(target.distance_to_move if target else None)} "
                              f"lateral={_fmt(target.lateral_offset if target else None)} "
                              f"bearing_deg={_fmt(bearing)} "
                              f"box_status={target.box_range_reason or 'ok' if target else 'no_target'}",
                              flush=True)
                    else:
                        delta = (box_range - assessment.target_range
                                 if box_range is not None and
                                 assessment.target_range is not None else None)
                        print(f"[follow] {decision.reason} x={decision.x:.2f} "
                              f"yaw={decision.yaw:.2f} target={_fmt(assessment.target_range)} "
                              f"box={_fmt(box_range)} box_delta={_fmt(delta)} "
                              f"forward={_fmt(assessment.forward_clearance)} "
                              f"near={_fmt(assessment.near_clearance)}", flush=True)
                if decision.end:
                    self.stop_event.set()
                    break
                if time.monotonic() < self.enable_at:
                    self._send(0.0, 0.0)
                    continue
                self._send(decision.x, decision.yaw)
        except Exception as exc:
            self.reason = f"control_error:{type(exc).__name__}"
            print(f"[follow] control worker failed: {exc}", flush=True)
            self.stop_event.set()
        finally:
            self._zero()
            self._cleanup()
            self.active = False

    def _send(self, x: float, yaw: float) -> None:
        if self.dry_run or self.motion is None:
            return
        with self.motion_lock:
            if self.stop_event.is_set() and (x or yaw):
                return
            if ((x or yaw) and
                    (time.time() - self.motion.state.last_heartbeat > 2.0 or
                     self.motion.state.motion_state != 17)):
                self.reason = "motion_state_stale"
                self.stop_event.set()
                x = yaw = 0.0
            items = {"X": float(x), "Y": 0.0, "Z": 0.0, "Roll": 0.0,
                     "Pitch": 0.0, "Yaw": float(yaw)}
            import motion_client as mc
            if self.motion.send(mc.TYPE_MOTION, mc.CMD_AXIS, items) is None:
                self.reason = "motion_send_failed"
                self.stop_event.set()

    def _zero(self) -> None:
        if self.dry_run or self.motion is None:
            return
        import motion_client as mc
        items = {"X": 0.0, "Y": 0.0, "Z": 0.0, "Roll": 0.0,
                 "Pitch": 0.0, "Yaw": 0.0}
        with self.motion_lock:
            for _ in range(5):
                self.motion.send(mc.TYPE_MOTION, mc.CMD_AXIS, items)
                time.sleep(0.02)

    def stop(self, reason: str = "voice_stop") -> None:
        self.reason = reason
        self.stop_event.set()
        self._zero()

    def wait(self, timeout: float = 3.0) -> None:
        thread = self.control_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def _cleanup(self) -> None:
        if self.camera is not None and self._owns_scanner:
            self.camera.stop()
        if (self.vision_thread is not None and
                self.vision_thread is not threading.current_thread()):
            self.vision_thread.join(timeout=1.5)
        if self.executor is not None:
            try:
                self.executor.shutdown()
            except Exception:
                pass
        if self.spin_thread is not None and self.spin_thread is not threading.current_thread():
            self.spin_thread.join(timeout=1.0)
        if self.node is not None:
            try:
                self.node.destroy_node()
            except Exception:
                pass
        if self.context is not None:
            try:
                self._rclpy.shutdown(context=self.context)
            except Exception:
                pass
        self.node = None
        self.context = None
        self.executor = None
        self.lidar = None


def _fmt(value: float | None) -> str:
    return "-" if value is None or math.isinf(value) else f"{value:.2f}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="sense and log commands without sending motion")
    parser.add_argument("--vision-only", action="store_true",
                        help="log box geometry without LiDAR; dry-run only")
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="stop after this many seconds (0 = Ctrl-C)")
    args = parser.parse_args(argv)
    if not args.dry_run:
        parser.error("standalone mode is sensing-only; use --dry-run")
    follower = PersonFollower(dry_run=True, vision_only=args.vision_only)
    try:
        follower.start()
        if args.seconds:
            time.sleep(args.seconds)
        else:
            while follower.active:
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        follower.stop("check_complete")
        follower.wait()
    print(f"[follow] finished reason={follower.reason}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
