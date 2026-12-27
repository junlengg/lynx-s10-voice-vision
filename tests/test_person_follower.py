#!/usr/bin/env python3
import math
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

import person_follower as pf


CFG = pf.FollowConfig()


def make_cloud(target_range=2.6, target_bearing=0.0, extras=()):
    points = []
    for x in np.linspace(0.6, 2.8, 8):
        for y in np.linspace(-1.0, 1.0, 5):
            points.append((x, y, -0.07))
    # Ceiling returns near the robot must not look like collision obstacles.
    points.extend([(0.6, 0.0, 3.0), (0.7, 0.1, 3.1), (0.8, -0.1, 3.0)])
    if target_range is not None:
        for dr, da, z in [(0.0, 0.0, 0.2), (0.05, 0.005, 0.6),
                          (-0.04, -0.005, 1.0), (0.08, 0.0, 1.4),
                          (0.02, -0.008, 0.9)]:
            r = target_range + dr
            a = target_bearing + da
            points.append((r * math.cos(a), r * math.sin(a), z))
    points.extend(extras)
    return pf.LidarFrame(stamp=time.monotonic(),
                         points=np.asarray(points, dtype=np.float32))


def assessment(target_range=2.6, target_bearing=0.0, extras=()):
    return pf.assess_lidar(make_cloud(target_range, target_bearing, extras),
                           target_bearing if target_range is not None else None, CFG)


def target(stamp=None, bearing=0.0):
    return pf.TargetObservation(stamp=time.monotonic() if stamp is None else stamp,
                                bearing=bearing, confidence=0.8,
                                box=(100, 50, 200, 300))


class LidarGeometryTests(unittest.TestCase):
    def test_target_range_comes_from_lidar(self):
        measured = assessment(2.6)
        self.assertAlmostEqual(measured.target_range, 2.6, delta=0.15)
        self.assertAlmostEqual(measured.forward_clearance, 2.56, delta=0.15)

    def test_ground_and_ceiling_are_filtered(self):
        measured = assessment(2.6)
        self.assertGreater(measured.forward_clearance, 2.0)
        self.assertGreater(measured.near_clearance, 2.0)

    def test_target_is_not_removed_from_obstacles(self):
        measured = assessment(0.9)
        self.assertLess(measured.forward_clearance, 1.0)
        self.assertEqual(measured.reason, "obstacle_stop")

    def test_independent_forward_obstacle_vetoes_motion(self):
        obstacle = [(0.72, 0.0, 0.3), (0.75, 0.03, 0.6), (0.73, -0.03, 0.9)]
        measured = assessment(2.8, extras=obstacle)
        decision = pf.FollowPolicy(CFG, time.monotonic()).decide(
            target(), measured, time.monotonic())
        self.assertEqual(decision.reason, "obstacle_stop")
        self.assertEqual((decision.x, decision.yaw), (0.0, 0.0))

    def test_missing_target_range_is_not_a_clear_path(self):
        measured = assessment(None)
        decision = pf.FollowPolicy(CFG, time.monotonic()).decide(
            target(), measured, time.monotonic())
        self.assertEqual(decision.reason, "target_range_unavailable")
        self.assertEqual(decision.x, 0.0)

    def test_two_nearby_clusters_are_ambiguous(self):
        other = [(3.35, 0.0, 0.2), (3.37, 0.02, 0.7), (3.34, -0.02, 1.1)]
        measured = assessment(2.5, extras=other)
        self.assertEqual(measured.reason, "range_association_ambiguous")
        self.assertIsNone(measured.target_range)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.now = time.monotonic()
        self.policy = pf.FollowPolicy(CFG, self.now)

    def test_far_target_allows_slow_forward_motion(self):
        decision = self.policy.decide(target(self.now), assessment(2.8), self.now)
        self.assertEqual(decision.reason, "following")
        self.assertGreater(decision.x, 0.0)
        self.assertLessEqual(decision.x, CFG.max_x)

    def test_left_target_produces_left_curving_correction(self):
        decision = self.policy.decide(target(self.now, 0.15),
                                      assessment(2.8, 0.15), self.now)
        self.assertGreater(decision.x, 0.0)
        self.assertGreater(decision.yaw, 0.0)

    def test_deadband_holds_position_without_pivoting(self):
        decision = self.policy.decide(target(self.now), assessment(1.6), self.now)
        self.assertEqual(decision.reason, "holding_distance")
        self.assertEqual((decision.x, decision.yaw), (0.0, 0.0))

    def test_close_target_never_reverses_or_advances(self):
        measured = pf.LidarAssessment(stamp=self.now, target_range=1.1,
                                      target_bearing=0.0, forward_clearance=1.1,
                                      near_clearance=1.1)
        decision = self.policy.decide(target(self.now), measured, self.now)
        self.assertEqual(decision.reason, "target_too_close")
        self.assertEqual(decision.x, 0.0)

    def test_off_axis_target_stops_instead_of_pivoting(self):
        decision = self.policy.decide(target(self.now, 0.5),
                                      assessment(2.8, 0.5), self.now)
        self.assertEqual(decision.reason, "target_off_axis")
        self.assertEqual((decision.x, decision.yaw), (0.0, 0.0))

    def test_stale_lidar_ends_follow(self):
        measured = assessment(2.8)
        measured = pf.LidarAssessment(stamp=self.now - CFG.lidar_stale - 0.01,
                                      target_range=2.8, target_bearing=0.0)
        decision = self.policy.decide(target(self.now), measured, self.now)
        self.assertEqual(decision.reason, "lidar_stale")
        self.assertTrue(decision.end)
        self.assertEqual(decision.x, 0.0)

    def test_missing_lidar_waits_briefly_then_ends(self):
        empty = pf.LidarAssessment(stamp=0.0, reason="no_lidar")
        waiting = self.policy.decide(target(self.now), empty, self.now)
        self.assertEqual(waiting.reason, "lidar_waiting")
        self.assertFalse(waiting.end)
        self.assertEqual(waiting.x, 0.0)
        expired = pf.FollowPolicy(CFG, self.now - CFG.lidar_boot_grace - 0.1).decide(
            target(self.now), empty, self.now)
        self.assertEqual(expired.reason, "lidar_missing")
        self.assertTrue(expired.end)

    def test_stale_camera_ends_follow(self):
        decision = self.policy.decide(target(self.now - CFG.target_stale - 0.01),
                                      assessment(2.8), self.now)
        self.assertEqual(decision.reason, "camera_stale")
        self.assertTrue(decision.end)

    def test_fresh_target_loss_stops_then_times_out(self):
        measured = assessment(2.8)
        lost = pf.TargetObservation(stamp=self.now)
        first = self.policy.decide(lost, measured, self.now)
        self.assertEqual(first.reason, "target_lost")
        self.assertFalse(first.end)
        later = pf.FollowPolicy(CFG, self.now - CFG.target_loss_timeout - 0.1).decide(
            lost, measured, self.now)
        self.assertTrue(later.end)


class TrackerTests(unittest.TestCase):
    def test_multiple_initial_people_are_ambiguous(self):
        tracker = pf.TargetTracker(CFG)
        people = [(0.8, 10, 20, 100, 300), (0.7, 300, 20, 400, 300)]
        observed = tracker.update(people, 640, 360, time.monotonic())
        self.assertTrue(observed.ambiguous)
        self.assertIsNone(observed.bearing)

    def test_right_side_image_has_negative_bearing(self):
        tracker = pf.TargetTracker(CFG)
        observed = tracker.update([(0.8, 500, 20, 600, 300)], 640, 360,
                                  time.monotonic())
        self.assertLess(observed.bearing, 0.0)


class BoxGeometryTests(unittest.TestCase):
    def test_distance_equation_and_distance_to_move(self):
        observed = pf.TargetTracker(CFG).update(
            [(0.9, 220, 40, 420, 240)], 640, 360, time.monotonic())
        focal = 640 / (2 * math.tan(CFG.camera_hfov / 2))
        expected = focal * CFG.person_height / 200
        self.assertAlmostEqual(observed.box_range, expected)
        self.assertAlmostEqual(observed.distance_to_move,
                               max(0.0, expected - CFG.desired_range))
        self.assertAlmostEqual(observed.bearing, 0.0)
        self.assertAlmostEqual(observed.lateral_offset, 0.0)

    def test_measured_calibration_scale_overrides_person_height(self):
        cfg = replace(CFG, box_range_scale=900.0)
        observed = pf.TargetTracker(cfg).update(
            [(0.9, 220, 20, 420, 320)], 640, 360, time.monotonic())
        self.assertAlmostEqual(observed.box_range, 3.0)
        self.assertAlmostEqual(observed.distance_to_move, 1.4)

    def test_cropped_box_has_no_distance(self):
        observed = pf.TargetTracker(CFG).update(
            [(0.9, 220, 40, 420, 360)], 640, 360, time.monotonic())
        self.assertIsNone(observed.box_range)
        self.assertEqual(observed.box_range_reason, "box_truncated")

    def test_small_box_has_no_distance(self):
        observed = pf.TargetTracker(CFG).update(
            [(0.9, 300, 100, 340, 120)], 640, 360, time.monotonic())
        self.assertIsNone(observed.box_range)
        self.assertEqual(observed.box_range_reason, "box_too_small")

    def test_right_side_has_negative_lateral_offset(self):
        observed = pf.TargetTracker(CFG).update(
            [(0.9, 500, 20, 600, 300)], 640, 360, time.monotonic())
        self.assertLess(observed.bearing, 0.0)
        self.assertLess(observed.lateral_offset, 0.0)


class VisionOnlyTests(unittest.TestCase):
    def test_vision_only_cannot_enable_motion(self):
        with self.assertRaises(ValueError):
            pf.PersonFollower(dry_run=False, vision_only=True)

    def test_valid_estimate_always_has_zero_velocity(self):
        now = time.monotonic()
        cfg = replace(CFG, box_range_scale=900.0)
        observed = pf.TargetTracker(cfg).update(
            [(0.9, 220, 20, 420, 320)], 640, 360, now)
        decision = pf.FollowPolicy(cfg, now).decide_vision_only(observed, now)
        self.assertEqual(decision.reason, "vision_only_estimate")
        self.assertEqual((decision.x, decision.yaw), (0.0, 0.0))
        self.assertFalse(decision.end)

    def test_invalid_box_never_produces_motion(self):
        now = time.monotonic()
        observed = pf.TargetTracker(CFG).update(
            [(0.9, 220, 40, 420, 360)], 640, 360, now)
        decision = pf.FollowPolicy(CFG, now).decide_vision_only(observed, now)
        self.assertEqual(decision.reason, "box_truncated")
        self.assertEqual((decision.x, decision.yaw), (0.0, 0.0))

    def test_camera_startup_grace_then_stale_stop(self):
        now = time.monotonic()
        policy = pf.FollowPolicy(CFG, now)
        waiting = policy.decide_vision_only(None, now)
        self.assertEqual(waiting.reason, "camera_starting")
        self.assertFalse(waiting.end)
        expired = policy.decide_vision_only(None, now + CFG.camera_boot_grace + 0.1)
        self.assertEqual(expired.reason, "camera_stale")
        self.assertTrue(expired.end)
        self.assertEqual((expired.x, expired.yaw), (0.0, 0.0))


class FakeMotion:
    def __init__(self):
        self.state = SimpleNamespace(last_heartbeat=time.time(), motion_state=17)
        self.commands = []

    def send(self, msg_type, command, items):
        self.commands.append(dict(items))
        return len(self.commands)


class StopPathTests(unittest.TestCase):
    def test_stop_preempts_motion_and_sends_only_zero_frames(self):
        follower = pf.PersonFollower(dry_run=False)
        fake = FakeMotion()
        follower.motion = fake
        follower._send(0.2, 0.1)
        follower.stop("test_stop")
        follower._send(0.2, 0.1)
        self.assertEqual(len(fake.commands), 6)
        self.assertTrue(any(c["X"] for c in fake.commands[:1]))
        self.assertTrue(all(c["X"] == 0.0 and c["Yaw"] == 0.0
                            for c in fake.commands[1:]))

    def test_voice_intents(self):
        import wake_test
        self.assertEqual(wake_test.match_command("跟着我"), "follow_person")
        self.assertEqual(wake_test.match_command("follow me"), "follow_person")
        self.assertEqual(wake_test.match_command("停下"), "stop")
        self.assertEqual(wake_test.match_command("stop following"), "stop")


if __name__ == "__main__":
    unittest.main()
