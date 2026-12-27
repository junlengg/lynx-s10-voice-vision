# Person-following safety design

The rule: **if the robot is not sure, it does not move.**

- The **camera decides who** to follow (identity), never how close it is safe to get.
- The **LiDAR decides whether it is safe to move** and how far away the target is.
- Missing data, stale data, disagreement or ambiguity all produce zero velocity.

## Motion is allowed only when all of these hold

1. One person is selected, with an unambiguous match to the previous frame.
2. Their range comes from LiDAR returns inside the camera's bearing cone.
3. Nothing is in the forward corridor closer than 0.95 m.
4. Nothing at all is within 0.70 m.
5. The latest LiDAR frame is younger than 0.45 s, and the camera observation younger than 0.7 s.
6. The robot is standing in its walkable state and the motion heartbeat is fresh.
7. No stop has been requested.

Losing the target for more than 1 s ends following.

## Design choices

| Choice | Reason |
|---|---|
| The followed person stays in the obstacle cloud | Removing them is the classic way a follower walks into the person it follows |
| Forward and curving motion only | LiDAR covered only ~180° forward, so turning in place would enter a blind arc |
| Box size is never used as a collision sensor | It changes with pose, clothing and detection jitter |
| Dry-run by default | The office had furniture within 0.3 m |
| Vision-only mode is hard-restricted to dry-run | The test robot's LiDAR was broken |
| Controlled zero-velocity frames to stop following | Joint damping is kept for the separate emergency-style stop |

## Evidence

- 28 unit tests: geometry, ground and ceiling filtering, ambiguous targets,
  stale and missing sensors, target loss, forward-only motion, stop preempting motion.
- Sensing-only run on the robot: detected a real obstacle at 0.24 m and held zero velocity.
- Physical stop test passed under supervision.
- Bounded tracking run: two forward pulses, then it cancelled the rest when a
  second person appeared.
- **Not tested:** a spoken stop while moving continuously, because continuous
  following was never enabled.
