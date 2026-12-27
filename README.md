# Lynx S10: onboard voice + vision control

Voice commands, offline Q&A, camera-based person search and a supervised
person-following prototype for the DEEP Robotics Lynx S10 (山猫) quadruped.
Everything runs on the robot's own board: no laptop and no remote controller.

<p align="center"><img src="docs/lynx-s10-demo.gif" width="240" alt="Voice command: the S10 finds a person and turns to face him"></p>

Built during a 10-week robotics software internship at DEEP Robotics,
Hangzhou (Oct–Dec 2026). Not affiliated with or endorsed by DEEP Robotics.
No vendor SDK, documentation, binaries or models are included.

> **Status: supervised prototype.** Voice control, Q&A, person search and
> closed-loop turning work on the robot. Following is limited to short,
> supervised steps. Continuous autonomous following is **off by default**
> and was never enabled. See [Limits](#limits).

## What it does

| Capability | How |
|---|---|
| Bilingual (Chinese/English) voice commands: stand, sit, stop, greet | Streaming sherpa-onnx ASR on the robot, regex intent matching, local TTS |
| "Stop" always wins | Stop is checked before every other intent; open questions are checked last |
| Offline Q&A | Qwen2.5-1.5B (Q4) via llama.cpp on the CPU, pinned to the fast cores, with a load watchdog and fallback replies |
| Find a person | YOLOv8n (ONNX, CPU) over the 4 RTSP cameras; says which side they are on |
| Turn to face them | Closed loop: yaw commands over the robot's UDP motion interface, heading feedback from `/IMU` (or `/ODOM`) over ROS 2 |
| Person following (prototype) | Camera picks *who*, LiDAR decides *whether it is safe*; any uncertainty means zero velocity |

## Architecture

```
mic (vendor audio socket)
  -> streaming ASR (sherpa-onnx)
  -> intent matcher   stop > motion > find/follow > greet > open question
       |-- motion  -> motion_client.py  (UDP, 1 Hz heartbeat)
       |-- find    -> scan_cameras.py -> vision_detect.py (YOLOv8n) -> turn_deg.py (IMU over ROS 2)
       |-- follow  -> person_follower.py (dry-run by default)
       '-- question-> llama.cpp subprocess (cores 4-7) -> answer
  -> local TTS -> robot speaker
```

| File | Role |
|---|---|
| `s10/wake_test.py` | Voice service: audio, ASR/TTS process management, intents, Q&A |
| `s10/motion_client.py` | Motion client: session, heartbeat, stand/sit/stop, normalised moves |
| `s10/turn_deg.py` | IMU/ODOM closed-loop turn by a signed angle |
| `s10/scan_cameras.py`, `s10/vision_detect.py` | 4-camera scan, ONNX person detection and post-processing |
| `s10/person_follower.py` | Target tracking, box-geometry range/bearing, LiDAR veto, follow policy |
| `tests/test_person_follower.py` | 28 unit tests for the follower's geometry and safety rules |
| `tools/convert_rknn.py` | ONNX to RKNN for the RK3576 NPU (built, but blocked by a missing kernel driver) |

## Results

Measured on the robot. Single runs and rough samples are labelled as such.

| Metric | Result |
|---|---|
| Voice-to-motion latency (end of speech to robot moving) | ~3.5 s -> ~1.5 s ([how](docs/latency.md)) |
| Turn to face a person | One verified +90° run, 4.9° residual (tolerance 6°) |
| LLM generation, core pinning | 1.6 -> 2.8 tokens/s (+75%) |
| Offline Q&A end to end | ~35–50 s per answer (cold start per query) |
| YOLOv8n on CPU | ~0.2–0.3 s per frame |
| Supervised forward step | `X=0.25` for 0.4 s ≈ 5 cm (one rough sample) |
| Bounded tracking run | 2 pulses, then aborted itself when a second person appeared |
| Unit tests | 28/28 passing (CI runs them without a robot) |

## Limits

- The test robot's LiDAR was broken, so collision sensing while moving was
  never validated and continuous following stays disabled.
- Distance comes from bounding-box height (assumes a 1.65 m standing person,
  70° FOV). It is uncalibrated and is used as a diagnostic, not a safety sensor.
- Motion is calibrated from a single rough sample.
- Q&A is slow (~50 s) because the model is loaded per query; a resident
  `llama-server` would cut this.
- The vendor's target-tracking package was not installed on the robot, so the
  documented follow-target API could not be used.

Safety design and test coverage: [docs/safety.md](docs/safety.md).

## Running

Tests (no robot needed):

```bash
pip install numpy
PYTHONPATH=s10 python -m unittest discover -s tests -v
```

On a robot, set the motion host first. Nothing moves unless you ask it to,
and following stays in dry-run (`FOLLOW_DRY_RUN=1`):

```bash
./scripts/fetch_assets.sh            # on a laptop with internet: ASR/TTS runtime and models
./scripts/deploy.sh user@<robot-host>
scp -r s10 user@<robot-host>:/var/opt/robot/data/voice-ctl/   # the code itself
# on the robot, from /var/opt/robot/data/voice-ctl:
export ROBOT_IP=<motion-host-ip>
python3 s10/wake_test.py -v --no-motion
```

## Credits

Internship team: Zhu Chenghao, Preetika Magendrakumar, Poh Jun Leng.
The S10 software in this repository was written by Poh Jun Leng.
Licensed under MIT (see `LICENSE`).
