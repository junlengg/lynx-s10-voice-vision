#!/usr/bin/env python3
"""Scan the four body cameras in clockwise order and report the first person.

No body motion is involved: the robot stays put and we look through its front,
right, rear and left cameras until one of them sees a person.

Two constraints shape this file:

* ``cv2.VideoCapture`` cannot be used.  The vendor cameras emit a corrupt frame
  every few seconds and OpenCV's RTSP backend then fails permanently, whereas
  ffmpeg skips the bad frame and carries on.
* Decoding all four streams continuously costs about half a core, which makes
  YOLO inference six times slower on this two-core robot.  Every camera is
  therefore opened, read once and closed before the next camera is checked.

    python3 scan_cameras.py                 # one sweep, print which camera
    python3 scan_cameras.py --loop          # keep sweeping
    python3 scan_cameras.py --order front,left,rear,right
"""
import argparse
import os
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vision_detect as vd                                    # model + postprocess

RTSP = os.environ.get("RTSP_BASE", "rtsp://127.0.0.1:8554")

# clockwise, starting at the front (as seen from above)
CAMERAS = [
    ("front", "video4", False),
    ("right", "video6", False),
    ("rear",  "video0", False),
    ("left",  "video2", True),      # sensor is mounted upside down
]

CONF = float(os.environ.get("YOLO_CONF", "0.35"))
WIDTH = int(os.environ.get("CAM_WIDTH", "640"))
HEIGHT = int(os.environ.get("CAM_HEIGHT", "360"))
FPS = int(os.environ.get("CAM_FPS", "15"))
# A frame older than this means the stream is down, not just quiet.
STALE_SEC = float(os.environ.get("CAM_STALE_SEC", "2.0"))


class CamStream:
    """One ffmpeg reader that keeps the newest frame available."""

    def __init__(self, name, path, flip):
        self.name, self.path, self.flip = name, path, flip
        self.frame = None
        self.stamp = 0.0
        self.lock = threading.Lock()
        self.proc = None
        self._stop = threading.Event()

    def start(self):
        self._stop.clear()
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def _command(self):
        return [
            "ffmpeg", "-loglevel", "error",
            "-fflags", "nobuffer", "-flags", "low_delay",
            "-rtsp_transport", "tcp",
            "-i", "%s/%s" % (RTSP, self.path),
            "-vf", "scale=%d:%d" % (WIDTH, HEIGHT),
            "-pix_fmt", "bgr24", "-f", "rawvideo", "-r", str(FPS), "-",
        ]

    def _run(self):
        size = WIDTH * HEIGHT * 3
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self.proc = subprocess.Popen(
                    self._command(), stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, bufsize=size,
                )
            except OSError:
                return
            try:
                while not self._stop.is_set():
                    buf = self.proc.stdout.read(size)
                    if not buf or len(buf) < size:
                        break
                    frame = np.frombuffer(buf, np.uint8).reshape(
                        HEIGHT, WIDTH, 3).copy()
                    if self.flip:
                        frame = cv2.rotate(frame, cv2.ROTATE_180)
                    with self.lock:
                        self.frame = frame
                        self.stamp = time.monotonic()
            finally:
                self._terminate()
            # ffmpeg exited (camera restart, network hiccup); back off a little
            # before reconnecting so we never spin.
            if time.monotonic() - started < 2.0:
                time.sleep(1.0)

    def _terminate(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        # ffmpeg is usually blocked writing into a pipe nobody reads, so keep
        # the shutdown short: a sweep must not pay seconds per camera.
        try:
            proc.terminate()
            proc.wait(timeout=0.4)
            return
        except Exception:
            pass
        try:
            proc.kill()
            proc.wait(timeout=0.4)
        except Exception:
            pass

    def stop(self):
        self._stop.set()
        self._terminate()

    def latest(self):
        with self.lock:
            if self.frame is None or time.monotonic() - self.stamp > STALE_SEC:
                return None
            return self.frame

    def wait_frame(self, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.latest() is not None:
                return True
            time.sleep(0.03)
        return False


def grab_once(path, flip, timeout=6.0):
    """One frame from one camera: ffmpeg connects, grabs a frame and exits.

    Much cheaper than starting a streaming session (~1.5 s instead of ~3 s),
    which is what makes checking the three non-front cameras affordable.
    """
    cmd = [
        "ffmpeg", "-loglevel", "error",
        "-fflags", "nobuffer", "-probesize", "500000",
        "-analyzeduration", "1000000", "-rtsp_transport", "tcp",
        "-i", "%s/%s" % (RTSP, path),
        "-frames:v", "1",
        "-vf", "scale=%d:%d" % (WIDTH, HEIGHT),
        "-pix_fmt", "bgr24", "-f", "rawvideo", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    size = WIDTH * HEIGHT * 3
    if len(proc.stdout) < size:
        return None
    frame = np.frombuffer(proc.stdout[:size], np.uint8).reshape(
        HEIGHT, WIDTH, 3).copy()
    return cv2.rotate(frame, cv2.ROTATE_180) if flip else frame


def detect_person(backend, frame):
    out, r, left, top = backend.infer(frame)
    dets = vd.postprocess(out, r, left, top, frame.shape, CONF, vd.IOU_THRES)
    best = None
    for name, score, x1, y1, x2, y2 in dets:
        if name != "person":
            continue
        if best is None or score > best[0]:
            best = (score, x1, y1, x2, y2)
    return best


def report(backend, name, frame, annotate, quiet):
    """Run detection on one frame. Returns (name, detection, frame) or None."""
    if frame is None:
        if not quiet:
            print("[scan] %-5s no frame" % name)
        return None
    t0 = time.monotonic()
    hit = detect_person(backend, frame)
    ms = (time.monotonic() - t0) * 1000.0
    if hit:
        print("[scan] %-5s PERSON %.3f  %.0fms  box=(%d,%d,%d,%d)" %
              (name, hit[0], ms, hit[1], hit[2], hit[3], hit[4]))
        if annotate:
            dets = [("person", hit[0], hit[1], hit[2], hit[3], hit[4])]
            cv2.imwrite(annotate, vd.draw(frame, dets, 0.0, name))
        return name, hit, frame
    if not quiet:
        print("[scan] %-5s clear  %.0fms" % (name, ms))
    return None


class Scanner:
    """All four cameras are read one at a time, on demand.

    Nothing is kept warm any more.  A persistent front ffmpeg reader cost ~20%
    of a core even when idle and competed with YOLO during a sweep; grab_once()
    also removes the warm-up race where front.latest() returned None and the
    front camera was silently skipped.
    """

    def __init__(self, order=None, backend=None):
        self.order = order or CAMERAS
        self.backend = backend
        # Retained only so existing callers (.front, .close()) keep working.
        # It is never started.
        self.front = CamStream(*self.order[0])

    def start(self):
        if self.backend is None:
            # 1 inference thread: this is a two-core box and ASR/TTS need the
            # other core while a sweep is running.
            self.backend = vd.make_backend(os.environ.get("YOLO_BACKEND", "cpu"), 1)
            # One dummy inference pulls in the worker threads so the first real
            # sweep is 250 ms instead of 1.6 s.
            self.backend.infer(np.zeros((HEIGHT, WIDTH, 3), np.uint8))
            print("[scan] scanner ready, backend=%s" % self.backend.name,
                  flush=True)
        return self

    def scan(self, annotate="", timeout=25.0):
        """One clockwise sweep, strictly one camera at a time."""
        deadline = time.monotonic() + timeout
        for name, path, flip in self.order:
            if time.monotonic() > deadline:
                print("[scan] %s skipped, out of time" % name, flush=True)
                break
            t0 = time.monotonic()
            frame = grab_once(path, flip)
            if frame is None:
                print("[scan] %-5s no frame" % name, flush=True)
                continue
            hit = report(self.backend, name, frame, annotate, True)
            if hit:
                return hit
            print("[scan] %-5s clear  %.1fs" % (name, time.monotonic() - t0),
                  flush=True)
        return None

    def close(self):
        self.front.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default="front,right,rear,left",
                    help="clockwise order to check cameras")
    ap.add_argument("--loop", action="store_true", help="sweep until a person is found")
    ap.add_argument("--interval", type=float, default=1.0,
                    help="seconds between sweeps when --loop is used")
    ap.add_argument("--annotate", default="", help="save the hit frame here")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--backend", default="cpu", choices=["auto", "npu", "cpu"])
    ap.add_argument("--timeout", type=float, default=0.0,
                    help="give up after N seconds (0 = no limit)")
    args = ap.parse_args()

    wanted = [w.strip() for w in args.order.split(",") if w.strip()]
    order = [c for c in CAMERAS if c[0] in wanted]
    if not order:
        sys.exit("unknown --order value: %s" % args.order)

    backend = vd.make_backend(args.backend, 1)
    print("[scan] backend=%s order=%s" % (backend.name,
                                          " -> ".join(c[0] for c in order)))
    scanner = Scanner(order, backend).start()

    t_start = time.monotonic()
    while True:
        hit = scanner.scan(args.annotate)
        if hit:
            print("[scan] FIRST PERSON on %s camera" % hit[0])
            return
        if not args.quiet:
            print("[scan] no person in this sweep")
        if not args.loop:
            return
        if args.timeout and (time.monotonic() - t_start) > args.timeout:
            print("[scan] timeout, no person found")
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
