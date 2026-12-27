#!/usr/bin/env python3
"""YOLOv8n object detection on the S10 Pro, reading camera frames over RTSP.

The vendor publishes every camera on mediamtx (rtsp://127.0.0.1:8554/<path>),
and /dev/video* is not readable by our user, so RTSP is the only usable source.

Runs fully offline: frames come from ffmpeg on stdin, inference uses the
exported yolov8n.onnx through onnxruntime (CPU), no cloud calls.

Usage:
    python3 vision_detect.py                      # front camera, 5 s
    python3 vision_detect.py --path video0 --seconds 10
    python3 vision_detect.py --loop               # keep latest frame updated
    python3 vision_detect.py --file /tmp/x.jpg    # run on a still image
"""
import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np

RTSP_BASE = os.environ.get("RTSP_BASE", "rtsp://127.0.0.1:8554")
MODEL_PATH = os.environ.get(
    "YOLO_MODEL",
    "/var/opt/robot/data/voice-ctl/models/yolov8n_256.onnx",
)
INPUT_SIZE = int(os.environ.get("YOLO_INPUT", "256"))
RKNN_PATH = os.environ.get(
    "YOLO_RKNN", "/var/opt/robot/data/voice-ctl/models/yolov8n_rk3576.rknn"
)
RKNN_INPUT = int(os.environ.get("YOLO_RKNN_INPUT", "416"))
CONF_THRES = float(os.environ.get("YOLO_CONF", "0.35"))
IOU_THRES = float(os.environ.get("YOLO_IOU", "0.45"))
OUT_PATH = os.environ.get("YOLO_OUT", "/tmp/vision_out.jpg")

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def letterbox(img, size):
    """Resize keeping aspect ratio and pad to a square, returns img and scale."""
    h, w = img.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = resized
    return out, r, left, top


def preprocess(img, size):
    padded, r, left, top = letterbox(img, size)
    blob = padded[:, :, ::-1].astype(np.float32) / 255.0  # BGR -> RGB
    blob = np.transpose(blob, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(blob), r, left, top


def postprocess(out, r, left, top, orig_shape, conf_thres, iou_thres):
    """YOLOv8 ONNX output is [1, 4+nc, N] with box = cx, cy, w, h in input px."""
    pred = np.squeeze(out[0]).T  # (N, 4+nc)
    boxes_xywh = pred[:, :4]
    scores_all = pred[:, 4:]
    class_ids = np.argmax(scores_all, axis=1)
    scores = scores_all[np.arange(len(scores_all)), class_ids]

    keep = scores >= conf_thres
    if not np.any(keep):
        return []
    boxes_xywh, scores, class_ids = boxes_xywh[keep], scores[keep], class_ids[keep]

    cx, cy, bw, bh = boxes_xywh.T
    x1 = cx - bw / 2 - left
    y1 = cy - bh / 2 - top
    rects = np.stack([x1, y1, bw, bh], axis=1) / r

    idxs = cv2.dnn.NMSBoxes(
        rects.tolist(), scores.tolist(), conf_thres, iou_thres
    )
    if len(idxs) == 0:
        return []
    h, w = orig_shape[:2]
    results = []
    for i in np.array(idxs).flatten():
        x, y, bw_, bh_ = rects[i]
        x1i = int(max(0, min(w - 1, x)))
        y1i = int(max(0, min(h - 1, y)))
        x2i = int(max(0, min(w - 1, x + bw_)))
        y2i = int(max(0, min(h - 1, y + bh_)))
        if x2i <= x1i or y2i <= y1i:
            continue
        results.append(
            (COCO_NAMES[int(class_ids[i])], float(scores[i]), x1i, y1i, x2i, y2i)
        )
    results.sort(key=lambda t: -t[1])
    return results


def draw(img, dets, fps, path):
    for name, score, x1, y1, x2, y2 in dets:
        colour = (0, 200, 0) if name == "person" else (255, 160, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        label = "%s %.2f" % (name, score)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), colour, -1)
        cv2.putText(
            img, label, (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
        )
    cv2.putText(
        img, "%s  %.1f fps  %d obj" % (path, fps, len(dets)),
        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA,
    )
    return img


def rtsp_reader(path, width=640, height=360, fps=15):
    """Spawn ffmpeg and yield BGR frames of a fixed size."""
    url = "%s/%s" % (RTSP_BASE, path)
    cmd = [
        "ffmpeg", "-loglevel", "error",
        "-fflags", "nobuffer", "-flags", "low_delay",
        "-rtsp_transport", "tcp",
        "-i", url,
        "-vf", "scale=%d:%d" % (width, height),
        "-pix_fmt", "bgr24", "-f", "rawvideo", "-r", str(fps), "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_bytes = width * height * 3
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3).copy()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


class OnnxBackend:
    """CPU path: onnxruntime, NCHW float input at INPUT_SIZE."""

    name = "onnx-cpu"

    def __init__(self, threads=2):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(MODEL_PATH, sess_options=opts,
                                         providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.size = INPUT_SIZE

    def infer(self, frame):
        blob, r, left, top = preprocess(frame, self.size)
        out = self.sess.run(None, {self.inp: blob})
        return out[0], r, left, top


class RknnBackend:
    """NPU path: rknn-toolkit-lite2, NHWC uint8 input normalized on-chip."""

    name = "rknn-npu"

    def __init__(self, path=RKNN_PATH, size=RKNN_INPUT):
        from rknnlite.api import RKNNLite

        self.size = size
        self.rknn = RKNNLite()
        if self.rknn.load_rknn(path) != 0:
            raise RuntimeError("load_rknn failed: %s" % path)
        target = os.environ.get("RKNN_TARGET", "rk3576")
        kw = {"target": target} if target else {}
        if self.rknn.init_runtime(**kw) != 0:
            raise RuntimeError("init_runtime failed (target=%s)" % target)
        print("[yolo] rknn model=%s input=%dx%d" %
              (os.path.basename(path), size, size))

    def infer(self, frame):
        # rknn does the /255 normalization and NCHW conversion itself
        padded, r, left, top = letterbox(frame, self.size)
        rgb = np.ascontiguousarray(padded[:, :, ::-1])
        outs = self.rknn.inference(inputs=[rgb])
        return outs[0], r, left, top


def make_backend(choice, threads):
    if choice in ("auto", "npu") and os.path.exists(RKNN_PATH):
        try:
            return RknnBackend()
        except Exception as e:
            if choice == "npu":
                sys.exit("npu backend failed: %s" % e)
            print("[yolo] npu unavailable (%s), falling back to cpu" % e)
    if not os.path.exists(MODEL_PATH):
        sys.exit("model not found: %s" % MODEL_PATH)
    return OnnxBackend(threads)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="video4",
                    help="rtsp path; video4 is the front/head camera (default)")
    ap.add_argument("--file", help="run on a still image instead of rtsp")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--loop", action="store_true", help="run until killed")
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--backend", default="cpu", choices=["auto", "npu", "cpu"],
                    help="cpu (default) or npu; npu needs the rknpu kernel driver")
    args = ap.parse_args()

    t0 = time.monotonic()
    be = make_backend(args.backend, args.threads)
    print("[yolo] backend=%s load=%.2fs" % (be.name, time.monotonic() - t0))

    if args.file:
        img = cv2.imread(args.file)
        if img is None:
            sys.exit("cannot read %s" % args.file)
        out, r, left, top = be.infer(img)
        dets = postprocess(out, r, left, top, img.shape, CONF_THRES, IOU_THRES)
        for name, score, x1, y1, x2, y2 in dets:
            print("[det] %-14s %.3f  box=(%d,%d,%d,%d)" % (name, score, x1, y1, x2, y2))
        cv2.imwrite(args.out, draw(img, dets, 0.0, args.path))
        print("[yolo] wrote %s (%d objects)" % (args.out, len(dets)))
        return

    deadline = time.monotonic() + args.seconds
    frames = 0
    total_ms = 0.0
    last_save = 0.0
    t_start = time.monotonic()

    for frame in rtsp_reader(args.path):
        t1 = time.monotonic()
        out, r, left, top = be.infer(frame)
        dets = postprocess(out, r, left, top, frame.shape, CONF_THRES, IOU_THRES)
        total_ms += (time.monotonic() - t1) * 1000.0
        frames += 1

        elapsed = time.monotonic() - t_start
        fps = frames / elapsed if elapsed > 0 else 0.0
        summary = ", ".join("%s %.2f" % (d[0], d[1]) for d in dets) or "nothing"
        print("[det] #%d %s | %s" % (frames, "%.0fms" % (total_ms / frames), summary))

        now = time.monotonic()
        if now - last_save > 0.5:
            cv2.imwrite(args.out, draw(frame.copy(), dets, fps, args.path))
            last_save = now

        if not args.loop and time.monotonic() > deadline:
            break

    if frames:
        print("[yolo] %d frames, avg %.0f ms/frame, out=%s" %
              (frames, total_ms / frames, args.out))
    else:
        print("[yolo] no frames received from %s/%s" % (RTSP_BASE, args.path))


if __name__ == "__main__":
    main()
