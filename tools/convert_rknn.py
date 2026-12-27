#!/usr/bin/env python3
"""Convert yolov8n.onnx to a Rockchip RKNN model for the RK3576 NPU.

Run on the *laptop* (x86), not the robot — rknn-toolkit2 only runs on x86.

    python3 convert_rknn.py --onnx models/yolov8n.onnx --out models/yolov8n_rk3576.rknn
"""
import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="models/yolov8n.onnx")
    ap.add_argument("--out", default="models/yolov8n_rk3576.rknn")
    ap.add_argument("--platform", default="rk3576")
    ap.add_argument("--quantize", action="store_true",
                    help="int8 quantization (needs --dataset)")
    ap.add_argument("--dataset", default="")
    args = ap.parse_args()

    if not os.path.exists(args.onnx):
        sys.exit("missing %s" % args.onnx)

    from rknn.api import RKNN

    rknn = RKNN(verbose=False)
    print("[rknn] config platform=%s quantize=%s" % (args.platform, args.quantize))
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform=args.platform,
        optimization_level=3,
    )

    print("[rknn] loading %s" % args.onnx)
    if rknn.load_onnx(model=args.onnx) != 0:
        sys.exit("load_onnx failed")

    print("[rknn] building (this takes a minute)")
    ret = rknn.build(do_quantization=args.quantize,
                     dataset=args.dataset if args.quantize else None)
    if ret != 0:
        sys.exit("build failed")

    print("[rknn] exporting %s" % args.out)
    if rknn.export_rknn(args.out) != 0:
        sys.exit("export failed")

    # quick self-check on the host simulator
    try:
        if rknn.init_runtime() == 0:
            import numpy as np
            dummy = np.zeros((1, 3, 320, 320), dtype=np.uint8)
            outs = rknn.inference(inputs=[dummy])
            print("[rknn] sim output shapes: %s" % [o.shape for o in outs])
    except Exception as e:                                  # simulator is optional
        print("[rknn] simulator skipped: %s" % e)

    rknn.release()
    print("[rknn] done -> %s (%.1f MB)" % (args.out, os.path.getsize(args.out) / 1e6))


if __name__ == "__main__":
    main()
