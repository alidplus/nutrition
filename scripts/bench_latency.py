"""Inference-only latency benchmark of the volume net (no training first).

    uv run python scripts/bench_latency.py [--backbone efficientnet_b0] [--ckpt runs/volume/<run>/best.pt]

Median ms per dish (batch=1) for K = 1, 2, 4 views on: GPU fp32 / fp16, CPU PyTorch, CPU ONNX Runtime.
Close heavy apps first: background load on a laptop inflates every number.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition_ml.config import class_space, load_config  # noqa: E402
from nutrition_ml.export import dummy_inputs, export_onnx  # noqa: E402
from nutrition_ml.geometry import N_GEO  # noqa: E402
from nutrition_ml.models.volume_net import INPUT_NAMES, build_model, model_from_checkpoint  # noqa: E402


def median_ms(fn, warmup=10, iters=50, cuda=False) -> float:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--views", default="1,2,4")
    args = ap.parse_args()
    cfg = load_config(overrides=[f"volume.backbone={args.backbone}"] if args.backbone else [])
    S = int(cfg.preprocess.img_size)
    if args.ckpt:
        model = model_from_checkpoint(torch.load(args.ckpt, map_location="cpu", weights_only=False))
    else:
        model = build_model(cfg, class_space(cfg), N_GEO, pretrained=False)
    model.eval()
    torch.set_flush_denormal(True)
    import onnxruntime as ort
    tmp = Path(tempfile.mkdtemp(prefix="nml_bench_"))
    onnx_path = export_onnx(model, tmp / "m.onnx", S)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    print(f"backbone={model.hparams['backbone']}  torch threads={torch.get_num_threads()}")
    print(f"{'K':>2} {'gpu_fp32':>9} {'gpu_fp16':>9} {'cpu_torch':>10} {'cpu_ort':>8}   (median ms per dish)")
    with torch.no_grad():
        gpu = model.cuda() if torch.cuda.is_available() else None
        for k in [int(v) for v in args.views.split(",")]:
            x = dummy_inputs(model, 1, k, S)
            row = {}
            if gpu is not None:
                xg = [t.cuda() for t in x]
                row["gpu_fp32"] = median_ms(lambda: gpu(*xg), cuda=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    row["gpu_fp16"] = median_ms(lambda: gpu(*xg), cuda=True)
                gpu.cpu()
            row["cpu_torch"] = median_ms(lambda: model(*x), 3, 20)
            feeds = {n: t.numpy() for n, t in zip(INPUT_NAMES, x)}
            row["cpu_ort"] = median_ms(lambda: sess.run(None, feeds), 3, 30)
            if gpu is not None:
                gpu.cuda()
            print(f"{k:>2} {row.get('gpu_fp32', float('nan')):9.1f} {row.get('gpu_fp16', float('nan')):9.1f} "
                  f"{row['cpu_torch']:10.1f} {row['cpu_ort']:8.1f}")
    onnx_path.unlink()
    tmp.rmdir()


if __name__ == "__main__":
    main()
