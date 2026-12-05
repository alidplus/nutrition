"""Export the volume net to ONNX (dynamic batch AND view count) and verify it.

    uv run python -m nutrition_ml.export --ckpt runs/volume/<run>/best.pt --out runs/volume/<run>/volume_net.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .models.volume_net import INPUT_NAMES, OUTPUT_NAMES, FastMultiViewVolumeNet, model_from_checkpoint


def dummy_inputs(model: FastMultiViewVolumeNet, batch: int, views: int, img_size: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    n_geo = model.geo_mean.numel()
    return (
        torch.randint(0, 256, (batch, views, 5, img_size, img_size), generator=gen).float(),
        torch.rand(batch, views, n_geo, generator=gen),
        torch.randint(0, model.n_foods, (batch, views), generator=gen),
        torch.randint(0, model.n_plates, (batch, views), generator=gen),
        torch.ones(batch, views),
    )


def export_onnx(model: FastMultiViewVolumeNet, path: str | Path, img_size: int = 224, opset: int = 17) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval().float().cpu()
    dyn = {name: {0: "batch", 1: "views"} for name in INPUT_NAMES}
    dyn.update({"volume_ml": {0: "batch"}, "view_attn": {0: "batch", 1: "views"},
                "food_logits": {0: "batch"}, "plate_logits": {0: "batch"}})
    with torch.no_grad():
        torch.onnx.export(model, dummy_inputs(model, 1, 2, img_size), str(path),
                          input_names=list(INPUT_NAMES), output_names=list(OUTPUT_NAMES),
                          dynamic_axes=dyn, opset_version=opset, do_constant_folding=True, dynamo=False)
    import onnx
    onnx.checker.check_model(onnx.load(str(path)))
    return path


def check_parity(model: FastMultiViewVolumeNet, onnx_path: str | Path, img_size: int = 224,
                 shapes=((1, 1), (1, 2), (2, 3))) -> list[dict]:
    """Compare PyTorch (CPU fp32) vs ONNX Runtime on several (batch, views) shapes."""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    model = model.eval().float().cpu()
    report = []
    for b, v in shapes:
        inp = dummy_inputs(model, b, v, img_size, seed=b * 10 + v)
        if v > 1:  # also exercise padding: last view of first dish is padding
            inp[4][0, -1] = 0.0
        with torch.no_grad():
            ref = model(*inp)
        feeds = {n: t.numpy() for n, t in zip(INPUT_NAMES, inp)}
        out = sess.run(list(OUTPUT_NAMES), feeds)
        diffs = {n: float(np.abs(o - r.numpy()).max()) for n, o, r in zip(OUTPUT_NAMES, out, ref)}
        rel = float(np.abs(out[0] - ref[0].numpy()).max() / (np.abs(ref[0].numpy()).max() + 1e-6))
        report.append({"batch": b, "views": v, "max_abs_diff": diffs, "volume_rel_diff": rel,
                       "volume_torch": ref[0].tolist(), "volume_onnx": out[0].tolist()})
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args(argv)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = model_from_checkpoint(ckpt)
    img_size = int(ckpt.get("img_size", 224))
    path = export_onnx(model, args.out, img_size, args.opset)
    for r in check_parity(model, path, img_size):
        print(f"B={r['batch']} K={r['views']}  max|dvolume|={r['max_abs_diff']['volume_ml']:.2e} mL")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
