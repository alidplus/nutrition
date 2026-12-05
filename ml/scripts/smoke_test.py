"""End-to-end smoke test on the real sample triplets (no training data needed).

    uv run python scripts/smoke_test.py [--pretrained] [--backbone efficientnet_b0]

1. geometric features for sample1 (oblique) and sample2 (top-down) + timing
2. masks -> YOLO polygon labels, manifest validation, dish-grouped split (no leakage)
3. MultiViewVolumeDataset -> FastMultiViewVolumeNet forward/backward on CUDA fp16, K=1 and K=2
4. latency per dish: GPU fp32/fp16, CPU PyTorch, CPU ONNX Runtime
5. ONNX export (dynamic batch + views), onnxruntime parity, temp file removed
6. training-step time + VRAM for a full batch, fp16 AMP vs fp32 (single run, cudnn.benchmark=True: its peak memory
   includes autotuning workspace; see report EXP-002 for the controlled measurement)
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nutrition_ml.config import class_space, load_config, resolve_path  # noqa: E402
from nutrition_ml.data.dataset import (MultiViewVolumeDataset, load_manifest, scan_triplets,  # noqa: E402
                                       split_by_dish)
from nutrition_ml.export import check_parity, export_onnx  # noqa: E402
from nutrition_ml.geometry import N_GEO, mask_features, prepare_view, read_mask, read_rgb  # noqa: E402
from nutrition_ml.models.volume_net import INPUT_NAMES, OUTPUT_NAMES, build_model  # noqa: E402
from nutrition_ml.train_seg import yolo_label_lines  # noqa: E402
from nutrition_ml.train_volume import compute_loss, run_model  # noqa: E402

PLACEHOLDER_VOLUME_ML = 300.0  # samples have no volume label yet; only used to exercise the loss


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def bench(fn, warmup: int, iters: int, cuda: bool) -> float:
    """Median ms per call (robust to background load on a busy laptop)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", action="store_true", help="download ImageNet weights (slower, needs internet)")
    ap.add_argument("--backbone", default=None)
    args = ap.parse_args()
    overrides = [f"volume.backbone={args.backbone}"] if args.backbone else []
    cfg = load_config(overrides=overrides)
    classes = class_space(cfg)
    S, pad, thr = cfg.preprocess.img_size, cfg.preprocess.crop_pad, cfg.preprocess.mask_threshold
    summary: dict = {}
    assert torch.cuda.is_available(), "CUDA not available"
    dev = torch.device("cuda")

    # ------------------------------------------------------------ 1 geometry
    section("1. geometry on real samples")
    samples = Path(cfg.paths.samples_dir)
    trip = scan_triplets(samples)
    print(f"found {len(trip)} triplets in {samples}")
    geo_out = {}
    for _, r in trip.iterrows():
        rgb = read_rgb(r.image_path)
        dish_raw = cv2.imread(r.dish_mask_path, cv2.IMREAD_GRAYSCALE)  # raw JPEG masks (thresholded inside)
        food_raw = cv2.imread(r.food_mask_path, cv2.IMREAD_GRAYSCALE)
        g = mask_features(dish_raw, food_raw, thr, pad)
        ms_feat = bench(lambda: mask_features(dish_raw, food_raw, thr, pad), 5, 200, cuda=False)
        ms_view = bench(lambda: prepare_view(rgb, dish_raw, food_raw, S, pad, thr), 5, 200, cuda=False)
        geo_out[r.dish_id] = {"image_hw": list(rgb.shape[:2]), "dish_box_xywh": list(g.dish_box),
                              "features": {k: round(v, 4) for k, v in g.as_dict().items()},
                              "ms_features": round(ms_feat, 2), "ms_features_plus_5ch_crop": round(ms_view, 2)}
        print(f"{r.dish_id}: {rgb.shape[1]}x{rgb.shape[0]}  dish_box={g.dish_box}  features {ms_feat:.2f} ms, "
              f"features + 5-ch {S}px crop {ms_view:.2f} ms")
        for k, v in g.as_dict().items():
            print(f"    {k:20s} {v:8.4f}")
    a1 = geo_out["sample1"]["features"]["dish_aspect_ratio"]
    a2 = geo_out["sample2"]["features"]["dish_aspect_ratio"]
    assert a1 < 0.5, f"oblique sample1 aspect {a1}"
    assert 0.85 < a2 < 1.15, f"top-down sample2 aspect {a2}"
    assert all(v["ms_features"] < 5 for v in geo_out.values())
    print(f"OK: sample1 (oblique) dish_aspect={a1:.3f} < 0.5, sample2 (top-down) dish_aspect={a2:.3f} ~ 1.0")
    summary["geometry"] = geo_out

    # ------------------------------------------------- 2 labels / manifest / split
    section("2. YOLO labels, manifest, dish-grouped split")
    yolo = {}
    for _, r in trip.iterrows():
        lines = yolo_label_lines(read_mask(r.dish_mask_path), read_mask(r.food_mask_path),
                                 classes.food_to_idx["ghormeh"], 0, classes)
        yolo[r.dish_id] = [{"class": classes.yolo_names()[int(l.split()[0])], "points": (len(l.split()) - 1) // 2}
                           for l in lines]
        print(f"{r.dish_id}: {yolo[r.dish_id]}")
    summary["yolo_labels"] = yolo
    man = trip.assign(dish_id="sample_dish_ghormeh", food_class="قورمه", plate_type=classes.plates[0],
                      volume_ml=PLACEHOLDER_VOLUME_ML)
    man = load_manifest(man, classes, check_files=True)
    rng = np.random.default_rng(0)  # synthetic 300-dish manifest to verify the splitter
    synth = pd.DataFrame([{"dish_id": f"d{d}", "image_path": f"d{d}_{v}.jpg", "dish_mask_path": "x",
                           "food_mask_path": "x", "food_class": classes.foods[d % 4],
                           "plate_type": classes.plates[(d // 4) % 6], "volume_ml": 100 + d}
                          for d in range(300) for v in range(int(rng.integers(1, 6)))])
    sp = split_by_dish(load_manifest(synth, classes), 0.15, 0.15, 42)
    counts = sp.groupby("split")["dish_id"].nunique().to_dict()
    leaks = int((sp.groupby("dish_id")["split"].nunique() > 1).sum())
    print(f"synthetic split dishes={counts} photos={sp['split'].value_counts().to_dict()} leaked_dishes={leaks}")
    assert leaks == 0
    summary["split_check"] = {"dishes": counts, "leaked_dishes": leaks}

    # --------------------------------------------------- 3 dataset + GPU fwd/bwd
    section("3. dataset + CUDA fp16 forward/backward")
    common = dict(img_size=S, max_views=cfg.volume.max_views, crop_pad=pad, mask_threshold=thr)
    ds_train = MultiViewVolumeDataset(man, mode="random", p_single=0.5, augment=True, **common)
    ks = [int(ds_train[0]["n_views"]) for _ in range(400)]
    print(f"random-K sampler over 400 draws (dish has 2 photos): K=1 {ks.count(1)/4:.0f}%  K=2 {ks.count(2)/4:.0f}%")
    item = ds_train[0]
    print({k: (tuple(v.shape), str(v.dtype).replace('torch.', '')) for k, v in item.items()})
    single = MultiViewVolumeDataset(man, mode="single", **common)
    multi = MultiViewVolumeDataset(man, mode="all", **common)
    feats = single.all_features()

    model = build_model(cfg, classes, N_GEO, pretrained=args.pretrained)
    model.set_geo_stats(feats.mean(0), feats.std(0) + 0.05)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: backbone={cfg.volume.backbone} pretrained={args.pretrained} params={n_params/1e6:.2f}M")
    model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    collate = torch.utils.data.default_collate
    fb = {}
    for name, batch in (("K=1", collate([single[0], single[1]])), ("K=2", collate([multi[0], multi[0]]))):
        b = {k: v.to(dev) for k, v in batch.items()}
        torch.cuda.reset_peak_memory_stats()
        out = run_model(model, b, dev, amp=True)
        loss, lv, lc = compute_loss(model, b, out, cfg.train, cfg.volume.volume_scale_ml)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9))
        scaler.step(opt)
        scaler.update()
        ok = bool(torch.isfinite(loss)) and bool(np.isfinite(gn))
        fb[name] = {"loss": round(loss.item(), 4), "grad_norm": round(gn, 3), "finite": ok,
                    "pred_ml": [round(x, 1) for x in out[0].float().tolist()],
                    "attn": [[round(x, 3) for x in row] for row in out[1].tolist()],
                    "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
        print(f"{name}: {fb[name]}")
        assert ok
    summary["gpu_forward_backward"] = fb

    # -------------------------------------------------------------- 4 latency
    section("4. inference latency (per dish, batch=1, after warmup)")
    torch.set_flush_denormal(True)
    torch.backends.cudnn.benchmark = False
    model.eval()
    lat = {}
    real = {1: collate([single[1]]), 2: collate([multi[0]])}  # single: sample2 top-down
    with torch.no_grad():
        for k, batch in real.items():
            bg = {n: v.to(dev) for n, v in batch.items()}
            for amp in (False, True):
                lat[f"gpu_{'fp16' if amp else 'fp32'}_K{k}"] = bench(lambda: run_model(model, bg, dev, amp), 20, 100, True)
        cpu_model = build_model(cfg, classes, N_GEO, pretrained=False)
        cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
        cpu_model.eval()
        for k, batch in real.items():
            lat[f"cpu_torch_K{k}"] = bench(lambda: cpu_model(*[batch[n] for n in INPUT_NAMES]), 5, 30, False)

    # ----------------------------------------------------------------- 5 ONNX
    section("5. ONNX export + onnxruntime parity")
    import onnxruntime as ort
    tmp = Path(tempfile.mkdtemp(prefix="nml_onnx_"))
    onnx_path = export_onnx(cpu_model, tmp / "volume_net.onnx", S, int(cfg.export.opset))
    size_mb = onnx_path.stat().st_size / 2**20
    parity = check_parity(cpu_model, onnx_path, S)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    real_parity = {}
    for k, batch in real.items():
        feeds = {n: batch[n].float().numpy() if n in ("images", "geo", "view_mask") else batch[n].numpy()
                 for n in INPUT_NAMES}
        o = sess.run(list(OUTPUT_NAMES), feeds)
        with torch.no_grad():
            ref = cpu_model(*[batch[n] for n in INPUT_NAMES])
        real_parity[f"K{k}"] = {"torch_ml": round(float(ref[0][0]), 4), "onnx_ml": round(float(o[0][0]), 4),
                                "abs_diff": float(abs(o[0][0] - float(ref[0][0])))}
        lat[f"cpu_onnxruntime_K{k}"] = bench(lambda: sess.run(None, feeds), 5, 50, False)
    for p in parity:
        print(f"B={p['batch']} K={p['views']}: max|dvolume|={p['max_abs_diff']['volume_ml']:.2e} mL "
              f"rel={p['volume_rel_diff']:.2e} max|dattn|={p['max_abs_diff']['view_attn']:.2e}")
    print(f"real samples: {real_parity}")
    worst = max(p["volume_rel_diff"] for p in parity)
    assert worst < 1e-3, worst
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    print(f"ONNX {size_mb:.1f} MB, opset {cfg.export.opset}, dynamic batch+views OK; temp file removed: {not tmp.exists()}")
    summary["onnx"] = {"size_mb": round(size_mb, 2), "parity": parity, "real_parity": real_parity,
                       "temp_removed": not tmp.exists()}

    section("6. training-step cost on the GTX 1050 (fp16 AMP vs fp32)")
    # realistic training step: batch_size dishes x max_views views, fp16 vs fp32
    B, V = int(cfg.train.batch_size), int(cfg.volume.max_views)
    syn = {"images": torch.randint(0, 255, (B, V, 5, S, S), dtype=torch.uint8, device=dev),
           "geo": torch.rand(B, V, N_GEO, device=dev), "food_idx": torch.randint(0, 4, (B, V), device=dev),
           "plate_idx": torch.randint(0, 6, (B, V), device=dev), "view_mask": torch.ones(B, V, device=dev),
           "volume_ml": torch.rand(B, device=dev) * 400 + 50, "food_target": torch.randint(0, 4, (B,), device=dev),
           "plate_target": torch.randint(0, 6, (B,), device=dev)}
    torch.backends.cudnn.benchmark = True
    model.train()
    for amp in (True, False):
        def step():
            out = run_model(model, syn, dev, amp)
            loss = compute_loss(model, syn, out, cfg.train, 250.0)[0]
            opt.zero_grad()
            loss.backward()
        torch.cuda.reset_peak_memory_stats()
        ms = bench(step, 3, 10, cuda=True)
        fb[f"train_step_B{B}xV{V}_{'fp16' if amp else 'fp32'}"] = {
            "ms": round(ms, 1), "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
        print(f"train step {B} dishes x {V} views ({'fp16 AMP' if amp else 'fp32'}): {ms:.1f} ms, "
              f"peak {torch.cuda.max_memory_allocated()/2**20:.0f} MB")
    summary["train_step"] = {k: v for k, v in fb.items() if k.startswith("train_step")}

    section("latency summary (median ms per dish, batch=1)")
    for k, v in lat.items():
        print(f"  {k:24s} {v:8.2f}")
    summary["latency_ms"] = {k: round(v, 2) for k, v in lat.items()}
    summary["env"] = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                      "capability": list(torch.cuda.get_device_capability(0)), "onnxruntime": ort.__version__,
                      "cpu_threads": torch.get_num_threads()}
    out = resolve_path(cfg.paths.runs_dir) / "smoke_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nALL CHECKS PASSED -> {out}")


if __name__ == "__main__":
    main()
