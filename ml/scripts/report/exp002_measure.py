"""EXP-002 measurements (raw data only; plots are made by exp002_figures.py from the CSVs).

    python exp002_measure.py all            # geometry -> train_step (4 sub-processes) -> latency -> onnx   (sequential, ~5 min)
    python exp002_measure.py geometry|train_step|latency|onnx
Every raw per-repeat / per-iteration value is written to report/experiments/EXP-002_v1_pipeline_smoke/data/*.csv.
Machine load (/proc/loadavg, CPU governor, power_mode, CPU frequency, AC status, GPU clocks/temperature) is logged before/after each block.
Official runs require the CPU governor 'performance' (cpupower-gui); pass --allow-any-governor to override.
Raw latency/train-step CSVs are written as *_raw_<power_mode>.csv so a powersave run is never overwritten by a performance run.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from _common import EXPERIMENTS, ML_ROOT, SAMPLES, git_commit, loadavg, now_tehran, provenance, write_csv, write_json

sys.path.insert(0, str(ML_ROOT / "src"))
from nutrition_ml.config import class_space, load_config  # noqa: E402
from nutrition_ml.export import dummy_inputs, export_onnx  # noqa: E402
from nutrition_ml.geometry import FEATURE_NAMES, N_GEO, load_view, mask_features, prepare_view, read_rgb  # noqa: E402
from nutrition_ml.models.volume_net import INPUT_NAMES, OUTPUT_NAMES, build_model  # noqa: E402
from nutrition_ml.train_volume import compute_loss, param_groups  # noqa: E402

OUT = EXPERIMENTS / "EXP-002_v1_pipeline_smoke"
DATA, LOGS = OUT / "data", OUT / "logs"
SEED = 0
TORCH_THREADS = 4          # of 8 logical CPUs: leaves room for the desktop
ORT_THREADS = 4
CFG = load_config()
CLASSES = class_space(CFG)
IMG = int(CFG.preprocess.img_size)


def sh(cmd: str) -> str:
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return ""


def read_governors() -> list[str]:
    root = Path("/sys/devices/system/cpu")
    paths = sorted(root.glob("cpu[0-9]*/cpufreq/scaling_governor"), key=lambda x: int(x.parent.parent.name[3:]))
    return [p.read_text().strip() for p in paths]


def detect_power_mode(govs: list[str] | None = None) -> tuple[str, str]:
    """Return (power_mode, governor_label). power_mode is performance, powersave, or mixed."""
    govs = govs if govs is not None else read_governors()
    uniq = sorted(set(govs)) or ["unknown"]
    if uniq == ["performance"]:
        return "performance", "performance"
    if uniq == ["powersave"]:
        return "powersave", "powersave"
    return "mixed", ",".join(govs)


def cpu_freq_fields() -> dict:
    def rd(name: str) -> str:
        p = Path(f"/sys/devices/system/cpu/cpu0/cpufreq/{name}")
        return p.read_text().strip() if p.exists() else ""
    epp = rd("energy_performance_preference")
    return {
        "cpu0_scaling_cur_freq_khz": rd("scaling_cur_freq"),
        "cpu0_scaling_min_freq_khz": rd("scaling_min_freq"),
        "cpu0_scaling_max_freq_khz": rd("scaling_max_freq"),
        "energy_performance_preference": epp or "N/A",
    }


LOAD_FIELDS = [
    "time_tehran", "phase", "load1", "load5", "load15",
    "cpu_governor", "power_mode", "cpu0_scaling_cur_freq_khz", "cpu0_scaling_min_freq_khz",
    "cpu0_scaling_max_freq_khz", "energy_performance_preference", "ac_online",
    "gpu_sm_clock_mhz", "gpu_max_sm_clock_mhz", "gpu_temp_c", "gpu_util_pct", "gpu_pstate",
]


def require_performance_or_exit() -> tuple[str, str]:
    mode, gov = detect_power_mode()
    if not ALLOW_ANY_GOVERNOR and mode != "performance":
        raise SystemExit(
            f"CPU governor is {gov!r} (power_mode={mode}); all official benchmarks require "
            "the cpupower-gui / scaling_governor 'performance' mode. Switch the laptop to "
            "performance and re-run, or pass --allow-any-governor to override (results will be tagged)."
        )
    return mode, gov


def log_load(phase: str) -> dict:
    g = sh("nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,utilization.gpu,pstate --format=csv,noheader,nounits").split(",")
    g = [x.strip() for x in g] + [""] * 5
    la = loadavg().split()
    mode, gov = detect_power_mode()
    row = {"time_tehran": now_tehran(), "phase": phase, "load1": la[0], "load5": la[1], "load15": la[2],
           "cpu_governor": gov, "power_mode": mode, **cpu_freq_fields(),
           "ac_online": sh("cat /sys/class/power_supply/AC*/online /sys/class/power_supply/ADP*/online 2>/dev/null | head -1"),
           "gpu_sm_clock_mhz": g[0], "gpu_max_sm_clock_mhz": g[1], "gpu_temp_c": g[2], "gpu_util_pct": g[3], "gpu_pstate": g[4]}
    for dest in (DATA / "load_log.csv", DATA / f"load_log_{mode}.csv"):
        new = not dest.exists()
        with open(dest, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=LOAD_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
    print(f"[load] {phase}: loadavg {row['load1']} {row['load5']} {row['load15']}  governor={gov} power_mode={mode}  "
          f"cpu0={row['cpu0_scaling_cur_freq_khz']}kHz  gpu {row['gpu_sm_clock_mhz']}MHz {row['gpu_temp_c']}C {row['gpu_pstate']}")
    return row


def wait_quiet(max_load1: float = 2.5, timeout: float = 90.0) -> None:
    t0 = time.time()
    while float(loadavg().split()[0]) > max_load1 and time.time() - t0 < timeout:
        time.sleep(5)


def append_rows(path: Path, rows: list[dict]) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def sample_triplets():
    return [(n, SAMPLES / f"{n}.jpg", SAMPLES / f"{n}-dish-mask.jpg", SAMPLES / f"{n}-food-mask.jpg") for n in ("sample1", "sample2")]


# ============================================================ geometry
def run_geometry() -> None:
    wait_quiet(); log_load("geometry:start")
    feats, timing, inv = [], [], []
    for name, img, dm, fm in sample_triplets():
        rgb = read_rgb(img)
        d_raw, f_raw = cv2.imread(str(dm), 0), cv2.imread(str(fm), 0)
        g = mask_features(d_raw, f_raw, int(CFG.preprocess.mask_threshold), float(CFG.preprocess.crop_pad))
        feats.append({"image": name, "image_w_px": rgb.shape[1], "image_h_px": rgb.shape[0], "dish_box_x_px": g.dish_box[0], "dish_box_y_px": g.dish_box[1],
                      "dish_box_w_px": g.dish_box[2], "dish_box_h_px": g.dish_box[3], **{k: float(v) for k, v in g.as_dict().items()}})
        for threads in (1, 8):
            cv2.setNumThreads(threads)
            stages = {
                "features_only": lambda: mask_features(d_raw, f_raw, 127, 0.08),
                "features_plus_5ch_crop224": lambda: prepare_view(rgb, d_raw, f_raw, IMG, 0.08, 127),
                "full_load_view_from_disk": lambda: load_view(img, dm, fm, IMG, 0.08, 127),
            }
            for stage, fn in stages.items():
                n_it = 50 if "disk" in stage else 200
                for _ in range(10):
                    fn()
                for i in range(n_it):
                    t0 = time.perf_counter(); fn(); timing.append({"image": name, "stage": stage, "cv2_threads": threads, "iter": i,
                                                                   "time_ms": (time.perf_counter() - t0) * 1e3})
        for kind, path in (("rgb", img), ("dish_mask", dm), ("food_mask", fm)):
            a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            inv.append({"image": name, "file": path.name, "kind": kind, "width_px": a.shape[1], "height_px": a.shape[0],
                        "channels": 1 if a.ndim == 2 else a.shape[2], "file_bytes": path.stat().st_size,
                        "n_unique_gray_values": int(len(np.unique(a if kind != "rgb" else a[..., 0])))})
    cv2.setNumThreads(1)
    write_csv(DATA / "geometry_features.csv", feats)
    write_csv(DATA / "geometry_timing_raw.csv", timing)
    log_load("geometry:end")


# ============================================================ train step
def run_train_step_child(amp: bool, cudnn_bench: bool, order: int, reps: int = 10, warm: int = 3, out_csv: Path | None = None) -> None:
    torch.manual_seed(SEED); np.random.seed(SEED)
    torch.set_num_threads(TORCH_THREADS)
    torch.backends.cudnn.benchmark = cudnn_bench
    dev = torch.device("cuda")
    model = build_model(CFG, CLASSES, N_GEO, pretrained=False).to(dev).train()
    opt = torch.optim.AdamW(param_groups(model, 3e-4, 0.05, 0.5), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    V = 4
    for B in (2, 4, 8):
        syn = {"images": torch.randint(0, 255, (B, V, 5, IMG, IMG), dtype=torch.uint8, device=dev), "geo": torch.rand(B, V, N_GEO, device=dev),
               "food_idx": torch.randint(0, 4, (B, V), device=dev), "plate_idx": torch.randint(0, 6, (B, V), device=dev),
               "view_mask": torch.ones(B, V, device=dev), "volume_ml": torch.rand(B, device=dev) * 400 + 50,
               "food_target": torch.randint(0, 4, (B,), device=dev), "plate_target": torch.randint(0, 6, (B,), device=dev)}

        def step():
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                out = model(syn["images"], syn["geo"], syn["food_idx"], syn["plate_idx"], syn["view_mask"])
            loss = compute_loss(model, syn, out, CFG.train, 250.0)[0]
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()

        torch.cuda.reset_peak_memory_stats()
        for _ in range(warm):
            step()
        torch.cuda.synchronize()
        warm_peak = torch.cuda.max_memory_allocated() / 2**20
        rows = []
        for r in range(reps):
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter(); step(); torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1e3
            mode, gov = detect_power_mode()
            rows.append({"run_order": order, "precision": "fp16_amp" if amp else "fp32", "cudnn_benchmark": int(cudnn_bench), "dishes_per_batch": B,
                         "views_per_dish": V, "repeat": r, "step_time_ms": ms, "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                         "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20, "warmup_peak_allocated_mib": warm_peak,
                         "torch_threads": TORCH_THREADS, "loadavg1": loadavg().split()[0],
                         "power_mode": mode, "cpu_governor": gov, "run_id": f"exp002_{now_tehran()[:10]}_{mode}",
                         "measured_at_tehran": now_tehran(),
                         "protocol": "exp002_measure (synthetic dummy_inputs; torch threads=4; GradScaler; per-repeat peak after warmup)"})
        append_rows(out_csv or (DATA / f"train_step_raw_{detect_power_mode()[0]}.csv"), rows)
        print(f"  amp={amp} cudnn_bench={cudnn_bench} B={B}: {np.mean([x['step_time_ms'] for x in rows]):.1f} ms, peak {np.mean([x['peak_allocated_mib'] for x in rows]):.0f} MiB")


def run_train_step() -> None:
    mode, _gov = require_performance_or_exit()
    p = DATA / f"train_step_raw_{mode}.csv"
    if p.exists():
        p.unlink()
    order = 0
    for amp, bench in ((0, 0), (1, 0), (0, 1), (1, 1)):
        wait_quiet(); log_load(f"train_step amp={amp} cudnn_bench={bench}:start")
        subprocess.run([sys.executable, __file__, "_train_child", "--amp", str(amp), "--bench", str(bench),
                        "--order", str(order), "--out-csv", str(p)], check=True)
        log_load(f"train_step amp={amp} cudnn_bench={bench}:end")
        order += 1


# ============================================================ latency
def timed(fn, warmup: int, iters: int, cuda: bool) -> list[float]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(iters):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter(); fn()
        if cuda:
            torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def run_latency() -> None:
    import onnxruntime as ort
    torch.set_num_threads(TORCH_THREADS); torch.set_flush_denormal(True)
    torch.backends.cudnn.benchmark = False
    plan = [("mobilenetv3_large_100", (1, 2, 4), 20, 100)] + [(b, (1, 2), 10, 50) for b in ("efficientnet_b0", "mobilenetv4_conv_small")]
    rows = []
    tmp = Path(tempfile.mkdtemp(prefix="nml_lat_"))
    for backbone, ks, warm, iters in plan:
        torch.manual_seed(SEED)
        cfg = load_config(overrides=[f"volume.backbone={backbone}"])
        model = build_model(cfg, CLASSES, N_GEO, pretrained=False).eval()
        onnx_path = export_onnx(model, tmp / f"{backbone}.onnx", IMG)
        so = ort.SessionOptions(); so.intra_op_num_threads = ORT_THREADS; so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        for k in ks:
            x = dummy_inputs(model, 1, k, IMG, seed=SEED)
            xg = [t.cuda() for t in x]
            feeds = {n: t.numpy() for n, t in zip(INPUT_NAMES, x)}
            gpu = model.cuda()
            blocks = {
                "gpu_fp32": (lambda: gpu(*xg), True), "gpu_fp16": (None, True),
                "cpu_torch": (None, False), "cpu_onnxruntime": (lambda: sess.run(None, feeds), False)}
            for backend in ("gpu_fp32", "gpu_fp16", "cpu_torch", "cpu_onnxruntime"):
                wait_quiet(3.5, 30)
                la = loadavg().split()[0]
                with torch.no_grad():
                    if backend == "gpu_fp32":
                        gpu.cuda(); ts = timed(lambda: gpu(*xg), warm, iters, True)
                    elif backend == "gpu_fp16":
                        def f16():
                            with torch.autocast("cuda", dtype=torch.float16):
                                gpu(*xg)
                        ts = timed(f16, warm, iters, True)
                    elif backend == "cpu_torch":
                        gpu.cpu(); ts = timed(lambda: gpu(*x), warm, max(iters, 20) if iters < 50 else iters, False); gpu.cuda()
                    else:
                        ts = timed(blocks[backend][0], warm, iters, False)
                mode, gov = detect_power_mode()
                for i, t in enumerate(ts):
                    rows.append({"backbone": backbone, "backend": backend, "views_K": k, "iter": i, "latency_ms": t, "loadavg1_at_block_start": la,
                                 "torch_threads": TORCH_THREADS, "ort_threads": ORT_THREADS,
                                 "power_mode": mode, "cpu_governor": gov,
                                 "run_id": f"exp002_{now_tehran()[:10]}_{mode}",
                                 "measured_at_tehran": now_tehran(),
                                 "protocol": "exp002_measure (synthetic dummy_inputs; ORT intra_op=4; torch threads=4; cudnn.benchmark=False)"})
                print(f"  {backbone} K={k} {backend}: median {np.median(ts):.2f} ms (n={len(ts)}, load1={la}, power_mode={mode})")
            gpu.cpu()
        log_load(f"latency {backbone}:end")
        onnx_path.unlink()
    tmp.rmdir()
    mode, _ = detect_power_mode()
    write_csv(DATA / f"latency_raw_{mode}.csv", rows)


# ============================================================ onnx / params
def run_onnx() -> None:
    import onnxruntime as ort
    torch.set_num_threads(TORCH_THREADS)
    wait_quiet(); log_load("onnx:start")
    params, parity, real = [], [], []
    tmp = Path(tempfile.mkdtemp(prefix="nml_onnx_"))
    for backbone in ("mobilenetv3_large_100", "efficientnet_b0", "mobilenetv4_conv_small"):
        torch.manual_seed(SEED)
        model = build_model(load_config(overrides=[f"volume.backbone={backbone}"]), CLASSES, N_GEO, pretrained=False).eval()
        n_total = sum(p.numel() for p in model.parameters())
        n_bb = sum(p.numel() for p in model.backbone.parameters())
        path = export_onnx(model, tmp / "m.onnx", IMG, int(CFG.export.opset))
        params.append({"backbone": backbone, "params_total": n_total, "params_backbone": n_bb, "params_other": n_total - n_bb,
                       "onnx_size_mib": path.stat().st_size / 2**20, "onnx_opset": int(CFG.export.opset), "input_img_size_px": IMG})
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        if backbone == "mobilenetv3_large_100":
            for (b, v) in ((1, 1), (1, 2), (1, 4), (2, 3)):
                for seed in range(5):
                    inp = dummy_inputs(model, b, v, IMG, seed=100 * b + 10 * v + seed)
                    padded = False
                    if v > 1:
                        inp[4][0, -1] = 0.0; padded = True
                    with torch.no_grad():
                        ref = model(*inp)
                    out = sess.run(list(OUTPUT_NAMES), {n: t.numpy() for n, t in zip(INPUT_NAMES, inp)})
                    for name, o, r in zip(OUTPUT_NAMES, out, ref):
                        r = r.numpy()
                        parity.append({"batch": b, "views_K": v, "seed": seed, "padded_view": int(padded), "output": name,
                                       "max_abs_diff": float(np.abs(o - r).max()), "max_abs_ref": float(np.abs(r).max()),
                                       "max_rel_diff": float(np.abs(o - r).max() / (np.abs(r).max() + 1e-12))})
            # real preprocessed samples: K=1 (sample2) and K=2 (sample1 + sample2)
            views = []
            for name, img, dm, fm in sample_triplets():
                crop, g = load_view(img, dm, fm, IMG, 0.08, 127)
                views.append((crop, g.features))
            for label, sel in (("K1_sample2", [1]), ("K2_sample1_sample2", [0, 1])):
                K = len(sel)
                images = np.stack([views[i][0].transpose(2, 0, 1) for i in sel])[None].astype(np.float32)
                geo = np.stack([views[i][1] for i in sel])[None].astype(np.float32)
                inp = (torch.from_numpy(images), torch.from_numpy(geo), torch.zeros(1, K, dtype=torch.long), torch.zeros(1, K, dtype=torch.long), torch.ones(1, K))
                with torch.no_grad():
                    ref = model(*inp)
                out = sess.run(list(OUTPUT_NAMES), {n: t.numpy() for n, t in zip(INPUT_NAMES, inp)})
                for name, o, r in zip(OUTPUT_NAMES, out, ref):
                    r = r.numpy()
                    real.append({"input": label, "output": name, "torch_value_first": float(r.reshape(-1)[0]), "onnx_value_first": float(o.reshape(-1)[0]),
                                 "max_abs_diff": float(np.abs(o - r).max())})
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    write_csv(DATA / "model_params_onnx.csv", params)
    write_csv(DATA / "onnx_parity_random_inputs.csv", parity)
    write_csv(DATA / "onnx_parity_real_samples.csv", real)
    log_load("onnx:end")


ALLOW_ANY_GOVERNOR = False


def main() -> None:
    global ALLOW_ANY_GOVERNOR
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "geometry", "train_step", "latency", "onnx", "_train_child"])
    ap.add_argument("--amp", type=int, default=0); ap.add_argument("--bench", type=int, default=0); ap.add_argument("--order", type=int, default=0)
    ap.add_argument("--out-csv", type=str, default="")
    ap.add_argument("--allow-any-governor", action="store_true",
                    help="do not abort when the CPU governor is not 'performance' (results are still tagged)")
    a = ap.parse_args()
    ALLOW_ANY_GOVERNOR = bool(a.allow_any_governor)
    DATA.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if a.stage == "_train_child":
        run_train_step_child(bool(a.amp), bool(a.bench), a.order, out_csv=Path(a.out_csv) if a.out_csv else None); return
    mode, gov = require_performance_or_exit()
    t0 = time.time()
    if a.stage == "all":
        # never delete historical per-mode load logs; only start a fresh combined file for this session
        (DATA / "load_log.csv").unlink(missing_ok=True)
    if a.stage in ("all", "geometry"):
        run_geometry()
    if a.stage in ("all", "train_step"):
        run_train_step()
    if a.stage in ("all", "latency"):
        run_latency()
    if a.stage in ("all", "onnx"):
        run_onnx()
    write_json(LOGS / f"measure_{a.stage}_{mode}_provenance.json", {**provenance("ml/scripts/report/exp002_measure.py " + a.stage),
               "wall_seconds": round(time.time() - t0, 1), "seed": SEED, "torch_threads": TORCH_THREADS, "ort_threads": ORT_THREADS,
               "cv2_threads_default_for_measure": 1, "model_init": "random weights (pretrained=False), seed 0",
               "inputs": "synthetic random uint8 images for latency/training-step; real samples for geometry + parity-real",
               "power_mode": mode, "cpu_governor": gov})


if __name__ == "__main__":
    main()
