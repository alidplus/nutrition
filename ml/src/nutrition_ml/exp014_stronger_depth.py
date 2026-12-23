"""EXP-014: stronger depth models and higher-resolution depth maps.

    python -m nutrition_ml.exp014_stronger_depth --mode smoke --device cpu --seed 42
    python -m nutrition_ml.exp014_stronger_depth --mode preflight --backend dav2_base --cache-dir cache/v1_1024 --device auto
    python -m nutrition_ml.exp014_stronger_depth --mode extract --backend dav2_base --cache-dir cache/v1_1024 --device auto --seed 42
    python -m nutrition_ml.exp014_stronger_depth --mode tabular --charts --backend dav2_base --cache-dir cache/v1_1024 --seed 42
    python -m nutrition_ml.exp014_stronger_depth --mode compare --compare-backends dav2_small,dav2_base,dav2_large --charts --seed 42

The Ridge protocol is the EXP-010 `geo14_plus_ruler_plus_depth_ridge` fit on train only.
`dav2_small` maps from `ml/cache/v1_640` stay in `ml/cache/depth/dav2_small/`. Other
backend / cache-size pairs write `ml/cache/depth/<backend>_<size>/`.

Volume numbers are visual volume (`vol1_visual_ml`). Real volume (`vol3`) is not computed.
Public CSVs keep an allowlist of columns. Private Excel fields and image paths are never written.
Laptop metrics are written only after a real run; this module never invents them.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, class_space, load_config, resolve_path
from .data.v1_manifest import cache_paths
from .depth_backends import (
    ANYDEPTH_SETUP,
    build_backend,
    cache_backend_name,
    empty_cuda_cache,
    list_registered_backends,
    time_backend,
)
from .depth_features import cache_path_for, save_depth_map
from .eval_baselines import (
    DEFAULT_MANIFEST,
    PRIVATE_COLUMNS,
    VOLUME_KIND,
    VOLUME_NOTE,
    mape,
    resolve_device,
    write_public_csv,
)
from .exp010_depth import (
    DEFAULT_CONFIG,
    DEFAULT_DEPTH_CACHE,
    RIDGE_ALPHA,
    TABULAR_MODELS,
    run_tabular,
)
from .geometry import read_rgb
from .paired_stats import paired_dish_comparison
from .plate_ruler import DEFAULT_DISHES
from .queue.gpu import read_gpu
from .queue.provenance import read_host_facts
from .shortcut_test import load_split_manifest

REPO_ROOT = PROJECT_ROOT.parent
DEFAULT_OUT_DIR = REPO_ROOT / "report" / "experiments" / "EXP-014_stronger_depth"
TEHRAN_OFFSET_HOURS = 3.5
PRIMARY_MODEL = "geo14_plus_ruler_plus_depth_ridge"
BASELINE_BACKEND = "dav2_small"
BASELINE_CACHE_SIZE = 640
PATH_COLUMNS = frozenset({
    "image_path", "dish_mask_path", "food_mask_path", "rel_path",
    "raw_counterpart_rel_path", "container_mask_path",
})
SUMMARY_COLS = (
    "backend", "cache_size", "model", "eval_unit", "view_mode", "n", "n_dishes",
    "mae_ml", "rmse_ml", "mape_pct", "pct_mae", "bias_ml", "r2",
    "fit_split", "eval_split", "volume_kind", "status",
)
PAIRED_COLS = (
    "backend", "cache_size", "baseline_backend", "baseline_cache_size", "model",
    "eval_unit", "view_mode", "n_dishes", "n_candidate_better", "n_candidate_worse",
    "n_tie", "mean_abs_err_diff_ml", "boot95_lo_ml", "boot95_hi_ml",
    "bootstrap_n", "bootstrap_seed", "sign_test_p_two_sided", "wilcoxon_p_two_sided",
    "volume_kind",
)
PER_DISH_COLS = (
    "backend", "cache_size", "model", "dish_id", "food_class", "plate_type", "n_images",
    "true_vol1_ml", "pred_ml", "err_ml", "abs_err_ml",
    "eval_unit", "view_mode", "volume_kind",
)


def infer_cache_size(cache_dir: str | Path) -> int:
    name = Path(cache_dir).name
    if name.startswith("v1_"):
        try:
            return int(name.split("_", 1)[1])
        except ValueError:
            return 0
    return 0


def depth_cache_key(backend: str, cache_size: int) -> str:
    """Keep the EXP-010 `dav2_small` folder for the original 640 cache."""
    safe = cache_backend_name(backend)
    if safe == BASELINE_BACKEND and int(cache_size) == BASELINE_CACHE_SIZE:
        return BASELINE_BACKEND
    if int(cache_size) > 0:
        return f"{safe}_{int(cache_size)}"
    return safe


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def write_exp014_csv(path: Path, df: pd.DataFrame, columns) -> Path:
    leaked = [c for c in df.columns if str(c).strip().lower() in PRIVATE_COLUMNS or c in PATH_COLUMNS]
    if leaked:
        df = df.drop(columns=leaked, errors="ignore")
    return write_public_csv(path, df, columns)


def _peak_vram_mib() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    except Exception:
        return None
    gpu = read_gpu()
    used = gpu.get("memory_used_mib")
    return float(used) if used is not None else None


def _resolve_cli_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    cwd_cand = Path.cwd() / path
    if cwd_cand.exists():
        return cwd_cand
    return resolve_path(path)


def build_exp014_backend(args) -> object:
    name = str(args.backend)
    model_id = str(args.hf_model_id).strip() or None
    return build_backend(
        name,
        device=args.device,
        anydepth_repo=args.anydepth_repo or None,
        anydepth_checkpoint=args.anydepth_checkpoint or None,
        anydepth_variant=args.anydepth_variant,
        model_id=model_id,
        safe=True,
        amp=not bool(args.no_amp),
        allow_cpu_fallback=not bool(args.no_cpu_fallback),
        output_kind=str(args.output_kind),
    )


def run_smoke(args, out_dir: Path) -> dict:
    names = list_registered_backends()
    keys = {
        "dav2_small_640": depth_cache_key("dav2_small", 640),
        "dav2_base_1024": depth_cache_key("dav2_base", 1024),
        "dav2_large_640": depth_cache_key("dav2_large", 640),
    }
    payload = {
        "status": "ok",
        "mode": "smoke",
        "registered_backends": list(names),
        "cache_keys": keys,
        "primary_model": PRIMARY_MODEL,
        "ridge_alpha": RIDGE_ALPHA,
        "volume_kind": VOLUME_KIND,
        "vol3_computed": False,
        "note": "Smoke checks the registry and cache naming. It does not download weights or invent MAE.",
    }
    _write_json(out_dir / "logs" / "smoke_status.json", payload)
    print("smoke ok", ",".join(names))
    return payload


def run_preflight(args, out_dir: Path) -> dict:
    status_path = out_dir / "logs" / "preflight_status.json"
    cache_dir = Path(args.cache_dir)
    images_dir = cache_dir / "images"
    if not images_dir.is_dir():
        payload = {
            "status": "missing_cache",
            "cache_dir": str(cache_dir),
            "note": "Preflight needs cached photos. No VRAM number is invented.",
        }
        _write_json(status_path, payload)
        print("preflight skipped: image cache missing")
        return payload
    paths = sorted(images_dir.glob("*.jpg"))[:1]
    if not paths:
        payload = {"status": "empty_cache", "cache_dir": str(cache_dir)}
        _write_json(status_path, payload)
        return payload
    try:
        backend = build_exp014_backend(args)
        rgb = read_rgb(paths[0])
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        depth = backend.predict(rgb)
        payload = {
            "status": "ok",
            "backend": getattr(backend, "name", args.backend),
            "model_id": getattr(backend, "model_id", None),
            "cache_dir": str(cache_dir),
            "input_hw": [int(rgb.shape[0]), int(rgb.shape[1])],
            "depth_hw": [int(depth.shape[0]), int(depth.shape[1])],
            "load_dtype": getattr(backend, "load_dtype", None),
            "fallback_reason": getattr(backend, "fallback_reason", None),
            "peak_vram_mib": _peak_vram_mib(),
            "device": str(args.device),
        }
    except Exception as exc:  # noqa: BLE001
        payload = {
            "status": "failed",
            "backend": args.backend,
            "error": str(exc),
            "peak_vram_mib": _peak_vram_mib(),
            "note": "The model did not complete a 4 GB-safe forward pass.",
        }
        _write_json(status_path, payload)
        print(f"preflight failed: {exc}")
        return payload
    _write_json(status_path, payload)
    print(f"preflight {payload['backend']}: peak_vram_mib={payload['peak_vram_mib']}")
    return payload


def run_extract(args, classes, out_dir: Path) -> dict:
    status_path = out_dir / "logs" / "extract_status.json"
    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        payload = {
            "status": "missing_manifest",
            "manifest": str(manifest_path),
            "note": "Extract needs manifest_with_splits.csv. Cached maps are not invented.",
        }
        _write_json(status_path, payload)
        print("extract skipped: manifest missing")
        return payload
    df = load_split_manifest(manifest_path, classes)
    cache_dir = Path(args.cache_dir)
    cache_size = infer_cache_size(cache_dir)
    depth_root = Path(args.depth_cache)
    try:
        backend = build_exp014_backend(args)
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        payload = {"status": "backend_unavailable", "error": str(exc), "backend": args.backend}
        _write_json(status_path, payload)
        print(f"extract skipped: {exc}")
        return payload

    folder = depth_cache_key(getattr(backend, "name", args.backend), cache_size)
    rows = df.to_dict("records")
    if args.limit:
        rows = rows[: int(args.limit)]
    n_skip = n_write = n_missing = n_fail = 0
    t0 = time.perf_counter()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    for i, rec in enumerate(rows, start=1):
        image_id = str(rec["image_id"])
        dest = cache_path_for(folder, image_id, cache_root=depth_root)
        if dest.is_file():
            n_skip += 1
        else:
            paths = cache_paths(cache_dir, image_id)
            image_path = paths["image_path"]
            if not image_path.is_file():
                raw = rec.get("image_path")
                image_path = Path(str(raw)) if raw and Path(str(raw)).is_file() else image_path
            if not image_path.is_file():
                n_missing += 1
            else:
                try:
                    rgb = read_rgb(image_path)
                    depth = backend.predict(rgb)
                    save_depth_map(dest, depth, output_kind=backend.output_kind, backend=folder)
                    sidecar = dest.with_suffix(".json")
                    meta = json.loads(sidecar.read_text(encoding="utf-8"))
                    meta["source_cache_size"] = cache_size
                    meta["source_cache_dir"] = str(cache_dir)
                    meta["model_id"] = getattr(backend, "model_id", None)
                    sidecar.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                    n_write += 1
                except Exception as exc:  # noqa: BLE001
                    n_fail += 1
                    print(f"extract failed {image_id}: {exc}", flush=True)
                    empty_cuda_cache()
        if i % 50 == 0 or i == len(rows):
            print(
                f"extract {i}/{len(rows)} wrote={n_write} skipped={n_skip} "
                f"missing={n_missing} failed={n_fail} peak_vram_mib={_peak_vram_mib()}",
                flush=True,
            )

    payload = {
        "status": "ok" if n_missing == 0 and n_fail == 0 else "partial",
        "backend": folder,
        "cache_size": cache_size,
        "output_kind": backend.output_kind,
        "n_rows": int(len(rows)),
        "n_wrote": int(n_write),
        "n_skipped": int(n_skip),
        "n_missing_images": int(n_missing),
        "n_failed": int(n_fail),
        "depth_cache": str(depth_root / folder),
        "load_dtype": getattr(backend, "load_dtype", None),
        "fallback_reason": getattr(backend, "fallback_reason", None),
        "peak_vram_mib": _peak_vram_mib(),
        "wall_clock_s": float(time.perf_counter() - t0),
    }
    _write_json(status_path, payload)
    return payload


def _enrich_summary(df: pd.DataFrame, backend: str, cache_size: int) -> pd.DataFrame:
    out = df.copy()
    out["backend"] = backend
    out["cache_size"] = int(cache_size)
    if "mape_pct" not in out.columns:
        # EXP-010 writes pct_mae (MAE / mean GT). MAPE is computed later from per-dish rows when present.
        out["mape_pct"] = np.nan
    return out


def _mape_from_per_dish(per_dish: pd.DataFrame, model: str) -> float:
    part = per_dish[per_dish["model"] == model] if "model" in per_dish.columns else per_dish
    if part.empty:
        return float("nan")
    return mape(part["true_vol1_ml"], part["pred_ml"])


def run_backend_tabular(args, classes, cfg, out_dir: Path, backend: str, cache_dir: Path) -> dict:
    cache_size = infer_cache_size(cache_dir)
    folder = depth_cache_key(backend, cache_size)
    backend_dir = out_dir / "backends" / folder
    (backend_dir / "data").mkdir(parents=True, exist_ok=True)
    (backend_dir / "logs").mkdir(parents=True, exist_ok=True)
    payload = run_tabular(
        Path(args.manifest), Path(args.dishes), classes, cfg, backend_dir, int(args.seed),
        backend=folder, cache_root=Path(args.depth_cache), image_cache=cache_dir,
    )
    payload["cache_size"] = cache_size
    payload["cache_key"] = folder
    payload["image_cache"] = str(cache_dir)
    return payload


def _primary_per_dish(backend_dir: Path) -> pd.DataFrame | None:
    path = backend_dir / "data" / "depth_ablation_per_dish.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if "model" in df.columns:
        df = df[df["model"] == PRIMARY_MODEL].copy()
    return df


def run_compare(args, classes, cfg, out_dir: Path) -> dict:
    names = [p.strip() for p in str(args.compare_backends or args.backend).split(",") if p.strip()]
    if BASELINE_BACKEND not in names:
        names = [BASELINE_BACKEND] + names
    cache_dirs = []
    if args.compare_cache_dirs:
        cache_dirs = [Path(p.strip()) for p in str(args.compare_cache_dirs).split(",") if p.strip()]
    else:
        cache_dirs = [Path(args.cache_dir)]

    summary_rows = []
    per_dish_rows = []
    paired_rows = []
    parts = {}
    tables: dict[tuple[str, int], pd.DataFrame] = {}

    for cache_dir in cache_dirs:
        cache_size = infer_cache_size(cache_dir)
        for name in names:
            folder = depth_cache_key(name, cache_size)
            payload = run_backend_tabular(args, classes, cfg, out_dir, name, cache_dir)
            parts[folder] = {k: v for k, v in payload.items() if k != "parts"}
            backend_dir = out_dir / "backends" / folder
            summary_path = backend_dir / "data" / "depth_ablation_summary.csv"
            per_dish_path = backend_dir / "data" / "depth_ablation_per_dish.csv"
            if payload.get("status") != "ok" or not summary_path.is_file():
                continue
            summary = pd.read_csv(summary_path)
            per_dish = pd.read_csv(per_dish_path) if per_dish_path.is_file() else pd.DataFrame()
            for rec in summary.to_dict("records"):
                row = dict(rec)
                row["backend"] = folder
                row["cache_size"] = cache_size
                if rec.get("model") == PRIMARY_MODEL and rec.get("eval_unit") == "dish" and not per_dish.empty:
                    row["mape_pct"] = _mape_from_per_dish(per_dish, PRIMARY_MODEL)
                else:
                    row["mape_pct"] = float("nan")
                summary_rows.append(row)
            if not per_dish.empty:
                primary = per_dish[per_dish["model"] == PRIMARY_MODEL].copy()
                primary["backend"] = folder
                primary["cache_size"] = cache_size
                per_dish_rows.extend(primary.to_dict("records"))
                tables[(folder, cache_size)] = primary

    baseline_key = (depth_cache_key(BASELINE_BACKEND, BASELINE_CACHE_SIZE), BASELINE_CACHE_SIZE)
    # Prefer a freshly computed dav2_small 640 table; otherwise use any dav2_small table.
    baseline = tables.get(baseline_key)
    if baseline is None:
        for key, table in tables.items():
            if str(key[0]).startswith(BASELINE_BACKEND):
                baseline = table
                baseline_key = key
                break

    if baseline is not None:
        for (folder, cache_size), table in tables.items():
            if folder == baseline_key[0] and cache_size == baseline_key[1]:
                continue
            stats = paired_dish_comparison(baseline, table, seed=int(args.seed), n_boot=int(args.n_boot))
            paired_rows.append({
                "backend": folder,
                "cache_size": cache_size,
                "baseline_backend": baseline_key[0],
                "baseline_cache_size": baseline_key[1],
                "model": PRIMARY_MODEL,
                "eval_unit": "dish",
                "view_mode": "primary_evenly_spaced",
                "n_dishes": stats["n_dishes"],
                "n_candidate_better": stats["n_candidate_better"],
                "n_candidate_worse": stats["n_candidate_worse"],
                "n_tie": stats["n_tie"],
                "mean_abs_err_diff_ml": stats["mean_abs_err_diff_ml"],
                "boot95_lo_ml": stats["boot95_lo_ml"],
                "boot95_hi_ml": stats["boot95_hi_ml"],
                "bootstrap_n": stats["bootstrap_n"],
                "bootstrap_seed": stats["bootstrap_seed"],
                "sign_test_p_two_sided": stats["sign_test_p_two_sided"],
                "wilcoxon_p_two_sided": stats["wilcoxon_p_two_sided"],
                "volume_kind": VOLUME_KIND,
            })

    if summary_rows:
        write_exp014_csv(out_dir / "data" / "depth_backend_summary.csv", pd.DataFrame(summary_rows), SUMMARY_COLS)
    if per_dish_rows:
        write_exp014_csv(out_dir / "data" / "depth_backend_per_dish.csv", pd.DataFrame(per_dish_rows), PER_DISH_COLS)
    if paired_rows:
        write_exp014_csv(out_dir / "data" / "paired_vs_dav2_small.csv", pd.DataFrame(paired_rows), PAIRED_COLS)

    result = {
        "status": "ok" if summary_rows else "incomplete",
        "backends": parts,
        "n_summary_rows": len(summary_rows),
        "n_paired_rows": len(paired_rows),
        "note": "Metrics are written only when the laptop cache, depth maps and manifest are present.",
    }
    _write_json(out_dir / "logs" / "compare_status.json", result)
    return result


def generate_figures(out_dir: Path) -> list[Path]:
    scripts = PROJECT_ROOT / "scripts" / "report"
    sys.path.insert(0, str(scripts))
    from exp014_figures import generate_figures as _generate  # noqa: WPS433
    return _generate(out_dir)


def collect_meta(args, t0: float, device, parts: dict) -> dict:
    now_utc = datetime.now(timezone.utc)
    tehran_dt = datetime.fromtimestamp(now_utc.timestamp() + TEHRAN_OFFSET_HOURS * 3600, tz=timezone.utc)
    facts = read_host_facts()
    versions = {"python": sys.version.split()[0]}
    try:
        import torch
        versions["torch"] = torch.__version__
    except Exception:
        versions["torch"] = "unavailable"
    try:
        import transformers
        versions["transformers"] = transformers.__version__
    except Exception:
        versions["transformers"] = "unavailable"
    try:
        import sklearn
        versions["sklearn"] = sklearn.__version__
    except Exception:
        versions["sklearn"] = "unavailable"
    try:
        import scipy
        versions["scipy"] = scipy.__version__
    except Exception:
        versions["scipy"] = "unavailable"
    return {
        "generated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "generated_at_asia_tehran": tehran_dt.strftime("%Y-%m-%d %H:%M:%S") + " (Asia/Tehran, UTC+3:30)",
        "git_commit": facts.get("git_commit"),
        "hostname": facts.get("hostname"),
        "cpu_governor": facts.get("cpu_governor"),
        "power_mode": facts.get("power_mode"),
        "loadavg": facts.get("loadavg"),
        "device": str(device),
        "gpu": read_gpu(),
        "versions": versions,
        "seed": int(args.seed),
        "mode": args.mode,
        "backend": args.backend,
        "flags": {k: _jsonable(v) for k, v in vars(args).items()},
        "volume_kind": VOLUME_KIND,
        "volume_note": VOLUME_NOTE,
        "vol3_computed": False,
        "primary_model": PRIMARY_MODEL,
        "tabular_models": list(TABULAR_MODELS),
        "parts": parts,
        "wall_clock_s": float(time.perf_counter() - t0),
        "anydepth_setup": ANYDEPTH_SETUP,
        "registered_backends": list(list_registered_backends()),
    }


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="smoke",
                    choices=("smoke", "preflight", "benchmark", "extract", "tabular", "compare", "figures", "all"))
    ap.add_argument("--backend", default="dav2_base")
    ap.add_argument("--hf-model-id", default="", help="custom Hugging Face depth model id")
    ap.add_argument("--compare-backends", default="dav2_small,dav2_base,dav2_large")
    ap.add_argument("--compare-cache-dirs", default="", help="comma list, e.g. cache/v1_640,cache/v1_1024")
    ap.add_argument("--charts", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--dishes", default=str(DEFAULT_DISHES))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--cache-dir", default=str(PROJECT_ROOT / "cache" / "v1_640"))
    ap.add_argument("--depth-cache", default=str(DEFAULT_DEPTH_CACHE))
    ap.add_argument("--anydepth-repo", default="")
    ap.add_argument("--anydepth-checkpoint", default="")
    ap.add_argument("--anydepth-variant", default="dav2_sdt_vitb", choices=("dav2_sdt_vitb", "da3_sdt_vitl"))
    ap.add_argument("--output-kind", default="disparity", choices=("disparity", "depth"))
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-cpu-fallback", action="store_true")
    return ap.parse_args(argv)


def run_benchmark(args, out_dir: Path) -> dict:
    status_path = out_dir / "logs" / "benchmark_status.json"
    cache_dir = Path(args.cache_dir)
    images_dir = cache_dir / "images"
    if not images_dir.is_dir():
        payload = {"status": "missing_cache", "cache_dir": str(cache_dir)}
        _write_json(status_path, payload)
        return payload
    paths = sorted(images_dir.glob("*.jpg"))[: max(int(args.limit) or 8, 1)]
    try:
        backend = build_exp014_backend(args)
        frames = [read_rgb(p) for p in paths]
        timing = time_backend(backend, frames, warmup=1)
        payload = {
            "status": "ok",
            "backend": getattr(backend, "name", args.backend),
            "n_timed": timing["n"],
            "sec_per_image": timing["sec_per_image"],
            "peak_vram_mib": _peak_vram_mib(),
            "load_dtype": getattr(backend, "load_dtype", None),
            "note": "Timing estimate only. Official numbers need the laptop GTX 1050 and performance governor.",
        }
    except Exception as exc:  # noqa: BLE001
        payload = {"status": "backend_unavailable", "error": str(exc), "backend": args.backend}
    _write_json(status_path, payload)
    return payload


def run(argv=None) -> Path:
    args = argv if isinstance(argv, argparse.Namespace) else parse_args(argv)
    t0 = time.perf_counter()
    np.random.seed(int(args.seed))
    cfg = load_config(args.config)
    classes = class_space(cfg)
    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    for name in ("data", "logs", "figures"):
        (out_dir / name).mkdir(parents=True, exist_ok=True)

    args.dishes = str(_resolve_cli_path(args.dishes) or args.dishes)
    args.manifest = str(_resolve_cli_path(args.manifest) or args.manifest)
    args.config = str(_resolve_cli_path(args.config) or args.config)
    args.cache_dir = str(_resolve_cli_path(args.cache_dir) or args.cache_dir)
    args.depth_cache = str(_resolve_cli_path(args.depth_cache) or args.depth_cache)

    print(VOLUME_NOTE)
    print(f"EXP-014 mode={args.mode} backend={args.backend} device={device} seed={args.seed}")

    parts: dict = {}
    if args.mode == "smoke":
        parts["smoke"] = run_smoke(args, out_dir)
    if args.mode in {"preflight", "all"}:
        parts["preflight"] = run_preflight(args, out_dir)
    if args.mode in {"benchmark", "all"}:
        parts["benchmark"] = run_benchmark(args, out_dir)
    if args.mode in {"extract", "all"}:
        parts["extract"] = run_extract(args, classes, out_dir)
    if args.mode == "tabular":
        cache_dir = Path(args.cache_dir)
        folder = depth_cache_key(args.backend, infer_cache_size(cache_dir))
        parts["tabular"] = run_backend_tabular(args, classes, cfg, out_dir, args.backend, cache_dir)
        # Also score the dav2_small 640 baseline so the paired table can be written.
        if folder != BASELINE_BACKEND:
            parts["baseline"] = run_backend_tabular(
                args, classes, cfg, out_dir, BASELINE_BACKEND, PROJECT_ROOT / "cache" / "v1_640",
            )
        args.compare_backends = f"{BASELINE_BACKEND},{args.backend}"
        parts["compare"] = run_compare(args, classes, cfg, out_dir)
    if args.mode in {"compare", "all"}:
        parts["compare"] = run_compare(args, classes, cfg, out_dir)
    if args.charts or args.mode in {"figures", "all"}:
        parts["charts"] = [str(p) for p in generate_figures(out_dir)]

    meta = collect_meta(args, t0, device, parts)
    _write_json(out_dir / "logs" / "exp014_meta.json", meta)
    print(f"wrote {out_dir} in {meta['wall_clock_s']:.1f} s")
    return out_dir


def main(argv=None) -> None:
    run(argv)


if __name__ == "__main__":
    main()
