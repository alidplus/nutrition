"""Shared helpers for report-generating scripts (paths, plotting style, provenance).

Rules (see /AGENTS.md): every figure is produced from a CSV saved under report/, never from in-memory-only data.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ML_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = ML_ROOT.parent
REPORT = PROJECT_ROOT / "report"
EXPERIMENTS = REPORT / "experiments"
DATASETS = REPORT / "datasets"
HDD = Path("/run/media/ali/STORAGE/nutrition")
N5K = HDD / "nutrition5k"
SAMPLES = HDD / "samples"

TEHRAN = _dt.timezone(_dt.timedelta(hours=3, minutes=30), "Asia/Tehran")

# consistent colours across the whole report
COLORS = {"train": "#1f77b4", "test": "#d62728", "cafe1": "#2ca02c", "cafe2": "#ff7f0e",
          "fp32": "#1f77b4", "fp16": "#d62728", "gpu_fp32": "#1f77b4", "gpu_fp16": "#d62728",
          "cpu_torch": "#2ca02c", "cpu_onnxruntime": "#ff7f0e", "paper": "#7f7f7f", "ours": "#1f77b4"}


def now_tehran() -> str:
    return _dt.datetime.now(TEHRAN).strftime("%Y-%m-%d %H:%M:%S %z (Asia/Tehran)")


def git_commit(repo: Path = ML_ROOT) -> str:
    try:
        sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
        return sha + ("+uncommitted-changes" if dirty else "")
    except Exception:
        return "unknown"


def loadavg() -> str:
    return Path("/proc/loadavg").read_text().strip()


def style() -> None:
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 10, "legend.fontsize": 9, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})


def save_fig(fig, out_dir: Path, name: str) -> list[Path]:
    """Write <name>.png (300 dpi) and <name>.svg."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "svg"):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    print("saved", *[p.relative_to(PROJECT_ROOT) for p in paths])
    return paths


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print("saved", path.relative_to(PROJECT_ROOT), f"({len(rows)} rows)")
    return path


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    print("saved", path.relative_to(PROJECT_ROOT))


def provenance(script: str) -> dict:
    return {"script": script, "generated_at": now_tehran(), "ml_git_commit": git_commit(),
            "python": sys.version.split()[0], "loadavg_1_5_15": loadavg().split()[:3]}
