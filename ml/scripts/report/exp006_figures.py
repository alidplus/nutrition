"""EXP-006 figures, generated only from the CSVs under report/experiments/EXP-006_gtx1050_baseline_speed/data/."""
from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt

from _common import EXPERIMENTS, save_fig, style, write_csv

OUT = EXPERIMENTS / "EXP-006_gtx1050_baseline_speed"
DATA, FIG = OUT / "data", OUT / "figures"

FP32 = "#1f77b4"
AMP = "#d62728"
OOM = "#7f7f7f"
CHOSEN = "#2ca02c"


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _stage1_color(row) -> str:
    if str(row.status).startswith("OOM"):
        return OOM
    if row.run_name == "s1_b8_amp_nondet":
        return CHOSEN
    return AMP if _as_bool(row.amp) else FP32


def fig_stage1_epoch_time() -> None:
    raw = pd.read_csv(DATA / "stage1_microbenchmark.csv")
    plot = raw.copy()
    plot["estimated_full_epoch_min"] = pd.to_numeric(plot["estimated_full_epoch_min"], errors="coerce")
    fig_csv = plot[[
        "run_name", "imgsz_px", "batch", "amp", "workers", "deterministic", "extra_setting",
        "estimated_full_epoch_min", "status",
    ]]
    write_csv(FIG / "stage1_estimated_full_epoch_min.csv", fig_csv.to_dict("records"))

    ok = plot[plot["estimated_full_epoch_min"].notna()].copy()
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    colors = [_stage1_color(r) for r in ok.itertuples()]
    bars = ax.bar(ok["run_name"], ok["estimated_full_epoch_min"], color=colors)
    ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_ylabel("estimated full epoch (min)")
    ax.set_xlabel("Stage 1 micro-benchmark run")
    ax.set_title("Stage 1 YOLO11n-seg: extrapolated full-epoch time on the GTX 1050")
    ax.tick_params(axis="x", rotation=55, labelsize=8)
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc=FP32, label="fp32"),
        plt.Rectangle((0, 0), 1, 1, fc=AMP, label="AMP"),
        plt.Rectangle((0, 0), 1, 1, fc=CHOSEN, label="chosen: s1_b8_amp_nondet"),
    ]
    ax.legend(handles=handles, loc="upper right")
    fig.tight_layout()
    save_fig(fig, FIG, "stage1_estimated_full_epoch_min")


def fig_stage2_epoch2() -> None:
    raw = pd.read_csv(DATA / "stage2_microbenchmark.csv")
    fig_csv = raw[[
        "run_name", "batch_size", "amp", "workers", "epoch_2_s",
        "estimated_60_epochs_including_prep_min", "status",
    ]]
    write_csv(FIG / "stage2_epoch2_s.csv", fig_csv.to_dict("records"))

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    colors = [AMP if _as_bool(v) else FP32 for v in raw["amp"]]
    colors = [CHOSEN if name == "s2_b4_fp32_w2" else c for name, c in zip(raw["run_name"], colors)]
    bars = ax.bar(raw["run_name"], raw["epoch_2_s"], color=colors)
    ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_ylabel("epoch 2 time (s)")
    ax.set_xlabel("Stage 2 micro-benchmark run")
    ax.set_title("Stage 2 volume net: epoch 2 time on the GTX 1050 (2-epoch runs)")
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc=FP32, label="fp32"),
        plt.Rectangle((0, 0), 1, 1, fc=AMP, label="AMP"),
        plt.Rectangle((0, 0), 1, 1, fc=CHOSEN, label="kept baseline: s2_b4_fp32_w2"),
    ]
    ax.legend(handles=handles, loc="upper left")
    fig.tight_layout()
    save_fig(fig, FIG, "stage2_epoch2_s")


def main() -> None:
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_stage1_epoch_time()
    fig_stage2_epoch2()


if __name__ == "__main__":
    main()
