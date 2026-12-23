"""EXP-014 figures. Every chart is drawn from a CSV written by the experiment runner."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from _common import COLORS  # noqa: E402

PRIMARY = "geo14_plus_ruler_plus_depth_ridge"


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "legend.fontsize": 8, "axes.grid": True, "grid.alpha": 0.3,
        "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
    })


def _save(fig, fig_dir: Path, name: str, written: list[Path]) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        path = fig_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        written.append(path)
    plt.close(fig)


def generate_figures(out_dir: str | Path) -> list[Path]:
    out_dir = Path(out_dir)
    data, fig_dir = out_dir / "data", out_dir / "figures"
    _style()
    written: list[Path] = []

    summary = data / "depth_backend_summary.csv"
    if summary.is_file():
        df = pd.read_csv(summary)
        dish = df[(df["model"] == PRIMARY) & (df["eval_unit"] == "dish")].copy()
        if not dish.empty:
            dish["label"] = dish["backend"].astype(str)
            fig, ax = plt.subplots(figsize=(8.2, 4.6))
            ax.bar(dish["label"], dish["mae_ml"], color=COLORS.get("ours", "#1f77b4"))
            ax.set_ylabel("primary dish MAE (mL)")
            ax.set_xlabel("depth backend / cache")
            ax.set_title("EXP-014 Ridge primary MAE by depth backend")
            ax.tick_params(axis="x", rotation=20)
            fig.tight_layout()
            _save(fig, fig_dir, "backend_primary_mae", written)
            dish.to_csv(fig_dir / "backend_primary_mae.csv", index=False)

    paired = data / "paired_vs_dav2_small.csv"
    if paired.is_file():
        df = pd.read_csv(paired)
        if not df.empty:
            fig, ax = plt.subplots(figsize=(8.0, 4.4))
            labels = df["backend"].astype(str)
            ax.bar(labels, df["mean_abs_err_diff_ml"], color="#ff7f0e")
            ax.axhline(0.0, color="#7f7f7f", linewidth=1.0)
            ax.set_ylabel("mean dish abs-err difference (mL)\ncandidate − dav2_small")
            ax.set_xlabel("candidate backend")
            ax.set_title("EXP-014 paired dish difference vs dav2_small")
            ax.tick_params(axis="x", rotation=20)
            fig.tight_layout()
            _save(fig, fig_dir, "paired_vs_dav2_small", written)
            df.to_csv(fig_dir / "paired_vs_dav2_small.csv", index=False)
    return written


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(__file__).resolve().parents[3] / "report" / "experiments" / "EXP-014_stronger_depth"
    )
    print(generate_figures(target))
