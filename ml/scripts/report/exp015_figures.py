"""EXP-015 figures. Every chart is drawn from a CSV written by the experiment runner."""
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


def _summary_label(row) -> str:
    """Bar label for one neural_stage2_summary.csv row, derived from eval_unit / view_mode."""
    unit = str(row.get("eval_unit", "")).strip().lower()
    mode = str(row.get("view_mode", "")).strip().lower()
    if unit == "dish" or mode.startswith("primary"):
        return "EXP-015 dish\n(primary, evenly spaced)"
    if mode == "k1":
        return "EXP-015 K=1\n(single photo, per image)"
    return f"EXP-015 {unit or 'row'} ({mode})" if mode else f"EXP-015 {unit or 'row'}"


def generate_figures(out_dir: str | Path) -> list[Path]:
    out_dir = Path(out_dir)
    data, fig_dir = out_dir / "data", out_dir / "figures"
    _style()
    written: list[Path] = []

    summary = data / "neural_stage2_summary.csv"
    if summary.is_file():
        df = pd.read_csv(summary)
        dish = df[df["eval_unit"] == "dish"] if "eval_unit" in df.columns else df
        if not dish.empty:
            fig, ax = plt.subplots(figsize=(6.4, 4.2))
            # Label each bar from its own row, not from its position: the summary CSV
            # lists the image-level K=1 row before the dish-level primary row.
            labels = [_summary_label(row) for _, row in df.iterrows()]
            bars = ax.bar(labels, df["mae_ml"], color=COLORS.get("ours", "#1f77b4"))
            ax.bar_label(bars, fmt="%.2f mL", padding=3)
            ax.set_ylim(0, float(df["mae_ml"].max()) * 1.15)
            ax.set_ylabel("MAE (mL)")
            ax.set_title("EXP-015 visual-volume MAE")
            fig.tight_layout()
            _save(fig, fig_dir, "summary_mae", written)
            df.to_csv(fig_dir / "summary_mae.csv", index=False)

    curve = data / "training_curve.csv"
    if curve.is_file():
        df = pd.read_csv(curve)
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        if "train_loss" in df.columns:
            ax.plot(df["epoch"], df["train_loss"], label="train loss", color="#1f77b4")
        if "val_mae_ml" in df.columns:
            ax.plot(df["epoch"], df["val_mae_ml"], label="val dish MAE (mL)", color="#d62728")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss / MAE (mL)")
        ax.set_title("EXP-015 training curve")
        ax.legend()
        fig.tight_layout()
        _save(fig, fig_dir, "training_curve", written)
        df.to_csv(fig_dir / "training_curve.csv", index=False)

    cv = data / "cv_fold_metrics.csv"
    if cv.is_file():
        df = pd.read_csv(cv)
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.bar(df["fold"].astype(str), df["mae_ml"], color="#2ca02c")
        ax.set_xlabel("CV fold")
        ax.set_ylabel("held-out dish MAE (mL)")
        ax.set_title("EXP-015 grouped k-fold MAE")
        fig.tight_layout()
        _save(fig, fig_dir, "cv_fold_mae", written)
        df.to_csv(fig_dir / "cv_fold_mae.csv", index=False)
    return written


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(__file__).resolve().parents[3] / "report" / "experiments" / "EXP-015_stronger_stage2"
    )
    print(generate_figures(target))
