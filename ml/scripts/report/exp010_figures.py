"""EXP-010 figures, generated only from CSVs under report/experiments/EXP-010_depth_height_features/data/.

Laptop ablation figures are skipped until those CSVs exist. Ablation legends sit
between the title and the axes so they cover neither the title nor the bars.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from nutrition_ml.exp010_depth import DEFAULT_OUT_DIR  # noqa: E402

FOODS = ("polo", "ghormeh", "gheymeh", "estamboli")
FOOD_COLORS = {
    "polo": "#1f77b4",
    "ghormeh": "#2ca02c",
    "gheymeh": "#ff7f0e",
    "estamboli": "#d62728",
}
MODEL_ORDER = (
    "geo14_plus_ruler_ridge",
    "geo14_plus_ids_ridge",
    "depth_only_ridge",
    "ruler_plus_depth_ridge",
    "geo14_plus_ruler_plus_depth_ridge",
    "geo14_plus_ruler_plus_depth_plus_ids_ridge",
)
ANGLE_ORDER = ("A", "B", "C", "top", "unknown")
EXP009_DISH_MAE_ML = 28.024979331276633
EXP007_DISH_MAE_ML = 30.165835293856535
PROFILE_FEATURES = (
    ("depth_h_rim_to_center", "rim-to-center height (norm.)"),
    ("depth_h_neg_frac", "fraction of food below rim"),
    ("depth_h_p90", "p90 height (norm.)"),
)


def _csv_ready(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    return df


def _legend_below_title(ax, title: str, ncol: int, pad: float) -> None:
    """Place the title above a legend that sits just over the axes (EXP-009 style)."""
    ax.set_title(title, pad=pad)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=ncol,
        frameon=False,
        borderaxespad=0.0,
    )


def generate_figures(out_dir: str | Path | None = None) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    data, fig_dir = out_dir / "data", out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "legend.fontsize": 8, "axes.grid": True, "grid.alpha": 0.3,
        "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
    })
    written: list[Path] = []

    def save(fig, name: str) -> None:
        for ext in ("png", "svg"):
            path = fig_dir / f"{name}.{ext}"
            fig.savefig(path, dpi=300, bbox_inches="tight")
            written.append(path)
        plt.close(fig)

    summary = _csv_ready(data / "depth_ablation_summary.csv")
    if summary is not None and {"model", "mae_ml", "eval_unit"} <= set(summary.columns):
        part = summary[summary["eval_unit"] == "dish"].copy()
        if "status" in part.columns:
            part = part[part["status"].fillna("ok") == "ok"]
        if not part.empty:
            order = [m for m in MODEL_ORDER if m in set(part["model"].astype(str))]
            part = part.set_index("model").loc[order].reset_index()
            fig, ax = plt.subplots(figsize=(9.4, 5.4))
            vals = pd.to_numeric(part["mae_ml"], errors="coerce")
            ax.bar(range(len(part)), vals, color="#1f77b4")
            ax.axhline(EXP009_DISH_MAE_ML, color="#d62728", linestyle="--", linewidth=1.2,
                       label=f"EXP-009 geo14+ruler {EXP009_DISH_MAE_ML:.2f} mL")
            ax.axhline(EXP007_DISH_MAE_ML, color="#7f7f7f", linestyle="--", linewidth=1.2,
                       label=f"EXP-007 Stage 2 {EXP007_DISH_MAE_ML:.2f} mL")
            ax.set_xticks(range(len(part)))
            ax.set_xticklabels(part["model"].astype(str), rotation=25, ha="right")
            ax.set_ylabel("MAE vs true vol1 (mL)")
            _legend_below_title(ax, "EXP-010 depth ablation, primary multi-view dish MAE", ncol=2, pad=36)
            fig.tight_layout()
            fig.subplots_adjust(top=0.82)
            save(fig, "depth_ablation_mae")

    per_food = _csv_ready(data / "depth_ablation_per_food.csv")
    if per_food is not None and {"model", "food_class", "mae_ml"} <= set(per_food.columns):
        part = per_food.copy()
        if "eval_unit" in part.columns:
            dish = part[part["eval_unit"] == "dish"]
            if not dish.empty:
                part = dish
        fig, ax = plt.subplots(figsize=(9.4, 5.6))
        models = [m for m in MODEL_ORDER if m in set(part["model"].astype(str))]
        x = np.arange(len(models))
        width = 0.18
        for i, food in enumerate(FOODS):
            vals = []
            for model in models:
                hit = part[(part["model"] == model) & (part["food_class"] == food)]
                vals.append(float(hit["mae_ml"].iloc[0]) if len(hit) else np.nan)
            ax.bar(x + (i - 1.5) * width, vals, width=width, color=FOOD_COLORS[food], label=food)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=25, ha="right")
        ax.set_ylabel("dish MAE vs true vol1 (mL)")
        _legend_below_title(
            ax, "EXP-010 tabular ablation per food (ghormeh highlighted by colour)", ncol=4, pad=36,
        )
        fig.tight_layout()
        fig.subplots_adjust(top=0.82)
        save(fig, "depth_per_food_mae")

    by_angle = _csv_ready(data / "depth_ablation_by_angle.csv")
    if by_angle is not None and {"model", "camera_angle", "mae_ml"} <= set(by_angle.columns):
        fig, ax = plt.subplots(figsize=(9.4, 6.0))
        models = [m for m in MODEL_ORDER if m in set(by_angle["model"].astype(str))]
        angles = [a for a in ANGLE_ORDER if a in set(by_angle["camera_angle"].astype(str))]
        x = np.arange(len(angles))
        width = 0.8 / max(len(models), 1)
        for i, model in enumerate(models):
            vals = []
            for angle in angles:
                hit = by_angle[(by_angle["model"] == model) & (by_angle["camera_angle"] == angle)]
                vals.append(float(hit["mae_ml"].iloc[0]) if len(hit) else np.nan)
            ax.bar(x + (i - (len(models) - 1) / 2) * width, vals, width=width, label=model)
        ax.set_xticks(x)
        ax.set_xticklabels(angles)
        ax.set_xlabel("camera angle label from image_id")
        ax.set_ylabel("K=1 MAE vs true vol1 (mL)")
        _legend_below_title(ax, "EXP-010 tabular error by camera angle", ncol=2, pad=58)
        fig.tight_layout()
        fig.subplots_adjust(top=0.74)
        save(fig, "depth_error_by_angle")

    stats = _csv_ready(data / "depth_feature_stats.csv")
    needed = {"food_class", "depth_h_rim_to_center", "depth_h_neg_frac", "depth_h_p90"}
    if stats is not None and needed <= set(stats.columns):
        fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.6), sharey=False)
        foods = [f for f in FOODS if f in set(stats["food_class"].astype(str))]
        x = np.arange(len(foods))
        for ax, (col, ylabel) in zip(axes, PROFILE_FEATURES):
            vals = []
            colors = []
            for food in foods:
                hit = stats[stats["food_class"] == food]
                vals.append(float(hit[col].iloc[0]) if len(hit) else np.nan)
                colors.append(FOOD_COLORS[food])
            ax.bar(x, vals, color=colors)
            ax.set_xticks(x)
            ax.set_xticklabels(foods, rotation=20, ha="right")
            ax.set_ylabel(ylabel)
            ax.set_title(col)
        fig.suptitle("EXP-010 median height-feature profile by food", y=1.02)
        fig.tight_layout()
        save(fig, "depth_height_profile_by_food")

    return written


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT_DIR
    written = generate_figures(out)
    if not written:
        print(f"no charts written: source CSVs under {out / 'data'} are missing or empty")
        return
    for path in written:
        print("saved", path)


if __name__ == "__main__":
    main()
