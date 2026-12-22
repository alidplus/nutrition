"""EXP-009 figures, generated only from CSVs under report/experiments/EXP-009_plate_metric_ruler/data/.

Laptop ablation figures are skipped until those CSVs exist. The container frustum
chart is drawn from `container_dimensions_summary.csv`, which comes from dishes.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from nutrition_ml.exp009_plate_ruler import DEFAULT_OUT_DIR  # noqa: E402

FOODS = ("polo", "ghormeh", "gheymeh", "estamboli")
FOOD_COLORS = {
    "polo": "#1f77b4",
    "ghormeh": "#2ca02c",
    "gheymeh": "#ff7f0e",
    "estamboli": "#d62728",
}
MODEL_ORDER = (
    "geo14_ridge",
    "geo14_plus_ids_ridge",
    "geo14_plus_angle_ridge",
    "ruler_only_ridge",
    "geo14_plus_ruler_ridge",
    "geo14_plus_ruler_plus_ids_ridge",
)
ANGLE_ORDER = ("A", "B", "C", "top", "unknown")


def _csv_ready(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    return df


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

    containers = _csv_ready(data / "container_dimensions_summary.csv")
    if containers is not None and {"container", "frustum_capacity_ml"} <= set(containers.columns):
        fig, ax = plt.subplots(figsize=(8.4, 4.4))
        labels = containers["container"].astype(str).tolist()
        vals = pd.to_numeric(containers["frustum_capacity_ml"], errors="coerce")
        ax.bar(range(len(labels)), vals, color="#1f77b4")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_ylabel("frustum capacity (mL)")
        ax.set_xlabel("container")
        ax.set_title("Verified container frustum capacity from dishes.csv")
        save(fig, "container_frustum_capacity")

    summary = _csv_ready(data / "tabular_ablation_summary.csv")
    if summary is not None and {"model", "mae_ml", "eval_unit"} <= set(summary.columns):
        part = summary[summary["eval_unit"] == "dish"].copy()
        if "status" in part.columns:
            part = part[part["status"].fillna("ok") == "ok"]
        if not part.empty:
            order = [m for m in MODEL_ORDER if m in set(part["model"].astype(str))]
            part = part.set_index("model").loc[order].reset_index()
            fig, ax = plt.subplots(figsize=(9.0, 4.6))
            vals = pd.to_numeric(part["mae_ml"], errors="coerce")
            ax.bar(range(len(part)), vals, color="#2ca02c")
            ax.set_xticks(range(len(part)))
            ax.set_xticklabels(part["model"].astype(str), rotation=25, ha="right")
            ax.set_ylabel("MAE vs true vol1 (mL)")
            ax.set_title("EXP-009 tabular ablation, primary multi-view dish MAE")
            save(fig, "plate_ruler_ablation_mae")

    by_angle = _csv_ready(data / "tabular_ablation_by_angle.csv")
    if by_angle is not None and {"model", "camera_angle", "mae_ml"} <= set(by_angle.columns):
        fig, ax = plt.subplots(figsize=(8.8, 4.6))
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
        ax.set_title("EXP-009 tabular error by camera angle")
        ax.legend(ncol=2)
        save(fig, "plate_ruler_error_by_angle")

    per_food = _csv_ready(data / "tabular_ablation_per_food.csv")
    if per_food is not None and {"model", "food_class", "mae_ml"} <= set(per_food.columns):
        part = per_food.copy()
        if "eval_unit" in part.columns:
            dish = part[part["eval_unit"] == "dish"]
            if not dish.empty:
                part = dish
        fig, ax = plt.subplots(figsize=(9.0, 4.6))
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
        ax.set_title("EXP-009 tabular ablation per food", pad=28)
        ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02))
        save(fig, "plate_ruler_per_food_mae")

    ellipse = _csv_ready(data / "ellipse_rim_vs_full.csv")
    if ellipse is not None and {"camera_angle", "camera_elevation_deg_full", "camera_elevation_deg_rim"} <= set(ellipse.columns):
        fig, ax = plt.subplots(figsize=(8.2, 4.6))
        angles = [a for a in ANGLE_ORDER if a in set(ellipse["camera_angle"].astype(str))]
        full_means, rim_means = [], []
        for angle in angles:
            part = ellipse[ellipse["camera_angle"] == angle]
            full_means.append(float(pd.to_numeric(part["camera_elevation_deg_full"], errors="coerce").mean()))
            rim_means.append(float(pd.to_numeric(part["camera_elevation_deg_rim"], errors="coerce").mean()))
        x = np.arange(len(angles))
        ax.plot(x, full_means, marker="o", color="#1f77b4", label="full dish|food ellipse")
        ax.plot(x, rim_means, marker="s", color="#d62728", label="visible rim ellipse")
        ax.set_xticks(x)
        ax.set_xticklabels(angles)
        ax.set_xlabel("camera angle label from image_id")
        ax.set_ylabel("estimated elevation (deg)")
        ax.set_title("Rim-fit vs full-silhouette camera elevation")
        ax.legend()
        save(fig, "ellipse_rim_vs_full_angle")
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
