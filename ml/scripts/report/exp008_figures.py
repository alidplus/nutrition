"""EXP-008 figures, generated only from CSVs under report/experiments/EXP-008_container_food_shortcut/data/.

Each figure is drawn only when its source CSV exists and is non-empty.
Audit figures can be drawn from the dishes.csv confound tables. Laptop-only
Stage 1 / Stage 2 / tabular figures are skipped until those CSVs exist.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from nutrition_ml.shortcut_test import DEFAULT_OUT_DIR  # noqa: E402

FOODS = ("polo", "ghormeh", "gheymeh", "estamboli")
CONTAINERS = (
    "rice_gray_plate",
    "rice_pink_plate",
    "rice_black_plate",
    "stew_gray_plate",
    "stew_pink_plate",
    "stew_black_bowl",
)
FOOD_COLORS = {
    "polo": "#1f77b4",
    "ghormeh": "#2ca02c",
    "gheymeh": "#ff7f0e",
    "estamboli": "#d62728",
}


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
        "axes.labelsize": 10, "legend.fontsize": 9, "axes.grid": True, "grid.alpha": 0.3,
        "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
    })
    written: list[Path] = []

    def save(fig, name: str) -> None:
        for ext in ("png", "svg"):
            path = fig_dir / f"{name}.{ext}"
            fig.savefig(path, dpi=300, bbox_inches="tight")
            written.append(path)
        plt.close(fig)

    counts = _csv_ready(data / "confound_food_x_container.csv")
    if counts is not None and {"food_class", "container", "n_dishes"} <= set(counts.columns):
        grid = np.zeros((len(FOODS), len(CONTAINERS)), dtype=float)
        lookup = {
            (str(r.food_class), str(r.container)): float(r.n_dishes)
            for r in counts.itertuples()
        }
        for i, food in enumerate(FOODS):
            for j, container in enumerate(CONTAINERS):
                grid[i, j] = lookup.get((food, container), 0.0)
        fig, ax = plt.subplots(figsize=(8.4, 4.2))
        im = ax.imshow(grid, cmap="Blues", vmin=0)
        ax.set_xticks(range(len(CONTAINERS)))
        ax.set_xticklabels(CONTAINERS, rotation=30, ha="right")
        ax.set_yticks(range(len(FOODS)))
        ax.set_yticklabels(FOODS)
        ax.set_xlabel("container")
        ax.set_ylabel("food class")
        ax.set_title("Dish counts: food class × container (excluded dishes dropped)")
        for i in range(len(FOODS)):
            for j in range(len(CONTAINERS)):
                ax.text(j, i, f"{int(grid[i, j])}", ha="center", va="center",
                        color="white" if grid[i, j] >= (grid.max() / 2 if grid.max() else 1) else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="n dishes")
        ax.grid(False)
        save(fig, "confound_food_x_container_heatmap")

    volume = _csv_ready(data / "confound_volume_by_container_food.csv")
    if volume is not None and {"group_kind", "container", "vol1_mean_ml"} <= set(volume.columns):
        part = volume[volume["group_kind"] == "container_food"].copy()
        if not part.empty:
            fig, ax = plt.subplots(figsize=(8.6, 4.6))
            x = np.arange(len(CONTAINERS))
            width = 0.18
            for i, food in enumerate(FOODS):
                means = []
                for container in CONTAINERS:
                    hit = part[(part["food_class"] == food) & (part["container"] == container)]
                    means.append(float(hit["vol1_mean_ml"].iloc[0]) if len(hit) else np.nan)
                ax.bar(x + (i - 1.5) * width, means, width=width, color=FOOD_COLORS[food], label=food)
            ax.set_xticks(x)
            ax.set_xticklabels(CONTAINERS, rotation=30, ha="right")
            ax.set_ylabel("mean visual volume vol1 (mL)")
            ax.set_xlabel("container")
            ax.set_title("Mean vol1 by container and food (dishes with a vol1 label)")
            ax.legend(ncol=4)
            save(fig, "confound_volume_by_container")

    stage1 = _csv_ready(data / "stage1_shortcut_summary.csv")
    if stage1 is not None and {"intervention", "food_acc"} <= set(stage1.columns):
        fig, ax = plt.subplots(figsize=(8.2, 4.4))
        labels = stage1["intervention"].astype(str).tolist()
        x = np.arange(len(labels))
        width = 0.36
        ax.bar(x - width / 2, pd.to_numeric(stage1["food_acc"], errors="coerce"),
               width=width, color="#1f77b4", label="food accuracy")
        if "plate_acc" in stage1.columns:
            ax.bar(x + width / 2, pd.to_numeric(stage1["plate_acc"], errors="coerce"),
                   width=width, color="#ff7f0e", label="plate accuracy")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("accuracy")
        ax.set_title("Stage 1 shortcut probes: food and plate accuracy")
        ax.legend()
        save(fig, "stage1_shortcut_accuracy")

    stage2 = _csv_ready(data / "stage2_shortcut_summary.csv")
    if stage2 is not None and {"probe", "mae_ml"} <= set(stage2.columns):
        part = stage2[stage2["view_mode"] == "primary_evenly_spaced"] if "view_mode" in stage2.columns else stage2
        if part.empty:
            part = stage2
        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        labels = part["probe"].astype(str).tolist()
        x = np.arange(len(labels))
        ax.bar(x, pd.to_numeric(part["mae_ml"], errors="coerce"), color="#1f77b4", label="MAE (mL)")
        ax.set_ylabel("MAE vs true vol1 (mL)")
        if "mean_abs_shift_ml" in part.columns:
            ax2 = ax.twinx()
            ax2.plot(x, pd.to_numeric(part["mean_abs_shift_ml"], errors="coerce"),
                     color="#d62728", marker="o", label="mean |shift| (mL)")
            ax2.set_ylabel("mean absolute prediction shift (mL)")
            ax2.spines["top"].set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_title("Stage 2 shortcut probes: MAE and prediction shift")
        ax.legend(loc="upper left")
        save(fig, "stage2_shortcut_mae_and_shift")

    tabular = _csv_ready(data / "tabular_baselines_summary.csv")
    if tabular is not None and {"model", "mae_ml"} <= set(tabular.columns):
        part = tabular.copy()
        if "view_mode" in part.columns:
            primary = part[part["view_mode"] == "primary_evenly_spaced"]
            if not primary.empty:
                part = primary
        if "status" in part.columns:
            part = part[part["status"].fillna("ok") == "ok"]
        if not part.empty:
            fig, ax = plt.subplots(figsize=(8.2, 4.4))
            labels = part["model"].astype(str).tolist()
            vals = pd.to_numeric(part["mae_ml"], errors="coerce")
            ax.bar(range(len(labels)), vals, color="#2ca02c")
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=25, ha="right")
            ax.set_ylabel("MAE vs true vol1 (mL)")
            ax.set_title("Tabular non-visual baselines vs neural Stage 2 (same test dishes)")
            save(fig, "tabular_vs_neural_mae")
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
