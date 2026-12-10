"""Curate report-ready figures/tables (each figure paired with a same-named CSV) and build report/workbook.xlsx.

Run after the experiment scripts. Reads only CSVs already saved under report/. Figures that contain Ali's photos are never copied.
"""
from __future__ import annotations

import shutil

import pandas as pd
from openpyxl.utils import get_column_letter

from _common import DATASETS, EXPERIMENTS, PROJECT_ROOT, REPORT, now_tehran, write_csv

N5K = DATASETS / "nutrition5k"
V1 = DATASETS / "v1_samples"
E0, E2 = EXPERIMENTS / "EXP-000_environment", EXPERIMENTS / "EXP-002_v1_pipeline_smoke"
E3 = EXPERIMENTS / "EXP-003_v1_dataset_audit"
FIGS, TABS = REPORT / "figures", REPORT / "tables"
LIT = REPORT / "literature" / "data"

# ---- paper Table 3 (typed from the PDF, arXiv:2103.03375v2) -> CSV so it can be used in charts/workbook
T3 = [("baseline_always_mean", 150.8, 60.2, 124.6, 58.5, 8.2, 67.6, 12.5, 62.1, 10.5, 62.1),
      ("2d_portion_independent", 24.1, 9.5, None, None, 2.3, 18.3, 2.7, 13.9, 2.2, 12.0),
      ("2d_direct", 70.6, 26.1, 40.4, 18.8, 5.0, 34.2, 6.1, 31.9, 5.5, 29.5),
      ("depth_as_4th_channel", 47.6, 18.8, 40.7, 18.9, 2.27, 18.1, 4.6, 23.8, 3.7, 20.9),
      ("volume_scalar_end_to_end", 41.3, 16.5, 29.4, 13.7, 3.0, 25.5, 4.5, 22.0, 5.2, 31.1)]
cols = ["method", "calories_mae_kcal", "calories_mae_pct", "mass_mae_g", "mass_mae_pct", "fat_mae_g", "fat_mae_pct", "carb_mae_g", "carb_mae_pct", "protein_mae_g", "protein_mae_pct"]
LIT.mkdir(parents=True, exist_ok=True)
t3 = pd.DataFrame(T3, columns=cols)
t3.to_csv(LIT / "nutrition5k_paper_table3.csv", index=False)
# internal consistency check used in literature note: mean of macro %MAE equals the aggregate quoted in the text
agg = t3.assign(macro_pct_mean=t3[["fat_mae_pct", "carb_mae_pct", "protein_mae_pct"]].mean(axis=1).round(1))[["method", "macro_pct_mean"]]
agg["aggregate_quoted_in_paper_text"] = [None, 14.7, 31.9, 20.9, 26.2]
agg.to_csv(LIT / "nutrition5k_paper_macro_aggregate_check.csv", index=False)
print(agg.to_string())

# ---- figure -> (source csv, optional column subset)
d = pd.read_csv(N5K / "data" / "dish_values.csv")
subsets = {
    "n5k_distributions_box": d[["dish_id", "split", "calories_kcal", "mass_g", "fat_g", "carb_g", "protein_g", "num_ingrs_count"]],
    "n5k_atwater_consistency": d[["dish_id", "split", "calories_kcal", "atwater_kcal", "atwater_rel_diff"]],
    "n5k_depth_validity": d[["dish_id", "split", "depth_nonzero_ratio", "depth_mean_nonzero_raw", "depth_max_raw"]],
}
pairs = [
    ("n5k_split_counts", N5K / "figures" / "split_counts", N5K / "data" / "official_split_counts.csv"),
    ("n5k_distributions_hist", N5K / "figures" / "distributions_hist", N5K / "data" / "hist_bins.csv"),
    ("n5k_distributions_box", N5K / "figures" / "distributions_box", None),
    ("n5k_atwater_consistency", N5K / "figures" / "atwater_consistency", None),
    ("n5k_depth_validity", N5K / "figures" / "depth_validity", None),
    ("n5k_baseline_vs_paper", N5K / "figures" / "baseline_vs_paper", N5K / "data" / "baseline_mae_vs_paper.csv"),
    ("n5k_top_ingredients", N5K / "figures" / "top_ingredients", N5K / "data" / "top25_ingredients_by_dish_count.csv"),
    ("v1_mask_gray_histogram", V1 / "figures" / "mask_gray_histogram", V1 / "data" / "mask_gray_histogram.csv"),
    ("exp002_geometry_features", E2 / "figures" / "geometry_features", E2 / "data" / "geometry_features.csv"),
    ("exp002_geometry_timing", E2 / "figures" / "geometry_timing", E2 / "data" / "geometry_timing_raw.csv"),
    ("exp002_train_step_fp32_vs_fp16", E2 / "figures" / "train_step_fp32_vs_fp16", E2 / "data" / "train_step_raw.csv"),
    ("exp002_latency_boxplot", E2 / "figures" / "latency_boxplot", E2 / "data" / "latency_summary.csv"),
    ("exp002_latency_backbones_k1", E2 / "figures" / "latency_backbones_k1", E2 / "data" / "latency_summary.csv"),
    ("exp002_latency_power_mode", E2 / "figures" / "latency_power_mode", E2 / "data" / "latency_power_mode_comparison.csv"),
    ("exp002_train_step_power_mode", E2 / "figures" / "train_step_power_mode", E2 / "data" / "train_step_power_mode_comparison.csv"),
    ("exp002_onnx_parity", E2 / "figures" / "onnx_parity", E2 / "data" / "onnx_parity_random_inputs.csv"),
    ("exp003_counts_per_food", E3 / "figures" / "counts_per_food", E3 / "data" / "per_food_summary.csv"),
    ("exp003_images_per_sample", E3 / "figures" / "images_per_sample", E3 / "data" / "per_sample_inventory.csv"),
    ("exp003_resolution_hist", E3 / "figures" / "resolution_hist", E3 / "data" / "resolution_counts.csv"),
    ("exp003_mask_coverage", E3 / "figures" / "mask_coverage", E3 / "data" / "mask_coverage_summary.csv"),
    ("exp003_issue_counts", E3 / "figures" / "issue_counts", E3 / "data" / "issue_counts.csv"),
    ("exp003_weight_vs_volume", E3 / "figures" / "weight_vs_volume", E3 / "data" / "excel_samples_public.csv"),
    ("exp002_model_size", E2 / "figures" / "model_size", E2 / "data" / "model_params_onnx.csv"),
]
FIGS.mkdir(exist_ok=True); TABS.mkdir(exist_ok=True)
manifest = []
for name, fig, csv in pairs:
    for ext in ("png", "svg"):
        shutil.copyfile(f"{fig}.{ext}", FIGS / f"{name}.{ext}")
    if csv is None:
        subsets[name].to_csv(FIGS / f"{name}.csv", index=False)
        shutil.copyfile(FIGS / f"{name}.csv", TABS / f"{name}.csv")
        src = "subset of datasets/nutrition5k/data/dish_values.csv"
    else:
        shutil.copyfile(csv, FIGS / f"{name}.csv"); shutil.copyfile(csv, TABS / f"{name}.csv")
        src = str(csv.relative_to(REPORT))
    manifest.append({"figure": f"figures/{name}.png", "svg": f"figures/{name}.svg", "paired_csv": f"figures/{name}.csv", "source": src,
                     "original_figure": str(fig.relative_to(REPORT)) + ".png"})
extra_tables = {"env_environment": E0 / "data" / "environment.csv", "n5k_summary_stats": N5K / "data" / "summary_stats.csv",
                "n5k_atwater_summary": N5K / "data" / "atwater_summary.csv", "n5k_image_integrity": N5K / "data" / "image_integrity.csv",
                "n5k_depth_summary": N5K / "data" / "depth_summary.csv", "n5k_paper_table2_vs_ours_means": N5K / "data" / "paper_table2_vs_ours_means.csv",
                "exp002_train_step_summary": E2 / "data" / "train_step_summary.csv", "exp002_latency_summary": E2 / "data" / "latency_summary.csv",
                "exp002_latency_power_mode": E2 / "data" / "latency_power_mode_comparison.csv",
                "exp002_train_step_power_mode": E2 / "data" / "train_step_power_mode_comparison.csv",
                "exp002_geometry_timing_summary": E2 / "data" / "geometry_timing_summary.csv", "exp002_onnx_parity_summary": E2 / "data" / "onnx_parity_summary.csv",
                "exp002_onnx_parity_real_samples": E2 / "data" / "onnx_parity_real_samples.csv", "v1_samples_inventory": V1 / "data" / "samples_inventory.csv",
                "v1_expected_manifest_schema": V1 / "data" / "expected_manifest_schema.csv", "paper_nutrition5k_table3": LIT / "nutrition5k_paper_table3.csv",
                "exp003_file_type_counts": E3 / "data" / "file_type_counts.csv", "exp003_excel_column_profile": E3 / "data" / "excel_column_profile.csv",
                "exp003_container_by_food": E3 / "data" / "container_by_food.csv", "exp003_videos": E3 / "data" / "videos.csv",
                "exp003_annotated_views": E3 / "data" / "annotated_views.csv", "exp003_issues": E3 / "data" / "issues.csv",
                "exp003_mask_encoding_summary": E3 / "data" / "mask_encoding_summary.csv", "exp003_auxiliary_photos": E3 / "data" / "auxiliary_photos.csv"}
for n, p in extra_tables.items():
    shutil.copyfile(p, TABS / f"{n}.csv")
pd.DataFrame(manifest).to_csv(REPORT / "figures" / "_figure_index.csv", index=False)

# ---- workbook
sheets = {"environment": "env_environment", "n5k_split_counts": "n5k_split_counts", "n5k_summary_stats": "n5k_summary_stats", "n5k_atwater": "n5k_atwater_summary",
          "n5k_image_integrity": "n5k_image_integrity", "n5k_depth": "n5k_depth_summary", "n5k_baseline_vs_paper": "n5k_baseline_vs_paper",
          "n5k_means_vs_paper": "n5k_paper_table2_vs_ours_means", "paper_table3": "paper_nutrition5k_table3", "v1_samples": "v1_samples_inventory",
          "v1_manifest_schema": "v1_expected_manifest_schema", "geometry_features": "exp002_geometry_features", "geometry_timing": "exp002_geometry_timing_summary",
          "train_step": "exp002_train_step_summary", "latency": "exp002_latency_summary",
          "latency_power_mode": "exp002_latency_power_mode", "train_step_power_mode": "exp002_train_step_power_mode",
          "onnx_parity": "exp002_onnx_parity_summary",
          "model_params_onnx": "exp002_model_size",
          "v1_per_food": "exp003_counts_per_food", "v1_per_sample": "exp003_images_per_sample", "v1_excel_labels": "exp003_weight_vs_volume",
          "v1_excel_profile": "exp003_excel_column_profile", "v1_file_types": "exp003_file_type_counts", "v1_containers": "exp003_container_by_food",
          "v1_views": "exp003_annotated_views", "v1_videos": "exp003_videos", "v1_resolution": "exp003_resolution_hist",
          "v1_mask_coverage": "exp003_mask_coverage", "v1_mask_encoding": "exp003_mask_encoding_summary", "v1_issue_counts": "exp003_issue_counts", "v1_issues": "exp003_issues"}
src_of = {"n5k_split_counts": "n5k_split_counts"}
with pd.ExcelWriter(REPORT / "workbook.xlsx", engine="openpyxl") as xw:
    idx = pd.DataFrame([{"sheet": s, "source_csv": f"tables/{t}.csv"} for s, t in sheets.items()])
    idx.loc[len(idx)] = {"sheet": "(generated)", "source_csv": f"ml/scripts/report/build_report_assets.py at {now_tehran()}"}
    idx.to_excel(xw, sheet_name="index", index=False)
    for s, t in sheets.items():
        pd.read_csv(TABS / f"{t}.csv").to_excel(xw, sheet_name=s[:31], index=False)
    for ws in xw.book.worksheets:
        ws.freeze_panes = "A2"
        for i, col in enumerate(ws.iter_cols(min_row=1, max_row=min(ws.max_row, 60)), 1):
            ws.column_dimensions[get_column_letter(i)].width = min(60, max(10, max(len(str(c.value)) if c.value is not None else 0 for c in col) + 2))
print("workbook sheets:", len(sheets) + 1)
