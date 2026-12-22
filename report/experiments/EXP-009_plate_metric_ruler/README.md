# EXP-009 - Plate-as-metric-ruler ablation

**Question:** do the verified container millimetres, an explicit camera-elevation angle, and a plate-rim ellipse turn the plate into a metric ruler that improves **visual volume (vol1, mL)** beyond the 14 scale-free geometry ratios used by v1 Stage 2?
**Status (2026-12-22, Asia/Tehran):** container geometry was computed on this repository's `ml/data_manifest/dishes.csv`. The tabular ridge ablation and the opt-in neural training run need Ali's laptop files (training manifest, cached masks, GTX 1050) and are marked *Pending laptop run*. No ablation or neural test number in those sections is estimated or filled in by hand.
**Volume target:** Stage 2 is trained on `vol1_visual_ml`. Real volume (`vol3`) is **not** computed in inference: the repository does not implement the class-dependent vol3/vol1 conversion (D-024). All volume errors in this experiment, once measured, are visual-volume errors. `logs/exp009_meta.json` records `vol3_computed: false`.

This README is the full record for EXP-009. `report/README.md`, `report/decisions.md`, `report/journal.md`, and `report/experiments/EXP-008_container_food_shortcut/README.md` are left unchanged so this experiment can merge without colliding with other documentation edits.

## Why this test exists
EXP-007 measured the v1 Stage 2 oracle multi-view MAE at **30.17 mL** (`R²=0.867`) on 11 test dishes / 429 images. EXP-008 then showed that a zero-pixel Ridge regression on the 14 scale-free mask-geometry features plus food/plate ids reached **31.49 mL** (`R²=0.856`) — only 1.32 mL worse than the neural net. Zeroing those 14 geometry features wrecked Stage 2.

The v1 geometry vector never uses the six verified container dimensions in `ml/data_manifest/dishes.csv`. It also never converts `dish_ellipse_ratio` into an explicit camera angle, and it fits `cv2.fitEllipse` on `dish | food`, which is skewed when food sticks above the rim at low camera angle **A**.

Jargon used below, in one line each:

- **Ellipse foreshortening:** a circle viewed from an angle projects to an ellipse. The major axis stays close to the true diameter; the minor axis shrinks.
- **Camera elevation `theta`:** `arcsin(clip(minor/major, 0.05, 1.0))`. Top-down views give `theta ≈ 90°`. The lower clamp keeps `1/sin(theta)` finite when a near-edge-on fit collapses; the upper clamp covers numerical fits whose minor axis slightly exceeds the major axis.
- **De-projection:** projected area is recovered as `area_px / px_per_mm² / sin(theta)`. `px_per_mm = major_px / container_diameter_mm` uses the major axis, which is invariant to tilt for a circle whose camera axis crosses near the plate centre.
- **Frustum capacity:** geometric container volume `π h / 3 * (R² + R r + r²) / 1000` in mL, with `R = diameter/2`, `r = outer_bottom_diameter/2`, and `h = inner_depth`. This is a container proxy, not the food volume.
- **Rim-fit fallback:** if too few visible rim pixels remain (`dish & ~food`), the fitter falls back to the full dish ellipse and sets `rim_fit_fallback=1`.

## Setup
- Code: `python -m nutrition_ml.exp009_plate_ruler` (`ml/src/nutrition_ml/exp009_plate_ruler.py`). Feature module: `ml/src/nutrition_ml/plate_ruler.py`. Figures: `ml/scripts/report/exp009_figures.py`, drawn only from the CSVs.
- Seed: 42 (`--seed`). Device: `--device auto|cpu|cuda` (tabular ablation is CPU / zero-GPU).
- Privacy (D-019 / D-030): public CSVs keep an allowlist of ids, class names, volumes and errors. `source`, `note`, and image paths are dropped. No photos, masks, or weights are committed.
- `geometry.py` still returns the same 14 scale-free features. Stage 2 keeps `n_geo=14` unless `volume.use_plate_ruler: true`.
- Tabular evaluation, when run, uses the same grouped v1 train/val/test split as EXP-007 / EXP-008 (`seed=42`, **11 test dishes / 429 images**) and the same `k1` and `primary_evenly_spaced` view subsets from `eval_baselines.py`.
- Ridge models are fit on the **train** split only. StandardScaler statistics never see test rows.

### Commands (Ali's laptop)
Container audit, which also runs on a machine that only has the manifest:

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp009_plate_ruler --mode audit --charts --device cpu --seed 42
```

Fast tabular ablation (~1 min) after `git pull`, with `manifest_with_splits.csv` and `ml/cache/v1_640/` present:

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp009_plate_ruler --mode tabular --charts --device auto --seed 42
```

`--mode all` writes the audit first; tabular then records a missing-file status under `logs/` if the laptop files are absent, and does not invent metrics.

Opt-in neural training run (~4 min on the GTX 1050), using the D-047 settings (`batch_size: 4`, `amp: false`, `num_workers: 2`, `epochs: 60`, `seed: 42`) and `use_plate_ruler: true`:

```bash
cd ml
.venv/bin/python -m nutrition_ml.train_volume --config configs/volume_v2_plate_ruler.yaml --run-name exp009_plate_ruler
```

Compare the resulting test MAE against the EXP-007 v1 baseline **30.17 mL**. The v1 config `configs/baseline_volume_v1.yaml` keeps `use_plate_ruler: false`.

Redraw figures from the CSVs (does not re-run models):

```bash
cd ml/scripts/report
../../.venv/bin/python exp009_figures.py
```

Print the neural command without training:

```bash
cd ml
.venv/bin/python -m nutrition_ml.exp009_plate_ruler --mode train-config --seed 42
```

## Hypotheses
1. **H1 (metric scale):** physical millimetre features recover volume without food/plate ids, because the verified container size replaces part of the `plate_id` shortcut.
2. **H2 (angle):** adding explicit `theta`, `sin/cos`, and the rim-fit delta improves on the 14 scale-free ratios, especially at camera angle **A**.
3. **H3 (rim fit):** the visible-rim ellipse disagrees with the full `dish | food` ellipse most at low angle, where food sits above the rim.
4. **H4 (neural):** Stage 2 trained with the metric-ruler vector appended (`n_geo = 14 + 21`) beats the v1 30.17 mL oracle multi-view MAE on the same test split.

H1-H4 stay open until the laptop run. The container table below is a dataset fact, not a model result.

## Part 1 - Verified container geometry (computed from `dishes.csv`)
Ran on 2026-12-22 16:17 Asia/Tehran with `--mode audit --charts --seed 42`. Source file: `ml/data_manifest/dishes.csv`. No photos, cache, or checkpoints were read. Provenance: `logs/exp009_meta.json` (git commit `ecf62accece912c6df8279e1c342fcad037d4f96`, Python 3.12.3). Missing `container_rim_thickness_mm` is stored as `0` with `rim_thickness_missing=1`.

Frustum capacity uses `π h / 3 * (R² + R r + r²) / 1000` with the verified millimetre columns. Values below are copied from `data/container_dimensions_summary.csv`.

| container | diameter_mm | inner_depth_mm | outer_height_mm | hollow_arc_mm | outer_bottom_diameter_mm | rim_thickness_mm | rim_thickness_missing | frustum_capacity_ml |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rice_black_plate | 245.0 | 19.0 | 26.0 | 257.0 | 170.0 | 5.0 | 0 | 649.5046461756048 |
| rice_gray_plate | 239.0 | 13.0 | 20.0 | 245.0 | 141.0 | 0.0 | 1 | 376.7589023737973 |
| rice_pink_plate | 255.0 | 15.0 | 21.5 | 263.0 | 147.0 | 0.0 | 1 | 487.41417321363934 |
| stew_black_bowl | 149.0 | 47.0 | 55.0 | 190.0 | 65.0 | 2.0 | 0 | 444.330371562309 |
| stew_gray_plate | 180.0 | 26.0 | 31.0 | 196.0 | 88.0 | 0.0 | 1 | 381.07100009023713 |
| stew_pink_plate | 228.0 | 26.0 | 34.0 | 244.0 | 110.0 | 0.0 | 1 | 606.9200959568074 |

![Verified container frustum capacity](figures/container_frustum_capacity.png)

Rice plates are wide and shallow, so their frustum capacity is not ordered by diameter alone: `rice_black_plate` has the largest capacity (`649.5046461756048` mL) because its inner depth is 19 mm and its outer bottom diameter is 170 mm. These capacities are geometric proxies for the empty container, not measured food volumes.

## Part 2 - Tabular ablation (*Pending laptop run*)
Needs `manifest_with_splits.csv` and readable dish/food masks. This VM run recorded `logs/tabular_status.json` status `missing_manifest` and wrote no ablation metrics.

When the laptop run finishes, this section will report, from the CSVs only:

| model | what it sees | dish MAE (mL) | R² |
|---|---|---:|---:|
| `geo14_ridge` | 14 scale-free geometry features | *Pending laptop run* | *Pending laptop run* |
| `geo14_plus_ids_ridge` | 14 + food/plate ids (EXP-008 benchmark 31.49 mL) | *Pending laptop run* | *Pending laptop run* |
| `geo14_plus_angle_ridge` | 14 + `theta_deg`, `sin/cos`, rim-fit delta | *Pending laptop run* | *Pending laptop run* |
| `ruler_only_ridge` | physical metric-ruler features, no ids | *Pending laptop run* | *Pending laptop run* |
| `geo14_plus_ruler_ridge` | 14 + metric ruler, no ids | *Pending laptop run* | *Pending laptop run* |
| `geo14_plus_ruler_plus_ids_ridge` | everything | *Pending laptop run* | *Pending laptop run* |

Also pending: `data/tabular_ablation_per_food.csv`, `data/tabular_ablation_per_dish.csv`, `data/tabular_ablation_by_angle.csv` (A vs B vs C vs top), and `data/ellipse_rim_vs_full.csv`.

Figures that wait on those CSVs:

| Figure | Source CSV |
|---|---|
| `figures/plate_ruler_ablation_mae.{png,svg}` | `data/tabular_ablation_summary.csv` |
| `figures/plate_ruler_error_by_angle.{png,svg}` | `data/tabular_ablation_by_angle.csv` |
| `figures/plate_ruler_per_food_mae.{png,svg}` | `data/tabular_ablation_per_food.csv` |
| `figures/ellipse_rim_vs_full_angle.{png,svg}` | `data/ellipse_rim_vs_full.csv` |

## Part 3 - Opt-in neural Stage 2 (*Pending laptop run*)
Config: `ml/configs/volume_v2_plate_ruler.yaml`. Checkpoint metadata stores `use_plate_ruler`, the concatenated feature names, and the train-split `geo_mean` / `geo_std`. v1 checkpoints without those keys still load as `n_geo=14`.

| run | n_geo | test dish MAE (mL) |
|---|---:|---:|
| EXP-007 v1 Stage 2 oracle, primary multi-view | 14 | 30.165835293856535 |
| EXP-009 plate-ruler Stage 2 | 35 | *Pending laptop run* |

## High-error EXP-007 samples (kept)
The held-out errors that motivated this experiment are systematic, not obviously bad labels. They stay in the test split.

- Worst K=1 photo: `ESTAMBOLI-4` right-A, true 250 mL, error **+121.6 mL**. Several other `ESTAMBOLI-4` angle-A photos sit at +98 to +122 mL. That dish's K=1 MAE is 49.1 mL, with angle-A MAE 97.5 mL versus 14.9 mL on top views.
- Largest dish: `ESTAMBOLI-21`, true 440 mL, K=1 bias **-74.7 mL**, primary multi-view error **-59.1 mL**.
- Small ghormeh dishes are overpredicted (`GHORMEH-5` primary multi-view **+46.9 mL**; `GHORMEH-3` **+38.7 mL**).

Removing those dishes would hide the low-angle and large-portion failures this ablation is built to measure, and the volume test set is already only 11 dishes.

## Limitations
- Test volume metrics, once measured, still cover 11 dishes.
- `vol3` is not reported as an inference target.
- Frustum capacity assumes a circular frustum from the verified rim and bottom diameters; it is not a measured fill volume.
- `vol_proxy_fill_ml` and `vol_proxy_mound_ml` are geometric proxies, not ground truth.
- Official speed numbers are out of scope here; this audit ran on a cloud CPU with governor `unknown`.

## Conclusion
The verified container table and frustum capacities are now recorded from `dishes.csv`. Whether the plate-as-metric-ruler features beat the 14 scale-free ratios, replace `plate_id`, or improve Stage 2 below 30.17 mL remains *Pending laptop run*. Real volume (`vol3`) is still not computed.
