# Research journal

Chronological record. Times are Asia/Tehran (UTC+3:30). Entries for 2026-12-02 were **back-filled on 2026-12-05** from the working session and from file timestamps; where an exact time or raw value was not saved this is stated. New entries must be appended at the end, with objective, method (commands/scripts, commit), results (numbers + file), interpretation, decisions (-> `decisions.md`), open issues, next steps.

---
## 2026-12-02 (Wed)

### J-001 Repository and paper study (afternoon; clone dir timestamp 15:46)
- **Objective:** understand Nutrition5k and what it offers before choosing an approach.
- **Method:** cloned `google-research-datasets/Nutrition5k` to `~/www/Nutrition5k`; read all files; read the CVPR 2021 paper (arXiv:2103.03375) in full.
- **Findings:** the repo is a data release only (README, sample images, two ffmpeg frame-extraction scripts, `compute_eval_statistics.py`, no training code or weights); full dataset 181.4 GB on `gs://nutrition5k_dataset/...`, dominated by 20,000 raw 1080p side-angle videos. Paper key numbers are in `literature/nutrition5k_thames2021.md` (e.g. direct 2D calories MAE 26.1%, with depth-volume 16.5%; per-gram model 9.5%; human mass error 41% nutritionists / 53% amateurs).
- Ali archived-repo note: since the upstream repo is archived by its owner he forked it (`alidplus/Nutrition5k`); `origin` was switched to the fork, Google's repo became `upstream`.

### J-002 What is needed to run the project; data scope (decision to drop video)
- Question from Ali: what is needed, should the full dataset be downloaded, what is `gsutil`. Answer: the repo has no model code, so our own pipeline is needed; do not download 181 GB; `gsutil` is Google's CLI for Cloud Storage buckets. Ali then decided: **only simple images, no videos** -> download metadata, splits and overhead images only (decisions D-001, D-002).
- Environment facts gathered: GTX 1050 4 GB, 103 GB free on the SSD.

### J-003 Geo-block on Google Cloud Storage and VPN download
- First download attempt from Ali's machine failed with `403: not available in your location` (GCS geo-restriction); the bucket was reachable from the assistant's own computer, which allowed sizing the non-video subset: `metadata/`+`dish_ids/` ~2.6 MB; `imagery/realsense_overhead/` 3,490 dishes = 1.45 GB (rgb only) or 3.18 GB (rgb + depth).
- Ali enabled a VPN; the download then succeeded: **10,481 files, 3.18 GB, zero errors, no videos.** Raw per-file listing was not saved; integrity was re-verified by full image decode (J-005, `datasets/nutrition5k/data/image_integrity.csv`).

### J-004 Storage on the HDD (vfat)
- Ali offered `/run/media/ali/STORAGE/nutrition` (918 GB free then) for all data, with code/runtime in `~/www`. Checked: read/write OK. The partition is **vfat (FAT32)**: 4 GB max file, no symlinks, no POSIX permissions. Decision D-003: data on the HDD, code/venv/checkpoints on the SSD; do not bind MinIO/Garage to vfat (needs POSIX features); any future service via Docker on the SSD.
- Data placed in `/run/media/ali/STORAGE/nutrition/nutrition5k/`.

### J-005 Nutrition5k audit (first run)
- **Method:** `scripts/prepare_manifest.py` (written in the old `Nutrition5k` clone; the clone was deleted later the same day, so the script itself is not preserved) parsed metadata, joined with overhead folders and official splits, decoded every image, computed statistics and a mean baseline, and wrote `processed/{dishes_overhead_all,train_overhead,test_overhead,groundtruth_test_overhead}.csv` + `sanity_report.json` on the HDD. The laptop went offline near the end of the first run; the run was completed after Ali reconnected.
- **Results:** train 2,754 / test 507 overhead dishes (all cafe1, no leakage); 4 official train ids excluded (3 without overhead folder, 1 with a 0-byte depth file); 228 cafe2 dishes have zero dish-level labels; 288 depth images contain saturated 65535 values; mean baseline on test: calories 168.5 kcal (66.0%), mass 121.9 g (61.4%).
- **Re-derivation 2026-12-05:** see J-011 / EXP-001.

### J-006 Ali's v1 scope and sample inspection
- Ali described the real goal: v1 = detect the food and **estimate its volume**; later versions add weight and nutrition. Samples in `/run/media/ali/STORAGE/nutrition/samples/`: 2 triplets (RGB 1152x864 + dish mask + food mask), sample1 oblique and sample2 top-down view of one Ghormeh Sabzi plate.
- Scope (Ali): 4 Iranian foods (polo/پلو, ghormeh/قورمه, gheymeh/قیمه, estamboli/استانبولی); 6 plate types = 3 colours x 2 types; >3,000 samples with measured volume and food names, from many sides/conditions/angles; at inference a single photo or several photos. **The dataset has not been received yet.** Card: `datasets/v1_samples.md`.
- Proposed architecture (D-005, D-006): stage 1 segmentation/classification (YOLO11-seg), stage 2 geometry features + multi-view volume regressor with attention pooling; split by dish id.

### J-007 Decision: new repository instead of the Nutrition5k fork
- Ali asked whether the cloned repo is usable. It contains nothing reusable (no model code; dataset-release history; CC BY 4.0 is a data licence). Decision D-004: **start a new project from scratch**; keep the Nutrition5k data on the HDD for optional pre-training/benchmarks. `~/www/Nutrition5k` and a preview cache were deleted; the HDD data was verified untouched (10,492 files before and after).

### J-008 Environment setup (18:47-19:00)
- Created `~/www/nutrition-ml` (git, `uv`, Python 3.12). The GPU is Pascal sm_61, and newer PyTorch CUDA 12.8+ wheels drop Pascal, so torch **2.6.0+cu124** (torchvision 0.21.0+cu124) was pinned. Verified with a real CUDA matmul (max error 9.5e-6 vs CPU), an fp16 matmul and a conv, `get_device_capability()` = (6, 1). Environment table: `experiments/EXP-000_environment/`.

### J-009 Scaffold, optimisation and smoke test (19:00-19:22)
- Built `geometry.py`, `data/dataset.py`, `models/volume_net.py`, `export.py`, `train_seg.py`, `train_volume.py`, `scripts/smoke_test.py` (commit `42af6da`).
- **Negative/iterative results recorded:**
  1. First geometry implementation took 25-52 ms/photo (assertion `< 5 ms` failed). Profiling showed connected-component cleanup and pixel moments dominate; rewriting to contour-based features on a <=512 px working copy gave ~1-2 ms (D-011).
  2. First model forward failed (feature-size mismatch 1376 vs 1056): MobileNetV3's pooled feature is 1280-d (`head_hidden_size`) not `num_features` 960. Fixed.
  3. First ONNX/latency numbers were erratic because the laptop was heavily loaded (load average 10-19); runs were repeated and medians used.
  4. **fp16 vs fp32 finding:** on the GTX 1050, fp16 autocast was ~2x slower than fp32 (single run: 679 ms vs 266 ms per 8x4-view step). The single run also showed higher peak memory for fp16 (3,610 vs 2,018 MB) - **this memory part was later shown to be a cudnn.benchmark artefact (J-012)**. `amp: auto` was added so fp16 is used only on sm_70+ GPUs (D-009).
- **Smoke test passed:** dish_aspect_ratio 0.357 (oblique) vs 0.994 (top-down); fp16 forward/backward finite for K=1 and K=2; ONNX parity max volume diff 1.5e-5 mL; temp ONNX deleted. Also ran a 2-epoch stage-2 training and 1-epoch stage-1 YOLO11n-seg run (convert -> train -> ONNX export) on throwaway copies of the samples in `/tmp` to prove the code path; deleted afterwards (console output only). Raw result of the last smoke run: `experiments/EXP-002_v1_pipeline_smoke/logs/smoke_test_2026-12-02_original_run.json`.

---
## 2026-12-05 (Sat)

### J-010 Academic framing and restructure (22:47-23:05)
- Ali: this is an **academic project**; record everything with raw data, real charts and the CSV behind every chart, for a final report read by ML and nutrition experts. Rules saved in `/AGENTS.md`.
- Restructure: `~/www/nutrition-ml` moved to `~/www/nutrition-ai/ml` (git history kept); `ml/.venv` removed and rebuilt with `uv sync` (same locked versions). After adding `matplotlib` and `openpyxl` to the dependencies the lock file only gained `openpyxl 3.1.5` and `et-xmlfile 2.0.0` (matplotlib was already present via ultralytics). **Verified after the move:** torch 2.6.0+cu124, CUDA available on the GTX 1050, capability (6, 1), 64x64 matmul max error 7.6e-6.
- The HDD partition was not mounted after the session break (`/run/media/ali` missing); it was mounted with `udisksctl mount -b /dev/sda3` (the standard desktop mount; no data touched).
- New project root `nutrition-ai/` with `ml/` (code) and `report/` (records).

### J-011 Backfill: Nutrition5k audit (EXP-001) and dataset cards
- Re-derived every audit table from the processed CSVs and generated 7 figures; **31/31 cross-checks vs the 2026-12-02 `sanity_report.json` matched** (`datasets/nutrition5k/logs/crosscheck_vs_sanity_report.csv`). Re-extracted paper Table 3 from the PDF (checked: macro %MAE means equal the aggregates quoted in the text). Wrote `datasets/nutrition5k.md`, `datasets/v1_samples.md`, `literature/nutrition5k_thames2021.md`, `references.md`.
- Noted discrepancies: paper Table 1 lists 5,066 dishes while the release has 5,006 ids; paper Table 4 image-only mass error 29.5% vs Table 3 direct 18.8%; our constant-prediction baseline differs from the paper's (different test subset).

### J-012 Backfill: controlled re-measurement of the smoke test (EXP-002)
- **Method:** `ml/scripts/report/exp002_measure.py all` (335.6 s, sequential blocks, 4 torch/ORT threads), figures by `exp002_figures.py`; commit `42af6da` + uncommitted docs. Laptop load average 1.7-3.7 during the run (Docker Desktop VM and browsers open).
- **Results:** fp32 276.6 +/- 0.7 ms and 1,476 MiB per 8x4-view step vs fp16 719.8 +/- 2.0 ms and 834 MiB (n=10 each): fp16 is 2.6x slower. **The earlier claim "fp16 uses more VRAM" is retracted**: with `cudnn.benchmark=True` the warm-up peak was 3,611 MiB (fp16) / 2,019 MiB (fp32) from autotuning workspace, but steady state is lower for fp16. CPU ONNX Runtime K=1 13.9 ms vs CPU PyTorch 50.8 ms; GPU fp32 22.6 ms. ONNX parity <= 3.1e-5 mL. Details: `experiments/EXP-002_v1_pipeline_smoke/README.md`.
- **Open issue:** GPU latency today (22.6 ms) is 2.3x the 2026-12-02 single-run value (9.9 ms), whereas CPU-ORT is 0.55x; cause not identified (CPU governor `performance` vs `powersave` suspected). To resolve: re-run `scripts/bench_latency.py` with controlled governor/load, and on the server hardware.

### J-013 Next steps
1. Commit and publish the repository (requested by Ali; see journal entry added when done).
2. When the v1 dataset arrives: dataset audit + card, manifest, dish-grouped split, stage-1 and stage-2 training with baselines (EXP-003...), K=1 vs K>=2 evaluation, per-food and per-plate MAE.
3. Decide the YOLO11 (AGPL-3.0) licence strategy before any server deployment (D-015).
4. Open question for Ali: how was the volume measured (method, precision)? It sets the achievable error floor.

## J-014 - 2026-12-05 (Asia/Tehran, ~23:30): single git repository and publication prep
- Ali asked to publish to the public repo `https://github.com/alidplus/nutrition`. The remote already contained one commit (`b8a6ba8`, MIT `LICENSE`), so it was **integrated, not overwritten** (no force-push).
- Layout: one repo at `nutrition-ai/`, `ml/` is a plain subfolder; its history (`42af6da`, `fda7a6d`) is preserved by a "move into `ml/`" commit followed by a merge with the remote's initial commit (`--allow-unrelated-histories`). `ml/.git` was removed.
- **Bug found while consolidating:** `ml/.gitignore` contained `data/`, which silently excluded the *source package* `ml/src/nutrition_ml/data/` (`__init__.py`, `dataset.py`) from the very first commit. Fixed (`/data/`) and the package committed. Lesson: ignore rules for data directories must be anchored.
- Exclusions (root `.gitignore`): `.venv`, `runs/`, weights (`*.pt *.pth *.onnx ...`), caches, HDD data, any image under `ml/`, `report/private/` and `*_PRIVATE.*` (figures showing Ali's own photos: `geometry_overlay_PRIVATE`, `samples_gallery_PRIVATE`; they remain on the laptop only and are regenerated by the scripts).
- Pre-push checks: staged files scanned for tokens/keys (none found), no staged file > 1 MB, no raster image outside `report/figures`-style plots, no `<image>` elements embedded in any staged SVG.
- Re-verified after the move: torch 2.6.0+cu124, CUDA available on the GTX 1050, real GPU matmul executes.


## J-015 - 2026-12-05 (Asia/Tehran, 23:40-23:50): CPU governor explains the EXP-002 latency mismatch
- Ali reported that 2026-12-02 was run in cpupower-gui **performance**, that the 23:07 controlled run was in **powersave** (unintentionally), and that he had switched back to performance at about 23:39. Confirmed before the re-run: all 8 CPUs `scaling_governor=performance`, AC online, load average 1.08 0.59 0.74, GPU idle P8 139 MHz. Snapshots: `experiments/EXP-002_v1_pipeline_smoke/logs/power_state_2026-12-05_performance_{before,after}.{txt,csv}`. `energy_performance_preference` is not exposed (`acpi-cpufreq`).
- Re-ran the same exp002 protocol, sequentially, for `train_step` then `latency` only (23:42:52-23:45:33, wall 161 s, load 0.68 at start; governor stayed `performance` on every `load_log` row). Raw per-iteration files: `data/latency_raw_performance.csv`, `data/train_step_raw_performance.csv`. The 23:07 files were tagged `power_mode=powersave` and kept beside them. Script change: `exp002_measure.py` now writes `cpu_governor` / `power_mode` on every row, writes per-mode filenames, and aborts if the governor is not `performance` (override `--allow-any-governor`).
- **Latency, MobileNetV3-L, K=1, median ms:**

  | backend | 12-05 powersave | 12-05 performance | speedup | 12-02 smoke (performance, different protocol) |
  |---|---|---|---|---|
  | GPU fp32 | 22.59 | 9.71 | 2.33x | 9.91 |
  | GPU fp16 | 29.05 | 12.49 | 2.33x | 11.24 |
  | CPU PyTorch | 50.81 | 27.93 | 1.82x | 22.16 |
  | CPU ONNX Runtime | 13.91 | 7.82 | 1.78x | 25.22 |

- **Resolved:** the GPU 9.9 vs 22.6 ms mismatch is explained by the CPU governor (performance re-run 9.71 ms, within 0.2 ms of the 12-02 smoke test). Most other official-protocol cells sped up 1.7-2.3x; GPU fp16 K=4 barely moved (30.17 -> 27.87, 1.08x). Training-step time is almost unaffected (~2%; B=8 fp32 271.0 vs 276.6 ms) because it is GPU-bound.
- **Not fully explained:** 12-02 CPU-ORT 25.2 ms is still slower than both controlled runs. Most likely: high load that day (4.7-5.9), default ORT thread pool (no `intra_op=4`) oversubscribing the 4C/8T CPU, and protocol differences (real tensors, 5+50 iterations, no per-iteration file). CPU PyTorch 22.2 vs 27.9 ms is closer but not identical for the same reasons.
- Decision D-017: official benchmarks require governor `performance` and must log it. Figures: `figures/latency_power_mode.png`, `figures/train_step_power_mode.png`; tidy CSVs and a `workbook.xlsx` sheet `latency_power_mode`.
- Also updated `AGENTS.md` hard rules (provenance + new rule 10), `ml/AGENTS.md`, EXP-002 README, and D-007 (the V4 vs V3 ORT gap was overstated under powersave: official is 7.00 vs 7.82 ms, not 7.3 vs 13.9).

## J-016 - 2026-12-10 11:31-13:30 (Asia/Tehran) - read-only audit of the v1 labeled dataset (EXP-003)
- Ali delivered the full v1 dataset to `/run/media/ali/STORAGE/nutrition/labeled` (83 GB, 31,296 files, one Excel workbook) and asked to organise it. First step: audit it **read-only** (no writes, moves or extraction on the HDD; the Excel file was copied before reading; zips listed only; `nice -n 19 ionice -c3`, 2 workers, partial hashes only). Scan wall time 1,195 s.
- Result: **96 dishes** (POLO 23, GHORMEH 25, GHEIMEH 27, ESTAMBOLI 21), 1:1 with the Excel rows; 19,636 raw photos; **3,733 annotated photos (39 per dish)**; binary 0/255 Label Studio masks for the food and the container. **95/96 dishes have a volume** (volume 3 = volume 2 - water = displacement volume). Design grid: 7 weights x 3 containers per food, plus a/b replicates.
- Main issues: 10 zero-byte JPEGs; masks only in the zip for 2 dishes; POLO-7 weight conflict (Excel 200 g vs 175 g in 166 file names); GHEIMEH-4a mask tagged GHORMEH; GHORMEH-17b has no volume; container type confounded with food; volume 1 vs volume 3 differ 1.8x for rice. Four extra POLO folders are duplicates.
- Pitfalls found and fixed in the analysis: the Huawei JPEG trailer breaks a naive end-marker check (23,543 false "truncated" files; check dropped); 10 masks were drawn on EXIF-rotated photos; the public Excel table contained a person's name (now mapped to `other_person`; raw copy kept private).
- Written: dataset card `datasets/v1_labeled.md`, `experiments/EXP-003_v1_dataset_audit/` (19 CSVs, 6 figures, logs), the **organisation proposal** `datasets/v1_labeled_organization_proposal.md` (manifest-only, not built) with 14 questions for Ali, and decisions D-018 to D-023. Private previews are in `report/private/EXP-003_v1_dataset_audit/`.

## J-017 - 2026-12-14 22:19-23:30 (Asia/Tehran) - QA follow-up on the v1 dataset after Ali's answers (EXP-004)
- Ali answered the EXP-003 questions (decisions D-024 to D-030). Read-only verification on the VivoBook; nothing under `labeled/` was modified; no manifest, cache or split was built.
- **Q6:**
  - GHEIMEH-4a: all 39 food-mask PNGs in `GHEIMEH/GHEIMEH-4a-annonated/` and the 39 zip entries `task-473..511-...-tag-GHORMEH-0.png` carry the label `GHORMEH`. The folder, the photo names, the Excel row and the image content (stew with fries) say gheymeh, so only the label string is wrong.
  - GHEIMEH-1-annonated: `ghormeh-150-front-A (13|15|17).jpg` and their 6 masks are byte-identical (SHA-1) to raw `GHEIMEH/GHEIMEH-1/gheimeh-150-front-A (13|15|17).jpg`, inside one capture sequence. So they are gheymeh; only the prefix of the annotated copies is wrong.
- **Q8:**
  - The 10 zero-byte files (9 IMG files in GHORMEH-11b, 1 in POLO-13) and the non-JPEG `GHORMEH-15b/IMG_20260324_181949.jpg` (5,376,074 bytes) are confirmed.
  - The GHORMEH-15b file contains embedded JPEGs of gheymeh from 2026-03-18, so the original cannot be recovered from it.
  - A full-decode scan found one more truncated file, `POLO/POLO-12/polo-225-right-B (7).jpg`.
  - No intact copy of any of the 12 files exists in `labeled/`, on disk or in the zips.
- **Q5:** container-ellipse elevation on 576 side views gives medians of **A 20.1°, B 43.3°, C 63.1°**, with A < B < C in 96/96 dish-view groups. So the letters are ordered camera elevations (approximate).
- **Ratio vol3/vol1:** POLO 0.553 (CV 8.9%), GHORMEH 0.964 (7.4%), GHEIMEH 0.959 (4.0%), ESTAMBOLI 0.614 (8.0%). This supports a class-dependent ratio.
- **Privacy (D-030):** the EXP-003 public tables still showed `home`/`cafeteria` in `source`. They are now mapped to `self_cooked` (94) / `other_person` (2) in 6 CSVs, the issues detail and 2 workbook sheets.
- Record: `experiments/EXP-004_dataset_qa_followup/` (README, 13 CSVs, 2 figures). Private previews are in `report/private/EXP-004_dataset_qa_followup/`.

## J-018 - 2026-12-15 01:11 (Asia/Tehran) - local training queue and dashboard
- **Objective:** make a training run pausable and give demo day a local screen, without starting training on the real dataset and without downloading data.
- **Method:** design first (`report/design/training_engine_and_dashboard.md`). Code commit `698e925`. The queue (`ml/src/nutrition_ml/queue/`) calls `train_volume.fit` and `train_seg.train` rather than a second training loop. SQLite is in-process. The screen is `dashboard/` (React, Vite, TypeScript) over FastAPI on `127.0.0.1`. Tests used a tiny volume net and in-memory tensors on CPU. This machine has no NVIDIA GPU; `nvidia-smi` is absent and the GPU reader returns unavailable.
- **Results:** `cd ml && .venv/bin/python -m pytest tests -q` → **12 passed in 4.65 s**. The pause/resume test matches an uninterrupted run's per-step loss, learning rate and weights (`num_workers=0`). `cd dashboard && npm run build` typechecks and builds. Ultralytics in the venv is **8.4.225**. Its trainer resumes at the next epoch, so a segmentation pause waits for the epoch checkpoint (read from `ultralytics/engine/trainer.py`; the Context7 docs quota was exceeded, so the installed source was the check). No experiment folder: these runs are tests and a labeled simulation, not measurements.
- **Decisions:** D-033 to D-038. D-009 (fp32, `cudnn.benchmark` off) and D-017 (official timings need governor `performance`) still apply. The queue records the governor and does not abort when it is something else.
- **Open:** bitwise resume is not claimed once DataLoader workers run augmentation. YOLO cannot resume mid-epoch. A real manifest job stays behind `confirm_real`.
- **Next:** on the laptop, `scripts/dev_dashboard.sh`, then a manifest job only when training is supposed to start.

## J-019 - 2026-12-15 00:17-02:30 (Asia/Tehran) - organised v1 dataset built (EXP-005)
- Ali approved Phase 2 on 2026-12-15 ("Yes, you can make the dataset. Just don't start training yet"). **No training was run.**
- Built `ml/src/nutrition_ml/data/build_v1.py` (CLI `python -m nutrition_ml.data.build_v1 manifest|splits|cache|validate|all`, seed 42). It reads `labeled/` read-only and writes `ml/data_manifest/`:
  `dishes.csv` (96), `images.csv` (19,637 rows; committed as `images.csv.gz`, the plain file is gitignored because it is about 6 MB), `overrides.csv` (60), `splits.csv`, `leave_one_container_out.csv`, `aux_photos.csv`, `ignored_files.csv`, `mask_pairing_log.csv`.
- Counts: 3,733 annotated photos, 3,693 used; 3,692 used annotated photos have both masks. 12 broken files excluded (D-032, proposed). 179 image rows excluded in total (166 belong to GHORMEH-17b).
- Splits grouped by `batch_group` (a/b together): fixed train/val/test = 69/13/13 dishes; 5 CV folds of 19 dishes; LOCO protocols for 4 containers.
- SSD cache: `ml/cache/v1_1024` 558 MB (855 s) and `ml/cache/v1_640` 256 MB (808 s), 3,693 photos each with masks; rerun skips everything (about 1 s). SSD free after build: 89.8 GiB.
- Validation: 9/9 PASS (files exist, mask sizes, no group crosses splits, no excluded/broken files in splits, class counts = Excel, mask completeness, source privacy, cache).
- New findings: misfiled `GHORMEH-11b-annonated/ghormeh-225-back-A (3).jpg` (copy of a GHORMEH-12a photo, excluded, proposed D-039); GHEIMEH-12b `top (18)` has no container mask; POLO-5 `left-A (7)` food mask saved under a wrong name (recovered from the zip); manifest-only organisation and cache location recorded as proposed D-040 and D-041.
- Record: `experiments/EXP-005_v1_dataset_build/`. Private overlays: `report/private/EXP-005_v1_dataset_build/`.

## J-020 - 2026-12-19 22:59 (Asia/Tehran) - six physical containers and verified dimensions
- **Objective:** record Ali's confirmed container set and millimetre measurements, and update the organised v1 manifest. **No training was run.** The HDD was not mounted on this machine, so the committed CSVs were updated in place; `build_v1.py` now emits the same 6-container schema on a future rebuild.
- **Ali's confirmation:** stews (`GHORMEH`, `GHEIMEH`) and rice (`POLO`, `ESTAMBOLI`) do **not** share the gray or pink plates. There are 6 physical containers. D-029 is resolved; D-044 records the split into 6 ids.
- **Canonical table** `ml/data_manifest/containers.csv` (mm):

  | container_id | type | colour | diameter | inner depth | outer height | hollow arc | outer bottom diameter | rim thickness |
  |---|---|---|---|---|---|---|---|---|
  | stew_gray_plate | plate | gray | 180.0 | 26.0 | 31.0 | 196.0 | 88.0 | (none) |
  | stew_pink_plate | plate | pink | 228.0 | 26.0 | 34.0 | 244.0 | 110.0 | (none) |
  | stew_black_bowl | bowl | black | 149.0 | 47.0 | 55.0 | 190.0 | 65.0 | 2.0 |
  | rice_gray_plate | plate | gray | 239.0 | 13.0 | 20.0 | 245.0 | 141.0 | (none) |
  | rice_pink_plate | plate | pink | 255.0 | 15.0 | 21.5 | 263.0 | 147.0 | (none) |
  | rice_black_plate | plate | black | 245.0 | 19.0 | 26.0 | 257.0 | 170.0 | 5.0 |

  Rim thickness was noted by Ali as unimportant. Compatibility columns `plate_height_mm` / `bowl_height_mm` store the **outer** height.
- **Dish mapping (96 dishes):** rice_black_plate 14, rice_gray_plate 15, rice_pink_plate 15, stew_black_bowl 18, stew_gray_plate 17, stew_pink_plate 17 (including excluded GHORMEH-17b). `images.csv.gz` has no `container` column, so it was left unchanged.
- **Fixed split kept from EXP-005** (only the `container` labels changed). Used dishes per container, train/val/test: rice_black_plate 10/2/2, rice_gray_plate 11/2/2, rice_pink_plate 11/2/2, stew_black_bowl 13/2/3, stew_gray_plate 12/3/2, stew_pink_plate 12/2/2. Totals remain 69/13/13. Every fixed part still contains all 6 containers. 5-fold CV assignments were also kept.
- **Leave-one-container-out regenerated** with seed 42 (`build_v1 loco`): 6 folds, 576 rows. GHORMEH-17b stays `excluded` in every fold. Test sizes equal the used-dish counts above (14/15/15/18/17/16). No `batch_group` is split across train/val/test.
- **Checks:** `cd ml && .venv/bin/python -m pytest tests -q` → **16 passed in 11.96 s** (12 previous queue/dashboard tests + 4 container-manifest tests).
- **Decisions:** D-029 resolved; D-044.
- **Open:** a full `build_v1 splits` re-run would re-optimise CV/fixed assignments with the 6 container labels; the committed `splits.csv` keeps the EXP-005 assignments on purpose.
- **Next:** training is still not started.

## J-021 - 2026-12-19 23:20 (Asia/Tehran) - baseline training wiring, no training run
- **Objective:** make real Stage 1 (YOLO11n-seg) and Stage 2 (FastMultiViewVolumeNet) jobs runnable through the existing queue and dashboard, without starting training.
- **What was missing:** `train_volume.prepare_run` and `data.dataset.load_manifest` still expected the older one-row-per-photo CSV (`image_path`, `plate_type`, `volume_ml`). The organised v1 files are `dishes.csv` + `images.csv.gz` + `splits.csv` + `containers.csv`, with photos/masks in `ml/cache/v1_640/`. `volume_job.py` wrote dashboard previews only for synthetic jobs. `scripts/dev_dashboard.sh` always passed `--demo`, so a normal dashboard start seeded simulated jobs into the real queue.
- **Wiring:**
  - `data/v1_manifest.py` joins the v1 tables, the fixed train/val/test split, the 6 container ids and verified millimetre columns, and the SSD cache. Volume training accepts `vol1_visual_ml` or `vol3_real_ml`. Dishes with `use_for_volume_visual == 0` (19 dishes, empty vol1) are dropped so the loss never sees NaN. Segmentation keeps `use_for_segmentation == 1` and `excluded == 0`. Splits stay grouped by `batch_group`.
  - `data/export_yolo_seg.py` writes `ml/cache/yolo_seg_v1_640/` with symlinks (copy fallback), YOLO polygons for 4 foods + 6 plate classes (`ClassSpace.yolo_names()`), and `data.yaml`. Re-runs skip finished files.
  - GTX 1050 configs: `configs/baseline_seg_v1.yaml` and `configs/baseline_volume_v1.yaml` (`amp: false`, batch 4, `num_workers` 2, seed 42, checkpointing on).
  - `python -m nutrition_ml.queue enqueue-baseline --confirm-real` queues the jobs and does not train. `--sanity-check` sets 1 epoch. Real volume jobs now write validation overlays (predicted vs true mL) for the dashboard.
  - `scripts/dev_dashboard.sh` uses `ml/runs/queue/queue.sqlite` by default. `--demo` is forwarded only when passed, and then uses `ml/runs/queue/demo.sqlite`.
- **Checks:** `cd ml && .venv/bin/python -m pytest tests -q` → **27 passed in 5.70 s**. `enqueue-baseline` without `--confirm-real` exits with the safety message. `--dry-run --sanity-check` plans 1-epoch seg + volume jobs. **No training was started.** The SSD cache is not on this machine, so the exporter was tested on tiny synthetic masks only.
- **Decisions:** D-015 resolved (keep YOLO11n-seg for v1 / academic / demo).
- **Next:** on the laptop, rebuild the cache if needed, export YOLO labels, start the dashboard without `--demo`, enqueue a 1-epoch sanity job, then the full baseline.

## J-022 - 2026-12-19 23:59 (Asia/Tehran) - queue retry, pause feedback, failed-job error display
- **Objective:** make a failed queue job retryable, make Pause look like it took effect (especially Stage-1 YOLO, which pauses at epoch end), and show the failure reason on the dashboard.
- **What was wrong:** Pause on a running job only set `pause_requested`. The dashboard never read that flag, so the button stayed labelled Pause and clickable until the worker actually stopped. YOLO can sit in that state until the current epoch ends. A failed job had no Retry control, and the error string was easy to miss.
- **Change:** `Store.retry` / `POST /api/jobs/{id}/retry` / CLI `retry <job_id>` requeue a failed job. No checkpoint → progress counters reset. Checkpoint present → resume stays possible. Pause and cancel flags are JSON booleans; the UI disables Pause while the request is in flight or `pause_requested` is true, and labels it `Pausing after epoch…` for YOLO. The run view shows `error` and the latest `traceback` event. Queue and history list the error under a failed job name.
- **Checks:** `cd ml && .venv/bin/python -m pytest tests -q` → **35 passed in 13.65 s**. `cd dashboard && npm run build` succeeded. Pause backend: existing YOLO epoch-end callback test, plus a synthetic volume job that paused after the current step and kept `resume.pt`. **No real-dataset training was started.**
- **Decisions:** D-045.
- **Next:** same as J-021.

## J-023 - 2026-12-20 (Asia/Tehran) - GTX 1050 baseline speed measurement and Stage 1 config change
- **Objective:** record the GTX 1050 speed measurements for Stage 1 and Stage 2, apply the Stage 1 settings Ali approved, and leave full baseline training unstarted.
- **Hardware / software:** Ali's VivoBook, NVIDIA GeForce GTX 1050, 4096 MiB, compute capability 6.1, driver 580.196.07, PyTorch 2.6.0+cu124, Ultralytics 8.4.225, 8 CPU cores, governor `performance`. The dashboard held about 996 MiB of VRAM, leaving about 3035 MiB free.
- **Sanity checks:** Stage 1 `job_e73295e515` completed in 18 min 43 s, 671/671 steps, `final_loss` 5.8658342361450195. Diagnosis: `cuda:0`, mid-run GPU utilization 99%, memory controller 88%, P0, 1759 MHz core, 3504 MHz memory, 63-74 C; startup 38 s; training 1,049 s / 671 batches (~1.56 s/batch); validation, plots and save ~36 s; `results.csv` 1,070.52 s for epoch 1 train+val. `amp: false` was the largest bottleneck. Stage 2 `job_f5d476eec0` first failed with `ValueError: Unknown scheme for proxy URL URL('socks://127.0.0.1:10808')` while downloading pretrained weights, then completed after retry: 13/13 steps, `final_loss` 0.6707279429985926, multi-view MAE 74.66703796386719 mL, single-view MAE 72.36578369140625 mL, 58 s.
- **Stage 1 micro-benchmarks:** `fraction=0.05` (134 train / 504 val images); per-epoch times extrapolated. Chosen row `s1_b8_amp_nondet`: train 5% 11.42 s, extrapolated full epoch 4.4 min, ~7.4 h for 100 epochs, peak 1441/2102 MiB. fp32 batch 4 baseline extrapolated 15.5 min/epoch; the full sanity run with mosaic and plots was 17.8 min/epoch (~29.7 h / 100 epochs). `cache=ram` and `overlap_mask=true` did not help. Batch 12 fp32 and imgsz 512 batch 16 OOMed. Raw table: `experiments/EXP-006_gtx1050_baseline_speed/data/stage1_microbenchmark.csv`.
- **Stage 2 micro-benchmarks:** 2 epochs, `cache_in_ram=true`, ~23.4 s RAM prep. Kept `s2_b4_fp32_w2`: epoch 2 3.56 s, ~4.0 min for 60 epochs, peak 614/930 MiB. AMP rows were about 2x slower. MAE after 2 epochs is not a final accuracy result. Raw table: `experiments/EXP-006_gtx1050_baseline_speed/data/stage2_microbenchmark.csv`.
- **Code:** `configs/baseline_seg_v1.yaml` now uses AMP, batch 8, workers 4, `deterministic: false`. `enqueue-baseline` no longer forces `seg.amp: false`. `train_seg.train` passes `deterministic` to Ultralytics. Stage 2 config unchanged. Figures from `ml/scripts/report/exp006_figures.py`.
- **Checks:** `cd ml && .venv/bin/python -m pytest tests -q` → **36 passed in 14.11 s**. Dry-run `enqueue-baseline --confirm-real --dry-run` plans Stage 1 batch 8 / 100 epochs and Stage 2 batch 4 / 60 epochs, and no longer overrides `seg.amp`. **No full baseline training was started.**
- **Decisions:** D-009 revised; D-046; D-047.
- **Limitations:** single micro-benchmark runs; Stage 1 times extrapolated from 5% of the train set; repeats, micro-benchmark `loadavg` and micro-benchmark GPU clocks were not in the supplied record.
- **Next:** after merge, queue the full Stage 1 and Stage 2 baselines on the laptop. Do not treat the sanity MAE as a trained-model result.

## J-024 - 2026-12-20 22:38 (Asia/Tehran) - Stage 1 pause/resume failed; checkpoint strip and coco8-seg fallback
- **Objective:** record the `baseline-seg-v1` pause/resume failure and the code fix. Do not start training. Do not modify any queue database.
- **What Ali reported from the laptop:** job `baseline-seg-v1`, id `job_b6a84f99db`, Stage 1 YOLO11n-seg, planned 100 epochs. Pause requested 2026-12-20 07:01 Asia/Tehran; paused at epoch 82 of 100, step 27,552 of 33,600, at 07:05. Resume at 22:23 failed at 22:23:50 with `RuntimeError: Dataset 'coco8-seg.yaml' error ❌ ❌  Download failure for https://ultralytics.com/assets/coco8-seg.zip. Environment may be offline.` The underlying error was that `github.com` could not be resolved because the internet was disconnected; Ali said it was not a proxy issue. Traceback: `ml/src/nutrition_ml/train_seg.py` line 120, `return model.train(resume=True)`, then Ultralytics trainer `self.data = self.get_dataset()`. Reported checkpoint inspection: `ml/runs/seg/job_b6a84f99db/weights/last.pt` and `best.pt`, both saved 07:05:58, load successfully; both have `epoch: -1`, `optimizer: None`, `ema: None`, `scaler: None`; model weights present; `train_args` has `data: /home/ali/www/nutrition-ai/ml/cache/yolo_seg_v1_640/data.yaml`, `epochs: 100`, `amp: True`, `resume: False`; `train_results` has 82 epochs, last epoch 82; `results.csv` ends at epoch 82; the job row still says epoch 82 and `last_checkpoint` points to that `last.pt`, status failed. Those `.pt` files are not in this repository and were not opened on this machine.
- **Verified here:** git `main` at `97348d8`. Installed Ultralytics in `ml/.venv` is **8.4.225**. In `ultralytics/engine/model.py`, `train(resume=True)` resumes only if `self.ckpt.get("epoch", -1) >= 0 and self.ckpt.get("optimizer") is not None`; otherwise it logs that the model is not a resumable training checkpoint and sets `args["resume"] = False`. If `data` is omitted, segmentation uses `TASK2DATA["segment"]` = `coco8-seg.yaml` (`ultralytics/cfg/__init__.py`). `trainer.final_eval()` calls `strip_optimizer` on last and best (`ultralytics/engine/trainer.py`); `strip_optimizer` sets `epoch = -1` and `optimizer = None` (`ultralytics/utils/torch_utils.py`). On `main`, pause in `queue/seg_job.py` set `trainer.stop = True` at epoch end, which led to that final evaluation. `store.retry` kept `last_checkpoint`. Resume in `train_seg.py` was `model.train(resume=True)` and did not pass the dataset path. Context7 docs quota was exceeded, so the installed 8.4.225 source was the check.
- **Change:** pause snapshots a resumable `last.pt` to `last.resume.pt` and restores `last.pt` after the trainer returns. Resume inspects the checkpoint, passes `data=` for the project YAML, and refuses a non-resumable file instead of starting new training. Retry of a stripped Stage 1 checkpoint is refused. `python -m nutrition_ml.queue continue-from-weights <job_id> --confirm-real` queues the remaining epochs from the saved weights on the project dataset and logs that this is not an exact resume.
- **Checks:** `cd ml && .venv/bin/python -m pytest tests -q` → **47 passed in 6.97 s**. **No training was started. No queue database was modified.** The epoch 82 continuation was not executed.
- **Decisions:** D-048; D-045 revised for Stage 1 retry.
- **Next:** after merge, if Ali wants the remaining 18 epochs of `baseline-seg-v1`, run the weights-only continuation command in J-024 / the pull request. That run is continuation from weights, not exact resume.

## J-025 - 2026-12-20 23:54 (Asia/Tehran) - Local pilot inference API and UI
- **Objective:** give Ali a local API and UI to test the trained two-stage model on his own photos. Testing only. Do not start training, do not touch the queue database or checkpoints, and do not build a product server.
- **Design:** separate process on `127.0.0.1:8766` (`python -m nutrition_ml.pilot`, `scripts/dev_pilot.sh`). Default device CPU so a running Stage 1 continuation can keep the GPU. Stage 1 YOLO11n-seg produces food and plate masks; `geometry.prepare_view` builds the same 5-channel crop and 14 geometric features used in Stage 2 training; Stage 2 `FastMultiViewVolumeNet` returns visual volume. Real volume (vol3) is not computed: D-024 describes a class-dependent ratio, but the repository has no inference conversion, so the API returns `real_volume_ml: null` and does not invent ratios. Design note: `design/pilot_inference.md`. Decision D-049.
- **Checkpoints:** Stage 2 default `ml/runs/queue/jobs/job_bdea80829d/best.pt` (best of the 60-epoch run, epoch 30). Stage 1 path is configurable; the resolver prefers `ml/runs/seg/job_b6a84f99db-from-weights/weights/best.pt` when that file exists, otherwise the original `job_b6a84f99db` weights. After the continuation finishes, restart the pilot or pass `--seg-weights`.
- **Checks:** `cd ml && .venv/bin/python -m pytest tests -q` → **65 passed**. `cd dashboard && npm run typecheck` and `npm run build` succeeded. Live API on this machine: `/api/health` reported both default checkpoints missing; `POST /api/predict` returned 503 for a missing Stage 1 checkpoint, 400 for an invalid file, and 400 for 5 views. Browser checks: standalone UI at `:8766` showed the missing-checkpoint error; a fixture-backed process (stub masks + untrained fixture Stage 2 weights, not the laptop model) returned overlays and labelled visual vs real volume; the dashboard still shows Queue and History, plus a Pilot tab. Context7 docs quota was exceeded; FastAPI upload and Ultralytics 8.4.225 predict/mask behaviour were checked in the installed packages.
- **Not verified here:** real-weight Stage 1 + Stage 2 inference. The laptop `.pt` files are not in git and were not present in this environment. No official latency measurement was taken.
- **Privacy:** no photos, masks, or `report/private/` files were committed.
- **Next:** on the laptop, start `scripts/dev_pilot.sh`, confirm the default checkpoints exist, and run a few of Ali's photos. After the Stage 1 continuation finishes, point `--seg-weights` at the continuation `best.pt` if the automatic resolver does not already pick it.

## J-026 - 2026-12-22 13:33 (Asia/Tehran) - baseline training finished on the laptop; EXP-007 eval scaffold
- **Objective:** record the laptop facts Ali verified for the two v1 baselines, and add a reproducible test-set evaluation / latency CLI. Do not invent test-set metrics. Do not start training.
- **Stage 1 (laptop, verified 2026-12-21 to 2026-12-22):** job `job_b6a84f99db` plus the weights-only continuation `job_b6a84f99db-from-weights` completed 100 epochs (82 + 18). Best checkpoint is continuation epoch 18: **validation** mask mAP50 = 0.99987, mask mAP50-95 = 0.9977 (ahead of the original epoch-68 peak 0.99768). Weights: `ml/runs/seg/job_b6a84f99db-from-weights/weights/best.pt` (5.8 MB). ONNX export 2026-12-21 01:19 Asia/Tehran: `best.onnx` (11.0 MB, opset 18). YOLO `images/{train,val,test}` are symlinks (507 test images, 13 test dishes).
- **Stage 2 (laptop):** `job_bdea80829d` finished 60/60 epochs on 2026-12-20 07:13 Asia/Tehran. Best **validation** checkpoint is epoch 30: `ml/runs/queue/jobs/job_bdea80829d/best.pt` (19 MB), val multi-view MAE 31.675 mL, val single-view MAE 32.107 mL, target `vol1_visual_ml`. ONNX export 2026-12-22 13:28 Asia/Tehran: `volume_net.onnx` (18 MB). Dummy-input CPU parity: B=1 K=1 max |dvolume| = 0.00e+00 mL; B=1 K=2 6.10e-05 mL; B=2 K=3 1.53e-05 mL. Manifest test split: 429 rows / 11 dishes. Two of the 13 YOLO test dishes (GHORMEH-9, GHORMEH-10) have no vol1 label.
- **Code:** `python -m nutrition_ml.eval_baselines` runs Stage 1 test val, Stage 2 oracle (GT masks/classes), end-to-end pilot packing, ONNX parity on real test inputs, latency, and optional charts. View subsets are deterministic (`primary_evenly_spaced`, plus chunked and seeded random when a dish has more than 4 photos). Public CSVs use a column allowlist (D-019 / D-030). Real volume (vol3) is still not computed. Record: `experiments/EXP-007_baseline_test_eval/`. Decision D-050.
- **Checks:** `cd ml && .venv/bin/python -m pytest tests -q` → **75 passed**. Tests use synthetic dishes, a tiny volume net and a stub segmenter. The laptop dataset and `.pt` / `.onnx` files are not in this environment, so **no test-set MAE or test mAP was measured here**.
- **Privacy:** no photos, masks, weights or `report/private/` files were committed.
- **Next:** on the laptop, after pull: `cd ml && .venv/bin/python -m nutrition_ml.eval_baselines --charts --device auto`. Copy the measured CSV rows into the EXP-007 README. Official latency still needs the `performance` governor.

## J-027 - 2026-12-22 (Asia/Tehran) - EXP-007 laptop test evaluation and official latency benchmark
- **Objective:** record the completed EXP-007 laptop run from the committed CSVs and logs. Do not re-run training or evaluation. Do not create a git tag.
- **Provenance:** evaluation code commit `b49ca84`; artifacts commit `11d5199`. `logs/eval_meta.json`: finished `2026-12-22 14:26:22 (Asia/Tehran, UTC+3:30)`; host `VivoBook`; GPU NVIDIA GeForce GTX 1050; device `cuda`; governor `performance`; `power_mode=performance`; `official_benchmark=true`; `/proc/loadavg` `4.26 9.39 18.25 1/1505 90396`; seed 42; wall clock `2323.410772153` s; Python 3.12.16, torch 2.6.0+cu124, Ultralytics 8.4.225, ONNX Runtime 1.32.0; latency warmup 5, iters 20. Volume target `vol1_visual_ml`. Real volume (vol3) is still not computed.
- **Stage 1 test** (`data/stage1_test_summary.csv`): PyTorch CUDA mask mAP50 `1.0`, mask mAP50-95 `0.99540502921388`; ONNX CPU matches those mAP values. GHORMEH-9 and GHORMEH-10: 78/78 food and 78/78 plate (`data/stage1_extra_test_dishes_no_vol1.csv`). Lowest per-class mask mAP50-95 is `food_ghormeh` `0.9703342024358129` (`data/stage1_test_per_class.csv`).
- **Volume, 11 test dishes** (`data/stage2_oracle_summary.csv`, `data/e2e_summary.csv`, `data/oracle_vs_e2e_summary.csv`): oracle K=1 MAE `32.54558287578307` mL, end-to-end K=1 MAE `33.00446947360094` mL, delta `0.4588865978178731` mL. Oracle primary multi-view MAE `30.165835293856535` mL (95% bootstrap CI `19.28334371393377` to `40.929424840753725`), end-to-end primary MAE `32.87217989834872` mL, delta `2.706344604492184` mL. End-to-end failure rate `0.0`, food accuracy `1.0`, plate accuracy `1.0` in every view mode. Primary oracle pattern: small ghormeh dishes overpredicted and the largest estamboli dish (`ESTAMBOLI-21`, true `440.0` mL) underpredicted (`data/stage2_oracle_per_dish.csv`).
- **ONNX / speed:** real-input Stage 2 parity n=`605`, max abs diff `0.000274658203125` mL, mean abs diff `5.0467499031508265e-05` mL (`data/stage2_onnx_parity_real.csv`). Official `performance` latency medians in `data/latency_summary.csv`: Stage 2 CPU PyTorch K=1 `95.94845399988117` ms vs ONNX `35.12390200012305` ms; K=4 `372.1116685010202` ms vs `187.63674599904334` ms.
- **Record:** `experiments/EXP-007_baseline_test_eval/README.md`. Decision D-050 is Done.
- **Privacy:** no photos, masks, weights, private provider columns or `report/private/` files were committed.
- **Next:** after this documentation PR merges, the repository is ready for a `v1` baseline tag. The `v1` tag itself has not been created.

## J-028 - 2026-12-22 15:15 (Asia/Tehran) - EXP-008 container-food shortcut test completed
- **Objective:** record the completed EXP-008 laptop run from the committed CSVs and logs. Do not re-run training or inference. Do not modify files under `data/`, `figures/` or `logs/`. Do not create a git tag.
- **Provenance:** code commit `e3ebe87`; artifacts commit `ecf62ac`. `logs/shortcut_meta.json`: finished `2026-12-22 15:15:05 (Asia/Tehran, UTC+3:30)`; host `VivoBook`; device `cuda`; governor `performance`; `/proc/loadavg` `1.76 2.77 3.14 3/1887 99572`; seed 42; wall clock `707.9034622709987` s; Python 3.12.16, torch 2.6.0+cu124, Ultralytics 8.4.225, scikit-learn 1.9.1. Volume target `vol1_visual_ml`. Real volume (vol3) is still not computed. Stage 2 baseline K=1 vs EXP-007: `n_compared=429`, `max_abs_diff_ml=0.0` (`logs/stage2_exp007_repro.json`).
- **Part 2 tabular** (`data/tabular_baselines_summary.csv`): primary `geom_plus_ids_ridge` MAE `31.491371848366477` mL vs Stage 2 baseline `30.165835293856535` mL (gap `1.3255365545099416` mL). Geometry-only ridge primary MAE `42.72238991477273` mL.
- **Part 3 Stage 1** (`data/stage1_shortcut_summary.csv`): baseline food_acc `1.0`. `food_only_gray` food_acc `0.9940828402366864`. `plate_only_no_food_gray` hallucinated-food rate `0.4891518737672584`, cross-group error rate `0.0039447731755424065`. `food_only_black` ghormeh food_acc `0.8846153846153846`. `food_crop_tight_gray` gheymeh food_acc `0.452991452991453`.
- **Part 4 Stage 2** (`data/stage2_shortcut_summary.csv`): `geom_zeroed` primary delta MAE `22.657019875266332` mL, R² `0.8671756300839133` → `0.5675129195449016`. `image_zeroed_gray` primary mean abs shift `32.29438226873224` mL; K=1 delta MAE `4.979818348562247` mL; primary delta MAE `-0.14082613858309756` mL, with ghormeh primary MAE falling because the EXP-007 overprediction shrinks (`data/stage2_shortcut_per_food.csv`). Cross-type plate-id swaps shift rice and `stew_gray_plate` primary predictions by about 12-39 mL (`data/stage2_shortcut_per_plate_swap.csv`).
- **Outliers (audit, not removed):** Python check of `ml/data_manifest/dishes.csv` flags train dishes `GHEIMEH-4a` (vol1 `110`, z `-2.0759180397`), `GHORMEH-4` (vol3/vol1 `0.6765`) and `ESTAMBOLI-19` (vol3 `220` vs other 300 g estamboli vol3 `270`/`280`). Test dish `POLO-3` stays untouched.
- **Record:** `experiments/EXP-008_container_food_shortcut/README.md`. Decision D-051.
- **Privacy:** no photos, masks, weights, private provider columns or `report/private/` files were committed.
- **Next:** EXP-009 plate-as-metric-ruler scaling, then depth maps (Depth Anything V2 vs AnyDepth). Do not start Leave-One-Container-Out retraining first. Do not drop test dishes to improve the reported MAE.

## J-029 - 2026-12-22 21:36 (Asia/Tehran) - EXP-009 plate-as-metric-ruler laptop results
- **Objective:** record the completed EXP-009 laptop run from the committed CSVs and logs. Do not re-run training or evaluation. Do not modify files under `data/` or `logs/`. Do not create a git tag.
- **Provenance:** code commit `f020fa2`; artifacts commit `7a18855`. Tabular `logs/exp009_meta.json`: finished `2026-12-22 21:30:00 (Asia/Tehran, UTC+3:30)`; host `VivoBook`; device `cuda`; governor `performance`; `power_mode=performance`; `/proc/loadavg` `1.43 0.98 0.50 1/1229 9941`; seed 42; wall clock `34.561244569999985` s; Python 3.12.16, torch 2.6.0+cu124, scikit-learn 1.9.1. Neural `logs/neural_run_summary.json`: GTX 1050 (4 GB); start `2026-12-22T21:30:26+03:30`; end `2026-12-22T21:36:26+03:30`; wall clock `360` s; best epoch 30; `best.pt` `18.9` MB (`18903884` bytes, not committed). Volume target `vol1_visual_ml`. Real volume (vol3) is still not computed (`vol3_computed: false`).
- **Tabular** (`data/tabular_ablation_summary.csv`): primary `geo14_plus_ruler_ridge` MAE `28.024979331276633` mL, RMSE `32.12698573127199` mL, R² `0.8898683168664375`. `ruler_only_ridge` `31.68408168445934` mL sits next to EXP-008 `geo14_plus_ids_ridge` `31.491371848366477` mL. Adding ids on the ruler raises MAE to `30.52154367620295` mL (`+2.496564344926316` mL). `ghormeh` dish MAE jumps from `24.61493492126465` mL (`geo14_ridge`) to `37.150238037109375` mL (`geo14_plus_ruler_ridge`) (`data/tabular_ablation_per_food.csv`). `ESTAMBOLI-21` remains underpredicted (`-36.65394592285156` mL) and `ESTAMBOLI-4` overpredicted (`+53.620887756347656` mL) on the best Ridge model (`data/tabular_ablation_per_dish.csv`).
- **Rim fit** (`data/ellipse_rim_vs_full.csv`): fallback `0` / `429`. Mean rim-minus-full elevation: A `-0.9067746952167254°`, B `-0.00043533723896218733°`, C `-0.0006950098220909548°`, top `-0.01572656572039157°`.
- **Neural vs EXP-007** (`data/neural_stage2_oracle_summary.csv` vs EXP-007 `data/stage2_oracle_summary.csv`): primary `29.654556274414062` vs `30.165835293856535` mL; K=1 `33.68488729694784` vs `32.54558287578307` mL. The zero-pixel ruler Ridge still beats both nets. `ghormeh` neural primary MAE `35.05525207519531` mL vs EXP-007 `42.78398895263672` mL, still overpredicted (`data/neural_stage2_oracle_per_food.csv`).
- **Code:** `eval_baselines.py` now inspects the ONNX `geo` input dimension before parity. A checkpoint whose `n_geo` / `use_plate_ruler` disagrees with the default v1 ONNX skips the check with a logged warning instead of raising `ONNXRuntimeError`. `plate_ruler_per_food_mae` legend sits above the axes.
- **Record:** `experiments/EXP-009_plate_metric_ruler/README.md`. Decision D-052.
- **Privacy:** no photos, masks, weights, private provider columns or `report/private/` files were committed.
- **Next:** EXP-010 depth pre-processing (Depth Anything V2 vs AnyDepth) for the missing 3D height signal, especially `ghormeh`. Do not replace the v1 Stage 2 baseline with the single-seed plate-ruler checkpoint. Do not drop test dishes.

## J-030 - 2026-12-22 22:49 (Asia/Tehran) - EXP-010 Depth Anything V2 Small height-feature ablation
- **Objective:** record the completed EXP-010 laptop run from the committed CSVs and logs. Do not re-run depth extraction or Ridge fitting. Do not modify files under `data/` or `logs/`. Do not create a git tag.
- **Provenance:** code commit `e33d9d7`; artifacts commit `05ab853`. Tabular `logs/exp010_meta.json`: finished `2026-12-22 22:49:04 (Asia/Tehran, UTC+3:30)`; host `VivoBook`; device `cuda`; GPU NVIDIA GeForce GTX 1050; governor `performance`; `power_mode=performance`; `/proc/loadavg` `2.62 2.42 1.90 2/1792 21972`; seed 42; wall clock `186.265196931` s; Python 3.12.16, torch 2.6.0+cu124, scikit-learn 1.9.1, transformers 5.27.1. Volume target `vol1_visual_ml`. Real volume (vol3) is still not computed (`vol3_computed: false`). Backend `dav2_small`, `output_kind=disparity`.
- **Benchmark / extract** (`logs/benchmark_status.json`, `logs/extract_status.json`): 20-image timing `0.1701442781500191` s/image, `5.87736485101358` images/s, peak VRAM `278.76318359375` MiB. The benchmark JSON notes that official numbers need the laptop GTX 1050 and performance governor. Extraction wrote `2990/2990` maps (`n_skipped=0`, `n_missing_images=0`) in `606.1741325140001` s.
- **Tabular** (`data/depth_ablation_summary.csv`): primary `geo14_plus_ruler_plus_depth_ridge` MAE `25.397233096036043` mL, RMSE `28.871373366984262` mL, R² `0.9110579363213467`. Previous best `geo14_plus_ruler_ridge` `28.024979331276633` mL / R² `0.8898683168664375`. EXP-007 Stage 2 `30.165835293856535` mL / R² `0.8671756300839133`. K=1 best-model MAE `29.17116758262083` mL. Adding ids raises primary MAE to `28.03034071488814` mL (`+2.633107618852097` mL). `depth_only_ridge` primary MAE `50.003409298983485` mL.
- **Per food / dish / angle:** best-model `ghormeh` dish MAE `37.65504837036133` mL, bias `+37.65504837036133` mL (`GHORMEH-3` true `140.0` pred `183.90587615966797`; `GHORMEH-5` true `160.0` pred `191.4042205810547`). Angle-A K=1 MAE `26.91474267208215` mL vs ruler `31.182636723373875` mL. Height-profile medians (`data/depth_feature_stats.csv`): `polo` `depth_h_rim_to_center` `1.1370137929916382`, `estamboli` `1.169884204864502`, `ghormeh` `0.14906814694404602`, `gheymeh` `0.17263951152563095`; `ghormeh` `depth_h_neg_frac` `0.9677281975746155`.
- **Figures:** `ml/scripts/report/exp010_figures.py` places each legend below the title with extra title pad so the three ablation charts no longer overlap. `depth_height_profile_by_food.{png,svg}` is unchanged.
- **Record:** `experiments/EXP-010_depth_height_features/README.md`. Decision D-053.
- **Privacy:** no photos, masks, weights, private provider columns or `report/private/` files were committed. The 4-sample qualitative preview stays local at gitignored `report/private/depth_samples_preview.png`.
- **Next:** test a neural Stage 2 model with ruler + depth features; investigate the remaining `ghormeh` overprediction on 140–160 mL bowls; implement the D-024 `vol3` real-volume conversion. Do not add food/plate ids on the current best Ridge model. Do not drop test dishes.

## J-031 - 2026-12-22 23:54 (Asia/Tehran) - EXP-011 neural ruler+depth results and GHORMEH-4 vol3 flag
- **Objective:** record the completed EXP-011 laptop run from the committed CSVs and logs at `12d8566`. Apply Ali's `GHORMEH-4` `use_for_volume_real=0` rule without changing raw volumes. Recompute only the train-only `vol3` ratios and conversion eval. Do not re-run training or oracle eval. Do not create a git tag.
- **Provenance:** artifacts commit `12d8566`. `logs/exp011_meta.json`: export finished `2026-12-22 23:22:33 (Asia/Tehran, UTC+3:30)`; host `VivoBook`; export device `cpu`; governor `performance`; `power_mode=performance`; `/proc/loadavg` `2.26 2.89 2.41 4/1761 27072`; seed 42; Python 3.12.16, torch 2.6.0+cu124; git commit at export `ddb26f6`. Train `logs/train_status.json` wall clock `707.8665057210001` s. Volume target `vol1_visual_ml`. `logs/eval_status.json` records `vol3_computed: false`.
- **Held-out visual volume** (`data/neural_stage2_oracle_summary.csv`): primary MAE `24.819595336914062` mL, RMSE `27.936071227267018` mL, R² `0.9167272370816515`, bias `-1.913517345081676` mL (n=11 dishes). K=1 MAE `28.211139207675462` mL (n=429). Previous best EXP-010 Ridge primary MAE `25.397233096036043` mL / R² `0.9110579363213467`.
- **Per food / dish** (`data/neural_stage2_oracle_per_food.csv`, `data/neural_stage2_oracle_per_dish.csv`): `estamboli` dish MAE `25.244598388671875` mL, `ESTAMBOLI-4` err `+0.781829833984375` mL; `ghormeh` dish MAE `23.568038940429688` mL (`GHORMEH-3` `+23.539794921875`, `GHORMEH-5` `+23.596282958984375`); `polo` `20.979909261067707` mL; `gheymeh` `29.068649291992188` mL. EXP-010 Ridge remains better on `polo` `12.823015848795572` mL and `gheymeh` `17.522576649983723` mL. `ghormeh` volume test dishes with `vol1` are only `GHORMEH-3` (`140.0` mL) and `GHORMEH-5` (`160.0` mL); train `ghormeh` mean `vol1` is `211.33333333333334` mL. `GHORMEH-9` and `GHORMEH-10` have `vol3` only.
- **ONNX:** `data/onnx_parity.csv` `n_geo=48`, `onnx_geo_dim=48`, max abs diff `1.52587890625e-05`. File size is not in the committed EXP-011 logs.
- **GHORMEH-4 (D-055):** `use_for_volume_real` set to `0`. Raw `vol1=170.0`, `vol3=115.0`, ratio `0.6765`, `excluded=0`, empty `exclude_reason`, segmentation and vol1 flags unchanged. Loaders do not drop dishes from `exclude_reason`. Train-only ghormeh ratios after excluding `GHORMEH-4` from vol3 fitting: median `0.9655172413793104` → `0.9713949843260188`, ratio of means `0.9577287066246056` → `0.9736666666666667`, OLS slope `0.9615406684837182` → `0.9738700987728225`, `n_train` `15` → `14`. `diagnostic_status.json` counts unchanged (`n_vol3=95`, `n_dishes=96`).
- **Checks:** `cd ml && uv run python -m pytest` → **128 passed**, including `test_ghormeh4_excluded_from_vol3_fit_but_kept_for_vol1_and_segmentation`. The vol3 loader count is 94 dishes because `GHORMEH-4` stays out of `vol3` training.
- **Figures:** `training_curve.{png,svg}` redrawn from `data/training_curve.csv` with a dual y-axis. The other three EXP-011 figure pairs were left unchanged.
- **Record:** `experiments/EXP-011_neural_ruler_depth/README.md`. Decisions D-054 and D-055.
- **Privacy:** no photos, masks, weights, private provider columns or `report/private/` files were committed.
- **Next:** measure a simple neural + Ridge ensemble; keep `vol3` conversion out of inference until it is explicitly implemented; do not drop test dishes. Re-apply D-055 if `dishes.csv` is rebuilt from `build_v1`.

## J-032 - 2026-12-23 00:30 (Asia/Tehran) - EXP-012 neural+Ridge blend
- **Objective:** test a leakage-free blend `w * EXP-011 neural + (1 - w) * EXP-010 Ridge`; choose weights on val only and treat the test sweep as diagnostic only.
- **Reproduction:** test primary / K=1 MAE: Ridge `25.3972` / `29.1712` mL, Neural `24.8196` / `28.2111` mL (exact match to EXP-010/011).
- **Result:** val-tuned global `w*=0.00` (= Ridge). The untuned 50/50 blend scores test primary `21.39` mL, K=1 `24.31` mL. Per-class val-tuned scores `21.21` mL (n_val = 3 per class, high variance). Against EXP-011 the 50/50 blend is 6/11 dishes better, mean `-3.43` mL, 95% CI `[-11.0, +4.5]`, p `1.0`. vol3 (PR #17 ratios, GHORMEH-4 excluded): 50/50 `20.59` mL vs Neural `25.22` mL.
- **Record:** `experiments/EXP-012_neural_ridge_blend/README.md`. Decision D-056. Code `ml/scripts/experiments/exp012_neural_ridge_blend.py`.

## J-033 - 2026-12-23 22:26 (Asia/Tehran) - EXP-013 multi-view photo count ablation
- **Objective:** measure dish-level accuracy vs number of photos K (1, 2, 3, 4, 6, 8, 12, 16, 24, all) for EXP-011 neural, EXP-010 Ridge and the EXP-012 50/50 blend, without retraining. Up to 20 seeded random subsets plus 1 evenly-spaced subset per dish and K, seed 42.
- **Photos per dish:** 39 for every test dish and for 11 of 12 val dishes; `ESTAMBOLI-10` has 36. All K values are supported by every dish.
- **Sanity:** reproduced test primary `24.8196 / 25.3972 / 21.3916` and pooled k1 `28.2111 / 29.1712 / 24.3099`. Dish-level K=1 differs from pooled k1 because predictions are averaged within each dish first.
- **Result (test, random-averaged, K=1/2/3):** neural `25.25/25.44/24.57`, Ridge `26.94/27.37/26.87`, 50/50 `22.79/22.62/22.47` mL. Val: 50/50 `28.34/29.90/29.22`. Larger K stays flat. K=2 mixed-angle pairs beat same-angle pairs for neural and 50/50.
- **Conclusion:** one photo is enough in practice (practical focus 1-3 photos). Decision D-057.
- **Record:** `experiments/EXP-013_multiview_count/README.md`. Code `ml/scripts/experiments/exp013_multiview_count.py`. GTX 1050, 635 s.

## J-034 - 2026-12-24 00:18 (Asia/Tehran) - EXP-014 / EXP-015 accuracy-ceiling code
- **Objective:** add reproducible code for stronger depth models / higher-resolution depth (EXP-014) and a stronger Stage 2 backbone with 384–512 px crops (EXP-015). Keep all camera angles. Do not invent laptop metrics.
- **Code:** `python -m nutrition_ml.exp014_stronger_depth`, `python -m nutrition_ml.exp015_stronger_stage2`, `configs/volume_v4_accuracy.yaml`. Depth registry adds `dav2_base`, `dav2_large` and a custom Hugging Face id. EXP-010 `dav2_small` 640 maps stay in `cache/depth/dav2_small/`. Stage 2 5-channel stems copy pretrained RGB weights and zero the two mask channels.
- **Checks:** `cd ml && .venv/bin/python -m pytest` → **139 passed**. `--mode smoke` ran for both experiments on CPU without the v1 cache.
- **Results:** no EXP-014 or EXP-015 MAE is recorded. This environment has no GTX 1050 and no `ml/cache/v1_640` / `v1_1024` / depth maps.
- **Record:** `experiments/EXP-014_stronger_depth/README.md`, `experiments/EXP-015_stronger_stage2/README.md`. Decision D-058.
- **Next:** on the VivoBook, run the README commands, then commit the measured CSVs. Do not replace EXP-011 as the official best until those numbers exist.

## J-035 - 2026-12-24 15:30 (Asia/Tehran) - EXP-014 stronger depth benchmark, laptop results
- **Objective:** measure whether Depth Anything V2 Base / Large, or depth from the 1024 px cache, lowers the EXP-010 Ridge visual-volume error versus `dav2_small` 640 on the same grouped v1 split.
- **Extraction:** five caches complete, 2,990/2,990 maps each, 0 failed: `dav2_small` (EXP-010), `dav2_small_1024` (1,237 s), `dav2_base_640` (2,531 s), `dav2_base_1024` (2,593 s), `dav2_large_640` (several sessions; interrupted twice by sudden laptop restarts, resumed). 29 zero-byte `dav2_large_640` files left by the restarts were re-extracted (29 written, 0 failed). Final check: 0 zero-byte, 0 unreadable files in all five caches. `dav2_large_1024` was not extracted. Daytime sessions ran under the dual-sensor thermal watchdog (GPU and CPU Tctl).
- **Command:** `cd ml && .venv/bin/python -m nutrition_ml.exp014_stronger_depth --mode compare --compare-backends dav2_small,dav2_base,dav2_large --compare-cache-dirs cache/v1_640,cache/v1_1024 --charts --device auto --seed 42 --no-amp` (14:35–15:03, 1,673 s including cooldown pauses). Code commit `05e8eda`, GTX 1050, FP32.
- **Result (test, dish primary MAE / K=1 MAE / dish R²):** `dav2_small` 640 `25.397 / 29.171 / 0.911`; `dav2_small_1024` `25.052 / 29.097 / 0.913`; `dav2_base_640` `23.085 / 28.229 / 0.927`; `dav2_base_1024` `23.069 / 28.023 / 0.927`; `dav2_large_640` `23.762 / 27.250 / 0.928` mL. The baseline reproduces EXP-010 exactly. The runner scores the test split only; no validation metric is produced.
- **Paired vs `dav2_small` 640 (11 dishes):** Base 640 −2.31 mL, 95% CI [−4.33, −0.38], Wilcoxon p 0.042, sign p 0.065 (9/11 better); Base 1024 −2.33 mL, CI [−4.87, +0.15], Wilcoxon p 0.042, sign p 0.065 (9/11); Large 640 −1.63 mL, CI [−4.59, +2.59], Wilcoxon p 0.054, sign p 0.012 (10/11); Small 1024 −0.35 mL, CI [−0.82, +0.12], Wilcoxon p 0.206.
- **640 vs 1024:** Base 1024 − Base 640 = −0.016 mL, CI [−0.81, +0.77], Wilcoxon p 0.898. Large 640 − Base 640 = +0.68 mL, CI [−1.24, +3.42].
- **Conclusion:** Depth Anything V2 Base is the winning depth backend; 1024 px input gives no measurable gain. The gain over Small is consistent (about 2.3 mL) but not conclusive on 11 dishes. Decision D-059.
- **Record:** `experiments/EXP-014_stronger_depth/README.md`.
- **Next:** EXP-015 (ConvNeXt-Tiny Stage 2, 384–512 px crops) with Base depth; runtime/VRAM estimate measured separately.


## J-036 - 2026-12-27 11:36 (Asia/Tehran) - EXP-015 stronger Stage 2 backbone, 512 px laptop results
- **Objective:** measure whether a stronger Stage 2 backbone (ConvNeXt-Tiny, 28.6M parameters) with 512 px crops and the EXP-014 depth winner (`dav2_base_1024`) lowers held-out visual-volume MAE versus EXP-011 (MobileNetV3, 224 px, `dav2_small`).
- **Training:** 2026-12-27, 02:18–09:57 Asia/Tehran, detached on the VivoBook GTX 1050 under the dual-sensor thermal watchdog. Command: `cd ml && .venv/bin/python -u -m nutrition_ml.exp015_stronger_stage2 --mode all --device auto --seed 42 --epochs 60 --no-amp --grad-checkpoint --backbone convnext_tiny --crop-size 512 --batch-size 2 --grad-accum 2 --max-views 4 --cache-dir cache/v1_1024 --depth-dir cache/depth --depth-backend dav2_base_1024`. Preflight fitted with peak VRAM `1276` MiB. The run saved its best checkpoint at **epoch 46 of 60**; the laptop powered off at 09:59 (system journal) before the last 14 epochs and the automatic evaluation. No per-epoch training log survived.
- **Evaluation:** the saved epoch-46 `best.pt` (val dish MAE `37.57417424519857` mL) was evaluated on the test split at 11:20 Asia/Tehran with `--mode eval --charts` (228.8 s). Code commit `bba23f1`, seed 42, same grouped v1 split (54 train / 12 val / 11 test dishes with a visual-volume label).
- **Result (test):** dish primary MAE `32.187291925603695` mL, K=1 MAE `34.48825610323108` mL, dish RMSE `37.749093595286425` mL, dish bias `+18.32209639115767` mL, dish R² `0.8479503684839955`. EXP-011: primary `24.819595336914062` mL, K=1 `28.211139207675462` mL, R² `0.9167272370816515`.
- **Paired vs EXP-011 (11 dishes):** EXP-015 better on 4, worse on 7; mean abs-err difference `+7.367696588689631` mL; 95% dish-bootstrap CI `[−6.723072814941406, +21.987954087690866]` mL; sign test p `0.548828125`; Wilcoxon p `0.365234375`.
- **Chart fix:** the auto-generated `figures/summary_mae` labelled bars by position while the CSV lists the K=1 row first, so the labels were swapped. `ml/scripts/report/exp015_figures.py` now labels each bar from its own `eval_unit` / `view_mode`; figures redrawn with `--mode figures`. `pytest tests/test_exp014_exp015.py`: 11 passed.
- **Interpretation:** negative result. With 54 training dishes, the larger backbone at 512 px generalises worse than the small 224 px model and overpredicts by about 18 mL on average, which is consistent with overfitting. The run is incomplete (46/60 epochs), but the gap is large.
- **Decision:** D-060. EXP-011 stays the official single-model best; ConvNeXt-Tiny 512 px is not adopted. Next: change strategy beyond larger end-to-end regressors trained on ~54 dishes.
- **Record:** `experiments/EXP-015_stronger_stage2/README.md`.
