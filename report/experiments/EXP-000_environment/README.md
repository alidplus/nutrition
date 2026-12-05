# EXP-000 - Environment (hardware + software)

**Purpose:** record exactly what every later measurement ran on, so results can be interpreted and reproduced.
**Recorded:** 2026-12-05 23:02 (Asia/Tehran) by `ml/scripts/report/exp000_environment.py` (re-run it to refresh; the 2026-12-02 setup used the same locked versions from `ml/uv.lock`).
**ml git commit:** `42af6da` (+ uncommitted changes at record time: path/docs updates and the new dependency lines).

| Item | Value |
|---|---|
| Machine | ASUS VivoBook X570DD (laptop), Ubuntu 26.04.1 LTS, kernel 7.0.0-44-generic |
| CPU | AMD Ryzen 7 3700U, 4 cores / 8 threads, max 2.3 GHz; governor `powersave` at record time (it was `performance` in one earlier check, so governor varies by power profile) |
| RAM | 28.8 GiB (+ 8 GiB swap) |
| Compute GPU | NVIDIA GeForce GTX 1050, **4 GiB**, compute capability 6.1 (Pascal, "sm_61"), driver 580.178.04 (supports up to CUDA 13.0) |
| Display GPU | AMD Radeon Vega (iGPU) - drives the desktop; the NVIDIA GPU is compute-only |
| Storage | SSD ext4 (code, venv, runs; ~95 GiB free); HDD `STORAGE` vfat/FAT32 931 GiB (datasets; 4 GB per-file limit, no symlinks) |
| Python / env | 3.12.16, uv 0.13.7, project `.venv` |
| PyTorch | 2.6.0+cu124 (CUDA runtime 12.4, cuDNN 9.1); wheel arch list `sm_50 sm_60 sm_70 sm_75 sm_80 sm_86 sm_90` -> Pascal runs the `sm_60` kernels. Newer wheels (CUDA 12.8+) dropped Pascal, hence the pin. |
| Key libraries | torchvision 0.21.0, timm 1.0.31, ultralytics 8.4.225, onnx 1.23.2, onnxruntime 1.32.0 (CPU provider), opencv-headless 5.1.0.95, numpy 2.2.6, pandas 3.1.2, scikit-learn 1.9.1, albumentations 2.0.8, matplotlib 3.11.2, openpyxl 3.1.5 |
| Docker | 29.9.3 (reserved for future supporting services; none used) |

**Verification after moving the project to `nutrition-ai/ml` (2026-12-05):** venv rebuilt with `uv sync`; `torch.cuda.is_available()` = True, device capability (6, 1), 64x64 CUDA matmul max error 7.6e-6 vs CPU.

Data: `data/environment.csv` (46 rows: category, item, value, source). Provenance: `logs/environment_provenance.json`.
Figures: none (a table, not a chart).

**Caveat for all benchmarks:** this is a shared laptop (desktop apps, Docker Desktop VM, browsers). 1-minute load average during our runs was typically 1.4-3.7 on 8 logical CPUs. `EXP-002/data/load_log.csv` records it per block.
