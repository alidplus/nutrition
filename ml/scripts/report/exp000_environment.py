"""EXP-000: record hardware + software environment -> CSV/JSON (no figures)."""
from __future__ import annotations

import importlib.metadata as md
import platform
import subprocess
from pathlib import Path

import torch

from _common import EXPERIMENTS, HDD, ML_ROOT, git_commit, loadavg, now_tehran, provenance, write_csv, write_json

OUT = EXPERIMENTS / "EXP-000_environment"
rows: list[dict] = []


def add(category, item, value, source):
    rows.append({"category": category, "item": item, "value": str(value).strip(), "source": source})


def sh(cmd: str) -> str:
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable ({type(e).__name__})"


# ---- hardware
q = sh("nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap,pcie.link.gen.max,clocks.max.sm --format=csv,noheader")
name, drv, mem, cc, pcie, clk = [x.strip() for x in q.split(",")]
add("gpu", "name", name, "nvidia-smi")
add("gpu", "driver_version", drv, "nvidia-smi")
add("gpu", "memory_total", mem, "nvidia-smi")
add("gpu", "compute_capability", cc, "nvidia-smi (Pascal = sm_61)")
add("gpu", "max_sm_clock", clk, "nvidia-smi")
add("gpu", "nvidia_smi_cuda_version", sh("nvidia-smi | grep -o 'CUDA Version: [0-9.]*'"), "nvidia-smi (max CUDA supported by driver)")
add("gpu", "other_gpu", sh("lspci | grep -iE 'vga|3d' | grep -vi nvidia | sed 's/^[^ ]* //'"), "lspci (AMD iGPU drives the desktop)")
lscpu = {l.split(":", 1)[0].strip(): l.split(":", 1)[1].strip() for l in sh("lscpu").splitlines() if ":" in l}
add("cpu", "model", lscpu.get("Model name"), "lscpu")
add("cpu", "logical_cpus", lscpu.get("CPU(s)"), "lscpu")
add("cpu", "threads_per_core", lscpu.get("Thread(s) per core"), "lscpu")
add("cpu", "max_mhz", lscpu.get("CPU max MHz"), "lscpu")
add("cpu", "governor", sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"), "sysfs")
mi = {l.split(":")[0]: l.split(":")[1].split()[0] for l in Path("/proc/meminfo").read_text().splitlines()[:3]}
add("memory", "ram_total_gib", round(int(mi["MemTotal"]) / 2**20, 1), "/proc/meminfo")
add("memory", "swap_total_gib", round(int(sh("grep SwapTotal /proc/meminfo | awk '{print $2}'") or 0) / 2**20, 1), "/proc/meminfo")
add("system", "loadavg_at_record_time", loadavg(), "/proc/loadavg")
add("system", "model", sh("cat /sys/devices/virtual/dmi/id/product_name"), "dmi")
add("storage", "ssd_root_fs", sh("findmnt -no FSTYPE,SIZE,AVAIL /"), "findmnt (code, venv, runs)")
add("storage", "hdd_data_fs", sh(f"findmnt -no FSTYPE,SIZE,AVAIL {HDD.parent}") , "findmnt (datasets; vfat: 4 GB/file max, no symlinks)")
# ---- software
add("os", "distribution", sh("lsb_release -ds") or platform.platform(), "lsb_release")
add("os", "kernel", platform.release(), "platform")
add("python", "version", platform.python_version(), "interpreter in ml/.venv")
add("python", "uv", sh("~/.local/bin/uv --version"), "uv")
add("cuda", "torch_cuda_runtime", torch.version.cuda, "torch.version.cuda")
add("cuda", "cudnn", torch.backends.cudnn.version(), "torch.backends.cudnn.version()")
add("cuda", "torch_arch_list", " ".join(torch.cuda.get_arch_list()), "torch.cuda.get_arch_list() (Pascal runs sm_60 kernels)")
add("cuda", "device_capability_torch", torch.cuda.get_device_capability(0), "torch")
add("cuda", "cuda_available", torch.cuda.is_available(), "torch")
add("docker", "version", sh("/usr/local/bin/docker --version"), "docker (only used for future supporting services)")
pkgs = ["torch", "torchvision", "timm", "ultralytics", "opencv-python-headless", "numpy", "pandas", "scikit-learn",
        "albumentations", "onnx", "onnxruntime", "pillow", "pyyaml", "tqdm", "matplotlib", "openpyxl"]
for p in pkgs:
    try:
        add("library", p, md.version(p), "importlib.metadata")
    except md.PackageNotFoundError:
        add("library", p, "not installed", "importlib.metadata")
add("project", "ml_git_commit", git_commit(), "git (ml/)")
add("project", "recorded_at", now_tehran(), "clock")
write_csv(OUT / "data" / "environment.csv", rows)
write_json(OUT / "logs" / "environment_provenance.json", provenance("ml/scripts/report/exp000_environment.py"))
