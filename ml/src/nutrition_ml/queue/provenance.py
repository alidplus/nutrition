"""Run provenance recorded with every job. Not an official benchmark log.

Official latency numbers still require the CPU governor `performance` (see AGENTS.md).
The queue records the governor and keeps training either way.
"""
from __future__ import annotations

import platform
import subprocess
from pathlib import Path

from ..config import PROJECT_ROOT


def read_host_facts() -> dict:
    governors = []
    cpu_root = Path("/sys/devices/system/cpu")
    if cpu_root.exists():
        for path in sorted(cpu_root.glob("cpu[0-9]*/cpufreq/scaling_governor")):
            try:
                governors.append(path.read_text(encoding="utf-8").strip())
            except OSError:
                continue
    uniq = sorted(set(governors))
    if not uniq:
        governor = "unknown"
    elif len(uniq) == 1:
        governor = uniq[0]
    else:
        governor = ",".join(uniq)
    load_path = Path("/proc/loadavg")
    loadavg = load_path.read_text(encoding="utf-8").strip() if load_path.exists() else "unknown"
    commit = "unknown"
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=2, check=False)
        if proc.returncode == 0:
            commit = proc.stdout.strip()
    except OSError:
        pass
    try:
        import torch
        torch_version = torch.__version__
        cuda = bool(torch.cuda.is_available())
    except Exception:
        torch_version = "unknown"
        cuda = False
    return {
        "git_commit": commit,
        "cpu_governor": governor,
        "power_mode": governor,
        "loadavg": loadavg,
        "n_cpus_with_governor": len(governors),
        "hostname": platform.node(),
        "torch": torch_version,
        "cuda_available": cuda,
        "official_benchmark": False,
        "note": "Queue timings are not official benchmarks unless cpu_governor is performance and the run was timed for that purpose.",
    }
