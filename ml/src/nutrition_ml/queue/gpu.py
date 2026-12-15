"""GPU readings via nvidia-smi. Missing GPU is a normal result, not an error."""
from __future__ import annotations

import shutil
import subprocess
from typing import Callable


def read_gpu(runner: Callable | None = None) -> dict:
    """Return utilization, VRAM (MiB) and temperature, or `available: false` with a reason."""
    if runner is None and shutil.which("nvidia-smi") is None:
        return {"available": False, "reason": "nvidia-smi is not on PATH", "name": None,
                "utilization_pct": None, "memory_used_mib": None, "memory_total_mib": None,
                "temperature_c": None}
    run = runner or _nvidia_smi
    try:
        completed = run()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _unavailable(str(exc))
    if completed.returncode != 0 or not (completed.stdout or "").strip():
        detail = (completed.stderr or completed.stdout or "nvidia-smi failed").strip()
        return _unavailable(detail[:500])
    line = completed.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 5:
        return _unavailable(f"unexpected nvidia-smi row: {line[:200]}")
    name, util, used, total, temp = parts[:5]
    try:
        return {
            "available": True,
            "reason": None,
            "name": name,
            "utilization_pct": float(util),
            "memory_used_mib": float(used),
            "memory_total_mib": float(total),
            "temperature_c": float(temp),
        }
    except ValueError as exc:
        return _unavailable(f"could not parse nvidia-smi numbers ({exc})")


def _nvidia_smi():
    return subprocess.run(
        ["nvidia-smi",
         "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=2, check=False,
    )


def _unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason, "name": None, "utilization_pct": None,
            "memory_used_mib": None, "memory_total_mib": None, "temperature_c": None}
