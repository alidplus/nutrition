"""Default and configurable checkpoint paths for the local pilot."""
from __future__ import annotations

from pathlib import Path

from ..config import PROJECT_ROOT

# Stage 2 job_bdea80829d finished 60 epochs; best.pt is epoch 30.
DEFAULT_VOLUME_CHECKPOINT = PROJECT_ROOT / "runs" / "queue" / "jobs" / "job_bdea80829d" / "best.pt"

# Prefer the continuation run when its best.pt exists; otherwise the original Stage 1 job.
SEG_CHECKPOINT_CANDIDATES: tuple[Path, ...] = (
    PROJECT_ROOT / "runs" / "seg" / "job_b6a84f99db-from-weights" / "weights" / "best.pt",
    PROJECT_ROOT / "runs" / "seg" / "job_b6a84f99db" / "weights" / "best.pt",
    PROJECT_ROOT / "runs" / "queue" / "jobs" / "job_b6a84f99db" / "best.pt",
)


def resolve_seg_checkpoint(explicit: str | Path | None) -> Path:
    """Return the Stage 1 weights path. Explicit wins; otherwise the first existing candidate."""
    if explicit:
        return Path(explicit).expanduser()
    for candidate in SEG_CHECKPOINT_CANDIDATES:
        if candidate.is_file():
            return candidate
    return SEG_CHECKPOINT_CANDIDATES[0]


def resolve_volume_checkpoint(explicit: str | Path | None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    return DEFAULT_VOLUME_CHECKPOINT
