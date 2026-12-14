"""Honest progress figures for the queue and the dashboard.

The bar is planned optimizer steps. `samples_seen` counts presentations of a dish
to the optimizer (the same dish counts again on later epochs). Dataset coverage is
how much of the training split the current epoch has touched, and it resets.
"""
from __future__ import annotations

PROGRESS_BASIS = "optimizer_steps"
SAMPLES_SEEN_MEANING = "example_presentations_with_replacement_across_epochs"
PROGRESS_NOTE = (
    "Progress is the share of planned optimizer steps. "
    "Examples seen counts presentations of a dish to the optimizer; the same dish is shown again across epochs. "
    "This is not a count of photos finished. "
    "Dataset coverage is only the current epoch, and it resets when the next epoch starts."
)


def estimate_eta_sec(step_seconds: list[float], steps_done: int, steps_planned: int) -> float | None:
    """Remaining seconds from the mean of the last 20 step durations. None until a step has finished."""
    if steps_done <= 0 or not step_seconds or steps_planned <= 0:
        return None
    recent = step_seconds[-20:]
    return (sum(recent) / len(recent)) * max(0, steps_planned - steps_done)


def coverage_ratio(unique_seen: int, unique_total: int) -> float:
    if unique_total <= 0:
        return 0.0
    return unique_seen / unique_total


def pct_complete(steps_done: int, steps_planned: int) -> float:
    if steps_planned <= 0:
        return 0.0
    return min(1.0, steps_done / steps_planned)
