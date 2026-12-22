"""EXP-007 figures, generated only from CSVs under report/experiments/EXP-007_baseline_test_eval/data/.

The CSVs themselves are written by `python -m nutrition_ml.eval_baselines` on the laptop.
This script redraws the charts and does not re-run the models.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from nutrition_ml.eval_baselines import DEFAULT_OUT_DIR, generate_charts  # noqa: E402


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT_DIR
    written = generate_charts(out)
    if not written:
        print(f"no charts written: source CSVs under {out / 'data'} are missing or empty")
        return
    for path in written:
        print("saved", path)


if __name__ == "__main__":
    main()
