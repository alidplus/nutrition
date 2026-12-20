"""Stage 1 YOLO11n-seg: food and plate masks from one RGB photo."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..config import ClassSpace


class SegmentationError(RuntimeError):
    """Stage 1 could not produce usable masks."""


def _as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _resize_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape != (height, width):
        arr = cv2.resize(arr.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    return (arr > 0.5).astype(np.uint8) * 255


class YoloSegmenter:
    """Loads a YOLO11-seg checkpoint and returns dish/food masks plus class names."""

    def __init__(self, weights: str | Path, classes: ClassSpace, device: str = "cpu",
                 imgsz: int = 640, conf: float = 0.25):
        from ultralytics import YOLO

        self.weights = Path(weights)
        self.classes = classes
        self.device = device
        self.imgsz = imgsz
        self.conf = conf
        self.model = YOLO(str(self.weights))

    def segment(self, rgb: np.ndarray) -> dict:
        height, width = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        results = self.model.predict(
            bgr, imgsz=self.imgsz, device=self.device, conf=self.conf,
            retina_masks=True, verbose=False,
        )
        result = results[0]
        food_mask = np.zeros((height, width), np.uint8)
        dish_mask = np.zeros((height, width), np.uint8)
        food_best = (-1.0, None)
        plate_best = (-1.0, None)
        if result.boxes is None or result.masks is None or len(result.boxes) == 0:
            return _empty_detection()

        classes = _as_numpy(result.boxes.cls).astype(int)
        confs = _as_numpy(result.boxes.conf).astype(float)
        masks = result.masks.data
        n_foods = self.classes.n_foods
        food_by_class: dict[int, np.ndarray] = {}
        plate_by_class: dict[int, tuple[float, np.ndarray]] = {}

        for i, (cls_id, conf) in enumerate(zip(classes, confs)):
            mask = _resize_mask(_as_numpy(masks[i]), height, width)
            if cls_id < n_foods:
                food_by_class[cls_id] = cv2.bitwise_or(food_by_class.get(cls_id, np.zeros_like(mask)), mask)
                if conf > food_best[0]:
                    food_best = (float(conf), int(cls_id))
            else:
                plate_idx = int(cls_id) - n_foods
                if 0 <= plate_idx < self.classes.n_plates:
                    prev = plate_by_class.get(plate_idx)
                    if prev is None or conf > prev[0]:
                        plate_by_class[plate_idx] = (float(conf), mask)
                    if conf > plate_best[0]:
                        plate_best = (float(conf), plate_idx)

        if food_best[1] is not None:
            food_mask = food_by_class[food_best[1]]
        if plate_best[1] is not None:
            dish_mask = plate_by_class[plate_best[1]][1]
            # Training dish masks are the full plate silhouette, food included.
            dish_mask = cv2.bitwise_or(dish_mask, food_mask)

        return {
            "food_mask": food_mask,
            "dish_mask": dish_mask,
            "food_class": self.classes.foods[food_best[1]] if food_best[1] is not None else None,
            "plate_type": self.classes.plates[plate_best[1]] if plate_best[1] is not None else None,
            "food_confidence": food_best[0] if food_best[1] is not None else None,
            "plate_confidence": plate_best[0] if plate_best[1] is not None else None,
        }


def _empty_detection() -> dict:
    return {
        "food_mask": None,
        "dish_mask": None,
        "food_class": None,
        "plate_type": None,
        "food_confidence": None,
        "plate_confidence": None,
    }
