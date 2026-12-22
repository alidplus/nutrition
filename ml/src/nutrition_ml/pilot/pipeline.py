"""Pilot inference: decode photos, Stage 1 masks, Stage 2 visual volume."""
from __future__ import annotations

import base64
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ..config import ClassSpace, class_space, load_config
from ..geometry import N_GEO, prepare_view
from ..models.volume_net import model_from_checkpoint
from ..plate_ruler import METRIC_FEATURE_NAMES, extract_metric_features
from .checkpoints import resolve_seg_checkpoint, resolve_volume_checkpoint
from .images import InvalidPhoto, decode_photo
from .segment import YoloSegmenter

REAL_VOLUME_NOTE = (
    "Real volume (vol3) is not computed. The repository does not implement the "
    "class-dependent vol3/vol1 conversion, so only visual volume (vol1) is returned."
)


class PilotError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def pack_stage2_batch(views: list[dict], img_size: int, crop_pad: float, mask_threshold: int,
                      max_views: int, *, use_plate_ruler: bool = False) -> dict[str, torch.Tensor]:
    """Build the Stage 2 tensors used in training: images [1,V,5,S,S], geo, class ids, view mask.

    Default `use_plate_ruler=False` keeps the v1 `n_geo=14` contract. When enabled, the
    metric-ruler vector is appended and each view must include `plate_type` (and optionally `dish_id`).
    """
    V, S = int(max_views), int(img_size)
    n_geo = N_GEO + (len(METRIC_FEATURE_NAMES) if use_plate_ruler else 0)
    images = np.zeros((1, V, 5, S, S), np.uint8)
    geo = np.zeros((1, V, n_geo), np.float32)
    food_idx = np.zeros((1, V), np.int64)
    plate_idx = np.zeros((1, V), np.int64)
    view_mask = np.zeros((1, V), np.float32)
    overlays = []
    for j, view in enumerate(views[:V]):
        crop, geom = prepare_view(
            view["rgb"], view["dish_mask"], view["food_mask"],
            img_size=S, crop_pad=crop_pad, threshold=mask_threshold,
        )
        if not geom.valid:
            raise PilotError(f"no plate detected in view {j + 1}", 422)
        if int(cv2.countNonZero(view["food_mask"])) < 16:
            raise PilotError(f"no food detected in view {j + 1}", 422)
        images[0, j] = crop.transpose(2, 0, 1)
        if use_plate_ruler:
            ruler, _, _ = extract_metric_features(
                view["dish_mask"], view["food_mask"], str(view["plate_type"]),
                dish_id=str(view["dish_id"]) if view.get("dish_id") is not None else None,
                threshold=mask_threshold,
            )
            geo[0, j] = np.concatenate([geom.features, ruler]).astype(np.float32)
        else:
            geo[0, j] = geom.features
        food_idx[0, j] = int(view["food_idx"])
        plate_idx[0, j] = int(view["plate_idx"])
        view_mask[0, j] = 1.0
        overlays.append(overlay_masks(view["rgb"], view["food_mask"], view["dish_mask"]))
    return {
        "images": torch.from_numpy(images),
        "geo": torch.from_numpy(geo),
        "food_idx": torch.from_numpy(food_idx),
        "plate_idx": torch.from_numpy(plate_idx),
        "view_mask": torch.from_numpy(view_mask),
        "overlays": overlays,
    }


def overlay_masks(rgb: np.ndarray, food_mask: np.ndarray, dish_mask: np.ndarray) -> bytes:
    """PNG of the photo with plate (amber) and food (green) masks overlaid."""
    out = rgb.copy()
    plate = dish_mask > 127
    food = food_mask > 127
    amber = np.array([228, 164, 92], np.float32)
    green = np.array([70, 170, 95], np.float32)
    out_f = out.astype(np.float32)
    out_f[plate] = out_f[plate] * 0.62 + amber * 0.38
    out_f[food] = out_f[food] * 0.50 + green * 0.50
    painted = np.clip(out_f, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(painted, cv2.COLOR_RGB2BGR)
    for mask, color in ((dish_mask, (40, 140, 220)), (food_mask, (40, 180, 70))):
        contours, _ = cv2.findContours((mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(bgr, contours, -1, color, 2)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise PilotError("could not encode overlay image", 500)
    return buf.tobytes()


def _vote(pairs: list[tuple[str, float]]) -> tuple[str, float]:
    scores: dict[str, float] = {}
    for name, conf in pairs:
        scores[name] = scores.get(name, 0.0) + float(conf)
    name = max(scores, key=scores.get)
    confs = [c for n, c in pairs if n == name]
    return name, float(sum(confs) / len(confs))


class PilotEngine:
    """Lazy-loads Stage 2 (and Stage 1 unless a stub segmenter is injected)."""

    def __init__(self, seg_weights: str | Path | None = None, volume_weights: str | Path | None = None,
                 device: str = "cpu", config_path: str | Path | None = None, segmenter=None,
                 load_yolo: bool = True, max_views: int | None = None):
        self.cfg = load_config(config_path)
        self.classes: ClassSpace = class_space(self.cfg)
        self.seg_weights = resolve_seg_checkpoint(seg_weights)
        self.volume_weights = resolve_volume_checkpoint(volume_weights)
        self.device_name = device
        self.segmenter = segmenter
        self.load_yolo = load_yolo
        self.max_views = int(max_views or self.cfg.volume.max_views)
        self.img_size = int(self.cfg.preprocess.img_size)
        self.crop_pad = float(self.cfg.preprocess.crop_pad)
        self.mask_threshold = int(self.cfg.preprocess.mask_threshold)
        self.imgsz = int(self.cfg.seg.imgsz)
        self._volume = None
        self._ckpt_meta: dict = {}

    @property
    def device(self) -> torch.device:
        if self.device_name == "cuda":
            if not torch.cuda.is_available():
                raise PilotError("CUDA was requested but is not available; use --device cpu", 503)
            return torch.device("cuda")
        return torch.device("cpu")

    def health(self) -> dict:
        return {
            "ok": True,
            "device": self.device_name,
            "max_views": self.max_views,
            "seg_checkpoint": str(self.seg_weights),
            "volume_checkpoint": str(self.volume_weights),
            "seg_checkpoint_present": self.seg_weights.is_file(),
            "volume_checkpoint_present": self.volume_weights.is_file(),
            "real_volume_computed": False,
            "volume_kind": "vol1_visual_ml",
        }

    def _ensure_segmenter(self):
        if self.segmenter is not None:
            return self.segmenter
        if not self.load_yolo:
            raise PilotError("Stage 1 segmenter is not configured", 503)
        if not self.seg_weights.is_file():
            raise PilotError(
                f"Stage 1 checkpoint is missing: {self.seg_weights}. "
                "Pass --seg-weights with the YOLO best.pt path.",
                503,
            )
        self.segmenter = YoloSegmenter(
            self.seg_weights, self.classes, device=self.device_name, imgsz=self.imgsz,
        )
        return self.segmenter

    def _ensure_volume(self):
        if self._volume is not None:
            return self._volume
        if not self.volume_weights.is_file():
            raise PilotError(
                f"Stage 2 checkpoint is missing: {self.volume_weights}. "
                "Pass --volume-weights with the volume best.pt path.",
                503,
            )
        ckpt = torch.load(self.volume_weights, map_location="cpu", weights_only=False)
        model = model_from_checkpoint(ckpt)
        model.to(self.device)
        model.eval()
        self._volume = model
        self._ckpt_meta = {
            "img_size": int(ckpt.get("img_size", self.img_size)),
            "crop_pad": float(ckpt.get("crop_pad", self.crop_pad)),
            "mask_threshold": int(ckpt.get("mask_threshold", self.mask_threshold)),
            "max_views": int(ckpt.get("max_views", self.max_views)),
            "epoch": ckpt.get("epoch"),
            "use_plate_ruler": bool(ckpt.get("use_plate_ruler", False)),
        }
        self.img_size = self._ckpt_meta["img_size"]
        self.crop_pad = self._ckpt_meta["crop_pad"]
        self.mask_threshold = self._ckpt_meta["mask_threshold"]
        self.max_views = self._ckpt_meta["max_views"]
        return model

    def predict_uploads(self, uploads: list[tuple[str, bytes]]) -> dict:
        if not uploads:
            raise PilotError("upload one or more photos of the same dish", 400)
        if len(uploads) > self.max_views:
            raise PilotError(
                f"too many views: got {len(uploads)}, maximum is {self.max_views}",
                400,
            )
        t0 = time.perf_counter()
        photos = []
        for name, data in uploads:
            try:
                rgb = decode_photo(data)
            except InvalidPhoto as exc:
                raise PilotError(f"{exc} ({name})", 400) from exc
            photos.append((name, rgb))

        segmenter = self._ensure_segmenter()
        model = self._ensure_volume()
        prepared = []
        food_votes = []
        plate_votes = []
        view_rows = []
        for i, (name, rgb) in enumerate(photos):
            det = segmenter.segment(rgb)
            food_mask = det.get("food_mask")
            dish_mask = det.get("dish_mask")
            if food_mask is None or det.get("food_class") is None or int(cv2.countNonZero(food_mask)) < 16:
                raise PilotError(f"no food detected in view {i + 1} ({name})", 422)
            if dish_mask is None or det.get("plate_type") is None or int(cv2.countNonZero(dish_mask)) < 16:
                raise PilotError(f"no plate detected in view {i + 1} ({name})", 422)
            food_votes.append((det["food_class"], float(det["food_confidence"] or 0.0)))
            plate_votes.append((det["plate_type"], float(det["plate_confidence"] or 0.0)))
            prepared.append({
                "rgb": rgb,
                "food_mask": food_mask,
                "dish_mask": dish_mask,
                "food_idx": self.classes.food_to_idx[det["food_class"]],
                "plate_idx": self.classes.plate_to_idx[det["plate_type"]],
                "plate_type": det["plate_type"],
            })
            view_rows.append({
                "filename": name,
                "food_class": det["food_class"],
                "plate_type": det["plate_type"],
                "food_confidence": det["food_confidence"],
                "plate_confidence": det["plate_confidence"],
            })

        food_class, food_conf = _vote(food_votes)
        plate_type, plate_conf = _vote(plate_votes)
        food_i = self.classes.food_to_idx[food_class]
        plate_i = self.classes.plate_to_idx[plate_type]
        for item in prepared:
            item["food_idx"] = food_i
            item["plate_idx"] = plate_i

        batch = pack_stage2_batch(
            prepared, self.img_size, self.crop_pad, self.mask_threshold, self.max_views,
            use_plate_ruler=bool(self._ckpt_meta.get("use_plate_ruler", False)),
        )
        device = self.device
        with torch.no_grad():
            volume, attn, food_logits, plate_logits = model(
                batch["images"].to(device),
                batch["geo"].to(device),
                batch["food_idx"].to(device),
                batch["plate_idx"].to(device),
                batch["view_mask"].to(device),
            )
        visual = float(volume.reshape(-1)[0].detach().cpu())
        food_prob = torch.softmax(food_logits.float(), dim=1)[0].detach().cpu().tolist()
        plate_prob = torch.softmax(plate_logits.float(), dim=1)[0].detach().cpu().tolist()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        for row, overlay in zip(view_rows, batch["overlays"]):
            row["overlay_png_base64"] = base64.b64encode(overlay).decode("ascii")
        return {
            "food_class": food_class,
            "food_name_fa": self.classes.food_names_fa.get(food_class),
            "plate_type": plate_type,
            "food_confidence": food_conf,
            "plate_confidence": plate_conf,
            "volume_ml": visual,
            "visual_volume_ml": visual,
            "volume_kind": "vol1_visual_ml",
            "real_volume_ml": None,
            "real_volume_note": REAL_VOLUME_NOTE,
            "n_views": len(prepared),
            "inference_ms": elapsed_ms,
            "device": self.device_name,
            "checkpoints": {
                "stage1": str(self.seg_weights),
                "stage2": str(self.volume_weights),
                "stage2_epoch": self._ckpt_meta.get("epoch"),
            },
            "stage2_food_probs": {name: float(food_prob[i]) for i, name in enumerate(self.classes.foods)},
            "stage2_plate_probs": {name: float(plate_prob[i]) for i, name in enumerate(self.classes.plates)},
            "view_attention": [float(x) for x in attn[0, : len(prepared)].detach().cpu().tolist()],
            "views": view_rows,
        }
