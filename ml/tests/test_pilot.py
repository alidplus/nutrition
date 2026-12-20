"""Local pilot inference API. Uses fixture checkpoints and a stub segmenter; no laptop weights."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from nutrition_ml.config import class_space, load_config
from nutrition_ml.geometry import N_GEO, prepare_view
from nutrition_ml.models.volume_net import FastMultiViewVolumeNet
from nutrition_ml.pilot.app import create_app, refuse_non_loopback
from nutrition_ml.pilot.checkpoints import (
    DEFAULT_VOLUME_CHECKPOINT,
    SEG_CHECKPOINT_CANDIDATES,
    resolve_seg_checkpoint,
    resolve_volume_checkpoint,
)
from nutrition_ml.pilot.pipeline import PilotEngine, pack_stage2_batch
from nutrition_ml.train_volume import save_ckpt


FOODS = ("polo", "ghormeh", "gheymeh", "estamboli")
PLATES = (
    "stew_gray_plate",
    "stew_pink_plate",
    "stew_black_bowl",
    "rice_gray_plate",
    "rice_pink_plate",
    "rice_black_plate",
)


def _jpeg_bytes(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


def _plate_photo(h: int = 240, w: int = 320) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = np.full((h, w, 3), 40, np.uint8)
    dish = np.zeros((h, w), np.uint8)
    food = np.zeros((h, w), np.uint8)
    cv2.ellipse(dish, (w // 2, h // 2), (110, 80), 0, 0, 360, 255, -1)
    cv2.ellipse(food, (w // 2, h // 2), (55, 40), 0, 0, 360, 255, -1)
    rgb[dish > 0] = (180, 180, 170)
    rgb[food > 0] = (210, 170, 60)
    return rgb, dish, food


class StubSegmenter:
    """Returns fixed masks so tests do not need YOLO weights."""

    def __init__(self, *, food: bool = True, plate: bool = True, food_name: str = "polo",
                 plate_name: str = "rice_gray_plate"):
        self.food = food
        self.plate = plate
        self.food_name = food_name
        self.plate_name = plate_name
        self.calls = 0

    def segment(self, rgb: np.ndarray) -> dict:
        self.calls += 1
        _, dish, food = _plate_photo(*rgb.shape[:2])
        return {
            "food_mask": food if self.food else np.zeros(rgb.shape[:2], np.uint8),
            "dish_mask": dish if self.plate else np.zeros(rgb.shape[:2], np.uint8),
            "food_class": self.food_name if self.food else None,
            "plate_type": self.plate_name if self.plate else None,
            "food_confidence": 0.91 if self.food else None,
            "plate_confidence": 0.88 if self.plate else None,
        }


def _write_volume_ckpt(path: Path) -> Path:
    cfg = load_config()
    classes = class_space(cfg)
    model = FastMultiViewVolumeNet(
        n_foods=classes.n_foods, n_plates=classes.n_plates, n_geo=N_GEO, pretrained=False,
        embed_dim=32, geo_hidden=16, class_embed_dim=8, attn_hidden=16, dropout=0.0,
        class_dropout=0.0, volume_scale_ml=250.0,
    )
    save_ckpt(path, model, cfg, classes, epoch=0, metrics={})
    return path


def _client(tmp_path: Path, segmenter=None, volume_ckpt: Path | None = None, seg_ckpt: Path | None = None):
    volume_ckpt = volume_ckpt or _write_volume_ckpt(tmp_path / "volume.pt")
    if seg_ckpt is None:
        seg_ckpt = tmp_path / "seg.pt"
        seg_ckpt.write_bytes(b"fixture-not-a-real-yolo-checkpoint")
    engine = PilotEngine(
        seg_weights=seg_ckpt,
        volume_weights=volume_ckpt,
        device="cpu",
        segmenter=segmenter if segmenter is not None else StubSegmenter(),
        load_yolo=False,
    )
    return TestClient(create_app(engine)), engine


def test_default_volume_checkpoint_is_stage2_best():
    assert DEFAULT_VOLUME_CHECKPOINT.as_posix().endswith("runs/queue/jobs/job_bdea80829d/best.pt")


def test_seg_checkpoint_candidates_prefer_continuation_then_original():
    names = [p.as_posix() for p in SEG_CHECKPOINT_CANDIDATES]
    assert names[0].endswith("runs/seg/job_b6a84f99db-from-weights/weights/best.pt")
    assert any(n.endswith("runs/seg/job_b6a84f99db/weights/best.pt") for n in names)


def test_resolve_seg_checkpoint_picks_first_existing(tmp_path, monkeypatch):
    missing = tmp_path / "missing.pt"
    present = tmp_path / "present.pt"
    present.write_bytes(b"x")
    monkeypatch.setattr(
        "nutrition_ml.pilot.checkpoints.SEG_CHECKPOINT_CANDIDATES",
        (missing, present),
    )
    assert resolve_seg_checkpoint(None) == present
    explicit = tmp_path / "explicit.pt"
    explicit.write_bytes(b"y")
    assert resolve_seg_checkpoint(explicit) == explicit


def test_resolve_volume_checkpoint_uses_explicit_path(tmp_path):
    path = tmp_path / "custom.pt"
    path.write_bytes(b"z")
    assert resolve_volume_checkpoint(path) == path


def test_health_reports_checkpoint_paths_and_cpu_default(tmp_path):
    client, engine = _client(tmp_path)
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert body["device"] == "cpu"
    assert body["max_views"] == 4
    assert body["volume_checkpoint"] == str(engine.volume_weights)
    assert body["seg_checkpoint"] == str(engine.seg_weights)
    assert body["real_volume_computed"] is False


def test_ui_page_is_served(tmp_path):
    client, _ = _client(tmp_path)
    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "pilot" in page.text.lower()
    docs = client.get("/api/docs")
    assert docs.status_code == 200


def test_predict_rejects_missing_files(tmp_path):
    client, _ = _client(tmp_path)
    response = client.post("/api/predict")
    assert response.status_code == 422


def test_predict_rejects_invalid_image(tmp_path):
    client, _ = _client(tmp_path)
    response = client.post("/api/predict", files=[("files", ("notes.txt", b"not an image", "text/plain"))])
    assert response.status_code == 400
    assert "invalid" in response.json()["detail"].lower()


def test_predict_rejects_too_many_views(tmp_path):
    client, _ = _client(tmp_path)
    rgb, _, _ = _plate_photo()
    blob = _jpeg_bytes(rgb)
    files = [("files", (f"v{i}.jpg", blob, "image/jpeg")) for i in range(5)]
    response = client.post("/api/predict", files=files)
    assert response.status_code == 400
    assert "4" in response.json()["detail"]


def test_predict_missing_volume_checkpoint(tmp_path):
    missing = tmp_path / "no-volume.pt"
    client, _ = _client(tmp_path, volume_ckpt=missing)
    rgb, _, _ = _plate_photo()
    response = client.post("/api/predict", files=[("files", ("dish.jpg", _jpeg_bytes(rgb), "image/jpeg"))])
    assert response.status_code == 503
    assert "checkpoint" in response.json()["detail"].lower()


def test_predict_missing_seg_checkpoint_without_stub(tmp_path):
    volume = _write_volume_ckpt(tmp_path / "volume.pt")
    missing_seg = tmp_path / "no-seg.pt"
    engine = PilotEngine(
        seg_weights=missing_seg,
        volume_weights=volume,
        device="cpu",
        segmenter=None,
        load_yolo=True,
    )
    client = TestClient(create_app(engine))
    rgb, _, _ = _plate_photo()
    response = client.post("/api/predict", files=[("files", ("dish.jpg", _jpeg_bytes(rgb), "image/jpeg"))])
    assert response.status_code == 503
    assert "stage 1" in response.json()["detail"].lower() or "checkpoint" in response.json()["detail"].lower()


def test_predict_no_food_detected(tmp_path):
    client, _ = _client(tmp_path, segmenter=StubSegmenter(food=False, plate=True))
    rgb, _, _ = _plate_photo()
    response = client.post("/api/predict", files=[("files", ("dish.jpg", _jpeg_bytes(rgb), "image/jpeg"))])
    assert response.status_code == 422
    assert "food" in response.json()["detail"].lower()


def test_predict_no_plate_detected(tmp_path):
    client, _ = _client(tmp_path, segmenter=StubSegmenter(food=True, plate=False))
    rgb, _, _ = _plate_photo()
    response = client.post("/api/predict", files=[("files", ("dish.jpg", _jpeg_bytes(rgb), "image/jpeg"))])
    assert response.status_code == 422
    assert "plate" in response.json()["detail"].lower()


def test_predict_returns_visual_volume_and_overlays(tmp_path):
    client, engine = _client(tmp_path)
    rgb, _, _ = _plate_photo()
    blob = _jpeg_bytes(rgb)
    response = client.post(
        "/api/predict",
        files=[
            ("files", ("a.jpg", blob, "image/jpeg")),
            ("files", ("b.jpg", blob, "image/jpeg")),
        ],
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["food_class"] in FOODS
    assert body["plate_type"] in PLATES
    assert body["n_views"] == 2
    assert body["visual_volume_ml"] > 0
    assert body["volume_ml"] == body["visual_volume_ml"]
    assert body["volume_kind"] == "vol1_visual_ml"
    assert body["real_volume_ml"] is None
    assert "not computed" in body["real_volume_note"].lower()
    assert body["inference_ms"] >= 0
    assert body["checkpoints"]["stage1"] == str(engine.seg_weights)
    assert body["checkpoints"]["stage2"] == str(engine.volume_weights)
    assert body["food_confidence"] == pytest.approx(0.91)
    assert body["plate_confidence"] == pytest.approx(0.88)
    assert len(body["views"]) == 2
    overlay = base64.b64decode(body["views"][0]["overlay_png_base64"])
    image = Image.open(io.BytesIO(overlay))
    assert image.format == "PNG"
    assert image.size[0] > 0


def test_pack_stage2_batch_matches_training_prepare_view():
    rgb, dish, food = _plate_photo()
    crop, geom = prepare_view(rgb, dish, food, img_size=224, crop_pad=0.08, threshold=127)
    batch = pack_stage2_batch(
        views=[{"rgb": rgb, "dish_mask": dish, "food_mask": food, "food_idx": 0, "plate_idx": 3}],
        img_size=224, crop_pad=0.08, mask_threshold=127, max_views=4,
    )
    assert tuple(batch["images"].shape) == (1, 4, 5, 224, 224)
    assert tuple(batch["geo"].shape) == (1, 4, N_GEO)
    np.testing.assert_array_equal(batch["images"][0, 0].numpy(), crop.transpose(2, 0, 1))
    np.testing.assert_allclose(batch["geo"][0, 0].numpy(), geom.features)
    assert batch["food_idx"][0, 0].item() == 0
    assert batch["plate_idx"][0, 0].item() == 3
    assert batch["view_mask"][0, 0].item() == 1.0
    assert batch["view_mask"][0, 1].item() == 0.0


def test_refuse_non_loopback_host():
    with pytest.raises(SystemExit):
        refuse_non_loopback("0.0.0.0", allow_remote=False)
    refuse_non_loopback("127.0.0.1", allow_remote=False)


def test_exif_orientation_is_applied(tmp_path):
    from nutrition_ml.pilot.images import decode_photo

    rgb, _, _ = _plate_photo(h=80, w=120)
    image = Image.fromarray(rgb)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", exif=image.getexif())
    # Orientation 6 = rotate 90 CW; decoded RGB should swap axes.
    tagged = Image.open(io.BytesIO(buf.getvalue()))
    exif = tagged.getexif()
    exif[274] = 6
    out = io.BytesIO()
    tagged.save(out, format="JPEG", exif=exif)
    decoded = decode_photo(out.getvalue())
    assert decoded.shape[0] == 120
    assert decoded.shape[1] == 80
