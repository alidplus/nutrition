"""Optional monocular-depth backends for EXP-010.

Heavy imports (`torch`, `transformers`) happen inside `predict` / constructors so
`pytest` can import this module with zero Hugging Face downloads and no GPU.

Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`, Apache-2.0,
24.8M params) is the default laptop backend. It is loaded with native Hugging Face
`AutoImageProcessor` + `AutoModelForDepthEstimation`. The model card and the
authors state that the network predicts relative inverse depth / disparity:
**higher values = closer to the camera**.

AnyDepth (arXiv:2601.02760, CC BY-NC-SA 4.0, https://github.com/AIGeeksGroup/AnyDepth)
is an optional adapter. It never fabricates weights: if the clone or checkpoint is
missing, construction raises `FileNotFoundError` with setup instructions.
"""
from __future__ import annotations

import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

DAV2_SMALL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DAV2_BASE_ID = "depth-anything/Depth-Anything-V2-Base-hf"
ANYDEPTH_REPO = "https://github.com/AIGeeksGroup/AnyDepth"
ANYDEPTH_PAPER = "https://arxiv.org/abs/2601.02760"
ANYDEPTH_WEIGHTS = {
    "dav2_sdt_vitb": "https://huggingface.co/AIGeeksGroup/AnyDepth/resolve/main/dav2_sdt_vitb.pth",
    "da3_sdt_vitl": "https://huggingface.co/AIGeeksGroup/AnyDepth/resolve/main/da3_sdt_vitl.pth",
}

BACKEND_ALIASES = {
    "dav2_small": DAV2_SMALL_ID,
    "dav2_base": DAV2_BASE_ID,
    "anydepth": "anydepth",
}

ANYDEPTH_SETUP = f"""AnyDepth weights are not bundled with this repository.

1. Clone the official code:
     git clone {ANYDEPTH_REPO}
2. Download one published checkpoint (CC BY-NC-SA 4.0):
     DAv2 + SDT (ViT-B): {ANYDEPTH_WEIGHTS["dav2_sdt_vitb"]}
     DA3 + SDT (ViT-L):  {ANYDEPTH_WEIGHTS["da3_sdt_vitl"]}
3. Re-run with:
     --backend anydepth --anydepth-repo /path/to/AnyDepth --anydepth-checkpoint /path/to/dav2_sdt_vitb.pth

Paper: {ANYDEPTH_PAPER}
This adapter never invents a checkpoint or pretends that inference ran.
"""


class DepthBackend(ABC):
    """Minimal interface: RGB uint8 HxWx3 -> float32 HxW map."""

    name: str
    output_kind: str  # "disparity" (higher = closer) or "depth" (higher = farther)

    @abstractmethod
    def predict(self, rgb_uint8: np.ndarray) -> np.ndarray:
        raise NotImplementedError


def resolve_torch_device(name: str = "auto"):
    import torch

    name = str(name or "auto").lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available; use --device cpu")
        return torch.device("cuda")
    if name != "cpu":
        raise ValueError(f"device must be cpu, cuda or auto, got {name!r}")
    return torch.device("cpu")


class DepthAnythingV2Backend(DepthBackend):
    """Hugging Face Depth Anything V2. Default: Small, relative disparity."""

    def __init__(
        self,
        model_id: str = DAV2_SMALL_ID,
        device: str = "auto",
        name: str | None = None,
    ) -> None:
        self.model_id = str(model_id)
        self.device_name = str(device)
        self.name = name or ("dav2_base" if "Base" in self.model_id else "dav2_small")
        # Document-verified: DAv2 relative checkpoints emit inverse depth / disparity.
        self.output_kind = "disparity"
        self._processor = None
        self._model = None
        self._device = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError as exc:
            raise ImportError(
                "Depth Anything V2 needs the `transformers` package. "
                "On the laptop: cd ml && ~/.local/bin/uv sync --all-groups --group depth"
            ) from exc
        import torch

        self._device = resolve_torch_device(self.device_name)
        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
        self._model.to(self._device)
        self._model.eval()
        self._torch = torch

    def predict(self, rgb_uint8: np.ndarray) -> np.ndarray:
        self._ensure_loaded()
        from PIL import Image

        rgb = np.asarray(rgb_uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB, got {rgb.shape}")
        image = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
        inputs = self._processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with self._torch.no_grad():
            outputs = self._model(**inputs)
        predicted = outputs.predicted_depth
        if predicted.ndim == 2:
            predicted = predicted.unsqueeze(0)
        interpolated = self._torch.nn.functional.interpolate(
            predicted.unsqueeze(1),
            size=rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        )
        depth = interpolated.squeeze().detach().float().cpu().numpy().astype(np.float32)
        if depth.shape != rgb.shape[:2]:
            raise RuntimeError(f"depth shape {depth.shape} != image shape {rgb.shape[:2]}")
        return depth


class AnyDepthBackend(DepthBackend):
    """Optional AnyDepth adapter. Fails loudly when the clone or weights are missing."""

    def __init__(
        self,
        repo_dir: str | Path | None = None,
        checkpoint_path: str | Path | None = None,
        variant: str = "dav2_sdt_vitb",
        device: str = "auto",
        output_kind: str = "disparity",
    ) -> None:
        self.repo_dir = Path(repo_dir).expanduser() if repo_dir else None
        self.checkpoint_path = Path(checkpoint_path).expanduser() if checkpoint_path else None
        self.variant = str(variant)
        self.device_name = str(device)
        self.name = "anydepth"
        # AnyDepth trains disparity d' = 1/d (paper §3). FeaturesToDepth then emits a
        # positive map; we treat the cached values as disparity unless overridden.
        self.output_kind = str(output_kind)
        if self.repo_dir is None or not self.repo_dir.is_dir():
            raise FileNotFoundError(
                "AnyDepth repo_dir is missing.\n" + ANYDEPTH_SETUP
            )
        if self.checkpoint_path is None or not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"AnyDepth checkpoint is missing: {self.checkpoint_path}\n" + ANYDEPTH_SETUP
            )
        self._model = None
        self._device = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch

        self._device = resolve_torch_device(self.device_name)
        repo = str(self.repo_dir.resolve())
        if repo not in sys.path:
            sys.path.insert(0, repo)
        payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        model = None
        if isinstance(payload, torch.nn.Module):
            model = payload
        elif isinstance(payload, dict):
            for key in ("model", "ema", "state_dict", "module"):
                maybe = payload.get(key)
                if isinstance(maybe, torch.nn.Module):
                    model = maybe
                    break
        if model is None:
            raise RuntimeError(
                "AnyDepth checkpoint loaded, but it is not a pickled nn.Module and this "
                "adapter will not guess an encoder architecture. The public AnyDepth "
                "repository currently ships DINOv3/SDT model code plus "
                "`dav2_sdt_vitb.pth` / `da3_sdt_vitl.pth`. Provide a checkpoint that "
                "contains the full module, or extend this adapter after inspecting the "
                f"downloaded files under {self.repo_dir}.\n" + ANYDEPTH_SETUP
            )
        model.to(self._device)
        model.eval()
        self._model = model
        self._torch = torch

    def predict(self, rgb_uint8: np.ndarray) -> np.ndarray:
        self._ensure_loaded()
        rgb = np.asarray(rgb_uint8)
        tensor = self._torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(self._device)
        with self._torch.no_grad():
            out = self._model(tensor)
        if isinstance(out, (tuple, list)):
            out = out[0]
        depth = out.squeeze().detach().float().cpu().numpy().astype(np.float32)
        if depth.shape != rgb.shape[:2]:
            import cv2
            depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        return depth.astype(np.float32)


def build_backend(
    name: str,
    *,
    device: str = "auto",
    anydepth_repo: str | Path | None = None,
    anydepth_checkpoint: str | Path | None = None,
    anydepth_variant: str = "dav2_sdt_vitb",
    model_id: str | None = None,
) -> DepthBackend:
    key = str(name).strip().lower()
    if key in {"dav2_small", "dav2-small", DAV2_SMALL_ID}:
        return DepthAnythingV2Backend(model_id=model_id or DAV2_SMALL_ID, device=device, name="dav2_small")
    if key in {"dav2_base", "dav2-base", DAV2_BASE_ID}:
        return DepthAnythingV2Backend(model_id=model_id or DAV2_BASE_ID, device=device, name="dav2_base")
    if key in {"anydepth", "any_depth"}:
        return AnyDepthBackend(
            repo_dir=anydepth_repo,
            checkpoint_path=anydepth_checkpoint,
            variant=anydepth_variant,
            device=device,
        )
    raise ValueError(f"unknown depth backend {name!r}; use dav2_small, dav2_base, or anydepth")


def time_backend(backend: DepthBackend, images: list[np.ndarray], warmup: int = 1) -> dict:
    """Time `predict` on a list of RGB frames. Does not invent numbers if images are empty."""
    if not images:
        return {"n": 0, "sec_per_image": float("nan"), "images_per_sec": float("nan")}
    for rgb in images[: max(int(warmup), 0)]:
        backend.predict(rgb)
    t0 = time.perf_counter()
    for rgb in images:
        backend.predict(rgb)
    elapsed = float(time.perf_counter() - t0)
    n = len(images)
    sec = elapsed / n
    return {
        "n": n,
        "elapsed_s": elapsed,
        "sec_per_image": sec,
        "images_per_sec": (n / elapsed) if elapsed > 0 else float("nan"),
    }
