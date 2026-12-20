"""Decode uploaded photos the same way training did: EXIF transpose, then RGB."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "MPO"}


class InvalidPhoto(ValueError):
    """The upload is not a readable photo."""


def decode_photo(data: bytes) -> np.ndarray:
    """Bytes -> uint8 RGB [H, W, 3], EXIF-rotated. Raises InvalidPhoto."""
    if not data:
        raise InvalidPhoto("invalid photo: empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise InvalidPhoto(f"invalid photo: file is larger than {MAX_UPLOAD_BYTES} bytes")
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = (im.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise InvalidPhoto(f"invalid photo: unsupported format {fmt or 'unknown'}")
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            arr = np.asarray(rgb)
    except InvalidPhoto:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidPhoto("invalid photo: could not decode the file as an image") from exc
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
        raise InvalidPhoto("invalid photo: decoded image is not RGB")
    return np.ascontiguousarray(arr)
