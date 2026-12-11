"""Image decoding / validation / encoding helpers. Everything happens in memory: uploaded
files are never written to disk, so no temporary files have to be cleaned up."""
from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np


class ImageValidationError(ValueError):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


# magic numbers of the formats OpenCV can decode and we accept
_SIGNATURES = {
    b"\xff\xd8\xff": "jpeg",
    b"\x89PNG\r\n\x1a\n": "png",
    b"BM": "bmp",
    b"II*\x00": "tiff",
    b"MM\x00*": "tiff",
}


def sniff_format(data: bytes) -> str | None:
    for sig, name in _SIGNATURES.items():
        if data.startswith(sig):
            return name
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def decode_image(data: bytes, filename: str | None, allowed_ext: tuple[str, ...], max_bytes: int,
                 min_side: int = 64, max_pixels: int = 60_000_000) -> np.ndarray:
    """bytes -> BGR uint8 image (same colour order as cv2.imread in the notebook)."""
    if not data:
        raise ImageValidationError("The uploaded file is empty.")
    if len(data) > max_bytes:
        raise ImageValidationError(
            f"File is too large ({len(data) / 1e6:.1f} MB). Limit: {max_bytes / 1024 / 1024:.0f} MB.", 413)
    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in allowed_ext:
            raise ImageValidationError(
                f"Unsupported file type '{ext}'. Supported: {', '.join(allowed_ext)}", 415)
    fmt = sniff_format(data)
    if fmt is None:
        raise ImageValidationError(
            "The file is not a supported image (JPEG, PNG, WEBP, BMP or TIFF). "
            "HEIC photos from iPhones must be converted to JPEG first.", 415)
    buf = np.frombuffer(data, dtype=np.uint8)
    # IMREAD_COLOR = 3-channel BGR, exactly what cv2.imread returned in the notebook
    # (grayscale / RGBA inputs are converted automatically).
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageValidationError("The image could not be decoded (corrupt or truncated file).", 422)
    h, w = img.shape[:2]
    if min(h, w) < min_side:
        raise ImageValidationError(f"Image is too small ({w}x{h}). Minimum side: {min_side}px.", 422)
    if h * w > max_pixels:
        raise ImageValidationError(f"Image has too many pixels ({w}x{h}).", 413)
    return img


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def encode_b64(img: np.ndarray, fmt: str = "jpeg", quality: int = 90, max_side: int | None = None) -> str:
    """BGR image -> data URI string ('data:image/jpeg;base64,...')."""
    if max_side:
        img = resize_max_side(img, max_side)
    if fmt == "png":
        ok, enc = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        mime = "image/png"
    else:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        mime = "image/jpeg"
    if not ok:
        raise RuntimeError("image encoding failed")
    return f"data:{mime};base64," + base64.b64encode(enc.tobytes()).decode("ascii")
