"""QR Code image decoder using OpenCV with multi-stage preprocessing."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _try_detect(detector: cv2.QRCodeDetector, img: np.ndarray) -> list[str]:
    ok, decoded_info, _, _ = detector.detectAndDecodeMulti(img)
    if ok and decoded_info:
        results = [s.strip() for s in decoded_info if s and s.strip()]
        if results:
            return results
    text, _, _ = detector.detectAndDecode(img)
    if text and text.strip():
        return [text.strip()]
    return []


def decode_qr_image_bytes(image_bytes: bytes) -> dict[str, Any]:
    """Decode QR payload(s) from raw image bytes (PNG/JPG/WEBP)."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"decoded": False, "payloads": [], "primary_payload": None, "error": "Invalid or unreadable image file"}

    detector = cv2.QRCodeDetector()

    # Pass 1: Original image
    payloads = _try_detect(detector, img)
    if payloads:
        return {"decoded": True, "payloads": payloads, "primary_payload": payloads[0], "method": "original"}

    # Pass 2: Grayscale + Otsu binarization
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    payloads = _try_detect(detector, otsu)
    if payloads:
        return {"decoded": True, "payloads": payloads, "primary_payload": payloads[0], "method": "otsu"}

    # Pass 3: Upscaled 2x + adaptive threshold (helps with low-res or camera captures)
    upscaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    payloads = _try_detect(detector, upscaled)
    if payloads:
        return {"decoded": True, "payloads": payloads, "primary_payload": payloads[0], "method": "upscaled"}

    adaptive = cv2.adaptiveThreshold(
        upscaled, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
    )
    payloads = _try_detect(detector, adaptive)
    if payloads:
        return {"decoded": True, "payloads": payloads, "primary_payload": payloads[0], "method": "adaptive"}

    return {
        "decoded": False,
        "payloads": [],
        "primary_payload": None,
        "error": "No QR code detected in the uploaded image. Ensure the QR code is clear and well-lit.",
    }
