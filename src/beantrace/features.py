"""Hand-made colour and shape features for the non-deep-learning baseline.

The baseline answers a question the report needs: how much does a CNN add
over simple measurements a grader would recognise (colour, size, shape)?
"""

from __future__ import annotations

import cv2
import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    *(f"{space}_{ch}_{stat}" for space in ("hsv", "lab") for ch in "012" for stat in ("mean", "std")),
    "dark_fraction",
    "area_px",
    "aspect_ratio",
    "solidity",
    "circularity",
    "extent",
)


def bean_mask(crop_bgr: np.ndarray) -> np.ndarray:
    """Crops have a white background (see segment.py); the bean is everything else."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask


def extract(crop_bgr: np.ndarray) -> np.ndarray:
    mask = bean_mask(crop_bgr)
    inside = mask > 0
    if not inside.any():
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    feats: list[float] = []
    for conv in (cv2.COLOR_BGR2HSV, cv2.COLOR_BGR2LAB):
        px = cv2.cvtColor(crop_bgr, conv)[inside].astype(np.float32)
        for ch in range(3):
            feats += [float(px[:, ch].mean()), float(px[:, ch].std())]

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)[inside]
    feats.append(float((gray < 60).mean()))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    perimeter = cv2.arcLength(c, True) or 1.0
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    hull_area = cv2.contourArea(cv2.convexHull(c)) or 1.0
    x, y, w, h = cv2.boundingRect(c)
    feats += [
        float(area),
        float(max(rw, rh) / max(min(rw, rh), 1e-6)),
        float(area / hull_area),
        float(4 * np.pi * area / perimeter**2),
        float(area / max(w * h, 1)),
    ]
    return np.asarray(feats, dtype=np.float32)


def extract_many(paths) -> np.ndarray:
    rows = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(f"Could not read image {p}")
        rows.append(extract(img))
    return np.vstack(rows)
