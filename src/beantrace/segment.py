"""Find individual beans in a photo and crop them.

Assumes the photo rig in the README: beans spread out, not touching, on a
plain light background under even light. Touching beans are split with a
distance-transform watershed, which handles light contact but not piles.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class BeanCrop:
    index: int
    bbox: tuple[int, int, int, int]  # x, y, w, h in the source image
    area_px: int
    image: np.ndarray  # BGR crop, background set to white
    mask: np.ndarray  # uint8 mask of the bean inside the crop


def foreground_mask(image_bgr: np.ndarray, min_diff: float = 18.0) -> np.ndarray:
    """Mark every pixel whose colour differs clearly from the background.

    The background colour is the median of the photo's border, measured in
    Lab space. A global Otsu threshold is not used on purpose: with very dark
    and very pale beans in one photo it splits dark from everything else and
    loses the pale (immature) beans.
    """
    lab = cv2.GaussianBlur(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB), (5, 5), 0).astype(np.float32)
    b = max(2, min(lab.shape[:2]) // 50)
    border = np.concatenate(
        [lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)]
    )
    background = np.median(border, axis=0)
    diff = np.linalg.norm(lab - background, axis=2)
    mask = (diff > min_diff).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def split_touching(mask: np.ndarray, min_distance_ratio: float = 0.5) -> np.ndarray:
    """Label connected beans, splitting ones that touch. Returns an int32 label image."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if dist.max() == 0:
        return np.zeros(mask.shape, dtype=np.int32)
    _, peaks = cv2.threshold(dist, min_distance_ratio * dist.max(), 255, cv2.THRESH_BINARY)
    peaks = peaks.astype(np.uint8)
    n, markers = cv2.connectedComponents(peaks)
    markers = markers + 1
    unknown = cv2.subtract(mask, peaks)
    markers[unknown == 255] = 0
    color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(color, markers.astype(np.int32))
    markers[markers == -1] = 0
    markers[mask == 0] = 0
    return markers - 1  # background becomes 0 again (it was label 1)


def find_beans(
    image_bgr: np.ndarray,
    min_area_frac: float = 0.0005,
    max_area_frac: float = 0.05,
    pad: int = 6,
    split: bool = True,
) -> list[BeanCrop]:
    """Return one crop per bean, ordered top-to-bottom then left-to-right."""
    h, w = image_bgr.shape[:2]
    mask = foreground_mask(image_bgr)
    if split:
        labels = split_touching(mask)
    else:
        _, labels = cv2.connectedComponents(mask)

    min_area, max_area = min_area_frac * h * w, max_area_frac * h * w
    found = []
    for label in range(1, int(labels.max()) + 1):
        region = (labels == label).astype(np.uint8) * 255
        area = int(cv2.countNonZero(region))
        if not (min_area <= area <= max_area):
            continue
        x, y, bw, bh = cv2.boundingRect(region)
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + bw + pad, w), min(y + bh + pad, h)
        crop_mask = region[y0:y1, x0:x1]
        crop = image_bgr[y0:y1, x0:x1].copy()
        crop[crop_mask == 0] = 255
        found.append(((y0 // 20, x0), (x0, y0, x1 - x0, y1 - y0), area, crop, crop_mask))

    found.sort(key=lambda f: f[0])
    return [BeanCrop(i, bbox, area, crop, m) for i, (_, bbox, area, crop, m) in enumerate(found)]


def crop_photo(photo: Path, out_dir: Path, size: int | None = 224) -> list[Path]:
    """Crop every bean in `photo` into `out_dir`, square-padded and resized."""
    image = cv2.imread(str(photo))
    if image is None:
        raise FileNotFoundError(f"Could not read image {photo}")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for bean in find_beans(image):
        img = square_pad(bean.image)
        if size:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        path = out_dir / f"{photo.stem}_bean{bean.index:03d}.png"
        cv2.imwrite(str(path), img)
        paths.append(path)
    return paths


def square_pad(image: np.ndarray, fill: int = 255) -> np.ndarray:
    h, w = image.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return cv2.copyMakeBorder(image, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=(fill,) * 3)


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Crop single beans from rig photos.")
    parser.add_argument("photos", nargs="+", type=Path, help="Photo files or folders")
    parser.add_argument("--out", type=Path, required=True, help="Output folder for crops")
    parser.add_argument("--size", type=int, default=224, help="Output size in pixels (0 = keep)")
    args = parser.parse_args(argv)

    files: list[Path] = []
    for p in args.photos:
        files += sorted(q for q in p.iterdir() if q.suffix.lower() in {".jpg", ".jpeg", ".png"}) if p.is_dir() else [p]
    total = 0
    for f in files:
        n = len(crop_photo(f, args.out / f.resolve().parent.name / f.name, args.size or None))
        total += n
        print(f"{f.name}: {n} beans")
    print(f"Done: {total} crops from {len(files)} photos -> {args.out}")


if __name__ == "__main__":
    main()
