"""Find individual beans in a photo and crop them.

Separate beans on a light tray give the most reliable crops. For a dark pile
on a light background, local surface highlights provide candidate centres
for a second watershed pass. A container packed to the brim (a crate of
picked cherries) shows no background at all, so the shadow lines between
neighbours mark out each object instead. Overlapping and hidden beans need
human review.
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


SOLID_BEAN = 0.9  # area / convex hull area; a lone bean is convex, two touching beans are pinched
TYPICAL_FACTOR = 1.7  # a blob this many times the typical bean area holds more than one bean


def label_beans(mask: np.ndarray, min_area: float, max_area: float) -> np.ndarray:
    """Label foreground blobs, splitting only those that look like several touching beans.

    Splitting every blob by its distance transform cuts long single beans in
    two along the crease, and each half then looks like a broken bean. A blob
    is split only when its outline is pinched (low solidity) or its area is
    well above the typical bean area in this photo.
    """
    n, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    areas = stats[1:, cv2.CC_STAT_AREA]
    plausible = areas[(areas >= min_area) & (areas <= max_area)]
    typical = float(np.median(plausible)) if len(plausible) >= 3 else None
    labels = np.zeros(mask.shape, np.int32)
    next_label = 1
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        roi = np.s_[y : y + h, x : x + w]
        blob = (components[roi] == i).astype(np.uint8) * 255
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.contourArea(cv2.convexHull(max(contours, key=cv2.contourArea))) if contours else 0
        solidity = area / hull if hull else 1.0
        oversized = area > max_area or (typical is not None and area > TYPICAL_FACTOR * typical)
        if area >= min_area and (solidity < SOLID_BEAN or oversized):
            padded = cv2.copyMakeBorder(blob, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            # Beans pressed together leave little waist, so one seed threshold can find a single ridge.
            for ratio in (0.5, 0.7, 0.85):
                parts = split_touching(padded, ratio)[1:-1, 1:-1]
                if parts.max() > 1 or not oversized:
                    break
            target = labels[roi]
            for part in range(1, int(parts.max()) + 1):
                inside = parts == part
                if inside.any():
                    target[inside] = next_label
                    next_label += 1
        else:
            labels[roi][blob > 0] = next_label
            next_label += 1
    return labels


def _pile_regions(image, oversized, min_area, max_area):
    """Yield local masks for visible surfaces within an oversized foreground region."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    threshold, dark = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    border = np.concatenate((blurred[0], blurred[-1], blurred[:, 0], blurred[:, -1]))
    if np.median(border) <= threshold:
        return
    # Keep the silhouette, including pale beans surrounded by darker neighbours.
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    silhouette = np.zeros_like(gray)
    cv2.drawContours(silhouette, [c for c in contours if cv2.contourArea(c) > max_area], -1, 255, cv2.FILLED)
    mask = cv2.bitwise_and(silhouette, oversized)
    if cv2.countNonZero(mask) <= max_area:
        return

    # Match the smoothing scale to the minimum plausible bean radius. Normalize
    # each blur by foreground weight so the bright tray does not create edge peaks.
    sigma = max(1.5, 0.88 * np.sqrt(min_area / np.pi))
    weight = (mask > 0).astype(np.float32)
    intensity = gray * weight

    def smooth(scale):
        numerator = cv2.GaussianBlur(intensity, (0, 0), scale)
        denominator = cv2.GaussianBlur(weight, (0, 0), scale)
        return numerator / np.maximum(denominator, 1e-5)

    response = smooth(sigma) - smooth(2.4 * sigma)
    window = 2 * round(1.6 * sigma) + 1
    maxima = cv2.dilate(response, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (window, window)))
    interior = cv2.distanceTransform(mask, cv2.DIST_L2, 5) > 0.9 * sigma
    peaks = ((response == maxima) & (response > 3.5) & interior).astype(np.uint8)
    _, _, _, centres = cv2.connectedComponentsWithStats(peaks)
    candidates = centres[1:].round().astype(int).tolist()
    allowed = interior.astype(np.uint8)
    seeds = []
    markers = np.zeros(mask.shape, np.int32)
    markers[mask == 0] = 1
    for x, y in sorted(candidates, key=lambda pt: -response[pt[1], pt[0]]):
        if allowed[y, x]:
            seeds.append((x, y))
            cv2.circle(markers, (x, y), max(1, round(0.65 * sigma)), len(seeds) + 1, -1)
            cv2.circle(allowed, (x, y), round(3.65 * sigma), 0, -1)
    if len(seeds) < 3:
        return
    cv2.watershed(cv2.GaussianBlur(image, (5, 5), 0), markers)
    # Limit growth near low-contrast boundaries; one crop cannot represent a
    # whole connected pile. Only allocate masks in the neighbourhood of each seed.
    radius = round(4.25 * sigma)
    h, w = mask.shape
    for label, (x, y) in enumerate(seeds, 2):
        left, top = max(0, x - radius), max(0, y - radius)
        right, bottom = min(w, x + radius + 1), min(h, y + radius + 1)
        roi = np.s_[top:bottom, left:right]
        dy, dx = np.ogrid[top:bottom, left:right]
        region = (markers[roi] == label) & (mask[roi] > 0) & ((dx - x) ** 2 + (dy - y) ** 2 <= radius**2)
        region = region.astype(np.uint8) * 255
        area = cv2.countNonZero(region)
        _, _, bw, bh = cv2.boundingRect(region)
        if min_area <= area <= max_area and area >= 0.42 * bw * bh and max(bw, bh) <= 3 * min(bw, bh):
            yield left, top, region


def packed_spacing(gray: np.ndarray, mask: np.ndarray) -> float | None:
    """Typical centre-to-centre distance of objects packed edge to edge, in pixels.

    In a crate or basket filled to the brim, round objects repeat at roughly
    one diameter. The radial autocorrelation of brightness then falls to a
    minimum and rises again at that distance. Returns None when no such
    repeat is found, for example on a flat surface.
    """
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 32:
        return None
    inside = mask[y : y + h, x : x + w] > 0
    patch = gray[y : y + h, x : x + w].astype(np.float32)
    patch = np.where(inside, patch - patch[inside].mean(), 0) * np.outer(np.hanning(h), np.hanning(w))
    if not patch.any():
        return None
    spectrum = np.fft.rfft2(patch, s=(2 * h, 2 * w))
    corr = np.fft.fftshift(np.fft.irfft2(np.abs(spectrum) ** 2, s=(2 * h, 2 * w)))
    yy, xx = np.indices(corr.shape)
    radius = np.hypot(yy - h, xx - w).astype(int).ravel()
    profile = np.bincount(radius, corr.ravel()) / np.maximum(np.bincount(radius), 1)
    profile = profile[: min(w, h) // 3] / profile[0]
    falling = np.flatnonzero(np.diff(profile) > 0)
    if not len(falling):
        return None
    low = int(falling[0])  # first minimum: roughly the gap between neighbours
    window = profile[low : min(len(profile), 4 * max(low, 2))]
    peak = low + int(np.argmax(window))
    if peak <= low or profile[peak] - profile[low] < 0.01:
        return None
    return float(peak)


PILE_MESH = 0.3  # share of gap pixels around a point inside a packed pile; smooth container walls have almost none
GAP_CONTRAST = 8.0  # black-hat on 40 * ln(lightness); 8 means a gap at least ~20 % darker than its surroundings


def _packed_regions(image, pile):
    """Yield one mask per visible object in a pile packed edge to edge, such as a full crate of cherries.

    No background shows between the objects, so there are no outlines to
    follow. The dark shadow lines between neighbours are found instead, on a
    log brightness scale so that the faint gaps between dark (overripe) cherries
    count as much as the gaps between bright ones. Each local maximum of the
    distance from those lines seeds one object, at the spacing measured from
    the photo itself.
    """
    lightness = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    spacing = packed_spacing(lightness, pile)
    if spacing is None or spacing < 8:
        return
    radius = spacing / 2
    log_light = 40 * np.log1p(cv2.GaussianBlur(lightness, (0, 0), 1.0))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.6 * spacing) | 1,) * 2)
    gaps = cv2.morphologyEx(log_light, cv2.MORPH_BLACKHAT, kernel) > GAP_CONTRAST
    # Keep the body of the pile: the area covered by a dense mesh of gap lines. With
    # no plain background in view, the border colour also marks the lit container
    # walls, slots, rim, floor and feet as foreground. Those are smooth, or striped
    # in strips narrower than a couple of objects.
    window = (2 * round(spacing),) * 2
    meshed = (cv2.blur(gaps.astype(np.float32), window) > PILE_MESH).astype(np.uint8) * 255
    body = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.5 * spacing) | 1,) * 2)
    meshed = cv2.morphologyEx(cv2.bitwise_and(meshed, pile), cv2.MORPH_OPEN, body)
    n, parts, stats, _ = cv2.connectedComponentsWithStats(meshed)
    if n < 2:
        return
    areas = stats[1:, cv2.CC_STAT_AREA]
    pile = np.isin(parts, 1 + np.flatnonzero(areas >= 0.5 * areas.max())).astype(np.uint8) * 255
    surface = (pile > 0) & ~gaps
    distance = cv2.distanceTransform(surface.astype(np.uint8), cv2.DIST_L2, 5)
    distance = cv2.GaussianBlur(distance, (0, 0), radius / 4)
    window = int(0.7 * spacing) | 1
    maxima = cv2.dilate(distance, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (window, window)))
    peaks = ((distance == maxima) & (distance > 0.15 * radius) & surface).astype(np.uint8)
    _, _, _, centres = cv2.connectedComponentsWithStats(peaks)
    seeds = centres[1:].round().astype(int).tolist()
    if len(seeds) < 3:
        return
    markers = np.zeros(pile.shape, np.int32)
    for label, (x, y) in enumerate(seeds, 2):
        cv2.circle(markers, (x, y), max(1, round(0.25 * radius)), label, -1)
    # Split the pile between the seeds over a signed distance: downhill into each
    # surface, uphill to the middle of each gap line. Borders then settle on the gaps
    # rather than on colour patches or highlights inside an object, and no seed can
    # flood along the connected network of gaps.
    inward = cv2.distanceTransform((~surface).astype(np.uint8), cv2.DIST_L2, 5)
    relief = cv2.normalize(inward - distance, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.watershed(cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR), markers)
    expected = np.pi * radius**2
    reach = round(1.1 * radius)  # a cell never extends past the neighbouring objects
    h, w = pile.shape
    for label, (x, y) in enumerate(seeds, 2):
        left, top = max(0, x - reach), max(0, y - reach)
        right, bottom = min(w, x + reach + 1), min(h, y + reach + 1)
        roi = np.s_[top:bottom, left:right]
        dy, dx = np.ogrid[top:bottom, left:right]
        region = (markers[roi] == label) & (pile[roi] > 0) & ((dx - x) ** 2 + (dy - y) ** 2 <= reach**2)
        region = cv2.morphologyEx(region.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        area = cv2.countNonZero(region)
        if not area:
            continue
        _, _, bw, bh = cv2.boundingRect(region)
        if 0.25 * expected <= area <= 1.3 * expected and max(bw, bh) <= 2.5 * min(bw, bh):
            yield left, top, region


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
    min_area, max_area = min_area_frac * h * w, max_area_frac * h * w
    if split:
        labels = label_beans(mask, min_area, max_area)
    else:
        _, labels = cv2.connectedComponents(mask)

    found = []

    def add_crop(left, top, region):
        x, y, bw, bh = cv2.boundingRect(region)
        x0, y0 = max(left + x - pad, 0), max(top + y - pad, 0)
        x1, y1 = min(left + x + bw + pad, w), min(top + y + bh + pad, h)
        crop_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        dx, dy = left + x - x0, top + y - y0
        crop_mask[dy : dy + bh, dx : dx + bw] = region[y : y + bh, x : x + bw]
        crop = image_bgr[y0:y1, x0:x1].copy()
        crop[crop_mask == 0] = 255
        found.append(((y0 // 20, x0), (x0, y0, x1 - x0, y1 - y0), cv2.countNonZero(crop_mask), crop, crop_mask))

    oversized = np.zeros_like(mask)
    for label in range(1, int(labels.max()) + 1):
        region = (labels == label).astype(np.uint8) * 255
        area = cv2.countNonZero(region)
        if min_area <= area <= max_area:
            add_crop(0, 0, region)
        elif split and area > max_area:
            cv2.bitwise_or(oversized, region, dst=oversized)
    if cv2.countNonZero(oversized):
        pile = list(_pile_regions(image_bgr, oversized, min_area, max_area))
        # A container packed to the brim shows no tray, and highlights alone miss its
        # dark objects. Read it from the gaps between objects instead, over the whole
        # connected foreground: the pieces split off above would duplicate those crops.
        _, components = cv2.connectedComponents(mask)
        touched = np.unique(components[oversized > 0])
        whole = np.isin(components, touched[touched > 0]).astype(np.uint8) * 255
        packed = list(_packed_regions(image_bgr, whole))
        if len(packed) > len(pile):
            pile = packed
            found = [f for f in found if not whole[f[1][1] + f[1][3] // 2, f[1][0] + f[1][2] // 2]]
        for left, top, region in pile:
            add_crop(left, top, region)

    found.sort(key=lambda f: f[0])
    return [BeanCrop(i, bbox, area, crop, m) for i, (_, bbox, area, crop, m) in enumerate(found)]


def touching_fraction(image_bgr: np.ndarray, max_area_frac: float = 0.05) -> float:
    """Share of the bean area that sits in clumps too large to be one bean.

    Beans in such clumps touch or overlap, so their crops can be partial,
    hold two beans or be missed. Intake warns the inspector above a threshold.
    """
    mask = foreground_mask(image_bgr)
    total = cv2.countNonZero(mask)
    if not total:
        return 0.0
    labels = split_touching(mask)
    areas = np.bincount(labels[labels > 0].ravel())[1:]
    limit = max_area_frac * mask.shape[0] * mask.shape[1]
    return float(areas[areas > limit].sum() / total)


def extend_background(image_bgr: np.ndarray) -> np.ndarray:
    """Give a tightly cropped bean photo a background border in its brightest corner colour."""
    h, w = image_bgr.shape[:2]
    k = max(3, min(h, w) // 12)
    corners = np.concatenate(
        [c.reshape(-1, 3) for c in (image_bgr[:k, :k], image_bgr[:k, -k:], image_bgr[-k:, :k], image_bgr[-k:, -k:])]
    )
    background = corners[corners.sum(axis=1).argsort()[-max(1, len(corners) // 4) :]].mean(axis=0)
    p = max(h, w) // 5
    return cv2.copyMakeBorder(image_bgr, p, p, p, p, cv2.BORDER_CONSTANT, value=background.tolist())


def isolate_bean(image_bgr: np.ndarray, pad: int = 6, min_diff: float = 18.0, extend: bool = False) -> np.ndarray:
    """Crop the largest object in a single-bean photo the way find_beans crops a tray bean.

    The background becomes white, as in intake crops, so a model trained on
    public single-bean photos sees the same kind of input as in the app.
    Returns the input unchanged when no object stands out from the border.
    """
    if extend:
        image_bgr = extend_background(image_bgr)
    mask = foreground_mask(image_bgr, min_diff=min_diff)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return image_bgr
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = stats[label]
    h, w = mask.shape
    if area < 0.01 * h * w:
        return image_bgr
    x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + bw + pad, w), min(y + bh + pad, h)
    crop = image_bgr[y0:y1, x0:x1].copy()
    crop[labels[y0:y1, x0:x1] != label] = 255
    return crop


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
