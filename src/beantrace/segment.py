"""Find individual beans in a photo and crop them.

Separate beans on a light tray give the most reliable crops. For a dark pile
on a light background, local surface highlights provide candidate centres
for a second watershed pass. Overlapping and hidden beans need human review.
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


SHEET_MIN_FRAC = 0.15  # a sheet smaller than this share of the photo is not trusted as the tray
SHEET_MAX_CHROMA = 22.0  # paper, card and trays are near-neutral; green and roasted beans are not
SHEET_MIN_L = 120.0  # OpenCV 8-bit Lab lightness; the sheet must be clearly light
SHEET_BEAN_MAX_FRAC = 0.005  # largest share of a sheet one bean can cover; a bean on A5 card is ~0.25%
SHEET_PIECE_FRAC = 0.03  # smaller light pieces (labels, glare) are not part of the sheet
NOTCH_RIM_SHARE = 0.25  # share of a hole's core on the rim above which it is a notch, not a pile
SHEET_MAX_TEXTURE = 17.0  # local lightness std; paper towel embossing ~8-12, a bag of beans ~20-26
PALE_L = 150.0  # a crop this light ...
PALE_MAX_CHROMA = 6.0  # ... and this colourless is sheet, not bean


@dataclass(frozen=True)
class Background:
    """Where beans can be in a photo and what the surface under them looks like."""

    region: np.ndarray  # uint8 mask: the sheet the beans lie on, or the whole photo
    colour: np.ndarray  # median Lab colour of the bare surface
    threshold: float  # Lab distance from that colour that counts as "not background"
    sheet: bool  # True when a light sheet was found and everything outside it is ignored
    light: bool  # True when the surface is lighter than beans, as the pile pass assumes


def _blurred_lab(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB), (5, 5), 0).astype(np.float32)


def _enclosed(component: np.ndarray) -> np.ndarray:
    """Areas inside the sheet's outline that the sheet surrounds: beans and piles, not notches.

    Something lying over the sheet's edge (a bag, a hand) leaves a notch that
    reaches the sheet's convex outline; beans lie inside it. A pile can touch
    such a notch at one point, so both are thinned first to tell them apart.
    """
    h, w = component.shape
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(component)
    cv2.drawContours(hull, [cv2.convexHull(np.concatenate(contours))], -1, 255, cv2.FILLED)
    holes = cv2.bitwise_and(hull, cv2.bitwise_not(component))
    k = max(3, min(h, w) // 15) | 1  # wider than the neck where a pile meets a notch
    thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    # Thinning leaves a notch's core about k/2 from the outline, so the rim must be wider than that.
    r = (3 * k // 2) | 1
    rim = cv2.bitwise_and(hull, cv2.bitwise_not(cv2.erode(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))))
    n, labels = cv2.connectedComponents(holes)
    # A hole that stays clear of the rim is enclosed: a bean or a pile on the sheet.
    touching_rim = np.unique(labels[rim > 0])
    enclosed = np.setdiff1d(np.arange(1, n), touching_rim)
    keep = np.isin(labels, enclosed).astype(np.uint8) * 255
    open_holes = np.isin(labels, touching_rim[touching_rim > 0]).astype(np.uint8) * 255
    if cv2.countNonZero(open_holes):
        n, labels = cv2.connectedComponents(cv2.erode(open_holes, thin))
        # A notch's core lies along the outline; a pile that merely reaches the photo's edge
        # (or the sheet's) touches the rim with a small part of its core only.
        on_rim = np.bincount(labels[rim > 0].ravel(), minlength=n)
        size = np.bincount(labels.ravel(), minlength=n)
        inner = [i for i in range(1, n) if on_rim[i] <= NOTCH_RIM_SHARE * size[i]]
        cores = np.isin(labels, inner).astype(np.uint8) * 255
        # Grow the kept cores back, a little past the thinning, but never beyond the holes.
        keep |= cv2.bitwise_and(cv2.dilate(cores, thin, iterations=2), open_holes)
    return keep


def _sheet(image_bgr: np.ndarray, lab: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """(sheet, bare): the filled sheet and the bare sheet pixels around the beans, or None."""
    h, w = image_bgr.shape[:2]
    lightness = lab[..., 0]
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    otsu, _ = cv2.threshold(lightness.astype(np.uint8), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # Bare sheet is smooth at the scale of a bean; a clear bag of beans or a printed label is not.
    win = max(5, min(h, w) // 45) | 1
    mean = cv2.blur(lightness, (win, win))
    rough = np.sqrt(np.maximum(cv2.blur(lightness * lightness, (win, win)) - mean * mean, 0)) > SHEET_MAX_TEXTURE
    light = ((lightness >= max(otsu, SHEET_MIN_L)) & (chroma <= SHEET_MAX_CHROMA) & ~rough).astype(np.uint8) * 255
    k = max(3, min(h, w) // 80) | 1
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # A wide opening keeps open sheet but drops light areas broken up by many objects.
    o = max(3, min(h, w) // 20) | 1
    light = cv2.morphologyEx(light, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (o, o)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(light)
    if n < 2:
        return None
    # A pile and a bag can cut one sheet into several light pieces; keep every large piece.
    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.max() < SHEET_MIN_FRAC * h * w:
        return None
    pieces = 1 + np.flatnonzero(areas >= SHEET_PIECE_FRAC * h * w)
    component = np.isin(labels, pieces).astype(np.uint8) * 255
    sheet = cv2.bitwise_or(component, _enclosed(component))
    e = max(3, min(h, w) // 100) | 1
    trim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e))
    bare = cv2.erode(component, trim)
    if cv2.countNonZero(sheet) < 0.98 * h * w:
        sheet = cv2.erode(sheet, trim)  # drop the sheet's rim and its shadow
    return sheet, bare


def sheet_mask(image_bgr: np.ndarray) -> np.ndarray | None:
    """Mask of the plain light sheet or tray under the beans, or None when there is none.

    Phone photos often show the table, a bag or a sleeve around the sheet. The
    largest smooth, light, near-neutral area is taken as the sheet; the beans
    on it are holes in that area and are filled back in. The rim is trimmed
    so the sheet's edge and its shadow never become crops.
    """
    found = _sheet(image_bgr, _blurred_lab(image_bgr))
    return found[0] if found else None


def find_background(image_bgr: np.ndarray, min_diff: float = 18.0) -> Background:
    """Measure the surface under the beans.

    With a light sheet in view, the background colour and the noise level of
    its texture (paper towel embossing, tray grain) come from the bare sheet,
    and only the sheet is searched. Without one, the background is the median
    of the photo's border, as for a tray that fills the frame.
    """
    lab = _blurred_lab(image_bgr)
    h, w = lab.shape[:2]
    found = _sheet(image_bgr, lab)
    if found is not None:
        sheet, bare = found
        pixels = lab[bare > 0]
        colour = np.median(pixels, axis=0)
        spread = np.linalg.norm(pixels - colour, axis=1)
        # Texture on the bare sheet sets the floor; a pale bean still differs by far more than this.
        # The 95th percentile ignores the few pale, smooth beans that pass as bare sheet.
        threshold = float(np.clip(np.percentile(spread, 95) + 8, min_diff, 40))
        return Background(sheet, colour, threshold, True, True)
    b = max(2, min(h, w) // 50)
    border = np.concatenate(
        [lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)]
    )
    colour = np.median(border, axis=0)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    otsu, _ = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    border_gray = np.median(np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1])))
    return Background(np.full((h, w), 255, np.uint8), colour, min_diff, False, bool(border_gray > otsu))


def foreground_mask(image_bgr: np.ndarray, min_diff: float = 18.0, background: Background | None = None) -> np.ndarray:
    """Mark every pixel on the tray whose colour differs clearly from the tray.

    Distance is measured in Lab space. A global Otsu threshold is not used on
    purpose: with very dark and very pale beans in one photo it splits dark
    from everything else and loses the pale (immature) beans.
    """
    bg = background or find_background(image_bgr, min_diff)
    diff = np.linalg.norm(_blurred_lab(image_bgr) - bg.colour, axis=2)
    mask = ((diff > bg.threshold) & (bg.region > 0)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return cv2.bitwise_and(mask, bg.region)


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


def _pile_regions(image, oversized, min_area, max_area, background: Background):
    """Yield local masks for visible surfaces within an oversized foreground region."""
    if not background.light:
        return
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    inside = background.region > 0
    threshold, _ = cv2.threshold(blurred[inside].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    dark = ((blurred <= threshold) & inside).astype(np.uint8) * 255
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


def _bean_coloured(crop_bgr: np.ndarray, mask: np.ndarray) -> bool:
    """False for a pale, colourless patch: a shadow or fold of the sheet, not a bean.

    Green and roasted beans are clearly coloured or, when black, dark.
    """
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)[mask > 0]
    if not len(lab):
        return False
    lightness, a, b = lab.mean(axis=0)
    return not (lightness > PALE_L and np.hypot(a - 128, b - 128) < PALE_MAX_CHROMA)


def typical_bean_area(mask: np.ndarray, min_area: float, max_area: float) -> float | None:
    """Median area of the lone, convex blobs in a mask, or None with fewer than three of them."""
    n, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    areas = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not min_area <= area <= max_area:
            continue
        blob = (components[y : y + h, x : x + w] == i).astype(np.uint8)
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.contourArea(cv2.convexHull(max(contours, key=cv2.contourArea)))
        if hull and area / hull >= SOLID_BEAN and max(w, h) <= 3 * min(w, h):
            areas.append(area)
    return float(np.median(areas)) if len(areas) >= 3 else None


def bean_size_limits(mask: np.ndarray, min_area: float, max_area: float) -> tuple[float, float]:
    """Narrow the fixed size limits to this photo's beans when enough lone beans show their size.

    A limit tied to the photo's size lets a clump of a dozen beans pass as one
    bean in a wide shot. Beans in one delivery vary in size by well under 2.5x.
    """
    typical = typical_bean_area(mask, min_area, max_area)
    if typical is None:
        return min_area, max_area
    return max(min_area, 0.3 * typical), min(max_area, 2.5 * typical)


def size_limits(
    mask: np.ndarray, background: Background, min_area_frac: float = 0.0005, max_area_frac: float = 0.05
) -> tuple[float, float, float]:
    """(min_area, max_area, pile_min): area limits for one bean in this photo, in pixels.

    The default limits are shares of the whole photo, which suits a tray that
    fills the frame. When the sheet is only part of a wider scene, one bean is
    capped by the sheet's size instead, and the pile pass looks for smaller
    surfaces so it can find beans inside a clump.
    """
    h, w = mask.shape[:2]
    min_area, max_area = min_area_frac * h * w, max_area_frac * h * w
    pile_min = None
    sheet_area = cv2.countNonZero(background.region)
    if background.sheet and sheet_area < 0.9 * h * w:
        max_area = min(max_area, SHEET_BEAN_MAX_FRAC * sheet_area)
        min_area = min(min_area, max_area / 12)
        pile_min = max_area / 25
    min_area, max_area = bean_size_limits(mask, min_area, max_area)
    return min_area, max_area, pile_min if pile_min is not None else min_area


def find_beans(
    image_bgr: np.ndarray,
    min_area_frac: float = 0.0005,
    max_area_frac: float = 0.05,
    pad: int = 6,
    split: bool = True,
    background: Background | None = None,
) -> list[BeanCrop]:
    """Return one crop per bean, ordered top-to-bottom then left-to-right.

    Objects cut by the edge of the photo are skipped: they are partial beans
    or, more often, part of the table, a bag or a hand around the tray.
    """
    h, w = image_bgr.shape[:2]
    background = background or find_background(image_bgr)
    mask = foreground_mask(image_bgr, background=background)
    min_area, max_area, pile_min = size_limits(mask, background, min_area_frac, max_area_frac)
    if split:
        labels = label_beans(mask, min_area, max_area)
    else:
        _, labels = cv2.connectedComponents(mask)

    found = []

    def add_crop(left, top, region):
        x, y, bw, bh = cv2.boundingRect(region)
        if left + x == 0 or top + y == 0 or left + x + bw >= w or top + y + bh >= h:
            return
        x0, y0 = max(left + x - pad, 0), max(top + y - pad, 0)
        x1, y1 = min(left + x + bw + pad, w), min(top + y + bh + pad, h)
        crop_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        dx, dy = left + x - x0, top + y - y0
        crop_mask[dy : dy + bh, dx : dx + bw] = region[y : y + bh, x : x + bw]
        crop = image_bgr[y0:y1, x0:x1].copy()
        if not _bean_coloured(crop, crop_mask):
            return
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
        for left, top, region in _pile_regions(image_bgr, oversized, pile_min, max_area, background):
            add_crop(left, top, region)

    found.sort(key=lambda f: f[0])
    return [BeanCrop(i, bbox, area, crop, m) for i, (_, bbox, area, crop, m) in enumerate(found)]


def _touching_share(mask: np.ndarray, max_area: float) -> float:
    total = cv2.countNonZero(mask)
    if not total:
        return 0.0
    labels = split_touching(mask)
    areas = np.bincount(labels[labels > 0].ravel())[1:]
    return float(areas[areas > max_area].sum() / total)


def touching_fraction(image_bgr: np.ndarray, max_area_frac: float = 0.05) -> float:
    """Share of the bean area that sits in clumps too large to be one bean.

    Beans in such clumps touch or overlap, so their crops can be partial,
    hold two beans or be missed. Intake warns the inspector above a threshold.
    """
    background = find_background(image_bgr)
    mask = foreground_mask(image_bgr, background=background)
    _, max_area, _ = size_limits(mask, background, max_area_frac=max_area_frac)
    return _touching_share(mask, max_area)


RETAKE_TOUCHING = 0.5  # above this share of touching bean area, crops and model calls are unreliable
RETAKE_FOUND_SHARE = 0.6  # fewer crops than this share of the estimated bean count means many were missed
RETAKE_MIN_ESTIMATE = 10  # do not judge "too few crops" on very small samples

RETAKE_REASONS = {
    "no_sheet": "No plain, light sheet was found under the beans.",
    "no_beans": "No beans were found on the sheet.",
    "few_crops": "Far fewer beans were cropped than appear to be on the sheet.",
    "touching": "Most beans touch or lie on top of each other.",
}


@dataclass(frozen=True)
class TrayCheck:
    """Whether a tray photo is good enough for the bean model's calls to mean anything."""

    sheet: bool  # a light sheet was found and only it was searched
    found: int  # crops the cropper produced
    estimated: int | None  # rough bean count from the bean area on the sheet
    touching: float  # share of bean area in clumps
    problems: tuple[str, ...]  # keys of RETAKE_REASONS, empty when the photo is usable

    @property
    def ok(self) -> bool:
        return not self.problems

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "sheet": self.sheet,
            "found": self.found,
            "estimated": self.estimated,
            "touching": round(self.touching, 4),
            "problems": list(self.problems),
        }


def check_tray(
    image_bgr: np.ndarray, beans: list[BeanCrop] | None = None, background: Background | None = None
) -> TrayCheck:
    """Judge a tray photo before the bean model runs on its crops.

    The model only sees crops, so a photo where the cropper failed gives
    confident-looking calls on table edges, bag corners or clumps of beans.
    """
    background = background or find_background(image_bgr)
    mask = foreground_mask(image_bgr, background=background)
    if beans is None:
        beans = find_beans(image_bgr, background=background)
    _, max_area, _ = size_limits(mask, background)
    touching = _touching_share(mask, max_area)
    estimated = None
    if len(beans) >= 3:
        typical = float(np.median([b.area_px for b in beans]))
        estimated = round(cv2.countNonZero(mask) / typical) if typical else None
    problems = []
    if not background.sheet and not background.light:
        problems.append("no_sheet")
    if not beans:
        problems.append("no_beans")
    elif estimated and estimated >= RETAKE_MIN_ESTIMATE and len(beans) < RETAKE_FOUND_SHARE * estimated:
        problems.append("few_crops")
    if touching >= RETAKE_TOUCHING:
        problems.append("touching")
    return TrayCheck(background.sheet, len(beans), estimated, touching, tuple(problems))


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
