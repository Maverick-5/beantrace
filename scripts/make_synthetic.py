"""Make a small synthetic dataset of fake bean photos.

Only for testing the pipeline end to end before real photos exist. The
"beans" are coloured ellipses: the numbers they produce mean nothing about
real coffee and must never appear in the report.

    python scripts/make_synthetic.py --out data/synthetic
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

# Rough BGR colours per class, just distinct enough to be learnable.
COLOURS = {
    "normal": (110, 150, 140),
    "full_black": (30, 30, 30),
    "full_sour": (40, 90, 170),
    "broken": (110, 150, 140),
    "immature": (170, 200, 200),
}


def draw_bean(img, cx, cy, label, rng):
    a, b = rng.randint(22, 28), rng.randint(15, 19)
    angle = rng.randint(0, 179)
    colour = tuple(int(np.clip(c + rng.randint(-12, 12), 0, 255)) for c in COLOURS[label])
    if label == "broken":
        cv2.ellipse(img, (cx, cy), (a, b), angle, 0, 200, colour, -1)
    else:
        cv2.ellipse(img, (cx, cy), (a, b), angle, 0, 360, colour, -1)
    # Centre crease, as on a real bean.
    cv2.ellipse(img, (cx, cy), (a - 6, 2), angle, 0, 360, tuple(max(c - 40, 0) for c in colour), -1)


def make_photo(labels, rng, size=(640, 480)):
    """Draw beans on a grid. Returns the image and each bean's centre."""
    w, h = size
    img = np.full((h, w, 3), 235, np.uint8)
    cols, rows = 6, 4
    centres = []
    for i, label in enumerate(labels[: cols * rows]):
        cx = int((i % cols + 0.5) * w / cols) + rng.randint(-8, 8)
        cy = int((i // cols + 0.5) * h / rows) + rng.randint(-8, 8)
        draw_bean(img, cx, cy, label, rng)
        centres.append((cx, cy))
    return cv2.GaussianBlur(img, (3, 3), 0), centres


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/synthetic"))
    p.add_argument("--lots", type=int, default=6)
    p.add_argument("--photos-per-lot", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    from beantrace.segment import find_beans, square_pad

    rng = random.Random(a.seed)
    names = list(COLOURS)
    rows = []
    for lot in range(a.lots):
        lot_id = f"lot{lot:02d}"
        species = "arabica" if lot % 2 == 0 else "robusta"
        for k in range(a.photos_per_lot):
            labels = [rng.choice(names) for _ in range(24)]
            photo = a.out / "photos" / lot_id / f"{lot_id}_p{k}.png"
            photo.parent.mkdir(parents=True, exist_ok=True)
            img, centres = make_photo(labels, rng)
            cv2.imwrite(str(photo), img)
            crop_dir = a.out / "crops" / lot_id
            crop_dir.mkdir(parents=True, exist_ok=True)
            for bean in find_beans(img):
                # Label each crop with the bean drawn nearest its centre.
                x, y, bw, bh = bean.bbox
                mx, my = x + bw / 2, y + bh / 2
                j = min(range(len(centres)), key=lambda t: (centres[t][0] - mx) ** 2 + (centres[t][1] - my) ** 2)
                path = crop_dir / f"{photo.stem}_bean{bean.index:03d}.png"
                cv2.imwrite(str(path), cv2.resize(square_pad(bean.image), (96, 96), interpolation=cv2.INTER_AREA))
                rows.append(
                    {"path": str(path.relative_to(a.out)), "label": labels[j], "species": species, "lot_id": lot_id}
                )

    with (a.out / "labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "species", "lot_id"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} labelled crops to {a.out}")


if __name__ == "__main__":
    main()
