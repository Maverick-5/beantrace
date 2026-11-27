"""Export completed photo reviews for training and cropper evaluation."""

import argparse
import csv
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .classes import CLASS_NAMES
from .segment import square_pad


def optional(row, column):
    """A column added by a later intake migration; read-only export may see an older database."""
    return row[column] if column in row.keys() else None


def export(database: Path, out: Path):
    if out.exists():
        raise ValueError("Choose a new export directory so existing labels are preserved.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=out.parent) as tmp,
        closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db,
    ):
        root = Path(tmp) / "dataset"
        root.mkdir()
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        with (root / "labels.csv").open("w", newline="") as labels, (root / "trays.csv").open("w", newline="") as trays:
            writer, tray_writer = csv.writer(labels), csv.writer(trays)
            writer.writerow(
                ["path", "label", "species", "lot_id", "inspection_id", "suggested", "grade", "grade_p", "area"]
            )
            tray_writer.writerow(
                [
                    "lot_id",
                    "inspection_id",
                    "detected_crops",
                    "rejected",
                    "missed",
                    "model",
                    "grade_model",
                    "area",
                    "quality",
                ]
            )
            for r in db.execute("SELECT * FROM inspections WHERE saved IS NOT NULL ORDER BY rowid"):
                crops = db.execute("SELECT * FROM crops WHERE inspection=? ORDER BY idx", (r["id"],))
                detected = rejected = 0
                for c in crops:
                    detected += 1
                    rejected += c["reviewed"] == "not_a_bean"
                    if c["reviewed"] not in CLASS_NAMES:
                        continue
                    rel = Path("crops") / r["lot"] / f"{r['id']}_{c['idx']:03}.png"
                    (root / rel).parent.mkdir(parents=True, exist_ok=True)
                    img = cv2.imdecode(np.frombuffer(c["image"], np.uint8), cv2.IMREAD_COLOR)
                    crop = cv2.resize(square_pad(img), (224, 224), interpolation=cv2.INTER_AREA)
                    if not cv2.imwrite(str(root / rel), crop):
                        raise OSError(f"Could not write crop {rel}")
                    grade = [optional(c, "grade"), optional(c, "grade_p"), optional(r, "area")]
                    writer.writerow([rel.as_posix(), c["reviewed"], "", r["lot"], r["id"], c["suggested"], *grade])
                tray_writer.writerow(
                    [
                        r["lot"],
                        r["id"],
                        detected,
                        rejected,
                        r["missed"],
                        r["model"],
                        optional(r, "grade_model"),
                        optional(r, "area"),
                        optional(r, "quality"),
                        optional(r, "model_quality"),
                    ]
                )
        root.rename(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--database", type=Path, default=Path("data/intake.sqlite3"))
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    export(args.database, args.out)
