"""Label file handling and leak-free train/val/test splits.

Labels live in a CSV with one row per bean crop:

    path,label,species,lot_id
    crops/lot07/IMG_0012_bean003.png,full_black,arabica,lot07

`path` is relative to the CSV's folder. Splits are made by `lot_id`, so
beans from the same lot never appear in both training and test sets. That
keeps the test score honest: it measures new lots, not near-duplicates.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from .classes import CLASS_NAMES, SPECIES

REQUIRED_COLUMNS = ("path", "label", "lot_id")


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str
    species: str
    lot_id: str


def read_labels(csv_path: Path) -> list[Sample]:
    csv_path = Path(csv_path)
    root = csv_path.parent
    samples = []
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {', '.join(sorted(missing))}")
        for i, row in enumerate(reader, start=2):
            if row["label"] not in CLASS_NAMES:
                raise ValueError(f"{csv_path}:{i}: unknown label {row['label']!r}")
            species = (row.get("species") or "").strip()
            if species and species not in SPECIES:
                raise ValueError(f"{csv_path}:{i}: unknown species {row['species']!r}")
            if not row["lot_id"].strip():
                raise ValueError(f"{csv_path}:{i}: missing lot ID")
            samples.append(Sample(root / row["path"], row["label"], species, row["lot_id"].strip()))
    if not samples:
        raise ValueError(f"{csv_path} has no rows")
    return samples


def split_by_lot(
    samples: list[Sample], val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42
) -> dict[str, list[Sample]]:
    """Split into train/val/test with no lot shared between splits."""
    groups = np.array([s.lot_id for s in samples])
    if len(set(groups)) < 3:
        raise ValueError("Need at least 3 lots to make train/val/test splits by lot")
    idx = np.arange(len(samples))

    outer = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    trainval, test = next(outer.split(idx, groups=groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=val_frac / (1 - test_frac), random_state=seed)
    tr, va = next(inner.split(trainval, groups=groups[trainval]))
    train, val = trainval[tr], trainval[va]
    return {
        "train": [samples[i] for i in train],
        "val": [samples[i] for i in val],
        "test": [samples[i] for i in test],
    }


def class_counts(samples: list[Sample]) -> dict[str, int]:
    counts = {name: 0 for name in CLASS_NAMES}
    for s in samples:
        counts[s.label] += 1
    return counts
