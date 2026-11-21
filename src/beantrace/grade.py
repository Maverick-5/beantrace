"""Turn per-bean predictions into a sample grade.

The SCA method grades a 350 g sample of green arabica:
- Specialty grade: no primary (category 1) defects and at most 5 full defects.
- Premium grade: at most 8 full defects (primary defects allowed).
- Below that the sample is exchange grade or lower.

A phone photo holds far fewer than the ~2,000+ beans in 350 g, so
`full_defects_per_350g` scales the count by the number of beans seen.
That scaling is an estimate and should be reported as one.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .classes import get_class

# Typical number of green arabica beans in a 350 g sample (about 0.15 g per bean).
BEANS_PER_350G = 2300


@dataclass(frozen=True)
class GradeResult:
    beans_seen: int
    counts: dict[str, int]
    primary_defect_beans: int
    full_defects: int
    full_defects_per_350g: float
    grade: str


def full_defect_count(counts: dict[str, int]) -> int:
    """Full-defect equivalents for a set of bean counts, rounded down per class."""
    total = 0
    for name, n in counts.items():
        cls = get_class(name)
        if cls.beans_per_full_defect:
            total += n // cls.beans_per_full_defect
    return total


def grade_sample(labels: Iterable[str], beans_per_350g: int = BEANS_PER_350G) -> GradeResult:
    labels = list(labels)
    if not labels:
        raise ValueError("Cannot grade an empty sample")
    counts = dict(Counter(labels))
    primary = sum(n for name, n in counts.items() if get_class(name).category == 1)

    # Scale defect beans up to a 350 g sample, then convert to full defects.
    scale = beans_per_350g / len(labels)
    scaled = {name: math.floor(n * scale) for name, n in counts.items()}
    per_350g = float(full_defect_count(scaled))

    if primary == 0 and per_350g <= 5:
        grade = "specialty"
    elif per_350g <= 8:
        grade = "premium"
    else:
        grade = "below_premium"

    return GradeResult(
        beans_seen=len(labels),
        counts=counts,
        primary_defect_beans=primary,
        full_defects=full_defect_count(counts),
        full_defects_per_350g=per_350g,
        grade=grade,
    )
