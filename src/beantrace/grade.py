"""Summarise the beans a reviewer actually inspected in a photograph."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .classes import get_class


@dataclass(frozen=True)
class InspectionCounts:
    beans_seen: int
    defect_beans: int
    counts: dict[str, int]


def grade_sample(labels: Iterable[str]) -> InspectionCounts:
    """Count reviewed beans. An empty review is valid when every crop was rejected."""
    counts = Counter(labels)
    defects = sum(n for name, n in counts.items() if get_class(name).category)
    return InspectionCounts(sum(counts.values()), defects, dict(counts))


def full_defect_count(counts: dict[str, int]) -> int:
    """Count complete equivalents for supplied observations, without extrapolation."""
    total = 0
    for name, n in counts.items():
        cls = get_class(name)
        if cls.beans_per_full_defect:
            total += n // cls.beans_per_full_defect
    return total
