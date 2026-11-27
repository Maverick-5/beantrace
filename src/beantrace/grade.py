"""Summarise the beans a reviewer actually inspected in a photograph."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .classes import LOT_GRADES, get_class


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


# Bean-check model calls shown to reviewers. Labels are either a green grade (premium, peaberry,
# longberry, defect) or, from the combined model, "green_<grade>" / "roasted_<kind>".
GOOD_KINDS = frozenset({"premium", "peaberry", "longberry", "normal"})
GOOD_GRADES = GOOD_KINDS  # kept for older imports
UNSURE_BELOW = 0.55  # top probability under this is shown as "unsure"
PRESELECT_FROM = 0.8  # a call at least this confident pre-selects the matching reviewer label
# Reviewer label pre-selected for a confident call; defects without a known type leave it to the inspector.
PRESELECT = {
    "premium": "normal",
    "peaberry": "normal",
    "longberry": "normal",
    "normal": "normal",
    "quaker": "quaker",
    "burnt": "burnt",
    "under": "under_roasted",
    "fragment": "broken",
}


def split_label(label):
    """("green" | "roasted", kind) for a model label."""
    stage, _, kind = label.partition("_")
    if stage in {"green", "roasted"} and kind:
        return stage, kind
    return "green", label


def model_call(grade, probability):
    """Turn a bean-model output into what the review page shows, or None without a model."""
    if not grade or probability is None:
        return None
    stage, kind = split_label(grade)
    if probability < UNSURE_BELOW:
        verdict = "unsure"
    else:
        verdict = "good" if kind in GOOD_KINDS else "defect"
    label = PRESELECT.get(kind) if verdict != "unsure" and probability >= PRESELECT_FROM else None
    shown = "defect" if kind == "defect" else kind.replace("_", " or ")
    return {"verdict": verdict, "stage": stage, "kind": shown, "grade": grade, "p": probability, "label": label}


def review_crops(rows):
    """Crop rows or dicts plus the model call and whether the reviewer corrected the models."""
    out = []
    for row in rows:
        crop = {key: row[key] for key in row.keys()}
        call = model_call(crop.get("grade"), crop.get("grade_p"))
        reviewed, suggested = crop.get("reviewed"), crop.get("suggested")
        crop["call"] = call
        crop["corrected"] = bool(reviewed) and bool(
            (suggested and reviewed != suggested)
            or (call and call["verdict"] == "good" and reviewed not in {"normal", "uncertain", "not_a_bean"})
            or (call and call["verdict"] == "defect" and reviewed == "normal")
        )
        out.append(crop)
    return out


def model_summary(crops):
    """Good, defect and unsure counts and the main bean stage for a tray, or None without a model."""
    calls = [c["call"] for c in crops if c.get("call")]
    if not calls:
        return None
    verdicts = Counter(c["verdict"] for c in calls)
    stages = Counter(c["stage"] for c in calls)
    stage = "roasted" if stages["roasted"] > stages["green"] else "green"
    mixed = min(stages["roasted"], stages["green"]) > max(1, 0.1 * len(calls))
    return {
        "total": len(calls),
        "stage": stage,
        "mixed": mixed,
        "green": stages["green"],
        "roasted": stages["roasted"],
        **{v: verdicts.get(v, 0) for v in ("good", "defect", "unsure")},
    }


# Share of confidently called beans that look defective, at most, for each lot label the model gives.
LOT_GRADE_LIMITS = (("excellent", 0.03), ("good", 0.08), ("fair", 0.15), ("poor", 0.30))
CONFIDENT_FROM = 10  # with fewer confident calls the model's lot label is marked low-confidence


def assess_lot(summary):
    """The model's own lot label for a tray, from the share of its confident calls that look defective.

    Unsure calls are left out of the share. Returns None when the model made no confident call or the
    tray mixes green and roasted beans. With few confident calls, or more unsure than confident ones,
    the label is still given but marked low-confidence.
    """
    if not summary or summary["mixed"]:
        return None
    called = summary["good"] + summary["defect"]
    if not called:
        return None
    share = summary["defect"] / called
    grade = next((g for g, limit in LOT_GRADE_LIMITS if share <= limit), LOT_GRADES[-1])
    return {
        "grade": grade,
        "share": share,
        "defect": summary["defect"],
        "called": called,
        "unsure": summary["unsure"],
        "confident": called >= CONFIDENT_FROM and summary["unsure"] <= called,
    }


def latest_lot_grades(records):
    """The most recently saved lot label per area.

    Each record is a dict with area, quality and graded (when the label was saved; any strings that sort by time).
    Records come oldest first, so of two labels saved in the same second the later record wins.
    """
    latest = {}
    for r in records:
        area, graded = r.get("area"), r.get("graded")
        if r.get("quality") and graded and graded >= latest.get(area, {}).get("graded", ""):
            latest[area] = {"grade": r["quality"], "graded": graded, "id": r.get("id"), "model": r.get("model_quality")}
    return latest
