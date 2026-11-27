import pytest

from beantrace.classes import AREAS, CLASS_NAMES, area_labels
from beantrace.grade import assess_lot, full_defect_count, grade_sample, latest_lot_grades
from beantrace.predict import area_call


def test_review_reports_only_observations():
    assert grade_sample(["normal"]).counts == {"normal": 1}
    result = grade_sample(["normal"] * 49 + ["broken"])
    assert (result.defect_beans, result.beans_seen) == (1, 50)
    assert not hasattr(result, "grade")
    assert not hasattr(result, "full_defects_per_350g")


def test_full_defect_equivalents():
    assert full_defect_count({"partial_black": 3, "broken": 5, "slight_insect": 9, "full_black": 1}) == 3


def test_unknown_and_empty():
    assert grade_sample([]).beans_seen == 0
    with pytest.raises(ValueError):
        grade_sample(["mystery"])


def test_area_labels_cover_every_class_without_crossing():
    assert set(area_labels("harvest")) | set(area_labels("roast")) == set(CLASS_NAMES) == set(area_labels(None))
    assert set(AREAS) == {"harvest", "roast"}
    with pytest.raises(ValueError):
        area_labels("cellar")


def test_area_call_never_leaves_its_area():
    probs = {"green_defect": 0.55, "green_premium": 0.05, "roasted_fragment": 0.4}
    assert area_call(probs) == ("green_defect", 0.55)
    assert area_call(probs, "harvest") == ("green_defect", 0.55)  # not rescaled to the area
    assert area_call(probs, "roast") == (None, None)
    assert area_call({"premium": 0.9, "defect": 0.1}, "harvest") == ("premium", 0.9)  # green-only model
    assert area_call({"premium": 0.9, "defect": 0.1}, "roast") == (None, None)


def test_model_assesses_the_lot_and_flags_thin_evidence():
    def summary(good, defect, unsure=0, mixed=False):
        return {"good": good, "defect": defect, "unsure": unsure, "mixed": mixed}

    assert assess_lot(None) is None
    assert assess_lot(summary(0, 0, unsure=4)) is None  # no confident call at all
    assert assess_lot(summary(40, 2, mixed=True)) is None  # green and roasted beans on one tray
    assert [assess_lot(summary(50 - d, d))["grade"] for d in (1, 4, 7, 14, 20)] == [
        "excellent",
        "good",
        "fair",
        "poor",
        "reject",
    ]
    assert assess_lot(summary(30, 20, unsure=3)) == {
        "grade": "reject",
        "share": 0.4,
        "defect": 20,
        "called": 50,
        "unsure": 3,
        "confident": True,
    }
    few, unsure = assess_lot(summary(5, 0)), assess_lot(summary(10, 2, unsure=13))
    assert few["grade"] == "excellent" and not few["confident"]  # still labelled, but marked low-confidence
    assert not unsure["confident"]
    records = [
        {"id": "a", "area": "harvest", "quality": "good", "graded": "2026-11-01"},
        {"id": "b", "area": "harvest", "quality": "poor", "graded": "2026-11-03"},
        {"id": "c", "area": "roast", "quality": "fair", "graded": "2026-11-02"},
        {"id": "d", "area": "roast", "quality": None, "graded": "2026-11-09"},
    ]
    assert latest_lot_grades(records) == {
        "harvest": {"grade": "poor", "graded": "2026-11-03", "id": "b", "model": None},
        "roast": {"grade": "fair", "graded": "2026-11-02", "id": "c", "model": None},
    }
