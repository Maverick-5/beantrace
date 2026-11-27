import pytest

from beantrace.classes import AREAS, CLASS_NAMES, area_labels
from beantrace.grade import full_defect_count, grade_sample, latest_lot_grades, suggest_lot_grade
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


def test_lot_grade_suggestion_needs_enough_confident_calls():
    def summary(good, defect, unsure=0, mixed=False):
        return {"good": good, "defect": defect, "unsure": unsure, "mixed": mixed}

    assert suggest_lot_grade(None) is None
    assert suggest_lot_grade(summary(5, 0)) is None  # too few calls to say anything about a lot
    assert suggest_lot_grade(summary(5, 5, unsure=11)) is None  # mostly unsure
    assert suggest_lot_grade(summary(40, 2, mixed=True)) is None  # green and roasted beans on one tray
    assert suggest_lot_grade(summary(49, 1))["grade"] == "excellent"
    assert suggest_lot_grade(summary(46, 4))["grade"] == "good"
    assert suggest_lot_grade(summary(43, 7))["grade"] == "fair"
    assert suggest_lot_grade(summary(36, 14))["grade"] == "poor"
    assert suggest_lot_grade(summary(30, 20)) == {"grade": "reject", "share": 0.4, "defect": 20, "called": 50}
    records = [
        {"id": "a", "area": "harvest", "quality": "good", "graded": "2026-11-01"},
        {"id": "b", "area": "harvest", "quality": "poor", "graded": "2026-11-03"},
        {"id": "c", "area": "roast", "quality": "fair", "graded": "2026-11-02"},
        {"id": "d", "area": "roast", "quality": None, "graded": "2026-11-09"},
    ]
    assert latest_lot_grades(records) == {
        "harvest": {"grade": "poor", "graded": "2026-11-03", "id": "b"},
        "roast": {"grade": "fair", "graded": "2026-11-02", "id": "c"},
    }
