import pytest

from beantrace.classes import AREAS, CLASS_NAMES, area_labels
from beantrace.grade import full_defect_count, grade_sample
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
