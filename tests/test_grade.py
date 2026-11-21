import pytest

from beantrace.grade import full_defect_count, grade_sample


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
