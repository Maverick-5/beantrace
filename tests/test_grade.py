import pytest

from beantrace.grade import full_defect_count, grade_sample


def test_full_defect_equivalents():
    # 3 partial black = 1, 5 broken = 1, 9 slight insect = 0, 1 full black = 1
    counts = {"partial_black": 3, "broken": 5, "slight_insect": 9, "full_black": 1}
    assert full_defect_count(counts) == 3


def test_clean_sample_is_specialty():
    assert grade_sample(["normal"] * 2300).grade == "specialty"


def test_any_primary_defect_blocks_specialty():
    r = grade_sample(["normal"] * 2299 + ["full_black"])
    assert r.primary_defect_beans == 1
    assert r.grade == "premium"


def test_small_photo_is_scaled_to_350g():
    # 1 broken bean in 46 -> ~50 broken in 2300 -> 10 full defects
    r = grade_sample(["normal"] * 45 + ["broken"])
    assert r.full_defects_per_350g == 10
    assert r.grade == "below_premium"


def test_unknown_or_empty_raises():
    with pytest.raises(ValueError):
        grade_sample([])
    with pytest.raises(ValueError):
        grade_sample(["mystery"])
