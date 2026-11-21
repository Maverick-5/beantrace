import numpy as np

from beantrace.segment import find_beans, square_pad
from scripts.make_synthetic import make_photo


def test_finds_every_bean_on_a_clean_photo():
    import random

    labels = ["normal", "full_black", "full_sour", "immature"] * 6
    img, centres = make_photo(labels, random.Random(1))
    beans = find_beans(img)
    assert len(beans) == len(centres) == 24


def test_crop_background_is_white_and_square_pad_is_square():
    import random

    img, _ = make_photo(["normal"] * 24, random.Random(2))
    bean = find_beans(img)[0]
    assert (bean.image[bean.mask == 0] == 255).all()
    sq = square_pad(bean.image)
    assert sq.shape[0] == sq.shape[1]


def test_blank_photo_has_no_beans():
    assert find_beans(np.full((200, 200, 3), 235, np.uint8)) == []
