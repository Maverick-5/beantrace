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


def test_crop_cli_preserves_same_camera_name_across_lots(tmp_path):
    import random

    import cv2

    from beantrace.segment import main

    lots = [tmp_path / "A", tmp_path / "B"]
    for i, lot in enumerate(lots, 1):
        lot.mkdir()
        img, _ = make_photo(["normal"] * i, random.Random(i))
        cv2.imwrite(str(lot / "IMG_0001.jpg"), img)
    out = tmp_path / "crops"
    main([*map(str, lots), "--out", str(out)])
    assert len(list((out / "A").rglob("*.png"))) == 1
    assert len(list((out / "B").rglob("*.png"))) == 2
