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


def test_dense_pile_recovers_visible_centres():
    # Slight overlaps merge all 30 shaded surfaces into one dark silhouette.
    image = np.full((240, 270, 3), 230, np.uint8)
    yy, xx = np.ogrid[:240, :270]
    centres = [(58 + 29 * col, 65 + 23 * row) for row in range(5) for col in range(6)]
    for x, y in centres:
        distance = ((xx - x) / 18)**2 + ((yy - y) / 15)**2
        inside = distance <= 1
        light = 45 + 72 * (1 - distance[inside])
        image[inside] = np.stack((light * 0.65, light * 0.8, light), axis=1).astype(np.uint8)
    beans = find_beans(image)
    assert len(beans) == len(centres)
    assert all(type(value) is int for bean in beans for value in bean.bbox)  # JSON and SQLite coordinates
    for x, y in centres:
        matching = [b for b in beans if b.bbox[0] <= x < b.bbox[0] + b.bbox[2]
                    and b.bbox[1] <= y < b.bbox[1] + b.bbox[3] and b.mask[y - b.bbox[1], x - b.bbox[0]]]
        assert len(matching) == 1


def test_large_flat_object_does_not_generate_pile_crops():
    image = np.full((240, 270, 3), 230, np.uint8)
    image[40:200, 30:240] = (40, 55, 70)
    assert find_beans(image) == []
