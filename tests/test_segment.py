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
        distance = ((xx - x) / 18) ** 2 + ((yy - y) / 15) ** 2
        inside = distance <= 1
        light = 45 + 72 * (1 - distance[inside])
        image[inside] = np.stack((light * 0.65, light * 0.8, light), axis=1).astype(np.uint8)
    beans = find_beans(image)
    assert len(beans) == len(centres)
    assert all(type(value) is int for bean in beans for value in bean.bbox)  # JSON and SQLite coordinates
    for x, y in centres:
        matching = [
            b
            for b in beans
            if b.bbox[0] <= x < b.bbox[0] + b.bbox[2]
            and b.bbox[1] <= y < b.bbox[1] + b.bbox[3]
            and b.mask[y - b.bbox[1], x - b.bbox[0]]
        ]
        assert len(matching) == 1


def test_large_flat_object_does_not_generate_pile_crops():
    image = np.full((240, 270, 3), 230, np.uint8)
    image[40:200, 30:240] = (40, 55, 70)
    assert find_beans(image) == []


def _bean(image, centre, axes, angle=0, crease=True):
    import cv2

    cv2.ellipse(image, centre, axes, angle, 0, 360, (95, 150, 160), -1)
    if crease:  # the dark centre cut that made distance-transform splitting cut beans in two
        cv2.ellipse(image, centre, (3, axes[1] - 6), angle, 0, 360, (40, 70, 80), -1)


def test_long_single_beans_are_not_cut_in_two():
    image = np.full((400, 500, 3), 235, np.uint8)
    centres = [(80, 100), (200, 100), (320, 100), (80, 270), (200, 270), (320, 270), (430, 180)]
    for i, c in enumerate(centres):
        _bean(image, c, (24, 52) if i % 2 else (30, 40), angle=15 * i)
    beans = find_beans(image)
    assert len(beans) == len(centres)


def test_two_touching_beans_are_still_separated():
    image = np.full((400, 500, 3), 235, np.uint8)
    for c in [(100, 100), (300, 100), (100, 280), (300, 280)]:
        _bean(image, c, (28, 38))
    _bean(image, (420, 180), (28, 38), crease=False)
    _bean(image, (420, 250), (28, 38), crease=False)  # touches the bean above
    assert len(find_beans(image)) == 6


def test_touching_fraction_separates_piles_from_spread_trays():
    import random

    from beantrace.segment import touching_fraction

    spread, _ = make_photo(["normal"] * 20, random.Random(5))
    assert touching_fraction(spread) < 0.05
    pile = np.full((240, 270, 3), 230, np.uint8)
    yy, xx = np.ogrid[:240, :270]
    for x, y in [(58 + 29 * col, 65 + 23 * row) for row in range(5) for col in range(6)]:
        pile[((xx - x) / 18) ** 2 + ((yy - y) / 15) ** 2 <= 1] = (60, 80, 100)
    assert touching_fraction(pile) > 0.8


def _table_scene(beans=(), pile=False):
    """A phone-style photo: a light sheet on a dark wooden table, a bag of beans over one corner,
    and a dark strip along the top edge, as in the Kandy02 tray that produced one crop of table."""
    import cv2

    rng = np.random.default_rng(3)
    image = np.zeros((600, 800, 3), np.uint8)
    for y in range(600):  # wood grain
        image[y] = (30 + 12 * np.sin(y / 9), 45 + 12 * np.sin(y / 9), 70 + 14 * np.sin(y / 9))
    image[:40, 500:] = (25, 60, 110)  # a lighter board cut by the photo's edge
    sheet = (180, 120, 700, 560)  # x0, y0, x1, y1
    image[sheet[1] : sheet[3], sheet[0] : sheet[2]] = (236, 238, 240)
    bag = image[60:240, 60:300]  # clear bag full of beans over the sheet's corner
    bag[:] = (205, 210, 212)
    for _ in range(160):
        cx, cy = int(rng.integers(0, 240)), int(rng.integers(0, 180))
        cv2.ellipse(bag, (cx, cy), (11, 8), int(rng.integers(0, 180)), 0, 360, (90, 140, 160), -1)
    if pile:
        for row in range(8):
            for col in range(10):
                cv2.ellipse(image, (300 + 22 * col, 250 + 17 * row), (13, 10), 0, 0, 360, (80, 125, 150), -1)
    for x, y in beans:
        cv2.ellipse(image, (x, y), (14, 10), 30, 0, 360, (95, 150, 160), -1)
        cv2.line(image, (x - 6, y - 3), (x + 6, y + 3), (50, 80, 90), 2)
    return image, sheet


SPREAD = [(260 + 60 * (i % 7), 300 + 55 * (i // 7)) for i in range(21)]


def test_sheet_on_a_table_crops_only_the_beans_on_the_sheet():
    from beantrace.segment import check_tray, find_background

    image, (x0, y0, x1, y1) = _table_scene(SPREAD)
    background = find_background(image)
    assert background.sheet
    beans = find_beans(image)
    assert len(beans) == len(SPREAD)
    for bean in beans:  # nothing from the table, the photo's edge or the bag
        x, y, w, h = bean.bbox
        assert x0 <= x and x + w <= x1 and y0 <= y and y + h <= y1
        assert not (x < 300 and y < 240)
    check = check_tray(image, beans)
    assert check.ok and check.sheet and check.problems == ()


def test_pile_on_a_sheet_fails_the_photo_check():
    from beantrace.segment import check_tray

    image, _ = _table_scene(pile=True)
    check = check_tray(image)
    assert not check.ok and "touching" in check.problems


def test_no_light_sheet_fails_the_photo_check():
    import cv2

    from beantrace.segment import check_tray

    image = np.full((400, 500, 3), (30, 40, 55), np.uint8)
    for c in [(100, 100), (300, 100), (100, 280), (300, 280)]:
        cv2.ellipse(image, c, (28, 38), 0, 0, 360, (95, 150, 160), -1)
    assert "no_sheet" in check_tray(image).problems


def test_clean_light_tray_passes_the_photo_check():
    import random

    from beantrace.segment import check_tray

    img, centres = make_photo(["normal", "full_black", "immature"] * 8, random.Random(4))
    check = check_tray(img)
    assert check.ok and check.found == len(centres)


def test_pile_that_splits_the_sheet_and_reaches_the_photo_edge_is_still_on_the_sheet():
    # Close-up phone photo: the sheet fills the frame, the pile runs off its left edge and
    # cuts the sheet into a top and a bottom piece; the top piece is in shade.
    import cv2

    image = np.full((500, 640, 3), 236, np.uint8)
    image[:200] = (214, 216, 218)
    centres = [(14 + 30 * col, 190 + 26 * row) for row in range(5) for col in range(14)]
    for x, y in centres:
        cv2.ellipse(image, (x, y), (14, 10), 20, 0, 360, (90, 140, 160), -1)
    beans = find_beans(image)
    assert len(beans) >= 0.6 * len(centres)
    for bean in beans:  # beans, not patches of sheet or shade
        lab = cv2.cvtColor(bean.image, cv2.COLOR_BGR2LAB)[bean.mask > 0].astype(float)
        assert np.hypot(lab[:, 1].mean() - 128, lab[:, 2].mean() - 128) > 6
