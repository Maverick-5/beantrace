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


def _packed_crate(seed=0, size=(420, 360), spacing=22):
    """Cherries packed edge to edge in a green crate: no tray shows between them."""
    rng = np.random.default_rng(seed)
    h, w = size
    image = np.zeros((h, w, 3), np.uint8)
    image[:] = (40, 120, 50)  # crate green, BGR
    yy, xx = np.ogrid[:h, :w]
    # ripe, overripe, dry, yellow and green cherries
    colours = [(60, 40, 170), (70, 30, 120), (60, 45, 70), (60, 170, 170), (60, 180, 120)]
    centres = []
    top, left, bottom, right = 30, 30, h - 30, w - 30
    image[top:bottom, left:right] = (20, 15, 25)  # shadow between cherries
    row = 0
    for y in np.arange(top + spacing / 2, bottom - spacing / 2 + 1, spacing * 0.87):
        offset = spacing / 2 if row % 2 else 0
        for x in np.arange(left + spacing / 2 + offset, right - spacing / 2 + 1, spacing):
            cx, cy = x + rng.uniform(-1, 1), y + rng.uniform(-1, 1)
            r = spacing / 2 - 1.5
            d = ((xx - cx) ** 2 + (yy - cy) ** 2) / r**2
            inside = d <= 1
            shade = 0.55 + 0.45 * (1 - d[inside])  # rounded surface, darker towards the rim
            image[inside] = (np.array(colours[rng.integers(len(colours))]) * shade[:, None]).astype(np.uint8)
            centres.append((int(round(cx)), int(round(cy))))
        row += 1
    return image, centres


def test_packed_crate_finds_each_visible_cherry_once():
    image, centres = _packed_crate()
    beans = find_beans(image)
    hits = []
    for x, y in centres:
        hits.append(
            sum(
                1
                for b in beans
                if b.bbox[0] <= x < b.bbox[0] + b.bbox[2]
                and b.bbox[1] <= y < b.bbox[1] + b.bbox[3]
                and b.mask[y - b.bbox[1], x - b.bbox[0]]
            )
        )
    assert sum(h == 1 for h in hits) >= 0.9 * len(centres)
    assert max(hits) == 1
    assert len(beans) <= 1.05 * len(centres)


def test_packed_spacing_matches_cherry_size_and_ignores_flat_surfaces():
    from beantrace.segment import packed_spacing

    image, _ = _packed_crate(seed=1)
    gray = image.mean(axis=2).astype(np.uint8)
    full = np.full(gray.shape, 255, np.uint8)
    assert 19 <= packed_spacing(gray, full) <= 25
    assert packed_spacing(np.full((200, 200), 90, np.uint8), np.full((200, 200), 255, np.uint8)) is None


def test_full_frame_flat_surface_has_no_packed_crops():
    image = np.full((300, 300, 3), (40, 120, 50), np.uint8)
    image[20:280, 20:280] = (60, 40, 170)
    assert find_beans(image) == []
