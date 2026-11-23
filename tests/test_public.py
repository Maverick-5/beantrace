import random
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from beantrace import public
from beantrace.classes import GRADE_CLASSES, ROAST_LEVELS

COLOURS = {
    "green": (120, 160, 90),
    "light": (190, 140, 80),
    "medium": (130, 80, 40),
    "dark": (40, 25, 15),
    "premium": (150, 170, 120),
    "peaberry": (170, 150, 110),
    "longberry": (110, 130, 140),
    "defect": (60, 50, 40),
}


def make_tree(root: Path, splits: dict[str, int], classes, folder_name=str) -> Path:
    """Write <split>/<class>/<n>.png with a distinct colour per class and a varying spot."""
    for split, n in splits.items():
        for c in classes:
            d = root / split / folder_name(c)
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                im = Image.new("RGB", (48, 48), COLOURS[c])
                im.putpixel((i % 48, (i * 7 + len(split)) % 48), (255, 255, 255))
                im.save(d / f"{c} ({i}).png")
    return root


@pytest.fixture
def kaggle_roast(tmp_path):
    # Kaggle layout: capitalised classes, train and test only, a CSV beside them.
    root = make_tree(tmp_path / "roast", {"train": 20, "test": 5}, ROAST_LEVELS, str.capitalize)
    (root / "Coffee Bean.csv").write_text("class index,filepaths,labels,data set\n")
    return root


@pytest.fixture
def usk_grade(tmp_path):
    return make_tree(tmp_path / "dl" / "USK-Coffee", {"train": 12, "val": 4, "test": 4}, GRADE_CLASSES)


def test_kaggle_layout_gets_stratified_validation(kaggle_roast):
    splits = public.load_splits(kaggle_roast, public.DATASETS["roast"])
    counts = public.split_counts(splits, ROAST_LEVELS)
    assert counts["test"] == dict.fromkeys(ROAST_LEVELS, 5)
    assert all(n == 3 for n in counts["val"].values())
    assert sum(counts["train"].values()) == 80 - 12
    seen = [s.path for group in splits.values() for s in group]
    assert len(seen) == len(set(seen)) == 100


def test_nested_layout_with_own_validation(usk_grade):
    splits = public.load_splits(usk_grade.parent, public.DATASETS["grade"])
    assert {k: len(v) for k, v in splits.items()} == {"train": 48, "val": 16, "test": 16}
    assert public.duplicate_report(splits) == {"val": 0, "test": 0}


def test_unknown_class_folder_is_rejected(kaggle_roast):
    (kaggle_roast / "train" / "Espresso").mkdir()
    with pytest.raises(ValueError, match="unknown class folder"):
        public.load_splits(kaggle_roast, public.DATASETS["roast"])


def test_two_copies_of_a_split_are_rejected(kaggle_roast, tmp_path):
    make_tree(tmp_path / "copy", {"train": 1, "test": 1}, ROAST_LEVELS)
    with pytest.raises(ValueError, match="Several"):
        public.find_splits(tmp_path, ROAST_LEVELS)


def test_duplicate_images_across_splits_are_counted(kaggle_roast):
    src = kaggle_roast / "train" / "Dark" / "dark (0).png"
    (kaggle_roast / "test" / "Dark" / "copy.png").write_bytes(src.read_bytes())
    splits = public.load_splits(kaggle_roast, public.DATASETS["roast"])
    assert public.duplicate_report(splits)["test"] == 1


def test_prepare_extracts_cached_zip_and_explains_manual_download(usk_grade, tmp_path):
    drive = tmp_path / "drive"
    manual = replace(public.DATASETS["grade"], kaggle=None)
    with pytest.raises(FileNotFoundError, match="put its zip at"):
        public.prepare(manual, drive, tmp_path / "work")
    drive.mkdir()
    with zipfile.ZipFile(drive / "usk-coffee.zip", "w") as z:
        for p in usk_grade.rglob("*.png"):
            z.write(p, p.relative_to(usk_grade.parent))
    local = public.prepare(public.DATASETS["grade"], drive, tmp_path / "work")
    assert len(public.load_splits(local, public.DATASETS["grade"])["test"]) == 16
    assert public.prepare(public.DATASETS["grade"], drive, tmp_path / "work") == local


def test_public_training_and_prediction(kaggle_roast, tmp_path):
    pytest.importorskip("timm")
    from beantrace.predict import DefectModel
    from beantrace.train import TrainConfig

    cfg = TrainConfig(
        model="mobilenetv3_small_050",
        pretrained=False,
        epochs=1,
        batch_size=16,
        image_size=64,
        num_workers=0,
        out_dir=str(tmp_path / "runs"),
    )
    results = public.train_public("roast", kaggle_roast, cfg)
    assert 0.0 <= results["test"]["accuracy"] <= 1.0
    run = tmp_path / "runs" / "roast_mobilenetv3_small_050"
    assert {"best.pt", "dataset.json", "test_metrics.json", "history.json"} <= {p.name for p in run.iterdir()}

    model = public.PublicModel(run / "best.pt")
    probs = model([Image.open(next((kaggle_roast / "test" / "Green").glob("*.png")))])
    assert set(probs[0]) == set(ROAST_LEVELS)
    assert sum(probs[0].values()) == pytest.approx(1.0, abs=1e-4)

    with pytest.raises(ValueError, match="defect classification checkpoint"):
        DefectModel(run / "best.pt")


def test_labels_csv_training_rejects_public_targets(tmp_path):
    from beantrace.train import TrainConfig, run

    with pytest.raises(ValueError, match="beantrace.public"):
        run(TrainConfig(target="roast"), tmp_path / "labels.csv")


def test_grade_checkpoint_loads_as_intake_grade_model(usk_grade, tmp_path):
    pytest.importorskip("timm")
    from beantrace.predict import DefectModel, GradeModel, crop_image
    from beantrace.segment import find_beans
    from beantrace.train import TrainConfig
    from scripts.make_synthetic import make_photo

    cfg = TrainConfig(
        model="mobilenetv3_small_050", pretrained=False, epochs=1, batch_size=16, image_size=64, num_workers=0
    )
    public.train_public("grade", usk_grade.parent, replace(cfg, out_dir=str(tmp_path / "grade")))
    grader = GradeModel(next((tmp_path / "grade").glob("*/best.pt")))
    tray, _ = make_photo(["normal", "broken", "normal"], random.Random(3))
    beans = find_beans(tray)
    calls = grader(beans)
    assert len(calls) == len(beans) > 0 and grader([]) == []
    assert all(label in GRADE_CLASSES and 0.0 <= p <= 1.0 for label, p in calls)
    with pytest.raises(ValueError, match="defect classification checkpoint"):
        DefectModel(next((tmp_path / "grade").glob("*/best.pt")))

    pytest.importorskip("onnx")
    from beantrace.predict import OnnxGradeModel

    exported = public.export_onnx(next((tmp_path / "grade").glob("*/best.pt")), tmp_path / "models" / "grade")
    onnx_model = OnnxGradeModel(exported)
    torch_probs = [[p[label] for label in grader.labels] for p in grader.model([crop_image(b) for b in beans])]
    # 64 px test model: PyTorch resizes via 224 px first, so allow small resampling differences.
    assert np.allclose(onnx_model.probabilities(beans), torch_probs, atol=2e-3)
    assert [label for label, _ in onnx_model(beans)] == [label for label, _ in calls]
    assert onnx_model([]) == []

    roast = tmp_path / "roast-data"
    make_tree(roast, {"train": 6, "test": 2}, ROAST_LEVELS)
    public.train_public("roast", roast, replace(cfg, out_dir=str(tmp_path / "roast")))
    with pytest.raises(ValueError, match="grade or bean checkpoint"):
        GradeModel(next((tmp_path / "roast").glob("*/best.pt")))


def test_train_only_dataset_holds_out_test_and_isolates_beans(tmp_path):
    root = tmp_path / "Deteksi Jenis Kopi"
    for label in GRADE_CLASSES:
        d = root / "train" / label
        d.mkdir(parents=True)
        for i in range(20):
            im = Image.new("RGB", (128, 128), (205, 205, 200))
            im.paste(COLOURS[label], (40 + i % 10, 30, 80, 100))
            im.save(d / f"{i}.jpg")
    (root / "test").mkdir()  # unlabelled test images are ignored
    Image.new("RGB", (128, 128)).save(root / "test" / "1.jpg")
    splits = public.load_splits(tmp_path, public.DATASETS["grade"])
    assert {k: len(v) for k, v in splits.items()} == {"train": 57, "val": 11, "test": 12}
    isolated = public.isolate_samples(splits, tmp_path / "crops")
    assert len(isolated["train"]) == 2 * 57 and len(isolated["test"]) == 12  # train gets shadow and no-shadow crops
    crop = Image.open(isolated["test"][0].path)
    assert crop.size == (224, 224) and crop.getpixel((2, 2)) == (255, 255, 255)


def test_phone_augmentation_keeps_size_and_changes_pixels():
    pytest.importorskip("torch")
    from beantrace.train import PhoneCapture, build_transforms

    bean = Image.fromarray(np.full((96, 96, 3), (120, 90, 60), np.uint8))
    capture = PhoneCapture(p=1.0, seed=0)
    shots = [capture(bean) for _ in range(8)]
    assert all(s.size == bean.size and s.mode == "RGB" for s in shots)
    assert any(not np.array_equal(np.asarray(s), np.asarray(bean)) for s in shots)
    assert PhoneCapture(p=0.0)(bean) is bean
    # DataLoader workers on macOS pickle the transforms
    import pickle

    assert pickle.loads(pickle.dumps(PhoneCapture()))(bean).size == bean.size

    train_tf, _ = build_transforms(64, "phone")
    assert tuple(train_tf(bean).shape) == (3, 64, 64)
    with pytest.raises(ValueError, match="Unknown augment"):
        build_transforms(64, "heavy")


def test_bean_model_calls_stay_within_the_chosen_stage():
    from beantrace.predict import top_call

    labels = ["green_premium", "green_defect", "roasted_normal", "roasted_fragment"]
    probs = [0.1, 0.1, 0.2, 0.6]
    assert top_call(labels, probs) == ("roasted_fragment", 0.6)
    label, p = top_call(labels, probs, "green")
    assert label == "green_premium" and abs(p - 0.5) < 1e-9
    assert top_call(["premium", "defect"], [0.7, 0.3], "roasted") == (None, None)
    assert top_call(["premium", "defect"], [0.7, 0.3], "green") == ("premium", 0.7)
