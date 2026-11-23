"""Train and use CNNs on public single-bean image datasets.

    beantrace-public train --dataset roast --data /path/to/extracted/dataset
    beantrace-public predict --checkpoint runs/public/roast_mobilenetv3_large_100/best.pt bean.png

Two datasets are registered:

* ``roast``: Kaggle "Coffee Bean Dataset Resized (224 X 224)" (gpiosenka),
  4 roast degrees, CC BY-SA 4.0.
* ``grade``: USK-Coffee (Universitas Syiah Kuala), 4 green arabica grades,
  listed as CC BY-NC-SA 4.0 (non-commercial).

Both ship as ``<split>/<class>/<image>`` folders. Neither has lot or
delivery IDs, so the provided splits may share photo sessions; their test
scores measure the public dataset, not new roastery deliveries. These
models never load as the intake defect model (see predict.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from .classes import BEAN_MODEL_CLASSES, GRADE_CLASSES, ROAST_LEVELS, ROASTED_CLASSES

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
SPLIT_ALIASES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}


@dataclass(frozen=True)
class PublicDataset:
    name: str  # also the training target
    classes: tuple[str, ...]
    title: str
    source: str
    licence: str
    cache_name: str  # zip file name in the Drive datasets folder
    kaggle: str | None = None
    isolate: bool = False  # crop each photo's bean onto white, as intake does, before training
    download: str | None = None  # direct zip URL when the dataset is not on Kaggle


DATASETS: dict[str, PublicDataset] = {
    "roast": PublicDataset(
        name="roast",
        classes=ROAST_LEVELS,
        title="Coffee Bean Dataset Resized (224 X 224)",
        source="https://www.kaggle.com/datasets/gpiosenka/coffee-bean-dataset-resized-224-x-224",
        licence="CC BY-SA 4.0",
        cache_name="coffee-roast-224.zip",
        kaggle="gpiosenka/coffee-bean-dataset-resized-224-x-224",
    ),
    "grade": PublicDataset(
        name="grade",
        classes=GRADE_CLASSES,
        title="USK-Coffee (Kaggle subset: Coffee Bean Classification Dataset)",
        source="https://www.kaggle.com/datasets/ardiyanto24/coffee-bean-classification-dataset",
        licence="Listed as Apache 2.0 on Kaggle; drawn from USK-Coffee (CC BY-NC-SA 4.0), so treat as non-commercial",
        cache_name="usk-coffee.zip",
        kaggle="ardiyanto24/coffee-bean-classification-dataset",
        isolate=True,
    ),
    "roasted": PublicDataset(
        name="roasted",
        classes=ROASTED_CLASSES,
        title="Roasted Coffee Defect Dataset",
        source="https://github.com/dont-text-me/RoastedCoffeeDefectDataset",
        licence="Apache 2.0",
        cache_name="roasted-coffee-defects.zip",
        isolate=True,
        download="https://codeload.github.com/dont-text-me/RoastedCoffeeDefectDataset/zip/refs/heads/main",
    ),
    "bean": PublicDataset(
        name="bean",
        classes=BEAN_MODEL_CLASSES,
        title="Green (USK-Coffee subset) and roasted (Roasted Coffee Defect Dataset) beans",
        source="grade + roasted",
        licence="Green part non-commercial (USK-Coffee); roasted part Apache 2.0",
        cache_name="",
        isolate=True,
    ),
}

# Folder names in the roasted dataset's beans.csv, mapped to BeanTrace names.
ROASTED_LABELS = {
    "normal": "normal",
    "quaker": "quaker",
    "frag": "fragment",
    "under": "under",
    "burnt": "burnt",
    "insectOrMold": "insect_mold",
}


@dataclass(frozen=True)
class ImageSample:
    path: Path
    label: str
    extend: bool = False  # tightly cropped photo: add background before isolating the bean


def get_dataset(name: str) -> PublicDataset:
    try:
        return DATASETS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown dataset {name!r}. Known: {', '.join(DATASETS)}") from exc


def _class_dirs(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))


def find_splits(root: Path, classes: tuple[str, ...]) -> dict[str, Path]:
    """Locate train/val/test folders whose subfolders are class names, at any depth."""
    root = Path(root)
    known = set(classes)
    found: dict[str, list[Path]] = {}
    for folder in [root, *sorted(p for p in root.rglob("*") if p.is_dir())]:
        split = SPLIT_ALIASES.get(folder.name.lower())
        if split and any(d.name.lower() in known for d in _class_dirs(folder)):
            found.setdefault(split, []).append(folder)
    for split, folders in found.items():
        if len(folders) > 1:
            listed = ", ".join(str(f.relative_to(root)) for f in folders)
            raise ValueError(f"Several {split!r} folders under {root}: {listed}. Pass the folder that holds one copy.")
    if "train" not in found:
        raise ValueError(f"No train folder with class subfolders ({', '.join(classes)}) found under {root}")
    return {split: folders[0] for split, folders in found.items()}


def read_split(folder: Path, classes: tuple[str, ...]) -> list[ImageSample]:
    samples = []
    for class_dir in _class_dirs(folder):
        label = class_dir.name.lower()
        if label not in classes:
            raise ValueError(f"{class_dir}: unknown class folder. Expected: {', '.join(classes)}")
        samples += [
            ImageSample(p, label)
            for p in sorted(class_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith(".")
        ]
    if not samples:
        raise ValueError(f"No images found in {folder}")
    return samples


def load_splits(
    root: Path, dataset: PublicDataset, val_frac: float = 0.15, seed: int = 42
) -> dict[str, list[ImageSample]]:
    """Read the dataset's own splits. Missing labelled test or validation splits are held out
    from train, stratified by class (test first, then validation)."""
    from sklearn.model_selection import train_test_split

    folders = find_splits(root, dataset.classes)
    splits = {split: read_split(folder, dataset.classes) for split, folder in folders.items()}
    for missing in ("test", "val"):
        if missing not in splits:
            train = splits["train"]
            tr, held = train_test_split(train, test_size=val_frac, random_state=seed, stratify=[s.label for s in train])
            splits["train"], splits[missing] = list(tr), list(held)
    return {k: splits[k] for k in ("train", "val", "test")}


# Mask thresholds for training crops. A loose mask keeps the bean's shadow and a strict one drops it,
# as tray photos do when the shadow is close to the tray colour. Training on both makes the model
# ignore the shadow; evaluation uses the loose crop only.
TRAIN_MASKS = (18.0, 32.0)


def isolate_samples(splits: dict[str, list[ImageSample]], cache: Path) -> dict[str, list[ImageSample]]:
    """Write each image's bean on a white square, matching intake crops, and point the samples at those."""
    import cv2

    from .segment import isolate_bean, square_pad

    out = {}
    for split, samples in splits.items():
        out[split] = []
        thresholds = TRAIN_MASKS if split == "train" else TRAIN_MASKS[:1]
        for i, s in enumerate(samples):
            image = None
            for variant, min_diff in enumerate(thresholds):
                target = cache / split / s.label / f"{i:05d}-{variant}.png"
                if not target.is_file():
                    image = cv2.imread(str(s.path)) if image is None else image
                    if image is None:
                        raise ValueError(f"Could not read {s.path}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    crop = isolate_bean(image, min_diff=min_diff, extend=s.extend)
                    cv2.imwrite(str(target), cv2.resize(square_pad(crop), (224, 224), interpolation=cv2.INTER_AREA))
                out[split].append(ImageSample(target, s.label))
    return out


def _stratified(samples, frac, seed):
    from sklearn.model_selection import train_test_split

    keep, held = train_test_split(samples, test_size=frac, random_state=seed, stratify=[s.label for s in samples])
    return list(keep), list(held)


def load_roasted(root: Path, frac: float = 0.15, seed: int = 42) -> dict[str, list[ImageSample]]:
    """Read the Roasted Coffee Defect Dataset (data/ plus beans.csv) into stratified splits."""
    import csv

    found = sorted(Path(root).rglob("beans.csv"))
    if len(found) != 1:
        raise ValueError(f"Expected one beans.csv under {root}; found {len(found)}")
    folder = found[0].parent
    rows = list(csv.DictReader(found[0].read_text().replace("\r\n", "\n").replace("\r", "\n").splitlines()))
    samples = []
    for row in rows:
        label = ROASTED_LABELS.get(row["defect_class"])
        if label is None:
            raise ValueError(f"Unknown roasted class {row['defect_class']!r}")
        path = folder / "data" / row["img_name"]
        if path.is_file():
            samples.append(ImageSample(path, label, extend=True))
    if not samples:
        raise ValueError(f"No roasted bean images found next to {found[0]}")
    train, test = _stratified(samples, frac, seed)
    train, val = _stratified(train, frac / (1 - frac), seed)
    return {"train": train, "val": val, "test": test}


def load_bean_splits(green_root: Path, roasted_root: Path, seed: int = 42) -> dict[str, list[ImageSample]]:
    """Combine green (grade) and roasted splits with green_/roasted_ label prefixes."""
    green = load_splits(green_root, DATASETS["grade"], seed=seed)
    roasted = load_roasted(roasted_root, seed=seed)
    return {
        split: [replace(s, label="green_" + s.label) for s in green[split]]
        + [replace(s, label="roasted_" + s.label) for s in roasted[split]]
        for split in ("train", "val", "test")
    }


def split_counts(splits: dict[str, list[ImageSample]], classes: tuple[str, ...]) -> dict[str, dict[str, int]]:
    out = {}
    for split, samples in splits.items():
        c = Counter(s.label for s in samples)
        out[split] = {name: c.get(name, 0) for name in classes}
    return out


def duplicate_report(splits: dict[str, list[ImageSample]]) -> dict[str, int]:
    """Count val/test images whose exact bytes also appear in train (a leakage check)."""

    def digest(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    train = {digest(s.path) for s in splits["train"]}
    return {split: sum(digest(s.path) in train for s in splits[split]) for split in ("val", "test")}


def prepare(dataset: PublicDataset, drive_dir: Path, work_dir: Path) -> Path:
    """Return a local extracted copy of the dataset, caching its zip in drive_dir.

    The first run downloads Kaggle datasets with kagglehub and stores the zip
    in Drive. Later runs and other datasets extract the zip from Drive.
    Training reads the local copy because Drive is slow for many small files.
    """
    drive_dir, work_dir = Path(drive_dir), Path(work_dir)
    cached = drive_dir / dataset.cache_name
    if not cached.is_file() and dataset.download:
        import requests

        drive_dir.mkdir(parents=True, exist_ok=True)
        partial = cached.with_suffix(".partial")
        with requests.get(dataset.download, stream=True, timeout=120) as r:
            r.raise_for_status()
            with partial.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        partial.replace(cached)
    if not cached.is_file():
        if not dataset.kaggle:
            raise FileNotFoundError(f"Download {dataset.title} from {dataset.source} and put its zip at {cached}")
        import kagglehub

        downloaded = Path(kagglehub.dataset_download(dataset.kaggle))
        drive_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            made = Path(shutil.make_archive(str(Path(tmp) / "dataset"), "zip", downloaded))
            partial = cached.with_suffix(".partial")
            shutil.copyfile(made, partial)
            partial.replace(cached)
    target = work_dir / dataset.name
    done = target / ".extracted"
    if not done.is_file():
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        with zipfile.ZipFile(cached) as z:
            z.extractall(target)
        done.write_text(dataset.cache_name)
    return target


def train_public(name: str, data_dir: Path, cfg=None, roasted_dir: Path | None = None) -> dict:
    """Train the registered dataset's model. cfg is a beantrace.train.TrainConfig.

    The "bean" model needs data_dir for the green beans and roasted_dir for the roasted ones.
    """
    from . import train

    dataset = get_dataset(name)
    cfg = replace(cfg or train.TrainConfig(out_dir="runs/public"), target=dataset.name)
    if name == "bean":
        if roasted_dir is None:
            raise ValueError("The bean model needs --roasted-data as well as --data")
        splits = load_bean_splits(data_dir, roasted_dir, seed=cfg.seed)
    elif name == "roasted":
        splits = load_roasted(data_dir, seed=cfg.seed)
    else:
        splits = load_splits(data_dir, dataset, seed=cfg.seed)
    counts = split_counts(splits, dataset.classes)
    for split, c in counts.items():
        print(split, sum(c.values()), c)
    dupes = duplicate_report(splits)
    if any(dupes.values()):
        print(f"Warning: exact duplicates of training images in val/test: {dupes}")
    out = Path(cfg.out_dir) / f"{cfg.target}_{cfg.model}"
    out.mkdir(parents=True, exist_ok=True)
    info = {
        "dataset": dataset.title,
        "source": dataset.source,
        "licence": dataset.licence,
        "classes": list(dataset.classes),
        "counts": counts,
        "duplicates_of_train": dupes,
    }
    (out / "dataset.json").write_text(json.dumps(info, indent=2))
    if dataset.isolate:
        splits = isolate_samples(splits, out / "crops")
    results = train.fit(cfg, splits)
    results["dataset"] = info
    return results


class PublicModel:
    """Classify single-bean images with a roast or grade checkpoint."""

    def __init__(self, path: Path, device: str = "cpu"):
        import torch

        from .train import build_model, build_transforms

        path = Path(path)
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        config = checkpoint["config"]
        if config["target"] not in DATASETS:
            raise ValueError(f"{path} is a {config['target']!r} checkpoint, not a public-dataset model")
        self.target = config["target"]
        self.labels = list(checkpoint["classes"])
        self.device = device
        self.model = build_model(config["model"], len(self.labels), pretrained=False)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(device).eval()
        _, self.transform = build_transforms(config["image_size"])
        self.version = f"{config['model']} / {hashlib.sha256(path.read_bytes()).hexdigest()[:12]}"

    def __call__(self, images) -> list[dict[str, float]]:
        """Return one {class: probability} dict per PIL image."""
        import torch

        out = []
        with torch.inference_mode():
            for offset in range(0, len(images), 32):
                batch = torch.stack([self.transform(im.convert("RGB")) for im in images[offset : offset + 32]])
                probs = self.model(batch.to(self.device)).softmax(1).cpu().tolist()
                out += [dict(zip(self.labels, p, strict=True)) for p in probs]
        return out


def export_onnx(checkpoint: Path, out: Path) -> Path:
    """Write <out>.onnx and <out>.json from a public-dataset checkpoint for OpenCV inference."""
    import torch

    model = PublicModel(checkpoint)
    out = Path(out).with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)
    config = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]
    size = int(config["image_size"])
    onnx_path = out.with_suffix(".onnx")
    torch.onnx.export(
        model.model,
        torch.zeros(1, 3, size, size),
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13,
        dynamo=False,
    )
    meta = {
        "target": model.target,
        "classes": model.labels,
        "image_size": size,
        "model": config["model"],
        "version": f"{config['model']} / {hashlib.sha256(onnx_path.read_bytes()).hexdigest()[:12]}",
        "source_checkpoint": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return onnx_path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="Train on an extracted public dataset")
    t.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    t.add_argument("--data", type=Path, required=True, help="Folder holding the dataset's train/ and test/")
    t.add_argument("--roasted-data", type=Path, help="For --dataset bean: the extracted roasted dataset")
    t.add_argument("--config", type=Path, default=None)
    t.add_argument("--model")
    t.add_argument("--epochs", type=int)
    t.add_argument(
        "--augment", choices=["basic", "phone"], help="phone: also train on phone-like JPEG, blur, noise and lighting"
    )
    t.add_argument("--out-dir", default="runs/public")
    t.add_argument("--no-pretrained", action="store_true")
    e = sub.add_parser("export", help="Export a checkpoint to ONNX for the hosted app")
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--out", type=Path, default=Path("models/bean"))
    r = sub.add_parser("predict", help="Classify bean images with a trained checkpoint")
    r.add_argument("--checkpoint", type=Path, required=True)
    r.add_argument("images", type=Path, nargs="+")
    a = p.parse_args(argv)

    if a.command == "train":
        from .train import TrainConfig

        cfg = TrainConfig.from_yaml(
            a.config,
            model=a.model,
            epochs=a.epochs,
            augment=a.augment,
            out_dir=a.out_dir,
            pretrained=False if a.no_pretrained else None,
        )
        train_public(a.dataset, a.data, cfg, roasted_dir=a.roasted_data)
    elif a.command == "export":
        print("Wrote", export_onnx(a.checkpoint, a.out))
    else:
        from PIL import Image

        model = PublicModel(a.checkpoint)
        images = [Image.open(path) for path in a.images]
        for path, probs in zip(a.images, model(images), strict=True):
            best = max(probs, key=probs.get)
            print(f"{path}: {best} ({probs[best]:.1%})")


if __name__ == "__main__":
    main()
