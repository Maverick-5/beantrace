"""Fine-tune a pretrained CNN on single-bean crops.

    python -m beantrace.train --config configs/default.yaml --labels data/labels.csv

Trains one model per target ("label" for defect class, "species" for
arabica/robusta). The best epoch on validation macro F1 is kept and then
scored once on the held-out test lots. The "roast" and "grade" targets
train on public datasets through beantrace.public instead of labels.csv.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from . import metrics
from .classes import BEAN_MODEL_CLASSES, CLASS_NAMES, GRADE_CLASSES, ROAST_LEVELS, SPECIES
from .dataset import Sample, read_labels, split_by_lot

TARGETS = {
    "label": list(CLASS_NAMES),
    "species": list(SPECIES),
    "roast": list(ROAST_LEVELS),
    "grade": list(GRADE_CLASSES),
    "bean": list(BEAN_MODEL_CLASSES),
}


@dataclass
class TrainConfig:
    model: str = "mobilenetv3_large_100"
    pretrained: bool = True
    target: str = "label"
    image_size: int = 224
    epochs: int = 25
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    balanced_sampling: bool = True
    num_workers: int = 2
    seed: int = 42
    augment: str = "basic"  # "phone" adds JPEG, blur, noise, lighting and distance changes seen in phone photos
    out_dir: str = "runs/cnn"
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path | None, **overrides) -> TrainConfig:
        data = yaml.safe_load(Path(path).read_text()) if path else {}
        data.update({k: v for k, v in overrides.items() if v is not None})
        known = {f for f in cls.__dataclass_fields__}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(**{k: v for k, v in data.items() if k in known}, extra=extra)


def target_of(sample, target: str) -> str:
    """Class name of a sample for a target. Only species lives in its own field."""
    return sample.species if target == "species" else sample.label


class BeanDataset(Dataset):
    def __init__(self, samples: list[Sample], target: str, tf):
        self.samples, self.target, self.tf = samples, target, tf
        self.classes = TARGETS[target]
        self.index = {c: i for i, c in enumerate(self.classes)}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        img = Image.open(s.path).convert("RGB")
        return self.tf(img), self.index[target_of(s, self.target)]


class PhoneCapture:
    """Randomly degrade a crop the way a phone tray photo does: distance, light colour, blur, noise, JPEG.

    Light-colour shifts stay within about 12 % per channel. Colour is the main defect
    signal, so the model should tolerate a lamp's tint, not learn to ignore colour.
    """

    def __init__(self, p: float = 0.8, seed: int | None = None):
        self.p = p
        # Without a seed, use the global generator: PyTorch reseeds it per DataLoader worker, so workers
        # don't repeat each other. The module itself can't be stored, as workers pickle this transform.
        self.rng = random.Random(seed) if seed is not None else None

    def __call__(self, img: Image.Image) -> Image.Image:
        import io

        from PIL import ImageFilter

        r = self.rng or random
        if r.random() > self.p:
            return img
        w, h = img.size
        if r.random() < 0.5:  # further from the tray: fewer pixels per bean
            f = r.uniform(0.3, 0.8)
            img = img.resize((max(8, int(w * f)), max(8, int(h * f))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
        arr = np.asarray(img).astype(np.float32)
        if r.random() < 0.6:  # warm or cool light and exposure
            gain = r.uniform(0.7, 1.15)
            tint = r.uniform(-0.12, 0.12)
            arr *= gain * np.array([1 + tint, 1 + tint / 4, 1 - tint], np.float32)
        if r.random() < 0.5:  # sensor noise
            arr += np.random.default_rng(r.getrandbits(32)).normal(0, r.uniform(2, 12), arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        if r.random() < 0.4:
            img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.3, 1.8)))
        if r.random() < 0.6:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=r.randint(25, 90))
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        return img


def build_transforms(size: int, augment: str = "basic"):
    if augment not in ("basic", "phone"):
        raise ValueError(f"Unknown augment {augment!r}; use 'basic' or 'phone'")
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    steps = [
        transforms.RandomResizedCrop(size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180, fill=255),
        # Mild colour jitter only: colour is the main defect signal, so heavy
        # jitter would teach the model to ignore it.
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.05, hue=0.0),
    ]
    if augment == "phone":
        steps.append(PhoneCapture())
    train = transforms.Compose([*steps, transforms.ToTensor(), norm])
    test = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), norm])
    return train, test


def build_model(name: str, num_classes: int, pretrained: bool) -> nn.Module:
    import timm

    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict(model: nn.Module, loader: DataLoader, device) -> tuple[list[int], list[int]]:
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps += model(x.to(device)).argmax(1).cpu().tolist()
            ys += y.tolist()
    return ys, ps


def run(cfg: TrainConfig, labels_csv: Path) -> dict:
    """Train on a BeanTrace labels.csv with lot-held-out splits."""
    if cfg.target not in ("label", "species"):
        raise ValueError(f"Target {cfg.target!r} does not use labels.csv; see beantrace.public for public datasets")
    samples = read_labels(labels_csv)
    if cfg.target == "species":
        samples = [s for s in samples if s.species]
    splits = split_by_lot(samples, seed=cfg.seed)
    if cfg.target == "species" and any({s.species for s in group} != set(SPECIES) for group in splits.values()):
        raise ValueError("Species comparison requires verified examples of both species in each lot-held-out split")
    return fit(cfg, splits)


def fit(cfg: TrainConfig, splits: dict[str, list]) -> dict:
    """Train on prepared train/val/test splits.

    Each sample needs a `path` and an attribute named after `cfg.target`
    holding its class name. The best epoch by validation macro F1 is saved
    as best.pt, then scored once on val and test.
    """
    seed_everything(cfg.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    out = Path(cfg.out_dir) / f"{cfg.target}_{cfg.model}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(f"device {device}  " + "  ".join(f"{k} {len(v)}" for k, v in splits.items()))

    tf_train, tf_test = build_transforms(cfg.image_size, cfg.augment)
    ds = {
        "train": BeanDataset(splits["train"], cfg.target, tf_train),
        "val": BeanDataset(splits["val"], cfg.target, tf_test),
        "test": BeanDataset(splits["test"], cfg.target, tf_test),
    }
    classes = ds["train"].classes

    sampler = None
    if cfg.balanced_sampling:
        y = [ds["train"].index[target_of(s, cfg.target)] for s in splits["train"]]
        counts = np.bincount(y, minlength=len(classes)).astype(float)
        weights = [1.0 / counts[c] for c in y]
        sampler = WeightedRandomSampler(weights, num_samples=len(y), replacement=True)

    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    loaders = {
        "train": DataLoader(ds["train"], sampler=sampler, shuffle=sampler is None, **kw),
        "val": DataLoader(ds["val"], **kw),
        "test": DataLoader(ds["test"], **kw),
    }

    model = build_model(cfg.model, len(classes), cfg.pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_f1, history = -1.0, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for x, y in loaders["train"]:
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        sched.step()

        yv, pv = predict(model, loaders["val"], device)
        rep = metrics.summarise([classes[i] for i in yv], [classes[i] for i in pv], classes)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / len(ds["train"]),
                "val_accuracy": rep["accuracy"],
                "val_macro_f1": rep["macro_f1"],
            }
        )
        print(
            f"epoch {epoch:3d}  loss {history[-1]['train_loss']:.4f}  val acc {rep['accuracy']:.3f}  "
            f"val macro F1 {rep['macro_f1']:.3f}  ({time.time() - t0:.0f}s)"
        )
        if rep["macro_f1"] > best_f1:
            best_f1 = rep["macro_f1"]
            torch.save({"state_dict": model.state_dict(), "classes": classes, "config": asdict(cfg)}, out / "best.pt")

    (out / "history.json").write_text(json.dumps(history, indent=2))

    ckpt = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    results = {}
    for split in ("val", "test"):
        ys, ps = predict(model, loaders[split], device)
        rep = metrics.summarise([classes[i] for i in ys], [classes[i] for i in ps], classes)
        metrics.print_summary(f"{cfg.model}/{split}", rep)
        metrics.save(rep, out / f"{split}_metrics.json")
        results[split] = rep
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--model")
    p.add_argument("--target", choices=["label", "species"])
    p.add_argument("--epochs", type=int)
    p.add_argument("--out-dir")
    p.add_argument("--no-pretrained", action="store_true", help="Train from scratch (offline or tests)")
    a = p.parse_args(argv)
    cfg = TrainConfig.from_yaml(
        a.config,
        model=a.model,
        target=a.target,
        epochs=a.epochs,
        out_dir=a.out_dir,
        pretrained=False if a.no_pretrained else None,
    )
    run(cfg, a.labels)


if __name__ == "__main__":
    main()
