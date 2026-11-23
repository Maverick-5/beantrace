"""Write notebooks/BeanTrace-public-datasets.ipynb. Edit the cells here, then rerun."""

# ruff: noqa: E501  (markdown cells are prose)

import json
from pathlib import Path

CELLS = [
    (
        "markdown",
        """
# BeanTrace · train on public bean datasets

This notebook trains a single-bean classifier on one of two public datasets and saves the dataset cache, checkpoint and metrics to your BeanTrace Drive folder.

| `DATASET` | Classes | Source | Licence |
| --- | --- | --- | --- |
| `roast` | green, light, medium, dark | [Kaggle: Coffee Bean Dataset Resized (224 × 224)](https://www.kaggle.com/datasets/gpiosenka/coffee-bean-dataset-resized-224-x-224) | CC BY-SA 4.0 |
| `bean` | green premium, peaberry, longberry, defect; roasted normal, quaker, fragment, under-roasted, burnt, insect or mould | `grade` below plus the [Roasted Coffee Defect Dataset](https://github.com/dont-text-me/RoastedCoffeeDefectDataset) | Green part non-commercial; roasted part Apache 2.0 |
| `grade` | premium, peaberry, longberry, defect | [USK-Coffee subset on Kaggle](https://www.kaggle.com/datasets/ardiyanto24/coffee-bean-classification-dataset) | Listed as Apache 2.0; drawn from USK-Coffee (CC BY-NC-SA 4.0), so treat as non-commercial |

The `bean` model is the app's good/defect check for green and roasted beans. Export it with the export cell and replace `models/bean.onnx` and `models/bean.json` in the repository to use a new run in the apps. Neither dataset uses the nine BeanTrace defect classes, so these checkpoints never load as the defect model. Neither dataset has delivery or lot IDs either, so test scores describe the public photos, not new roastery deliveries.

Before you start:
1. **Runtime → Change runtime type → T4 GPU.**
2. Put `beantrace-0.2.0-py3-none-any.whl` (or newer) in `My Drive/BeanTrace`.
3. If Kaggle asks for credentials, add the Colab secrets `KAGGLE_USERNAME` and `KAGGLE_KEY` (🔑 in the left sidebar, from kaggle.com → Settings → API → Create New Token) and allow notebook access. The first run caches each dataset zip in Drive; later runs skip the download.
""",
    ),
    (
        "code",
        """
import os
import subprocess
import sys
from pathlib import Path

import torch  # preinstalled on Colab
from google.colab import drive

drive.mount("/content/drive")
root = Path("/content/drive/MyDrive/BeanTrace")


def wheel_version(path):
    return tuple(int(part) for part in path.name.split("-")[1].split("."))


wheels = sorted(root.glob("beantrace-*-py3-none-any.whl"), key=wheel_version)
if not wheels or wheel_version(wheels[-1]) < (0, 2, 0):
    raise FileNotFoundError(f"Put beantrace-0.2.0-py3-none-any.whl or newer in {root}")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"{wheels[-1]}[colab]"], check=True)
print("Installed", wheels[-1].name)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none. Training on CPU is very slow.")
""",
    ),
    (
        "markdown",
        """
## Choose the dataset and get the images
Set `DATASET` to `"roast"` or `"grade"`. The cell copies the cached zip from Drive to the Colab disk, because Drive is slow for thousands of small files. It then prints the images per class and split, and checks for exact duplicate images shared between training and test.
""",
    ),
    (
        "code",
        """
from google.colab import userdata

from beantrace import public

DATASET = "bean"  # or "grade" (green only) or "roast"

for key in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
    try:
        os.environ[key] = userdata.get(key)
    except Exception:
        pass

spec = public.get_dataset(DATASET)
roasted_dir = None
if DATASET == "bean":
    data_dir = public.prepare(public.DATASETS["grade"], root / "datasets", Path("/content/datasets"))
    roasted_dir = public.prepare(public.DATASETS["roasted"], root / "datasets", Path("/content/datasets"))
    splits = public.load_bean_splits(data_dir, roasted_dir)
else:
    data_dir = public.prepare(spec, root / "datasets", Path("/content/datasets"))
    splits = public.load_splits(data_dir, spec)
for split, counts in public.split_counts(splits, spec.classes).items():
    print(f"{split:5s} {sum(counts.values()):5d}  {counts}")
print("val/test images duplicated from train:", public.duplicate_report(splits))
""",
    ),
    (
        "code",
        """
import random

import matplotlib.pyplot as plt
from PIL import Image

random.seed(0)
fig, axes = plt.subplots(len(spec.classes), 6, figsize=(9, 1.6 * len(spec.classes)))
for row, label in zip(axes, spec.classes, strict=True):
    picks = random.sample([s for s in splits["train"] if s.label == label], 6)
    for ax, sample in zip(row, picks, strict=True):
        ax.imshow(Image.open(sample.path).convert("RGB"))
        ax.set_axis_off()
    row[0].set_title(label, loc="left", fontsize=10)
plt.tight_layout()
""",
    ),
    (
        "markdown",
        """
## Train and save to Drive
The bean check uses ConvNeXt-Nano with phone-photo augmentation (JPEG, blur, noise, lighting, distance), the model that runs live. The roast and grade models default to MobileNetV3, which trains in a few minutes on a T4. The best epoch on validation macro F1 is kept and then scored once on the test split. The run directory under `BeanTrace/models` holds `best.pt`, `config.json`, `dataset.json`, `history.json` and the val and test metrics.
""",
    ),
    (
        "code",
        """
from datetime import datetime, timezone

from beantrace.train import TrainConfig

if DATASET == "bean":  # matches configs/bean.yaml, the live model
    MODEL, EPOCHS, LR, AUGMENT = "convnext_nano.in12k_ft_in1k", 18, 1e-4, "phone"
else:
    MODEL, EPOCHS, LR, AUGMENT = "mobilenetv3_large_100", 15, 3e-4, "basic"

run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
run_root = root / "models" / f"{DATASET}-{run_id}"
cfg = TrainConfig(
    model=MODEL, epochs=EPOCHS, lr=LR, augment=AUGMENT, batch_size=32, num_workers=2, out_dir=str(run_root)
)
results = public.train_public(DATASET, data_dir, cfg, roasted_dir=roasted_dir)
run_dir = run_root / f"{DATASET}_{MODEL}"
print("Saved to", run_dir)
""",
    ),
    (
        "code",
        """
import json

import numpy as np

history = json.loads((run_dir / "history.json").read_text())
test = results["test"]
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
a.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], label="train loss")
a.plot([h["epoch"] for h in history], [h["val_macro_f1"] for h in history], label="val macro F1")
a.set_xlabel("epoch")
a.legend()
cm = np.array(test["confusion_matrix"])
b.imshow(cm, cmap="Greens")
b.set_xticks(range(len(test["labels"])), test["labels"], rotation=45)
b.set_yticks(range(len(test["labels"])), test["labels"])
b.set_xlabel("predicted")
b.set_ylabel("true")
for (i, j), n in np.ndenumerate(cm):
    b.text(j, i, n, ha="center", va="center", color="white" if n > cm.max() / 2 else "black")
b.set_title(f"test: accuracy {test['accuracy']:.3f}, macro F1 {test['macro_f1']:.3f}")
plt.tight_layout()
fig.savefig(run_dir / "results.png", dpi=150)
""",
    ),
    (
        "code",
        """
if DATASET in ("bean", "grade"):
    onnx_path = public.export_onnx(run_dir / "best.pt", run_dir / DATASET)
    print("Copy", onnx_path, "and", onnx_path.with_suffix(".json"), "to the repository's models/ folder, then deploy.")
""",
    ),
    (
        "markdown",
        """
## Try your own bean photos
Upload one or more photos of a **single bean** each, framed like the dataset images. A tray photo with many beans will give a meaningless answer.
""",
    ),
    (
        "code",
        """
import io

from google.colab import files

model = public.PublicModel(run_dir / "best.pt", device="cuda" if torch.cuda.is_available() else "cpu")
uploads = files.upload()
images = [Image.open(io.BytesIO(data)) for data in uploads.values()]
for name, probs in zip(uploads, model(images), strict=True):
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    print(name, " · ".join(f"{label} {p:.1%}" for label, p in ranked))
""",
    ),
]


def main() -> None:
    cells = []
    for i, (kind, text) in enumerate(CELLS, start=1):
        cell = {"cell_type": kind, "id": f"public-{i}", "metadata": {}, "source": text.strip().splitlines(True)}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = Path(__file__).resolve().parent.parent / "notebooks" / "BeanTrace-public-datasets.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print("Wrote", out)


if __name__ == "__main__":
    main()
