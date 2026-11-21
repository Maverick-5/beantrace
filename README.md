# BeanTrace

Phone-camera grading and lot traceability for coffee, from harvester to roaster.

Transfer-programme project (Coventry University BSc Computer Science with AI, via NIBM), built with a partner roastery. This repo holds the code for the transfer phase: cropping single beans from rig photos, a defect and species classifier, a hand-made-feature baseline, and SCA-style grading. The app and the multi-stage traceability layer come later.

## What's here

| Path | What it does |
| --- | --- |
| `src/beantrace/segment.py` | Finds every bean in a rig photo and saves one crop per bean (`beantrace-crop`) |
| `src/beantrace/dataset.py` | Reads `labels.csv`, makes train/val/test splits **by lot** so no lot leaks into the test set |
| `src/beantrace/features.py` | Colour and shape features for the baseline |
| `src/beantrace/baseline.py` | Random-forest baseline (`beantrace-baseline`) |
| `src/beantrace/train.py` | Fine-tunes a pretrained CNN via `timm` (`beantrace-train`) |
| `src/beantrace/metrics.py` | Accuracy, macro F1, Cohen's kappa, confusion matrix |
| `src/beantrace/grade.py` | Turns per-bean labels into a full-defect count and a grade |
| `src/beantrace/classes.py` | Label set and SCA defect weights |
| `scripts/make_synthetic.py` | Fake bean photos for testing the pipeline only |
| `configs/default.yaml` | Training defaults |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train,dev]"
pytest -q
```

## Workflow

1. **Photograph** beans on the rig (below), one folder per lot: `data/photos/<lot_id>/`.
2. **Crop** single beans:
   ```bash
   beantrace-crop data/photos/* --out data/crops
   ```
   Check a few crops by eye. If pale beans are missed or shadows are picked up, adjust lighting first, then `min_diff` in `segment.foreground_mask`.
3. **Label** each crop in `data/labels.csv` (`path,label,species,lot_id`). Labels must be names from `classes.py`. Have the partner check a random sample and record how often you agree.
4. **Baseline:**
   ```bash
   beantrace-baseline --labels data/labels.csv --out runs/baseline
   ```
5. **CNN** (run on Google Colab with a GPU):
   ```bash
   beantrace-train --config configs/default.yaml --labels data/labels.csv
   beantrace-train --config configs/default.yaml --labels data/labels.csv --model efficientnet_b0
   beantrace-train --config configs/default.yaml --labels data/labels.csv --target species
   ```
   Each run writes `best.pt`, `history.json` and `val_metrics.json` / `test_metrics.json` under `runs/cnn/`.

Macro F1 is the headline metric. Defect beans are rare, so plain accuracy flatters a model that calls everything "normal".

### On Colab

```python
!git clone https://github.com/Maverick-5/beantrace.git && cd beantrace && pip install -q -e ".[train]"
from google.colab import drive; drive.mount('/content/drive')
# Keep photos and labels.csv in Drive, not in git:
!beantrace-train --config configs/default.yaml --labels /content/drive/MyDrive/beantrace/data/labels.csv
```

A private repo needs a GitHub token to clone on Colab.

## Photo rig

Consistency matters more than camera quality.

- Matte, plain light background (white or light grey card).
- Diffuse light from two sides, no direct sun, no flash.
- Phone fixed at the same height every time, straight down.
- About 50 beans per photo, spread out so they don't touch.
- A coin in one corner for scale (size features later).
- Leave a clear border of background around the edge: the cropper measures the background colour there.

## Data and ownership

Photos and labels are **not** committed (see `.gitignore` and `data/README.md`). They come from the partner roastery.

No open-source licence is set yet. Ownership of code and data is to be agreed in writing with the partner before this is made public.

## Status

- [x] Bean cropping, lot-safe splits, baseline, CNN training, metrics, grading
- [x] Tests and CI on synthetic data
- [ ] First real photos from the partner roastery
- [ ] Labelled dataset and first real results
- [ ] Minimal app: photo, grade, save to a QR lot ID
