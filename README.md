# BeanTrace

Phone-assisted green-bean defect inspection and QR-linked lot records for a single roastery. The transfer project tests what a phone camera can identify on new deliveries. An inspection reports the beans visible in one tray and preserves the roaster’s own assessment.

## Hosted intake

[Hosting, Google Drive and Colab setup](docs/hosting.md) · [Training notebook](notebooks/BeanTrace.ipynb).

## Run the intake app

Use Python 3.10 or newer. From the repo root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
beantrace-intake
```

Open **http://127.0.0.1:8765**. Enter a delivery lot ID, take or select a tray photo, check the numbered crops, record missed beans and save. Open the lot’s QR image to print its label. Scanning it opens the same lot and its inspection history. A draft can be reopened from that history. Saved reviews retain the original image bytes, model suggestions, reviewed labels, missed count and the roaster’s note.

Intake starts in manual labelling mode. For suggestions, install `pip install -e ".[train]"` and start with `beantrace-intake --checkpoint runs/cnn/label_mobilenetv3_large_100/best.pt`. Use a trusted, locally trained defect checkpoint. The model version travels with each inspection.

### Use a phone

On a private pilot network, set `BEANTRACE_PASSWORD` and run `beantrace-intake --host 0.0.0.0`. Open the computer’s **LAN address** on the phone (for example, `http://192.168.1.20:8765`), sign in as `roaster`, and generate the QR there. Keep the hostname and port stable for printed labels. Plain HTTP is suitable for a trusted-network demo with synthetic photos. Use an HTTPS endpoint or a private encrypted tunnel before collecting partner material. The pilot has a single shared operator account.

The SQLite file at `data/intake.sqlite3` holds the evidence. Keep it private and include it in the roastery’s backups. To export completed reviews into a **new** directory:

```bash
beantrace-export --out data/pilot-export
beantrace-baseline --labels data/pilot-export/labels.csv --out runs/pilot-baseline
```

The export supplies reviewed crops with lot IDs and a tray-level CSV for missed and rejected detections. Training needs multiple independent lots. Uncertain labels stay in the inspection and are excluded from classifier training. Human corrections to visible suggestions can supply training examples. Collect evaluation labels independently with suggestions hidden. See the [transfer proposal](docs/transfer-proposal.md) for the study design.

## What's here

| Path | What it does |
| --- | --- |
| `src/beantrace/segment.py` | Detects candidate beans in a rig photo and saves one crop per bean (`beantrace-crop`) |
| `src/beantrace/dataset.py` | Reads `labels.csv`, makes train/val/test splits **by lot** so no lot leaks into the test set |
| `src/beantrace/features.py` | Colour and shape features for the baseline |
| `src/beantrace/baseline.py` | Random-forest baseline (`beantrace-baseline`) |
| `src/beantrace/train.py` | Fine-tunes a pretrained CNN via `timm` (`beantrace-train`) |
| `src/beantrace/metrics.py` | Accuracy, macro F1, Cohen's kappa, confusion matrix |
| `src/beantrace/grade.py` | Summarises the actual reviewed labels for one tray |
| `src/beantrace/classes.py` | Label set and SCA defect weights |
| `scripts/make_synthetic.py` | Fake bean photos for testing the pipeline only |
| `configs/default.yaml` | Training defaults |

## Training and test setup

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
3. **Label** each crop in `data/labels.csv` (`path,label,species,lot_id`). Defect labels must be names from `classes.py`. Leave `species` empty when unknown. Have the partner check a random sample and record how often you agree.
4. **Baseline:**
   ```bash
   beantrace-baseline --labels data/labels.csv --out runs/baseline
   ```
5. **CNN** (run on Google Colab with a GPU):
   ```bash
   beantrace-train --config configs/default.yaml --labels data/labels.csv
   beantrace-train --config configs/default.yaml --labels data/labels.csv --model efficientnet_b0
   ```
   Each run writes `best.pt`, `history.json` and `val_metrics.json` / `test_metrics.json` under `runs/cnn/`.

Macro F1 is the headline metric. Defect beans are rare, so plain accuracy flatters a model that calls everything "normal".

### On Colab

```python
!git clone https://github.com/Maverick-5/beantrace.git
%cd beantrace
%pip install -q -e ".[train]"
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
- Keep coins and other reference objects outside the crop area to avoid false detections.
- Leave a clear border of background around the edge: the cropper measures the background colour there.

## Data and ownership

Photos and labels are **not** committed (see `.gitignore` and `data/README.md`). They come from the partner roastery.

No open-source licence is set yet. Ownership of code and data is to be agreed in writing with the partner before this is made public.

## Status

Implemented: tray inspection, QR lookup, persistent lot history, review export, lot-wise training and synthetic regression tests. Field evidence pending: partner-labelled deliveries, independent test labels, model selection and real-phone timing. Species prediction is optional and requires species-verified lots of both types across all splits. Multi-stage traceability and roast assessment are final-year candidates.
