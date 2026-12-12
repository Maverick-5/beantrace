# BeanTrace

Phone-assisted green-bean defect inspection and QR-linked lot records for a single roastery. The transfer project tests what a phone camera can identify on new deliveries. An inspection reports the beans visible in one tray and preserves the roaster’s own assessment.

## Roastery workspace

Use **Explore sample lots** on the sign-in page to try the register and printable reports. The read-only demo at /demo uses fictional Sri Lankan deliveries. Its QR codes open sample reports. It has no access to private lots or photos.

- **Open or create lot** starts a delivery record. Inspectors can add origin, supplier, variety, process, weight in kilograms and the received date. These fields are optional. Each save records a new revision with its author and time. Deleting the lot removes its revisions.
- **Awaiting review** finds lots with drafts. Resume a single draft directly or choose from multiple drafts on the lot page. **Quality flags** finds lots whose latest harvesting or roasting label is poor or reject. **Both stages** means both labels exist. A lot can appear in several groups.
- Search by lot ID, supplier or origin. Grade filters match the latest label in either area. **Ungraded** means neither area has a label. Counts above the list refer to the entire register. The CSV contains just the visible lots in the selected order, including delivery details. Search and export run in the browser.
- **Lot report** shows delivery details, both latest labels, inspection history, reviewer notes and a QR code that reopens the lot. Review the contents before sharing a PDF. Reports include internal notes and reviewer usernames. Scanning a real lot QR on the hosted deployment requires sign-in.

Delivery details use the existing key store. There is no database migration and no change to the training export or Drive sync. Those exports do not back up the new delivery fields.

## Hosted intake

The hosted app runs as a container on Google Cloud Run with its records in a private Cloudflare R2 bucket. It moved off Vercel when the Hobby plan's Blob limits blocked the store; see [hosting](docs/hosting.md) for the deployment and the record migration.

[Model roadmap](docs/model-roadmap.md) · [Dataset directory](docs/datasets.md) · [Hosting, Google Drive and Colab setup](docs/hosting.md) · [Training notebook](notebooks/BeanTrace.ipynb) · [Public-dataset notebook](notebooks/BeanTrace-public-datasets.ipynb).

## Run the intake app

Use Python 3.10 or newer. From the repo root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
beantrace-intake
```

Open **http://127.0.0.1:8765**. Enter a delivery lot ID, choose Harvesting or Roasting, take or select a tray photo, confirm or change the model's lot label and save. Open the lot’s QR image to print its label. Scanning it opens the same lot and its inspection history. A draft can be reopened from that history. Saved reviews retain the original image bytes, model suggestions, the model's and the reviewer's lot labels, any bean labels and missed count, and the reviewer's assessment.

### Capture from a phone

Inspectors open **Capture** (the camera button in the phone's bottom tab bar, or the link in the header). They take a photo with the phone's camera, or choose one from the device, then pick a recorded lot from the list or type a new lot ID, which creates the lot. After choosing Harvesting or Roasting, **Upload and find beans** opens the lot-label review. The lot is opened or created first (`POST /capture/lot`), and the photo then goes to that lot's usual upload route, in 1 MiB parts on the hosted app. The page remembers the last six lots used on that phone as one-tap shortcuts.

On phones the header shrinks to the brand and an avatar with the person's initials, and navigation moves to a bottom tab bar: Lots, Capture, Users (admins) and Account. Sign out is on the Account page.

### Your account

Everyone signed in can edit their name, job title, email, phone and the area they usually inspect at **/account** (the avatar or name in the header). The preferred area is pre-selected on the capture page. Admins see job titles and contact details on the Users page. Each save is kept as a new record, like other account changes; the username and role stay with admins.

### Lot labels

The main record of a lot is one overall quality label per inspection, in both areas: **excellent**, **good**, **fair**, **poor** or **reject**. Each area describes the labels in its own terms (defects in green beans for harvesting, roast evenness and quakers for roasting). The lot register shows each lot's latest harvesting and roasting label, the lot page shows them on the area cards, and each inspection in the history carries its label.

The bean model gives each tray its own lot label from the share of its confident calls that look defective (up to 3 % excellent, 8 % good, 15 % fair, 30 % poor, above that reject; unsure calls are left out). The review page shows that assessment and its basis, and pre-selects the model's label. With fewer than 10 confident calls, or more unsure than confident ones, it is marked low-confidence. The model gives no label when the photo fails its check, no bean model is running, the tray mixes green and roasted beans or no call is confident; the reviewer then chooses.

The reviewer confirms the model's label or picks another. Changing it requires the reviewer's own written assessment; confirming does not. Both labels are stored (`quality` is the reviewer's final label, `model_quality` the model's), and the saved inspection, the lot page and the history say whether the reviewer confirmed or changed the model's label.

Labelling single beans is optional and sits in a collapsed **Label single beans** section. Bean labels and the missed count are saved only when the inspector ticks *Save a label for every crop*; then every crop and the missed count are required, as before. Model pre-selections in that section are not saved on their own. Only inspections with bean labels add rows to the training export. `trays.csv` has `quality` and `model_quality` columns, and hosted reviews store both in `review.json`, with `labels` of `null` for unlabelled crops. Inspections saved before lot labels show "No lot label".

### Photo check

The cropper first looks for the plain, light sheet the beans lie on and searches only that sheet, so the table, a sample bag over the corner or the photo's edge never become crops. It takes the sheet's colour and texture (paper towel embossing, tray grain) from the bare sheet around the beans.

Before any model runs, intake checks the photo. It asks for a retake, and runs no model, when there is no light sheet, no beans, far fewer crops than beans on the sheet, or most beans touching. The inspector can still label the crops by hand. The check is stored with each inspection (`tray_check` in the hosted manifest and the local database).

Intake starts in manual labelling mode. For suggestions, install `pip install -e ".[train]"` and start with `beantrace-intake --checkpoint runs/cnn/label_mobilenetv3_large_100/best.pt`. Use a trusted, locally trained defect checkpoint. The model version travels with each inspection.

To show advisory grades from a USK-Coffee model next to each crop, add `--grade-checkpoint BeanTrace/models/grade-…/grade_mobilenetv3_large_100/best.pt` (copied from Drive). The review page then shows the grade call and confidence for every crop, a tray tally, and a red border on crops called `defect`. Grades never pre-select a label. The reviewer still picks one of the defect labels, so the reviewed labels stay independent of the grade model. Grade calls and the grade model version are stored with the inspection and exported as `grade`, `grade_p` and `grade_model` columns for comparison with the reviewed labels. Databases created before this change are upgraded in place when intake starts.

### Accounts and roles

With `BEANTRACE_PASSWORD` set, people request an account at **/signup** and an admin approves it at **/admin/users**.

| Role | Can |
| --- | --- |
| viewer | Read the lot register, lots, tray photos and saved inspections |
| inspector | Also create lots, upload trays and save reviews, including corrections to model suggestions |
| admin | Also approve or reject sign-ups, change roles and disable accounts |

The operator login (`roaster` with `BEANTRACE_PASSWORD`) is the built-in admin that approves the first accounts. The Drive sync and Apps Script keep using it. Role changes and disabling take effect on the person's next request. Every sign-up and decision is stored append-only with who made it and when. Saved inspections record the reviewer, and the review page marks labels that differ from the model's suggestion as corrected. People change their password from their account page (their name or avatar in the header). An admin can **Reset password** on the Users page: it shows a one-time temporary password, signs out that account's devices and makes the person choose a new password at their next sign-in. Changing a password signs out the account's other devices. The operator password changes only in the deployment settings.

Five wrong passwords for one username, or 30 from one address, block further attempts for 15 minutes. A correct sign-in clears the username's count. One address can send five sign-up requests per 15 minutes.

Set `BEANTRACE_SESSION_KEY` locally to keep phone sign-ins across restarts. Without `BEANTRACE_PASSWORD`, the local app on `127.0.0.1` stays in single-operator mode with no sign-in.

### Use a phone

On a private pilot network, set `BEANTRACE_PASSWORD` and run `beantrace-intake --host 0.0.0.0`. Open the computer’s **LAN address** on the phone (for example, `http://192.168.1.20:8765`), sign in, and generate the QR there. Keep the hostname and port stable for printed labels. Plain HTTP is suitable for a trusted-network demo with synthetic photos. Use an HTTPS endpoint or a private encrypted tunnel before collecting partner material.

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
| `src/beantrace/public.py` | Trains roast-level and bean-grade models on public datasets (`beantrace-public`) |
| `src/beantrace/metrics.py` | Accuracy, macro F1, Cohen's kappa, confusion matrix |
| `src/beantrace/grade.py` | Summarises the reviewed labels for one tray and gives the model's lot label from its calls |
| `src/beantrace/classes.py` | Label set and SCA defect weights |
| `scripts/make_synthetic.py` | Fake bean photos for testing the pipeline only |
| `scripts/make_public_notebook.py` | Regenerates the public-dataset Colab notebook |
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

### Separate areas for harvesting and roasting

The solution separates harvesting from roasting. Each area has its own uploads, labels, model classes and history, so a roasted tray is not judged by green-bean rules or the other way round. The lot and its QR are shared.

| Area | Covers | Model today |
| --- | --- | --- |
| Harvesting | Picked cherries and the green beans that come from them | Green beans: the four green classes of the shared bean check. Cherry ripeness: none yet |
| Roasting | Roasted batches | The six roasted classes of the shared bean check. Roast level: none yet |

The inspector opens a lot and picks Harvesting or Roasting before uploading. Both areas still run the one shared model, `models/bean.onnx`, limited to the area's classes. When most of the model's probability lies in the other area, the crop gets no call and the review page says so. Probabilities are not rescaled to the area. Labels from the other area are rejected on save. A `--checkpoint` defect model advises in harvesting only. Inspections from before areas existed stay on the lot page with every label. Exports carry an `area` column; filter on it before training, because `beantrace-baseline` and `beantrace-train` do not. See the [model roadmap](docs/model-roadmap.md).

### Good/defect bean check (green and roasted)

When a photo passes the check above, both apps run one bean model on every crop, limited to the classes of the area the inspector picked. It calls the bean **good**, **defect** or **unsure** with its confidence and, for roasted beans, names the defect (quaker, fragment, under-roasted, burnt, insect or mould). The review page shows a tray tally and the bean stage. A call of 80 % or more pre-selects the matching label: normal in harvesting; normal, quaker, burnt, under-roasted or broken in roasting. The inspector chooses the type for other defects and checks the unsure ones. Labels that differ from the model's call are marked corrected after saving. The model is `models/bean.onnx` and runs through OpenCV, so the hosted app needs no PyTorch. Pass `--no-grade-model` to the local app to hide it.

It is a ConvNeXt-Nano (pretrained on ImageNet-12k) trained on 1,211 green-bean photos (a Kaggle subset of USK-Coffee) and 2,786 roasted-bean photos (Roasted Coffee Defect Dataset). Each bean is cropped onto white as intake crops it, with and without its shadow. Training also shows each bean as a phone might capture it: JPEG compression, blur, sensor noise, warm or cool light, and fewer pixels from further away. Light-colour changes stay within about 12 %, because colour is the main defect signal. It replaced a MobileNetV3 that scored as well on clean photos but failed on phone-like ones.

The checks below place 599 held-out test beans on synthetic trays, alter the tray photo, and run the cropper and model as the app does. Figures are good-vs-defect calls that were right.

| Check | Previous MobileNetV3 | ConvNeXt-Nano (live) |
| --- | --- | --- |
| Held-out test accuracy, 10 classes (600 beans) | 96.0 % (macro F1 0.93) | 95.0 % (macro F1 0.89) |
| Clean tray photo | 98.2 % | 97.8 % |
| Strong JPEG compression | 83.0 % | 96.5 % |
| Slight blur | 84.5 % | 97.0 % |
| Warm lamp light | 68.1 % | 96.5 % |
| Sensor noise | 62.8 % | 97.3 % |
| Phone further away | 92.2 % | 96.7 % |
| Mix of the above | 62.1 % | 92.7 % |
| Mix: good beans flagged as defect | 65.2 % | 8.4 % |
| Mix: green vs roasted correct | 91.0 % | 100 % |

These are public-dataset numbers for beans spread apart, not the roastery's own beans and phone. Burnt and insect/mould beans have only about 50 training photos each and are the least reliable; the new model sends more of them to another defect type (still flagged as defect) than the old one did. Partner-labelled deliveries are still needed to measure the model properly. The green part of the training data is non-commercial (USK-Coffee).

When more than a quarter of the bean area is in touching clumps, the review page warns that crops and calls are unreliable. The cropper splits a blob only when it is pinched or clearly larger than a typical bean, so long single beans are not cut in two.

Retrain with `beantrace-public train --dataset bean --data <green dataset> --roasted-data <roasted dataset> --config configs/bean.yaml` (or the Colab notebook), then `beantrace-public export --checkpoint <run>/best.pt --out models/bean` and deploy.

### Deleting lots and inspections

Admins see **Delete this lot…** at the bottom of a lot page and **Delete this inspection…** at the bottom of an inspection. A confirmation page explains what goes. Deleting removes the photos, crops, labels and notes for good, keeps a record of what was deleted and by whom, and leaves copies already synced to Google Drive alone.

### Public datasets

Two public single-bean datasets can train separate models before partner photos exist. Neither one uses the BeanTrace defect classes, so the intake app refuses their checkpoints.

| Dataset | Target | Classes | Licence |
| --- | --- | --- | --- |
| [Kaggle Coffee Bean Dataset Resized (224 × 224)](https://www.kaggle.com/datasets/gpiosenka/coffee-bean-dataset-resized-224-x-224) | `roast` | green, light, medium, dark | CC BY-SA 4.0 |
| [USK-Coffee](https://coffee.comvislab-usk.org/) | `grade` | premium, peaberry, longberry, defect | CC BY-NC-SA 4.0 |

Run [the public-dataset notebook](notebooks/BeanTrace-public-datasets.ipynb) on Colab. It caches the dataset zip under `BeanTrace/datasets` and writes each run under `BeanTrace/models` in Drive. Locally, on an extracted copy:

```bash
beantrace-public train --dataset roast --data path/to/coffee-bean-dataset
beantrace-public predict --checkpoint runs/public/roast_mobilenetv3_large_100/best.pt bean.png
```

The loader accepts `train/`, `val/` (or `valid/`) and `test/` folders with one subfolder per class at any depth. When a dataset has no validation folder, it holds out a stratified 15 % of training images. These datasets have no lot IDs, so their test scores do not measure new deliveries. In the roast set, each roast degree also comes from a different origin, so a model can partly learn the origin. The USK-Coffee licence rules out commercial use of models trained on it unless the authors agree otherwise.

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
