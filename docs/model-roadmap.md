# Model roadmap

This plan covers every dataset in [datasets.md](datasets.md). It says what each one is for, how it fits BeanTrace's chain from harvester to roaster, what has to change in the code and the apps, and how to tell whether a step worked. Nothing here is trained yet. The models in production today are described first.

## Where the models stand (November 2026)

| Model | File | Classes | Trained on | Result |
| --- | --- | --- | --- | --- |
| Bean check (green and roasted) | `models/bean.onnx` | green premium, peaberry, longberry, defect; roasted normal, quaker, fragment, under-roasted, burnt, insect or mould | USK-Coffee Kaggle subset (1,211) and Roasted Coffee Defect Dataset (2,786) | ConvNeXt-Nano: 95.0 % on 600 held-out beans; 92.7 % good-vs-defect on phone-like tray photos (MobileNetV3 was 62 %) |
| SCA defect model (`beantrace-train`) | none yet | the nine BeanTrace defect labels | needs partner-labelled lots | not trained |

Both apps crop each bean with the intake cropper, run the bean check through OpenCV (no PyTorch on Vercel) and show good, defect or unsure. The bean check is about 60 MB. The hosted app's function budget leaves room for roughly one more model of that size, or several MobileNetV3-sized ones (about 17 MB), next to OpenCV.

## Separate harvesting and roasting areas

The two areas are kept apart in the app and the record, but not yet in the models. Harvesting covers picked cherries and green beans (the first two stages below). Roasting covers roasted batches (the third). Status: steps 1 and 2 are built, steps 3 and 4 are planned. One ConvNeXt-Nano serves both green and roasted beans, and no harvest (cherry) model exists.

1. Built: each inspection records the area the inspector chose before upload. Older inspections stay unassigned.
2. Built: only that area's labels are shown and accepted, and the shared model is limited to that area's classes: SCA green defects for harvesting, roast defects for roasting.
3. Replace the shared bean check with one green model and one roasted model, each tested on held-out partner photos. Filter training exports by their `area` column.
4. Add the cherry ripeness detector (phase 4) and roast level (phase 1) inside their own areas.

Done when a tray cannot receive a label or call from the other area, and each area reports its own test results.

## Chain stages and the datasets that serve them

| Stage in the lot record | Question at the hand-off | Datasets |
| --- | --- | --- |
| Harvest (harvester) | How ripe was the picked cherry? | Dataset Coffee Cherry, Coffee Fruit Maturity, Cherry Coffe Bean Dataset (Zenodo), Coffee Cherry Object Detection (Roboflow) |
| Green beans (collector or processor, roastery intake) | Which species? Which grade? Which SCA defects? | BIJI KOPI v10, Coffee Bean Grading Dataset, USK-COFFEE, Coffee Green Bean with 17 Defects, Liberica captures |
| Roasting (roaster) | Which roast level? Any burnt or under-developed beans? | Coffee Bean Dataset v1 and its 224 × 224 copy, RoastedCoffeeDefectDataset, Bunnah, Coffee Bean Roast, AS7265X multispectral, Coffee Roast Profiles |
| Lot record | Origin, variety, process, altitude, cupping | Coffee Quality Database (CQI) |

## Licences and what they allow

Check each licence again before a commercial release. A model trained on non-commercial data inherits that limit in practice.

| Dataset | Licence | Commercial use | Note |
| --- | --- | --- | --- |
| Dataset Coffee Cherry (Kaggle) | ODbL | Yes, with share-alike for the database | 1.9 GB |
| Coffee Fruit Maturity (Kaggle) | CC BY-NC 4.0 | No | 52 MB |
| Cherry Coffe Bean Dataset (Zenodo 14271151) | CC BY 4.0 | Yes, with attribution | four zips, 223 MB |
| Coffee Cherry Object Detection (Roboflow) | per project page | Check | Roboflow export needs an API key |
| Coffee Bean Dataset v1 / 224 × 224 (Kaggle) | CC BY-SA 4.0 | Yes, share-alike | 155 MB resized |
| RoastedCoffeeDefectDataset (GitHub) | Apache 2.0 | Yes | in use |
| Bunnah (Roboflow) | per project page | Check | detection boxes |
| Coffee Bean Roast (Roboflow) | CC BY 4.0 | Yes | 1,741 images |
| AS7265X multispectral (Mendeley) | per record | Check | needs the AS7265X sensor at inference |
| Coffee Roast Profiles (Hugging Face) | per card | Check | time series, not images |
| BIJI KOPI v10 (Ultralytics) | per project page | Check | likely needs an Ultralytics account |
| Coffee Bean Grading Dataset (Hugging Face) | MIT | Yes | 3,877 high-resolution images |
| USK-COFFEE (GitHub / Kaggle) | CC BY-NC-SA 4.0 at source | No | Kaggle copy says Apache 2.0, source says non-commercial; in use |
| Coffee Green Bean with 17 Defects (Kaggle) | Unknown | Ask the authors | 80 MB |
| Coffee Quality Database (Kaggle) | ODbL | Yes, share-alike | 1.3 MB tabular |

## Phase 1: roast spectrum (roaster stage)

Goal: a roast level for every roasted tray, from green through light, medium and dark to burnt, kept separate from the per-bean defect check.

Data:
- Coffee Bean Dataset v1 (original 3024 × 3032 photos) or its 224 × 224 copy: green, light, medium, dark, 1,200 each.
- RoastedCoffeeDefectDataset: the `burnt` and `under` beans extend both ends of the scale.
- Coffee Bean Roast (Roboflow, 1,741): other cameras and lighting.
- Bunnah (Roboflow): green, normal, burnt and broken boxes on multi-bean trays, for testing on realistic trays.

Risk: in v1 each roast level comes from one origin (Laos for green and light, Doi Chaang for medium, Brazil for dark), so a model can learn bean shape instead of colour. Counter it by training on single-bean crops from several sources, holding out whole sources for testing, using colour-preserving augmentation only (no hue jitter, mild brightness) and adding CIE L\*a\*b\* colour statistics of the bean pixels as a second input or a check.

Build:
1. Register `roast_v1`, `roast_roboflow` and `bunnah` in `public.py` with loaders and label maps (`burnt` and `under` from the defect set become the ends of the scale).
2. Add a `roast` target with six ordered levels: green, light, medium, dark, very dark, burnt.
3. Report the tray's roast level as the median of bean calls, and show the spread (how many beans differ by two or more levels).
4. Export `models/roast.onnx` and show the level on the review page for roasted trays only.

Done when the model reaches macro F1 ≥ 0.85 on a held-out source it never saw in training, and when tray-level roast calls match a roaster's judgement on ten partner batches.

Later: AS7265X readings give Agtron values for roasters with that sensor; Coffee Roast Profiles link the drop temperature and development time ratio to the visual roast level in the lot record.

## Phase 2: green SCA defects (intake stage)

Goal: the defect model the intake app was built for. It pre-selects the exact SCA defect for each green bean, so the inspector only corrects.

Data:
- Coffee Green Bean with 17 Defects (500 × 500): broken, cut, dry cherry, fade, floater, full black, full sour, fungus damage, husk, immature, parchment, partial black, partial sour, severe insect, shell, slight insect, withered.
- USK-COFFEE premium, peaberry and longberry as the sound-bean class.
- Partner-labelled crops from intake exports for fine-tuning and for the only test that counts: new lots from the roastery.

Label map to BeanTrace classes (extend `classes.py` for the rest, with SCA weights):

| 17-defect class | BeanTrace label |
| --- | --- |
| Full Black | full_black |
| Partial Black | partial_black |
| Full Sour | full_sour |
| Partial Sour | partial_sour |
| Severe Insect Damage | severe_insect |
| Slight Insect Damage | slight_insect |
| Broken, Cut | broken |
| Immature, Withered | immature |
| Dry Cherry, Fungus Damage, Floater, Husk, Parchment, Shell, Fade | new labels: dry_cherry, fungus, floater, husk, parchment, shell, faded |

Risk: the defect photos and the USK sound beans come from different rigs, so a model can separate them by background. Isolate every bean onto white (as the bean check does) and test on mixed trays.

Build: register the dataset, add the new labels, train the `label` target with lot-held-out splits once partner data exists, export `models/defect.onnx`, and load it as the intake `predictor` in both apps. Clear the licence with the dataset authors before release.

Done when macro F1 ≥ 0.80 on partner lots held out by delivery, with inspector agreement measured as in the transfer proposal.

## Phase 3: species and grading (green stage)

Goal: species per tray (Arabica, Robusta, Excelsa, Liberica) and a quality grade, stored on the lot.

Data:
- BIJI KOPI v10: Arabica, Robusta and Excelsa with per-bean masks on plain surfaces.
- Coffee Bean Grading Dataset (Coorg, India): four pre-roast grades with polygons.
- USK-COFFEE: Arabica shape types (in use).
- Liberica: capture 200 to 300 overhead photos at a partner, plus Roboflow sets tagged `liberica`. Liberica beans are larger and more asymmetric, so a fine-tuned backbone should separate them with few samples.
- CQI: species, variety and origin fields to check that the lot record captures what graders record.

Build: a `species` target on bean crops (the existing `species` field in `labels.csv` already supports it for partner data); a tray-level species vote with a "mixed lot" flag; grade mapping from the Coorg grades to the app's summary. Export `models/species.onnx`.

Done when species accuracy ≥ 0.95 on held-out sources for Arabica vs Robusta, with Excelsa and Liberica reported separately until enough examples exist.

## Phase 4: harvest ripeness (harvester stage)

Goal: a harvest hand-off record with the share of unripe, semi-ripe, ripe, overripe and dry cherries in a picked batch.

Data:
- Dataset Coffee Cherry (1,000 plantation images, YOLO boxes, 1.9 GB): unripe, half-ripe, ripe.
- Coffee Fruit Maturity (859 images, 11,044 masks): adds overripe, semi-dry and dry. Heavily unripe, so use class weights or focal loss. Non-commercial.
- Cherry Coffe Bean Dataset (Zenodo): natural and controlled lighting for robustness tests.
- Coffee Cherry Object Detection (Roboflow): extra ripe, semi-ripe and overripe boxes.

This is a detector, not a crop classifier: cherries on branches or in a picking basket overlap, so the intake cropper does not apply. Train a small YOLO model (nano size), export it to ONNX and run it through OpenCV's DNN module, which handles YOLO outputs. Add a harvest stage to the lot record: photo of the picked batch, counts per ripeness class, and the harvester's details from the final-year traceability plan.

Done when per-class recall ≥ 0.85 for ripe and unripe on held-out farms, and when batch ripeness shares match a hand count within 10 points on twenty partner batches.

## Phase 5: lot data and sensors

- CQI: map its fields (country, region, altitude, variety, processing, moisture, colour, defects, cupping scores) to the lot record; use it to model the link between recorded defects and cupping scores.
- AS7265X multispectral: an optional Agtron reading for roasters with the sensor, stored next to the visual roast level.
- Coffee Roast Profiles: attach roast-curve summaries to roasted lots.

## Engineering that every phase needs

- Dataset registry: every source above gets an entry in `public.py` with its licence, download method (Kaggle, Zenodo, GitHub zip or a manual download into the Drive `datasets` folder) and a label map. Datasets stay out of git.
- One crop recipe: isolate each bean or cherry onto white with and without its shadow, as `isolate_samples` does today, so training matches what the apps see.
- Honest splits: hold out by source, farm or lot wherever the data allows; report exact duplicates between splits (`duplicate_report`).
- Tray tests: extend the synthetic tray check (held-out beans placed on a tray, picked by `find_beans`) to each new model, then replace it with partner trays as they arrive.
- Model files: `models/<name>.onnx` plus `<name>.json` (classes, version, image size); the apps load whichever exist. Keep the hosted bundle under Vercel's function limit by quantising to 8-bit if needed.
- Colab: each phase gets a notebook section that caches its dataset in Drive and exports the ONNX file.

## Order and rough effort

| Phase | Depends on | Rough effort |
| --- | --- | --- |
| 1 Roast spectrum | public data only | 2 to 3 days |
| 2 Green SCA defects | licence answer; partner lots for the real test | 3 to 5 days, then fine-tuning as lots arrive |
| 3 Species and grading | Ultralytics access; Liberica captures | 3 to 4 days plus capture time |
| 4 Harvest ripeness | 2 GB download; harvest stage in the app | 1 to 2 weeks |
| 5 Lot data and sensors | sensor hardware for AS7265X | as needed |
