# BeanTrace \- Recommended Coffee Bean Analysis Datasets

A curated directory of publicly available datasets covering the full coffee bean lifecycle:

1. **Harvesting (Cherry Ripeness):** Green (unripe) to yellow (semi-ripe), red (ripe), overripe, and dry cherries.  
2. **Roasting (Browns to Burnt):** Unroasted green through light, medium, dark, and burnt/over-roasted beans, plus Agtron spectral and roast-curve telemetry.  
3. **Species, Varieties & Grading:** Visual and tabular datasets spanning Arabica, Robusta, Excelsa, Liberica, and green-bean defects.

---

## 1\. Harvesting \- Coffee Cherry Ripeness (Green to Red / Overripe)

| Dataset | Platform & License | Task & Size | Classes Covered | Best Use Case & Notes |
| :---- | :---- | :---- | :---- | :---- |
| [Coffee Fruit Maturity](https://www.kaggle.com/datasets/cienciacafeto/coffee-fruit-maturity) | Kaggle | Instance segmentation \- 859 images, 11,044 masks (70/20/10 split) | `unripe` (8,207), `ripe` (1,428), `semi_dry` (874), `dry` (301), `overripe` (234) (*C. arabica* on-plant) | Field-level segmentation and yield counting in natural backgrounds. Heavily skewed toward `unripe`, so apply class weighting or focal loss. |
| [Dataset Coffee Cherry](https://www.kaggle.com/datasets/harisyunanda/dataset-coffee-cherry) | Kaggle | Object detection \- 1,000 plantation images (YOLO bounding boxes) | Unripe (Green), Half-Ripe (Yellow), Ripe (Red) | Real-time harvest detection (YOLOv8/YOLOv11) on mobile or edge devices in natural lighting. |
| [Cherry Coffe Bean Dataset](https://zenodo.org/records/14271151) | Zenodo (CC BY 4.0) | Classification \- 1,211 video-extracted records \+ 945 images (\~222.7 MB across 4 zips) | Ripening stages captured in both natural and controlled lighting | Cross-lighting robustness testing. Includes companion Python code at [VictorPintoUnicomfacauca/Dataset\_Coffee\_Bean](https://github.com/VictorPintoUnicomfacauca/Dataset_Coffee_Bean). |
| [Coffee Cherry Object Detection](https://universe.roboflow.com/uniproyectos/coffee-cherry-0ig00-owzky) | Roboflow Universe | Object detection (YOLO / COCO / Pascal VOC export) | Ripe, Semi-ripe, Overripe | Fast export and augmentation for object detectors. |

---

## 2\. Roasting \- Browns to Burnt (and Agtron / Telemetry)

No single public image dataset cleanly spans every roast shade from cinnamon/light brown all the way to burnt. The most effective strategy is pairing a balanced 4-level roast dataset with a roasted defect dataset that explicitly labels `burnt` and `under` (under-roasted) beans.

| Dataset | Platform & License | Task & Size | Classes / Features | Best Use Case & Notes |
| :---- | :---- | :---- | :---- | :---- |
| [Coffee Bean Dataset v1](https://www.kaggle.com/datasets/sot2542/coffee-bean-dataset-v1) / [224x224 Resized](https://www.kaggle.com/datasets/gpiosenka/coffee-bean-dataset-resized-224-x-224) | Kaggle | Classification \- 4,800 PNGs (1,200/class; 3024x3032 original or 224x224 resized) | Green (unroasted), Light, Medium, Dark (*C. arabica*; LED light box & natural light) | Standard baseline roast classifier (*Coffee Roast Intelligence*, [arXiv:2206.01841](https://arxiv.org/abs/2206.01841)). **Caveat:** Each roast level uses a specific origin (Laos Typica Bolaven for Green/Light, Doi Chaang for Medium, Brazil Cerrado for Dark), so models can overfit to bean geometry unless augmented or combined with other datasets. |
| [RoastedCoffeeDefectDataset](https://github.com/dont-text-me/RoastedCoffeeDefectDataset) | GitHub (Apache-2.0) | Classification \+ `beans.csv` \- 2,786 images | `burnt` (overroasted, shiny/oily dark), `under` (pale yellow-green), `quaker` (underdeveloped/scorched), `frag`, `insect`, `mold` \+ 6 processing methods | Extending standard Light/Medium/Dark classifiers to explicitly catch **burnt** and underdeveloped beans. |
| [Bunnah Object Detection](https://universe.roboflow.com/coffee-beans-4qgnq/bunnah-tmpmr) | Roboflow Universe | Object detection (YOLO / COCO export) | Green, Normal, **Burnt**, Broken | Multi-bean tray or conveyor scanning for burnt and broken beans. |
| [Coffee Bean Roast](https://universe.roboflow.com/coffee-bean-classification-project/coffee-bean-roast/dataset/2) | Roboflow Universe (CC BY 4.0) | Classification \- 1,741 images | Roast-level annotations | Additional lighting and camera diversity to reduce overfitting to v1. |
| [AS7265X Multispectral Reflectance](https://data.mendeley.com/datasets/zpv2kjcyh7) | Mendeley Data | Tabular spectral \- 18 channels (410-940 nm) | **Agtron** ground-truth values across Arabica and Robusta beans | Hardware/sensor-based roast degree regression beyond RGB cameras. |
| [Coffee Roast Profiles](https://huggingface.co/datasets/luispoveda93/coffee-roast-profiles) | Hugging Face | Time-series JSON | Bean temperature curves, RoR, drop temp, DTR, Agtron | Pairing visual roast classification with roast-curve telemetry. |

---

## 3\. Species, Varieties & Grading (Arabica, Robusta, Excelsa, Liberica)

Clean, open-license image datasets containing all four commercial species in a single download are rare (most 4-species studies use private farm captures). Combining a multi-species vision dataset with green-bean grading sets and tabular metadata provides the broadest coverage.

| Dataset | Platform & License | Task & Size | Species / Classes | Best Use Case & Notes |
| :---- | :---- | :---- | :---- | :---- |
| [BIJI KOPI DATASET v10](https://platform.ultralytics.com/muhammad-ariiq/datasets/biji-kopi-datasetv10iyolo26) | Ultralytics Platform | Instance segmentation (overhead close-ups on plain surfaces) | **Arabica, Robusta, Excelsa** | Multi-species visual classification and per-bean segmentation. |
| [Coffee Bean Grading Dataset](https://huggingface.co/datasets/SamruddhK/coffee-bean-grading-dataset) | Hugging Face | Polygon segmentation \- 3,877 high-res images | Pre-roast beans from Coorg, India across 4 quality grades | High-resolution green bean morphology and grading. |
| [USK-COFFEE-DATASET](https://github.com/cvitlab/USK-COFFEE-DATASET-A-multi-class-dataset-composed-of-the-various-green-bean-arabica/blob/main/README.md) / [Kaggle mirror](https://www.kaggle.com/datasets/ardiyanto24/coffee-bean-classification-dataset/data) | GitHub / Kaggle | Classification (green Arabica) | Peaberry, Longberry, Premium, Defect | Sub-type and shape-based Arabica sorting. |
| [Coffee Green Bean with 17 Defects](https://www.kaggle.com/datasets/sujitraarw/coffee-green-bean-with-17-defects-original) | Kaggle | Classification \- 500x500px original images | 17 SCA-style Arabica green defects (Broken, Cut, Dry Cherry, Fade, Floater, Full Black, Full Sour, Fungus Damage, Husk, Immature, Parchment, Partial Black, Partial Sour, Severe/Slight Insect Damage, Shell, Withered) | Pre-roast green bean quality control ([DOI: 10.1016/j.atech.2024.100680](https://doi.org/10.1016/j.atech.2024.100680)). |
| [Coffee Quality Database (CQI)](https://www.kaggle.com/datasets/volpatto/coffee-quality-database-from-cqi) | Kaggle | Tabular CSV (Arabica, Robusta, and merged) | Species, cultivar/variety, origin, altitude, processing method, moisture, green color, defects, cupping scores | Traceability metadata enrichment and tabular quality modeling. |

### Handling the Liberica Gap

Public, well-curated image datasets with *Coffea liberica* beans are limited. Two practical workarounds:

- Pull community-annotated sets from [Roboflow Universe (`class:liberica`)](https://universe.roboflow.com/search?q=class%3Aliberica) to supplement [BIJI KOPI DATASET v10](https://platform.ultralytics.com/muhammad-ariiq/datasets/biji-kopi-datasetv10iyolo26).  
- Capture a small custom Liberica set (200-300 overhead images): because Liberica beans are noticeably larger and more asymmetrical/teardrop-shaped than Arabica and Robusta, transfer-learned vision backbones typically separate them cleanly with relatively few samples.

---

## 4\. Recommended Starting Stack for BeanTrace

If you want a practical, end-to-end starter pipeline across all three stages:

1. **Stage 1 \- Harvest Ripeness Detector (YOLO / Segmentation):** Start with [Dataset Coffee Cherry](https://www.kaggle.com/datasets/harisyunanda/dataset-coffee-cherry) for fast 3-class bounding-box detection (`unripe`, `half_ripe`, `ripe`), and add [Coffee Fruit Maturity](https://www.kaggle.com/datasets/cienciacafeto/coffee-fruit-maturity) if you need `overripe` / `dry` classes or mask-level counting.  
2. **Stage 2 \- Species & Green Defect Classifier:** Combine [BIJI KOPI DATASET v10](https://platform.ultralytics.com/muhammad-ariiq/datasets/biji-kopi-datasetv10iyolo26) (`arabica`, `robusta`, `excelsa`) with [Coffee Green Bean with 17 Defects](https://www.kaggle.com/datasets/sujitraarw/coffee-green-bean-with-17-defects-original) for pre-roast quality checks, backed by [CQI metadata](https://www.kaggle.com/datasets/volpatto/coffee-quality-database-from-cqi) for traceability fields.  
3. **Stage 3 \- Roast Spectrum Classifier (Green \-\> Light \-\> Medium \-\> Dark \-\> Burnt):** Merge [Coffee Bean Dataset v1](https://www.kaggle.com/datasets/sot2542/coffee-bean-dataset-v1) with the `burnt` and `under` classes from [RoastedCoffeeDefectDataset](https://github.com/dont-text-me/RoastedCoffeeDefectDataset) (and optionally [Coffee Bean Roast](https://universe.roboflow.com/coffee-bean-classification-project/coffee-bean-roast/dataset/2) for lighting diversity). Use color-space features (CIE L\*a\*b\* \+ RGB) or strong color-preserving augmentations (avoid aggressive hue/brightness jitter that blurs Medium vs. Dark vs. Burnt).