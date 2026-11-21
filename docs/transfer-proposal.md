# BeanTrace
## Phone-assisted green coffee inspection and lot traceability

Rakitha Balasuriya · IT25100192 · BSc Computer Science with AI, Coventry University via NIBM
Solo transfer project · Revised proposal · 21 November 2026

### Problem and aim

When a delivery arrives, Eddie, a small coffee shop owner and roaster, wants a record of the beans he received and the defects he saw. A note against a bag gives the next reviewer little evidence to inspect. This project will test whether a phone photograph can help Eddie find visible defects and retrieve the supporting evidence when he scans the bag again.

### What the roaster will do

At intake, Eddie scans or creates a lot, spreads a tray of green beans under diffuse light and photographs it. The app numbers the detected beans. He reviews each crop, corrects its suggested class or marks it uncertain, and rejects objects that are not beans. He enters the number of missed beans and can add his own assessment. The lot QR opens the original photo, reviewed counts and inspection history.

For example, if one of 50 classified beans is broken, the record shows one broken bean among 50. The result applies to that photographed sample. A physical grade would require representative sampling, a measured sample weight, the correct species-specific protocol and a separate assessment. SCA Education identifies the CVA physical assessment and Washed Arabica Green Coffee Defect Guide as references for green grading [1].

### Research questions

1. On deliveries held out from training, how many visible beans does the cropper find, and which conditions cause misses or false detections?
2. For the beans it finds, how closely do a colour-and-shape baseline, MobileNetV3 and EfficientNet-B0 agree with independent roaster labels on the chosen defects?
3. Can Eddie capture, review, save and retrieve an inspection during normal intake, and how much time and correction does each tray require?

### Transfer deliverable

By mid-February 2027, the deliverable is a phone-accessible app, a partner-reviewed set of green-bean images, a comparison on held-out lots and a demonstration at one roastery, subject to partner access. The prototype supports manual review from the first session. Local model training and field measurements are still to be completed.

---

## Data collection and evaluation

### Collection at the roastery

Agree with Eddie which visible defects matter at intake. Start with normal beans and a small set he can label consistently across deliveries. Record each physical lot, capture session, tray photo and crop. A working target is 1,500 local bean crops. At roughly 50 beans per tray, that could mean only 30 photos. Report the actual numbers of independent lots, photos and beans per class, including their distribution across the evaluation splits.

Keep the phone height and lighting consistent and leave space between beans. Reserve several lots for evaluation before model selection. Keep repeat views and all crops of one lot in the same split. If a class occurs in too few lots for a meaningful comparison, report its support and defer a separate performance claim.

USK-Coffee provides 8,000 Arabica images labelled peaberry, longberry, premium or defect [2]. Check the terms of use first. It may support a broad defect-screening experiment. Eddie’s labels provide the local defect subtypes. Species classification is an extension only if verified Arabica and Robusta occur in independent training, validation and test lots.

### Measurements

**Crop detection.** Independently count visible beans in each held-out tray. Match numbered crops to individual beans. Count one match per bean, then record extra crops and missed beans. Report precision as matches divided by all detections and recall as matches divided by all visible beans. Show examples of touching beans, pale beans and shadows.

**Defect classification.** Independently label test crops before showing any suggestions. Keep ambiguous cases and report how often they occur. Compare the baseline and both CNNs on identical lots, select using validation macro F1 and evaluate the final selection on the reserved test lots. Report class counts, per-class recall, macro F1 and a confusion matrix. Use a second independent review on a subset to estimate agreement and describe why graders differ.

**Practical use.** Record the phone and server, tray size, upload-to-preview time, review time, corrections and success reopening a saved inspection from its QR. The pilot runs inference on the host. Measure on-device latency separately if an offline model is built. Record a second photo of the same tray to estimate repeatability before interpreting differences between two hand-offs.

---

## Delivery plan and partner arrangements

### Schedule

**Mid-November to mid-December 2026.** Confirm access, photo and data permissions, the rig and defect labels with Eddie. Collect pilot trays from separate deliveries, check missed detections and reserve test lots.

**Mid-December 2026 to mid-January 2027.** Label the local images, compare the colour-and-shape baseline with MobileNetV3 [3] and EfficientNet-B0 [4], and review the classes with too few examples. Connect the selected defect checkpoint to the intake app.

**Mid-January to mid-February 2027.** Freeze the model, collect independent reference labels, evaluate the reserved lots and time the intake workflow. Present the demo, errors and reviewed examples together. If access or coverage is limited, report the feasibility results and actual class support.

### Ownership and field access

Seek written agreement with Eddie covering photo collection, access, retention and permitted use in the dissertation. Clarify Frontwalker’s involvement and any ownership interest with the supervisor. Use lot identifiers in research exports and keep the original photos and notes in the private roastery store. Confirm the partner letter and any required university approvals before field collection. Supplier participation remains a separate agreement.

### Final-year extension

Over the following 12 months, prioritise a second hand-off with a willing supplier and compare repeated inspections with normal sampling variation. Evaluate whole-tray detection under less controlled conditions and offline inference if the transfer results justify them. Roast checks require roast-labelled samples. Cup-quality prediction requires paired cupping data and a separate study. A later hand-off record should identify who made each entry and preserve corrections.

### References

[1] Specialty Coffee Association Education. How to Prepare for the Q Grader Course. Physical Assessment Practical Exam. https://education.sca.coffee/how-to-prepare-for-the-q-grader-course

[2] Febriana, A., Muchtar, K., Dawood, R. and Lin, C.-Y. (2022). USK-COFFEE Dataset. IEEE CyberneticsCom. https://doi.org/10.1109/CyberneticsCom55287.2022.9865489

[3] Howard, A. et al. (2019). Searching for MobileNetV3. ICCV. https://arxiv.org/abs/1905.02244

[4] Tan, M. and Le, Q. (2019). EfficientNet. Proceedings of ICML, 97, 6105–6114. https://proceedings.mlr.press/v97/tan19a.html
