# Master's thesis working protocol

## 1. Introduction and objectives
Investigate classification of tinea corporis versus adjudicated mimics on smartphone photographs. Quantify discrimination, calibration, abstention, and subgroup differences under source shift. Treat the nine other disease categories in the brief as candidates whose inclusion depends on data sufficiency.

## 2. Background and literature
Use the accompanying review to frame anatomical overlap, differential diagnosis, external generalization, subgroup representation and attribution. Extend it with reproducible search strings, eligibility criteria, independent screening and methodological quality assessment.

## 3. Methodology and ethics
Use a retrospective research design initially. Define eligibility, reference diagnoses, shifts of interest, primary metric and analysis plan in advance. Ask the local ethics body whether new consent or an approved waiver applies. A clinician should resolve uncertain labels. A planned Afghanistan cohort needs local collaboration and separate approval.

## 4. Cohort construction
Record participant, site, visit, device and image counts with private pseudonymous identifiers. Run duplicate checks and use patient groups to prevent crossover. Freeze the external set early. Report missingness and whether subgroup annotation was reliable.

## 5. Model development
Use handcrafted feature baselines, a custom CNN, EfficientNet-B0 and a lightweight MobileNet model. Keep training partitions and evaluation equal. Select checkpoints with validation macro F1. Compare architecture size and inference latency on the same device and batch size.

## 6. Implementation
The digit lab demonstrates image decoding, padding and normalization, training, model reloading, local inference and Grad-CAM. Diagram: input → image checks → normalization → model logits → calibration and ranking → uncertainty and heatmap → browser.

## 7. Results
Digit results are stored as JSON and plots in the project. Tables for clinical class counts, sensitivity, specificity, calibration, confidence intervals and external performance are pending clinical experiments.

## 8. Discussion
Discuss acquisition artifacts, spectrum bias, label ambiguity, severe class imbalance and the difference between saliency and a clinical explanation. Compare uncertainty coverage against performance, including subgroup gaps and calibration under source shift.

## 9. Conclusion
Complete verified patient-level experiments and clinical expert review before drawing clinical conclusions. The tested deliverable demonstrates the software pipeline on public nonclinical data.

