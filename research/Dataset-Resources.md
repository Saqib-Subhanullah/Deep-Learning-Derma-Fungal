# Dataset resources

## Primary candidate: SkinDisNet v1

[Mendeley Data record](https://data.mendeley.com/datasets/yj3md44hxg/1) · [Data in Brief paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12664407/) · [Publisher archive](https://data.mendeley.com/public-files/datasets/yj3md44hxg/files/ec865f3f-59d9-47b8-b715-4fe11edd3c83/file_downloaded)

The official repository lists CC BY-NC 4.0, 1,710 preprocessed 512×512 JPGs, 11,970 augmented images, and six classes. The tinea class is tinea corporis. The comparison classes are atopic dermatitis, contact dermatitis, eczema, scabies and seborrheic dermatitis. The authors describe dermatologist labels and collection at two hospitals in Bangladesh. Consult the article and metadata to verify each case definition and whether any case has laboratory confirmation. Patient IDs, person-level totals and reliably annotated tone counts require verification before patient-level evaluation.

The official archive is 1,398,802,309 bytes. Its published SHA-256 is `dc51a058a1a001418a2413367fa19078058b19a9aa667e5b41b4f936967c3e90`. Use the original preprocessed folder. Never mix the separately augmented images into validation or test. Record per-class counts from the original manifest, audit near duplicates and reconcile overlapping eczema labels with a clinical supervisor. Annotate a stable group identifier that links all images from a patient or verified acquisition group. Never use an image filename as a stand-in for a patient identifier.

## Other candidates

- [DDI](https://ddi-dataset.github.io/) has 656 pathologically confirmed images representing 570 patients, with diverse skin tones. The Stanford agreement requires individual registration and restricts use to personal noncommercial research. Evaluate target class counts and suitability before selecting it for external validation.
- [SCIN](https://github.com/google-research-datasets/scin) contains more than 10,000 images with dermatologist-provided potential conditions and estimated skin-tone annotations. This is crowdsourced with separate data use terms. Review the diagnostic label uncertainty and cohort selection before using its data.
- [Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k) lists 16,577 clinical atlas images across 114 conditions. Verify individual image source rights and access. Skin-type estimates require caution and should not be treated as race or self-identification.
- [DermNet](https://dermnetnz.org/image-library) is useful for background review. Obtain explicit rights for research training and redistribution before using the images.
- A collection at Afghan clinics would require a clinical partner, ethics approval, appropriate consent, an agreed reference standard, removal of identifying image content and metadata, and permission-controlled encrypted storage. Keep clinical files outside the public web folder and publication repository.

## Manifest and feasibility

Create a private local CSV with columns `image,label,group`. Paths are relative to the manifest directory. Use stable de-identified patient IDs or clinically verified grouping. For example, `preprocessed/example.jpg,tinea_corporis,P0001` is an illustration of the format. Hold out patients and preferably a site before evaluating, and document any unresolved leakage risk. The current loader removes identical images within a group and rejects identical images across groups. It does not detect near-duplicates automatically.

Start with only classes supported by sufficient independently grouped examples and reliable labels. Tinea pedis, capitis, cruris, manuum, faciei, versicolor, candidiasis and healthy skin require additional cohorts. Use the classifier only as a research instrument. Clinical diagnosis depends on professional assessment and may require laboratory confirmation.

## Nonclinical teaching data

[scikit-learn load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) provides 1,797 real 8×8 handwritten digit images. The project loads it directly from the installed library. It is used solely to exercise data splitting, learning, calibration, API inference and Grad-CAM.

