# System architecture

## Web inference

Browser sample or digit upload → content-type and byte limits → Pillow decode and pixel limit → size/contrast/grayscale checks → RGB letterbox and normalization → trained CNN → temperature scaling → top scores and abstention → Grad-CAM overlay → JSON and browser display.

The web app and API share one local origin. The app streams bounded image bytes into memory and never writes uploads into a file or database. Set the listener to loopback. All assets are bundled locally. Grad-CAM hooks are registered only during the inference call and removed in a finally block.

## Training

scikit-learn digits or approved manifest → image audit and exact duplicate checks → group-stratified partition → training batches → CNN and AdamW → validation macro F1 selects checkpoint → temperature and threshold fitted on validation → held-out test metrics and plots.

Custom CNN shape at 64 × 64 input: RGB → 16 feature channels and pool to 32 × 32 → 32 channels and pool to 16 × 16 → 48 channels → adaptive 4 × 4 pooling → flatten 768 features → linear class logits.

## Research extension

The offline trainer can replace the custom CNN with a supported torchvision backbone and optional ImageNet weights. Clinical validation should use an independently approved evaluation cohort. The demonstration browser serves the digits model on purpose so its score cannot be mistaken for a disease prediction.

