# Local verification

- Final installation: `C:\xampp\htdocs\Programming\DermaFungi-AI`.
- Python 3.13.5 and PyTorch 2.15.0, CPU. The tested dependency versions are recorded in `requirements-tested.txt`.
- Executed digit EDA and six epochs of custom CNN training, plus SVM, random forest and KNN baselines. Test partition contained 299 images.
- Pytest: five passed. Starlette emitted a deprecation warning concerning the installed HTTP test client. It did not prevent test execution.
- Live API: health, built-in sample and actual trained prediction succeeded. The selected sample label and predicted class both were 4.
- Browser: sample loading, image preview, prediction, alternative scores and two Grad-CAM images displayed.
- Clinical dataset listing verified. Direct archive access returned HTTP 403 to both HEAD and ranged GET. No clinical data are included.
- Cloud and mobile deployment were not run. No clinical model results are claimed.

- Forward-pass checks produced the expected two-class output shape for EfficientNet-B0, EfficientNet-B3, ResNet50, MobileNetV3 Small and DenseNet121 with random initialization.
