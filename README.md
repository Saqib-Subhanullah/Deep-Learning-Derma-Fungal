# DermaFungi AI

A local research learning lab and reproducible image-classification project.

**The runnable model predicts handwritten digits.** Clinical dataset candidates and a medical research protocol are documented under `research/`. No clinical inference is exposed by the web application.

## This computer

- Project folder: `C:\xampp\htdocs\Programming\DermaFungi-AI`
- Virtual environment: `C:\xampp\htdocs\Programming\DermaFungi-AI\.venv`
- Extra materials: `E:\DermaFungi-AI-Materials`
- Local application: http://127.0.0.1:8026
- API reference: http://127.0.0.1:8026/docs

From PowerShell:

```powershell
Set-Location 'C:\xampp\htdocs\Programming\DermaFungi-AI'
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8026
```

Click **Load sample**, then **Analyze image**. Check the predicted digit, alternatives, uncertainty, heatmap and overlay. To see another result, load another sample. The download control saves the text result as JSON.

## Reproduce the experiment

On a new computer, install Python, then create a virtual environment with `python -m venv .venv`. On Windows use `.venv\Scripts\python.exe`; on Linux use `.venv/bin/python` in place of `python` below.

```shell
python -m pip install -r requirements.txt
python -m src.eda
python -m src.train --baselines
python -m pytest -q
python -m uvicorn src.api:app --host 127.0.0.1 --port 8026
```

The data come with scikit-learn. Model artifacts and measured outputs are written to `results/digits/`. Tests use that checkpoint, so train first on a fresh checkout. Judge model changes using the validation partition. The test partition is for reserved evaluation.

## Research data workflow

Review `research/Dataset-Resources.md`. Place authorized images and a de-identified `image,label,group` manifest outside the app’s public directory. Use the same patient or verified group ID for all related images, and audit near-duplicates before splitting.

```shell
python -m src.eda --manifest PATH/manifest.csv --output PATH/private-eda
python -m src.train --manifest PATH/manifest.csv --arch efficientnet_b0 --pretrained --epochs 12 --output PATH/private-run
```

`--pretrained` retrieves official ImageNet weights for supported torchvision backbones. Add `--device cuda` only when the installed PyTorch build and NVIDIA drivers support it. The research trainer accepts EfficientNet-B0/B3, ResNet50, MobileNetV3 Small and DenseNet121, while the web server loads only the bundled digit checkpoint. Preserve the dataset version, manifest locally, license, class definitions, and split grouping in your research record.

## Source map

| File | Responsibility |
| --- | --- |
| `src/data.py` | Manifest validation, exact duplicate handling, group splits and image tensors |
| `src/eda.py` | Class counts, dimensions and brightness |
| `src/models.py` | Custom CNN and transfer-learning backbones |
| `src/train.py` | Training, validation selection, temperature scaling, test metrics and figures |
| `src/explain.py` | Grad-CAM |
| `src/api.py` | Local FastAPI endpoints and bounded in-memory image handling |
| `web/` | Responsive browser interface |
| `tests/test_lab.py` | Group split, explanation, upload rejection and checkpoint-to-API checks |

The application has no account system, image database or cloud storage. Keep it bound to loopback. The confidence threshold is selected from the digit validation set and does not detect all out-of-distribution inputs. A clinical study requires independently reviewed labels, patient separation, clinic-held-out evaluation and subgroup analysis. See the research folder for the candidate dataset and evidence review.

