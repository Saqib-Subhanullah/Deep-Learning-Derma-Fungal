# DermaFungi AI learning guide

## 1. Open and run the project

The project on this PC lives on **Drive C**. The guides and download archives live on **Drive E**.

    C:\xampp\htdocs\Programming\DermaFungi-AI
    C:\xampp\htdocs\Programming\DermaFungi-AI\.venv
    E:\DermaFungi-AI-Materials

Open PowerShell and run:

    cd 'C:\xampp\htdocs\Programming\DermaFungi-AI'
    .\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8026

Open [the local app](http://127.0.0.1:8026). Select **Load sample**, then **Analyze image**. Identify the top digit, its alternatives, and where the heatmap is strongest. Select **Download result JSON** to save the scores. Press Ctrl+C in PowerShell to stop the server. The application is for digit images. Keep patient data out of the demo.

## 2. Make a new installation

Install [Python](https://www.python.org/downloads/), [Git](https://git-scm.com/install/) and [VS Code](https://code.visualstudio.com/). On this computer the base interpreter was Anaconda Python at `C:\ProgramData\anaconda3\python.exe`. Open the repository folder in VS Code and select its virtual-environment interpreter.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

On Linux, use `.venv/bin/python` instead. The Windows commands call the virtual environment's executable directly, so activation is optional. In Colab or Kaggle, upload or extract the source archive, change the notebook working directory to the project root, run `%pip install -r requirements.txt`, then use the included notebook. Clinical material should only be used in an environment approved by your institution and compatible with its data terms.

## 3. Python and image tensors

Start with `src/data.py`. Make a list, index a NumPy array, and print the shape of a sample. A scalar is one number, a vector is a line of numbers, and a matrix is a grid. A tensor generalizes these shapes. The CNN accepts a batch of images with shape `[batch, channels, height, width]`. The preprocessing code converts image orientation and RGB, letterboxes to the input size, scales pixels into [0, 1], and normalizes each channel.

Exercise: change the preprocessing size in a scratch call to `tensor()` and confirm the dimensions. Keep the evaluated input size identical to the saved checkpoint.

## 4. Explore the data first

    .\.venv\Scripts\python.exe -m src.eda

Open `results/digits/eda/overview.png` and `overview.json`. Compare each class count and then inspect the brightness distribution. The data include 1,797 handwritten digit images. Training, validation and test sizes come from six stratified group folds, approximately 67/17/17. A group holds related samples together. The digit dataset does not provide writer identifiers through scikit-learn, so the demo groups identical image bytes.

Exercise: explain why multiple photographs from the same patient must stay together in a clinical study, and why augmenting before splitting leaks information.

## 5. Train and compare models

    .\.venv\Scripts\python.exe -m src.train --baselines

A feature is an input pattern, such as a stroke. A label is its target digit. Machine learning fits a rule from examples. Deep learning learns multiple stages of representation. This ten-class exercise is multiclass. A tinea-versus-selected-mimic study would be binary.

A convolution slides learned filters over image patches. A neuron computes a weighted sum plus a bias. ReLU keeps positive values. Leaky ReLU also allows a small negative slope. Pooling summarizes local areas. The final linear layer returns logits. Softmax divides each exponential score by the sum of exponentials, giving class scores that sum to one. Sigmoid is commonly used for a single binary or multi-label output.

A forward pass computes logits. Cross-entropy is the negative log probability of the correct class. Backpropagation computes gradients. AdamW uses these gradients to update the weights, with separately applied weight decay. The learning rate controls step size. A batch is the group of images used for one update. An epoch is one pass through the training partition. Regularization such as weight decay or dropout may reduce overfitting. Underfitting appears as weak training and validation performance. Overfitting often appears as improving training performance with worsening validation performance.

Start with the custom CNN. Compare SVM (margin-based), random forest (decision-tree ensemble) and KNN (nearby images under a feature distance). Transfer learning starts with weights trained on another dataset. Fine-tuning updates those learned weights for the new labels. EfficientNet scales depth, width, and resolution. ResNet adds residual shortcuts. MobileNet optimizes lightweight layers. DenseNet connects each block to earlier features.

Exercise: run one epoch with `--epochs 1 --output results/practice`, then explain the gap relative to the recorded training curves. Select experiments using validation results.

## 6. Read the evaluation

Open `results/digits/metrics.json`, `training.png`, and `confusion.png`. The saved CNN checkpoint is selected by validation macro F1. Accuracy counts all correct predictions. Precision measures the share of positive predictions that are correct. Recall or sensitivity measures the share of true positives detected. Specificity measures the share of true negatives detected. Macro F1 weights each class equally. ROC-AUC measures ranking quality. Calibration measures the match between scores and observed correctness.

The model fits a temperature on validation logits. Its score threshold is also determined from validation. Coverage is the portion of examples accepted by the threshold. Try a low-contrast digit and see how the image-quality check differs from a confidence-based uncertain result.

Exercise: inspect an error in the confusion matrix and write a hypothesis for why it occurred. Never treat digit accuracy as evidence of clinical accuracy.

## 7. Explain a prediction and read the API

Read `src/explain.py`. Grad-CAM differentiates the chosen output logit with respect to feature-map activations. It averages the gradients per channel, combines weighted channels, keeps positive contributions and resizes the map. Compare the overlay with the original. A heatmap gives model attribution and does not verify the underlying classification.

Open [FastAPI Swagger](http://127.0.0.1:8026/docs). GET /api/health reports checkpoint availability. GET /api/sample/{index} returns a sample. POST /api/analyze accepts PNG or JPEG bytes, validates size and type, and returns scores and a heatmap. The browser uses JavaScript fetch to call it. Test input rejection with a plain-text file.

    .\.venv\Scripts\python.exe -m pytest -q

## 8. Plan a real study

Read the dataset resource and literature documents before preparing any manifest. Study only supported classes. Review provenance, permissions, patient grouping and clinician-confirmed labels, then audit duplicates and decide how to report uncertainty and coverage by site and skin tone. Preserve a locked external cohort when possible. Public availability does not establish sufficient consent or validated labels for every intended use.

    python -m src.eda --manifest PATH/manifest.csv --output PATH/eda
    python -m src.train --manifest PATH/manifest.csv --arch efficientnet_b0 --pretrained --epochs 12 --output PATH/run

The first command inventories data; the second trains and writes results outside the demo directory. If importing a clinical manifest fails with a group-split error, check class support and patient counts. Do not fabricate IDs or switch to image-wise random splitting to get around the error.

## 9. Share, troubleshoot and extend

Run `git init`, review `git status`, and stage only shareable code and documentation before publishing to a repository you control. Keep protected images, identifiable metadata, credentials and restricted checkpoints out of Git. For Docker, use `docker build -t dermafungi-lab .` and `docker run --rm -p 127.0.0.1:8026:8026 dermafungi-lab` from an archive containing the trained demo checkpoint. The Docker recipe, AWS deployment and mobile app were not exercised in this local delivery.

If Python is not found on Windows, use the full interpreter path. If the UI reports a missing checkpoint, train from the project root first. If the port is already occupied, stop the other process or choose a different localhost port. If CUDA is unavailable, continue with CPU or install a matching CUDA-enabled PyTorch distribution. If official model weights cannot download, omit `--pretrained` for an explicit from-scratch run.

## 10. Suggested study sequence

1. **Python and NumPy, 4 hours.** Work through the [Python tutorial](https://docs.python.org/3/tutorial/) and array indexing. Print an image and label.
2. **Machine learning, 5 hours.** Read the [scikit-learn guide](https://scikit-learn.org/stable/user_guide.html). Compare the three baselines.
3. **Deep learning, 6 hours.** Use [PyTorch tutorials](https://pytorch.org/tutorials/beginner/basics/intro.html). Trace a forward and backward pass.
4. **Image processing and dataset preparation, 5 hours.** Inspect preprocessing and make a tiny manifest with two classes and separate groups.
5. **CNN and transfer learning, 8 hours.** Sketch layer sizes and compare starting weights. Keep evaluation partitions fixed.
6. **Evaluation and Grad-CAM, 7 hours.** Read the confusion plot, calibration study and attribution paper. Review incorrect predictions.
7. **Backend, frontend and testing, 6 hours.** Trace upload bytes through FastAPI. Add a test for a malformed input.
8. **Deployment and mobile, 5 hours.** Study how a React Native client can call the same API. Compare latency and privacy trade-offs.
9. **Academic writing, 8 hours.** Use CLAIM and TRIPOD+AI. Draft methods before adding clinical results. Read Goodfellow, Bengio and Courville's [Deep Learning](https://www.deeplearningbook.org/) for deeper mathematical background.

