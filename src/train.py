import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    ConfusionMatrixDisplay, f1_score, roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader

from .data import Images, digits, read_manifest, split
from .models import build


def measure(labels, predictions, names):
    return {
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, predictions, average="weighted", zero_division=0),
        "per_class": classification_report(labels, predictions, target_names=names, output_dict=True, zero_division=0),
    }


def evaluate(model, loader, device):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(images.to(device)).cpu() for images, _ in loader])


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    images, labels, groups, names = read_manifest(args.manifest) if args.manifest else digits()
    train, validation, test = split(labels, groups, args.seed)
    size = {"cnn": 64, "efficientnet_b3": 300}.get(args.arch, 224)
    train_loader, validation_loader, test_loader = (
        DataLoader(Images(images, labels, indices, size), batch_size=args.batch, shuffle=position == 0)
        for position, indices in enumerate((train, validation, test))
    )
    model, _ = build(args.arch, len(names), args.pretrained)
    model.to(device)
    counts = np.bincount(labels[train], minlength=len(names))
    weights = torch.tensor(len(train) / (len(names) * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start = perf_counter()
    history, best_score, best_weights = [], -1, None
    validation_labels = torch.tensor(labels[validation])
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, correct = 0.0, 0
        for batch, targets in train_loader:
            batch, targets = batch.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = loss_fn(logits, targets)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(targets)
            correct += (logits.argmax(1) == targets).sum().item()
        validation_logits = evaluate(model, validation_loader, device)
        predicted = validation_logits.argmax(1).numpy()
        score = f1_score(labels[validation], predicted, average="macro", zero_division=0)
        entry = {
            "epoch": epoch, "train_loss": loss_sum / len(train), "train_accuracy": correct / len(train),
            "validation_loss": nn.functional.cross_entropy(validation_logits, validation_labels).item(),
            "validation_accuracy": accuracy_score(labels[validation], predicted), "validation_macro_f1": score,
        }
        history.append(entry)
        if score > best_score:
            best_score = score
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(json.dumps(entry), flush=True)

    model.load_state_dict(best_weights)
    validation_logits = evaluate(model, validation_loader, device)
    temperatures = np.geomspace(0.25, 4, 41)
    temperature = float(min(temperatures, key=lambda t: nn.functional.cross_entropy(validation_logits / t, validation_labels).item()))
    confidence = (validation_logits / temperature).softmax(1).max(1).values.numpy()
    threshold = float(np.quantile(confidence, 0.15))
    started = perf_counter()
    test_logits = evaluate(model, test_loader, device)
    elapsed = perf_counter() - started
    probabilities = (test_logits / temperature).softmax(1).numpy()
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    accepted = confidence >= threshold
    calibration_error = 0.0
    for lower in np.arange(0, 1, 0.1):
        mask = (confidence > lower) & (confidence <= lower + 0.1 + (1e-8 if lower > 0.89 else 0))
        if mask.any():
            calibration_error += mask.mean() * abs(confidence[mask].mean() - (predicted[mask] == labels[test][mask]).mean())
    domain = "research-manifest" if args.manifest else "handwritten-digits"
    checkpoint = out / "model.pth"
    torch.save({
        "model": args.arch, "weights": best_weights, "classes": names, "size": size,
        "domain": domain, "temperature": temperature, "threshold": threshold,
    }, checkpoint)
    metrics = {
        "domain": domain, "architecture": args.arch, "pretrained": args.pretrained,
        "seed": args.seed, "device": str(device), "python": platform.python_version(),
        "pytorch": str(torch.__version__), "train_seconds": perf_counter() - start,
        "split_sizes": dict(train=len(train), validation=len(validation), test=len(test)),
        "class_counts": dict(zip(names, np.bincount(labels).tolist())),
        "parameters": sum(p.numel() for p in model.parameters()), "checkpoint_bytes": checkpoint.stat().st_size,
        "batch_size": args.batch, "learning_rate": args.lr, "history": history,
        "test": measure(labels[test], predicted, names),
        "macro_roc_auc": roc_auc_score(labels[test], probabilities[:, 1]) if len(names) == 2 else
            roc_auc_score(labels[test], probabilities, multi_class="ovr", average="macro"),
        "ece_10_bins": float(calibration_error),
        "test_coverage": float(accepted.mean()),
        "accepted_accuracy": float((predicted[accepted] == labels[test][accepted]).mean()) if accepted.any() else None,
        "temperature": temperature, "threshold": threshold,
        "batch_eval_ms_per_image": 1000 * elapsed / len(test),
    }
    if args.baselines:
        features = np.stack([np.array(im.convert("L").resize((16, 16))).ravel() / 255 for im in images])
        metrics["baselines"] = {}
        for name, estimator in {
            "svm": SVC(class_weight="balanced"), "random_forest": RandomForestClassifier(
                n_estimators=80, random_state=args.seed, class_weight="balanced",
            ), "knn": KNeighborsClassifier(n_neighbors=5),
        }.items():
            estimator.fit(features[train], labels[train])
            metrics["baselines"][name] = measure(labels[test], estimator.predict(features[test]), names)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    fig, (loss, accuracy) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for axis, metric in ((loss, "loss"), (accuracy, "accuracy")):
        for subset in ("train", "validation"):
            axis.plot([row["epoch"] for row in history], [row[f"{subset}_{metric}"] for row in history], label=subset)
        axis.set(xlabel="Epoch", title=metric.title())
        axis.legend()
    fig.savefig(out / "training.png", dpi=150)
    plt.close(fig)
    disp = ConfusionMatrixDisplay.from_predictions(labels[test], predicted, display_labels=names, cmap="Purples", xticks_rotation=45)
    disp.figure_.tight_layout()
    disp.figure_.savefig(out / "confusion.png", dpi=150)
    plt.close(disp.figure_)
    print(f"{domain}: test macro F1 {metrics['test']['macro_f1']:.3f}; artifacts in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a reproducible image classifier.")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--arch", default="cnn", choices=("cnn", "efficientnet_b0", "efficientnet_b3", "resnet50", "mobilenet_v3_small", "densenet121"))
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--baselines", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--output", type=Path, default=Path("results/digits"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.lr <= 0:
        parser.error("Epochs, batch size, and learning rate must be positive.")
    if args.manifest and args.output == Path("results/digits"):
        parser.error("Choose a separate --output directory for research data.")
    run(args)


if __name__ == "__main__":
    main()

