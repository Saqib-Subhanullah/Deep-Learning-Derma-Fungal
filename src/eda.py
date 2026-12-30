import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import digits, read_manifest


def main():
    parser = argparse.ArgumentParser(description="Audit image dimensions, classes and brightness.")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/digits/eda"))
    args = parser.parse_args()
    if args.manifest and args.output == Path("results/digits/eda"):
        parser.error("Choose a separate --output path for private research data.")
    images, labels, groups, names = read_manifest(args.manifest) if args.manifest else digits()
    args.output.mkdir(parents=True, exist_ok=True)
    counts = np.bincount(labels, minlength=len(names))
    brightness = np.array([np.asarray(img.convert("L")).mean() for img in images])
    dimensions = Counter(f"{img.width}x{img.height}" for img in images)
    report = {
        "domain": "research-manifest" if args.manifest else "handwritten-digits",
        "image_count": len(images), "group_count": len(set(groups)),
        "class_counts": dict(zip(names, counts.tolist())), "dimensions": dict(dimensions),
        "mean_brightness": float(brightness.mean()),
    }
    (args.output / "overview.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    figure, (classes, light) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    classes.bar(names, counts, color="#603bb0")
    classes.tick_params(axis="x", labelrotation=45)
    classes.set(ylabel="Images", title="Class distribution")
    light.hist(brightness, bins=20, color="#8a67cd")
    light.set(xlabel="Mean grayscale intensity", ylabel="Images", title="Image brightness")
    figure.savefig(args.output / "overview.png", dpi=150)
    plt.close(figure)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

