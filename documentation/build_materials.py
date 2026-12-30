"""Create the learning PDFs from their editable Markdown sources."""
import argparse
import json
import re
from html import escape
from pathlib import Path

from reportlab.lib import colors
from matplotlib import get_data_path
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer

PURPLE = colors.HexColor("#5633A4")
INK = colors.HexColor("#241947")
LAVENDER = colors.HexColor("#F0E9FD")
ROOT = Path(__file__).resolve().parents[1]

font_dir = Path(get_data_path()) / "fonts" / "ttf"
for name, filename in (
    ("LabSans", "DejaVuSans.ttf"),
    ("LabBold", "DejaVuSans-Bold.ttf"),
    ("LabMono", "DejaVuSansMono.ttf"),
):
    pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
pdfmetrics.registerFontFamily("LabSans", normal="LabSans", bold="LabBold", italic="LabSans", boldItalic="LabBold")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle("LabTitle", fontName="LabBold", fontSize=27, leading=30, textColor=INK, spaceAfter=19))
styles.add(ParagraphStyle("LabHeading", fontName="LabBold", fontSize=14, leading=18, textColor=PURPLE, spaceBefore=13, spaceAfter=7, keepWithNext=True))
styles.add(ParagraphStyle("LabBody", fontName="LabSans", fontSize=10, leading=15, textColor=INK, spaceAfter=8))
styles.add(ParagraphStyle("LabCode", parent=styles["LabBody"], fontName="LabMono", fontSize=8, leading=11, backColor=LAVENDER, borderPadding=4, spaceAfter=6))


def inline(line):
    line = escape(line)
    line = re.sub(r"\[([^]]+)\]\((https?://[^)]+)\)", r'<link href="\2" color="#5633A4"><u>\1</u></link>', line)
    line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
    return re.sub(r"`([^`]+)`", r'<font name="LabMono">\1</font>', line)


def footer(canvas, doc):
    width, height = doc.pagesize
    canvas.setStrokeColor(LAVENDER)
    canvas.line(52, height - 39, width - 52, height - 39)
    canvas.setFillColor(PURPLE)
    canvas.setFont("LabBold", 9)
    canvas.drawString(52, height - 31, "DERMAFUNGI AI  /  RESEARCH LEARNING LAB")
    canvas.line(52, 41, width - 52, 41)
    canvas.setFont("LabSans", 8)
    canvas.drawString(52, 27, "Computer vision training and research documentation")
    canvas.drawRightString(width - 52, 27, str(doc.page))


def make_pdf(text, destination, figures=()):
    story = []
    for line in text.splitlines():
        line = line.rstrip()
        if not line or line.startswith("| ---") or line.startswith("| Study"):
            continue
        if line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), styles["LabTitle"]))
        elif line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), styles["LabHeading"]))
        elif line.startswith("    "):
            story.append(Paragraph(escape(line.strip()), styles["LabCode"]))
        elif line.startswith("| "):
            parts = [segment.strip() for segment in line.strip("|").split("|")]
            story.extend(Paragraph(inline(part), styles["LabHeading" if index == 0 else "LabBody"]) for index, part in enumerate(parts))
        else:
            story.append(Paragraph(inline(line.removeprefix("- ")), styles["LabBody"], bulletText="•" if line.startswith("- ") else None))
    for path in figures:
        image = Image(str(path))
        scale = min(475 / image.imageWidth, 360 / image.imageHeight)
        image.drawWidth = image.imageWidth * scale
        image.drawHeight = image.imageHeight * scale
        story.extend((Spacer(1, 12), image))
    document = SimpleDocTemplate(str(destination), leftMargin=52, rightMargin=52, topMargin=55, bottomMargin=53, title=destination.stem)
    document.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for source, filename in (
        ("documentation/Learning-Guide.md", "11_Installation_and_Learning_Guide.pdf"),
        ("documentation/Architecture.md", "10_System_Architecture.pdf"),
        ("research/Literature-Review.md", "02_Literature_Review.pdf"),
        ("research/Dataset-Resources.md", "03_Dataset_Resources.pdf"),
        ("research/Thesis-Protocol.md", "15_Masters_Thesis_Protocol.pdf"),
    ):
        make_pdf((ROOT / source).read_text(encoding="utf-8"), args.output / filename)

    results_dir = ROOT / "results/digits"
    metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    scores = metrics["test"]
    summary = [
        "# Measured experiment results",
        "## Handwritten-digit benchmark",
        "The data consist of 1,797 real nonclinical samples from scikit-learn. The model predicts digits 0 to 9. These measurements provide no clinical validation.",
        f"Split sizes: {metrics['split_sizes']}. Six training epochs. Best checkpoint selected by validation macro F1. Python {metrics['python']} and PyTorch {metrics['pytorch']} on {metrics['device']}.",
        f"CNN accuracy {scores['accuracy']:.3%}. Macro F1 {scores['macro_f1']:.4f}. Balanced accuracy {scores['balanced_accuracy']:.3%}. Macro ROC-AUC {metrics['macro_roc_auc']:.4f}.",
        f"Temperature {metrics['temperature']:.3f}. Test coverage {metrics['test_coverage']:.3%}. Ten-bin expected calibration error {metrics['ece_10_bins']:.4f}.",
        f"Model parameters {metrics['parameters']:,}. Checkpoint {metrics['checkpoint_bytes']:,} bytes. Batch inference and loading {metrics['batch_eval_ms_per_image']:.3f} ms per image on this machine.",
        "## Baseline comparison",
    ]
    summary.extend(f"{name.replace('_', ' ').upper()}: accuracy {row['accuracy']:.3%}, macro F1 {row['macro_f1']:.4f}." for name, row in metrics["baselines"].items())
    summary.extend(["## Clinical experiment status", "The SkinDisNet download endpoint returned HTTP 403 from this environment. No patient-level clinical experiment or clinical performance estimate was produced. The literature and thesis protocol describe how to proceed after authorized data acquisition."])
    make_pdf("\n".join(summary), args.output / "08_Experimental_Results.pdf",
             [results_dir / "training.png", results_dir / "confusion.png", results_dir / "eda/overview.png"])
    make_pdf("\n".join([
        "# DermaFungi AI",
        "Explainable image classification for a future superficial fungal disease study",
        "## Research protocol and software feasibility report",
        "This draft defines a research question and reports a nonclinical software feasibility experiment. Clinical endpoints remain prospective.",
        "## Abstract",
        "We developed an image-classification teaching pipeline with a CNN, conventional baselines, temperature scaling, an abstention rule and Grad-CAM. A patient-grouped comparison on labeled smartphone dermatology photographs is proposed. The executed experiment uses handwritten digits and tests the software path end to end.",
        "## Introduction and related work",
        "Tinea corporis can resemble inflammatory dermatoses. SkinDisNet supplies a clinically relevant starting label taxonomy. DDI and clinician studies motivate evaluating performance variation by skin tone and source. See the literature review for study-level citations.",
        "## Methods",
        "The proposed clinical study compares a custom CNN and transfer learning against SVM, random forest and KNN on independently grouped clinical images. Freeze an external set, choose the model and temperature on validation, and report sensitivity, specificity, macro F1, calibration and accepted-case coverage.",
        "## Executed results",
        f"The delivered digit model obtained accuracy {scores['accuracy']:.3%} and macro F1 {scores['macro_f1']:.4f}. The separate experimental report records the split, baselines, plots and checkpoint size.",
        "## Discussion, ethics and conclusion",
        "Digit results demonstrate implementation feasibility alone. Prior to any clinical evaluation, verify image provenance, label validity, patient separation, clinical ethics provisions, and privacy controls. Heatmaps support model inspection but supply no diagnostic confirmation.",
        "## References",
        "Sultana et al., Data in Brief, 2025. [DOI](https://doi.org/10.1016/j.dib.2025.112239)",
        "Daneshjou et al., Science Advances, 2022. [DOI](https://doi.org/10.1126/sciadv.abq6147)",
        "Groh et al., Nature Medicine, 2024. [DOI](https://doi.org/10.1038/s41591-023-02728-3)",
        "Tejani et al., CLAIM 2024 update. [DOI](https://doi.org/10.1148/ryai.240300)",
        "Collins et al., TRIPOD+AI, 2024. [DOI](https://doi.org/10.1136/bmj-2023-078378)",
    ]), args.output / "12_Research_Protocol_Draft.pdf")


if __name__ == "__main__":
    main()


