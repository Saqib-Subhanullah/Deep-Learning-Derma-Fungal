"""Package only explicitly selected deliverables and verify the ZIP contents."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ("src", "web", "tests", "documentation", "research", "notebooks",
          "README.md", "requirements.txt", "requirements-tested.txt",
          "start-local.ps1", "LICENSE", "Dockerfile", ".dockerignore", ".gitignore", ".htaccess")


def files(path):
    if path.is_file():
        return [path]
    return sorted(item for item in path.rglob("*") if item.is_file() and "__pycache__" not in item.parts)


def write_zip(output, entries):
    with ZipFile(output, mode="w", compression=ZIP_DEFLATED) as archive:
        for source, names in entries:
            for name in names:
                for artifact in files(source / name):
                    archive.write(artifact, artifact.relative_to(source).as_posix())
    with ZipFile(output) as archive:
        if not archive.namelist() or archive.testzip() is not None:
            raise RuntimeError(f"Archive verification failed for {output}")
        print(f"{output.name}: {len(archive.namelist())} verified files")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    write_zip(output / "05_Source_Code.zip", [(ROOT, SOURCE)])
    write_zip(output / "06_Jupyter_Notebook.zip", [(ROOT, ["notebooks"])])
    write_zip(output / "07_Trained_Digit_Model.zip", [(ROOT, ["results/digits/model.pth"])])
    write_zip(output / "08_Experimental_Results.zip", [
        (ROOT, ["results/digits/metrics.json", "results/digits/confusion.png", "results/digits/training.png",
                "results/digits/eda", "documentation/TEST-REPORT.md"]),
        (output, ["08_Experimental_Results.pdf"]),
    ])
    write_zip(output / "09_Web_Application.zip", [
        (ROOT, ["src", "web", "requirements.txt", "start-local.ps1", "README.md", "results/digits/model.pth"]),
    ])
    write_zip(output / "14_LaTeX_Source.zip", [(ROOT, ["research/Protocol.tex", "research/References.bib"])])
    papers = output / "Research-Papers"
    if list(papers.glob("*.pdf")):
        write_zip(output / "01_Research_Papers.zip", [(output, ["Research-Papers"])])
    docs = [item.name for item in output.iterdir() if item.suffix.lower() in {".pdf", ".docx", ".pptx"}]
    write_zip(output / "18_DermaFungi_AI_Complete.zip", [
        (ROOT, (*SOURCE, "results/digits")), (output, (*docs, "Research-Papers", "START-HERE.md", "Verification.md")),
    ])


if __name__ == "__main__":
    main()
