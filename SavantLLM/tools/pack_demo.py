"""Make a private, offline demo backup with an explicit list of project assets."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


# Only include the files needed for the offline demo and check both weight files
def package(target):
    names = [
        "Start Savant.cmd", "Start CLI.cmd", "app.py", "cli.py", "frontend/index.html",
        "frontend/app.js", "frontend/style.css", "docs/MODEL_CARD.md", "docs/EXPORT.md",
        "tools/requirements-export.txt",
        "requirements.txt", "README.md", "docs/VIVA.md", "docs/RECOVERY.md",
        "docs/TRAINING.md", "tools/notebooks/Savant_Colab.ipynb",
        "model/data/qasper.tgz", "model/tokenizer.json",
        "model/data/sft_train.jsonl", "model/data/sft_dev.jsonl",
        "evaluation/results/colab_progress.json", "evaluation/results/retrieval.json",
        "evaluation/results/loss_savant.json", "rag/minilm/encoder.onnx", "rag/minilm/tokenizer.json",
        "model/weights/savant_base/continuation.json", "model/weights/savant_base/manifest.json"
    ]
    for folder in ("frontend", "model", "assignments_incorporated", "rag", "tools", "evaluation", "tests"):
        names.extend(f"{folder}/{p.name}" for p in sorted((ROOT/folder).glob("*.py")))
    names.extend(f"assignments_incorporated/artifacts/{name}" for name in (
        "SVM.joblib", "SVM_vectorizer.joblib", "SVM_feature_selector.joblib", "id3_model.joblib",
        "vectorizer.joblib", "feature_selector.joblib", "Bernoulli NB.joblib",
        "Multinomial NB.joblib", "gates.json", "bayes_scores.json"))
    names.extend(str(p.relative_to(ROOT)) for p in sorted((ROOT/"model/data/pilot").glob("*"))
                 if p.suffix == ".bin" or p.name == "manifest.json")
    for stage in ("base", "sft"):
        names.extend(f"model/weights/savant_{stage}/{file}"
                     for file in ("best.pt", "settings.json", "metrics.jsonl"))
    for report in ("answers", "quotes"):
        path = ROOT/f"evaluation/results/{report}_savant_sft.json"
        if path.is_file():
            names.append(str(path.relative_to(ROOT)))
    paths = [ROOT/name for name in names]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    expected = json.loads((ROOT/"evaluation/results/loss_savant.json").read_text())
    for stage in ("base", "sft"):
        with (ROOT/f"model/weights/savant_{stage}/best.pt").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected[stage]["sha256"]:
                raise ValueError(f"Wrong weights for {stage}")

    with zipfile.ZipFile(target, "x") as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT.parent))
    with zipfile.ZipFile(target) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Failed ZIP checksum for {bad}")
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n")
    print(target, len(paths), "files", target.stat().st_size, "bytes", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    package(p.parse_args().archive)
