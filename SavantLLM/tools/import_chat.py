"""Check a downloaded chat run before adding it beside the two original models."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import tempfile
import zipfile

import torch

from model.model_config import SavantConfig
from model.modelARC import SavantLLM
from model.paths import BASE, CHAT, RUNS, TOKENIZER
from model.pre_training import check_archive, load
from model.Tokens_for_pretraining import digest


# Make sure the export belongs to our model and to the best recorded validation step
def check_run(folder):
    settings = json.loads((folder/"settings.json").read_text())
    baseline = json.loads((folder/"baseline.json").read_text())["chat"]
    data = json.loads((folder/"chat_data.json").read_text())
    rows = [json.loads(line) for line in (folder/"metrics.jsonl").read_text().splitlines()]
    scores = [r for r in rows if "validation_loss" in r]
    if not scores or not math.isfinite(baseline) or any(
        not math.isfinite(r["validation_loss"]) or r["validation_loss"] != r["validation"]["chat"]
        for r in scores
    ):
        raise ValueError("Missing or non-finite validation score")
    best = min(scores, key=lambda r: r["validation_loss"])
    if best["validation_loss"] >= baseline:
        raise ValueError("No held-out improvement over the starting model")
    if settings["data"] != data["train"]["sha256"] or settings["dev"] != data["dev"]["sha256"]:
        raise ValueError("Training and validation splits have changed")
    if settings["stage"] != "chat" or settings["tokenizer"] != digest(TOKENIZER):
        raise ValueError("Expected the chat model with the local tokenizer")

    check_archive(folder/"best.pt")
    state = load(folder/"best.pt")
    if state["pretrained_sha256"] != digest(BASE) or state["config"] != asdict(SavantConfig()):
        raise ValueError("Wrong base model or architecture")
    if any(state[field] != settings[field] for field in ("config", "tokenizer", "stage", "base")):
        raise ValueError("Wrong source, tokenizer or stage")
    if any(state[field] != best[field] for field in ("step", "targets", "validation")):
        raise ValueError("Selected checkpoint does not match the validation log")

    # Check all tensors and do a small forward pass before making this file available
    weights = state["model"]
    if not torch.equal(weights["out.weight"], weights["tok_emb.weight"]):
        raise ValueError("Output weights and token embeddings do not agree")
    if not all(torch.isfinite(t).all().item() for t in weights.values()):
        raise ValueError("Non-finite parameters")
    with torch.device("meta"):
        model = SavantLLM(SavantConfig())
    model.load_state_dict(weights, strict=True, assign=True)
    model.out.weight = model.tok_emb.weight
    model.float().eval()
    with torch.inference_mode():
        logits = model(torch.tensor([[3, 5, 8, 6]]), last_only=True)
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite inference output")
    print("Steps trained", rows[-1]["step"], "of", settings["steps"], "targets", rows[-1]["targets"])
    print("Best step", best["step"], "initial loss", baseline, "selected", best["validation_loss"])


# Extract only the five expected files. Never overwrite an existing model directory
def import_chat(archive, checksum):
    if CHAT.parent.exists() or CHAT.parent.is_symlink():
        raise FileExistsError("A chat directory already exists")
    if digest(archive) != checksum.strip().lower():
        raise ValueError("The file does not match the SHA256 printed by Colab")
    # Match generator.load_model. Two CPU threads gave NaN logits on the demo PC
    torch.set_num_threads(1)
    names = {"best.pt", "metrics.jsonl", "baseline.json", "settings.json", "chat_data.json"}
    with tempfile.TemporaryDirectory(dir=RUNS) as temp, zipfile.ZipFile(archive) as z:
        if len(z.infolist()) != len(names) or set(z.namelist()) != names:
            raise ValueError("Unexpected files in the chat archive")
        folder = Path(temp) / "savant_chat"
        folder.mkdir()
        for name in names:
            limit = 220_000_000 if name == "best.pt" else 5_000_000
            if z.getinfo(name).file_size > limit:
                raise ValueError(f"Unexpected file size for {name}")
            with z.open(name) as src, (folder/name).open("xb") as out:
                shutil.copyfileobj(src, out)
        check_run(folder)
        (folder/"SHA256.txt").write_text(digest(folder/"best.pt") + "  best.pt\n")
        folder.rename(CHAT.parent)
    print("Chat model", CHAT)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("sha256", help="Result checksum printed by Colab")
    args = p.parse_args()
    import_chat(args.archive, args.sha256)
