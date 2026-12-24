"""Check a downloaded resume checkpoint on CPU. Never replace an existing run."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import torch
from model.modelARC import SavantLLM
from model.model_config import SavantConfig
from model.train_tokenizer import TOKENIZER
from model.Tokens_for_pretraining import digest


# Checking the checkpoint before using it for recovery
def verify(path):
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f"Damaged archive member: {bad}")
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    settings = state["settings"]
    if settings["tokenizer"] != digest(TOKENIZER):
        raise ValueError("Tokenizer fingerprint mismatch")
    if len(state["optimizer"]["state"]) == 0:
        raise ValueError("Missing optimizer moments")
    if not 0 < state["next_step"] <= settings["steps"]:
        raise ValueError("Invalid cursor")
    config = SavantConfig(**settings["config"])
    with torch.device("meta"):
        model = SavantLLM(config)
    model.load_state_dict(state["model"], assign=True)
    torch.set_num_threads(1)
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor([[3, 4, 6]]))
        if not torch.isfinite(logits).all():
            raise ValueError("Invalid logits")
    report = {"stage":settings["stage"], "completed_updates":state["next_step"],
              "targets":state["targets"], "best_validation":state["best"],
              "optimizer_entries":len(state["optimizer"]["state"]), "sha256":digest(path)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    verify(parser.parse_args().path)
