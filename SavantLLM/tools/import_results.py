"""Validate Colab exports before activating the cloud model in the local desk."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
import torch
from model.modelARC import SavantLLM
from model.model_config import SavantConfig
from model.pre_training import load, RUNS
from model.paths import TOKENIZER, DATA
from model.Tokens_for_pretraining import digest


# Check the downloaded results before placing them in the local project
def import_results(archive):
    RUNS.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=RUNS) as tmp, zipfile.ZipFile(archive) as z:
        work = Path(tmp)
        if z.read("data/tokenizer.json") != TOKENIZER.read_bytes():
            raise ValueError("Cloud tokenizer differs from local tokenizer")
        for stage in ("base", "sft"):
            folder = f"savant_{stage}"
            if (RUNS/folder).exists():
                raise FileExistsError(f"Existing cloud result already installed in {RUNS/folder}")
            (work/folder).mkdir()
            names = ["settings.json", "metrics.jsonl", "best.pt"]
            if stage == "base" and "runs/savant_base/continuation.json" in z.namelist():
                names.append("continuation.json")
            for name in names:
                member = z.getinfo(f"runs/{folder}/{name}")
                if member.file_size > 500_000_000:
                    raise ValueError("Unexpected export size")
                with z.open(member) as src, (work/folder/name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            state = load(work/folder/"best.pt")
            if stage == "base" and "data/savant/manifest.json" in z.namelist():
                info = json.loads(z.read("data/savant/manifest.json"))
                local = DATA/"full"/"manifest.json"
                if local.is_file() and info != json.loads(local.read_text()):
                    raise ValueError("Cloud corpus differs from the local corpus")
                (work/folder/"manifest.json").write_text(json.dumps(info, indent=2))
            if state["stage"] != ("pretrain" if stage=="base" else "sft"):
                raise ValueError("Unexpected model stage")
            if state["tokenizer"] != digest(TOKENIZER):
                raise ValueError("Mismatched tokenizer hash")
            if stage == "sft" and state["base"] != digest(work/"savant_base"/"best.pt"):
                raise ValueError("SFT was trained on a different base")
            config = SavantConfig(**state["config"])
            if config != SavantConfig():
                raise ValueError("Unexpected architecture")
            model = SavantLLM(config)
            model.load_state_dict(state["model"])
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError("Non-finite model weights")
            model.eval()
            with torch.inference_mode():
                if not torch.isfinite(model(torch.tensor([[3, 4, 6]]))).all():
                    raise ValueError("Bad inference values")
            rows = [json.loads(line) for line in (work/folder/"metrics.jsonl").read_text().splitlines()]
            if not any(row["step"] == state["step"] and row["targets"] == state["targets"]
                       and row.get("validation") == state["validation"] for row in rows):
                raise ValueError("Export does not match a validated step in the training log")
            print(folder, "export step", state["step"], "trained targets", rows[-1]["targets"],
                  "validation", state["validation"])
            del state, model
        for folder in ("savant_base", "savant_sft"):
            (work/folder).rename(RUNS/folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    import_results(p.parse_args().archive)
