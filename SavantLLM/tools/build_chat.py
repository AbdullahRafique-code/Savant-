"""Create an isolated Colab training ZIP and notebook for the chat branch."""
import argparse
import json
from pathlib import Path
import zipfile

from model.Tokens_for_pretraining import digest
from model.paths import BASE, MODEL, TOKENIZER
from model.pre_training import load, save_atomic


# The research instructions and QASPER checkpoint do not go into this ZIP
def pack(folder):
    original = load(BASE)
    if original["stage"] != "pretrain" or original["tokenizer"] != digest(TOKENIZER):
        raise ValueError("Wrong pretrained checkpoint")
    # Transfer half precision weights, load them into a float32 model before training
    original["fp32_source"] = digest(BASE)
    original["model"] = {k: v.half() for k, v in original["model"].items() if k != "out.weight"}
    original["model"]["out.weight"] = original["model"]["tok_emb.weight"]
    save_atomic(original, folder/"base16.pt")
    bundle = folder/"SavantChat01.zip"
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for name in ("__init__.py", "pre_training.py", "train_tokenizer.py", "tokenizer.json",
                     "paths.py", "sources.py", "model_config.py", "MultiAttentionHead.py",
                     "instruction_finetuning.py", "chat_format.py", "generator.py",
                     "Tokens_for_pretraining.py", "T_Block_Utils.py", "TransformerBlock.py",
                     "modelARC.py", "dataloaders.py"):
            z.write(MODEL / name, "model/" + name)
        for name in ("chat_train.jsonl", "chat_dev.jsonl", "chat_data.json"):
            z.write(folder/name, "chat_data/" + name)
        z.write(folder/"base16.pt", "base16.pt", compress_type=zipfile.ZIP_STORED)
    return bundle


# Waiting for the Files panel avoids buffering a large checkpoint in notebook output
START = """
import os, time, hashlib, json, zipfile, sys
from pathlib import Path
import torch, tokenizers
from google.colab import files

assert torch.cuda.is_available(), "Choose a GPU runtime and run again."
print("Device", torch.cuda.get_device_name(), flush=True)
work = Path("/content/savant_chat01")
archive = Path("/content/SavantChat01.zip")
print("Upload SavantChat01.zip in the Files panel. Waiting for the verified copy.", flush=True)
for _ in range(600):
    if archive.is_file() and archive.stat().st_size == FILESIZE:
        break
    time.sleep(2)
else:
    raise TimeoutError("Re-run after the upload completes.")
with archive.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == "FILEHASH", "Upload incomplete"
work.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    z.extractall(work)
os.chdir(work)
sys.path.insert(0, str(work))
print("Archive verified. Research checkpoint excluded.", flush=True)
"""

TRAIN = """
from model.pre_training import arguments, train, load
from model.Tokens_for_pretraining import digest
run = work / "model/weights/savant_chat"
options = ["--base", "base16.pt", "--run", "savant_chat", "--chat-data", "chat_data",
           "--epochs", "2", "--micro", "24", "--accum", "1", "--lr", "0.00006",
           "--eval-batches", "22", "--save-every", "250", "--minutes", "35"]
if (run/"latest.pt").is_file():
    options.append("--resume")
print(Path("chat_data/chat_data.json").read_text(), flush=True)
train(arguments(options))
"""

EXPORT = """
selected = load(run/"best.pt")
assert selected["stage"] == "chat" and selected["base"] == digest(Path("base16.pt"))
print("Best step", selected["step"], "response loss", selected["validation"]["chat"])
selected["pretrained_sha256"] = load(Path("base16.pt"))["fp32_source"]
selected["model"] = {k:v.half() for k,v in selected["model"].items() if k != "out.weight"}
selected["model"]["out.weight"] = selected["model"]["tok_emb.weight"]
export = work/"chat16.pt"
torch.save(selected, export)
result = work/"SavantChat01-result.zip"
with zipfile.ZipFile(result, "w") as z:
    z.write(export, "best.pt")
    for name in ["settings.json", "baseline.json", "metrics.jsonl"]:
        z.write(run/name, name)
    z.write("chat_data/chat_data.json", "chat_data.json")
print("RESULT", result.stat().st_size, digest(result), flush=True)
files.download(str(result))
"""


# Keep training, export and download separate so a download can be repeated safely
def notebook(folder, bundle):
    start = START.replace("FILESIZE", str(bundle.stat().st_size)).replace("FILEHASH", digest(bundle))
    cells = [dict(cell_type="markdown", metadata={}, source=[
        "# Savant 100M | General conversation\n",
        "Select a GPU and run all cells. Upload SavantChat01.zip to the Files panel at /content. "
        "Only the pretrained copy is used. Keep the downloaded result separate from the research branch."])]
    for source in (start, TRAIN, EXPORT):
        compile(source, "<colab>", "exec")
        cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                          source=source.strip().splitlines(True)))
    metadata = {"accelerator": "GPU", "colab": {"gpuType": "A100"},
                "kernelspec": {"display_name": "Python 3", "name": "python3"}}
    book = dict(nbformat=4, nbformat_minor=0, metadata=metadata, cells=cells)
    (folder/"SavantChat01.ipynb").write_text(json.dumps(book, indent=2), encoding="utf8")
    print(bundle, bundle.stat().st_size, digest(bundle))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    notebook(folder, pack(folder))
