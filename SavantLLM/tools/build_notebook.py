"""Build an inspectable, transportable Colab notebook from the same local modules."""
import base64
import hashlib
import json
from pathlib import Path
import zipfile
from textwrap import wrap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"tools"/"notebooks"
OUT.mkdir(exist_ok=True)
files = ["__init__.py", "paths.py", "model_config.py", "MultiAttentionHead.py", "T_Block_Utils.py", "TransformerBlock.py",
         "modelARC.py", "sources.py", "train_tokenizer.py", "Tokens_for_pretraining.py",
         "dataloaders.py", "instruction_finetuning.py", "pre_training.py", "streaming.py",
         "cloud_train.py", "tokenizer.json"]
bundle = OUT/"Savant_training.zip"
with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for name in files:
        z.write(ROOT/"model"/name, "model/"+name)

raw = bundle.read_bytes()
encoded = "\n".join(wrap(base64.b64encode(raw).decode(), 180))
sha256 = hashlib.sha256(raw).hexdigest()
notebook = {"nbformat":4, "nbformat_minor":0,
            "metadata":{"kernelspec":{"name":"python3","display_name":"Python 3"},
                        "accelerator":"GPU","colab":{"gpuType":"A100","provenance":[]}},
            "cells":[]}


# Add a code or markdown cell to the Colab notebook
def cell(text, md=False, hidden=False):
    entry = {"cell_type":"markdown" if md else "code", "metadata":{},
             "source":text.strip().splitlines(keepends=True)}
    if not md:
        entry.update(outputs=[], execution_count=None)
    if hidden:
        entry["metadata"]["cellView"] = "form"
    notebook["cells"].append(entry)


cell("""# Savant · 100M research assistant
The first cell verifies the assigned GPU and sets a maximum session time. Check the Colab resource panel before starting training.
The bundle contains the project Python modules and a custom BPE tokenizer. The corpus and QASPER are downloaded from their public sources by the runtime. Keep this tab open and download results before disconnecting. Colab runtime storage is temporary.
""", True)

cell('''
import os, sys, time, threading, subprocess
from pathlib import Path
from google.colab import runtime, files
import torch
print("Torch", torch.__version__)
assert torch.cuda.is_available(), "Select GPU under Runtime > Change runtime type"
print(torch.cuda.get_device_name(), round(torch.cuda.get_device_properties(0).total_memory/2**30), "GiB")
os.environ["RAYON_NUM_THREADS"] = str(min(8, max(2, os.cpu_count()-1)))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
if "session_start" not in globals():
    session_start = time.monotonic()
    # Safety cutoff. End the session sooner after retrieving the results.
    cutoff = threading.Timer(8*3600, runtime.unassign)
    cutoff.daemon = True
    cutoff.start()
print("Check the hourly compute unit rate in Resources.")
''')

cell('''#@title Unpack Savant source and tokenizer
import base64, hashlib, io, zipfile
root = Path("/content/SavantLLM")
root.mkdir(exist_ok=True)
os.chdir(root)
archive = base64.b64decode("""\n''' + encoded + '''\n""")
assert hashlib.sha256(archive).hexdigest() == "''' + sha256 + '''"
with zipfile.ZipFile(io.BytesIO(archive)) as z:
    print(z.namelist())
    z.extractall(root)
import tokenizers, pyarrow, requests
print("Libraries", tokenizers.__version__, pyarrow.__version__)
''', hidden=True)

cell('''
# Running the same Python training modules as the local project
def run(*args):
    process = subprocess.Popen([sys.executable, "-u", *args], cwd=root,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
        if process.wait():
            raise RuntimeError(f"Failed to run {args[0]}")
    finally:
        if process.poll() is None:
            process.terminate()

run("-m", "model.instruction_finetuning")
''')
cell('''
# Train and time a real run. Progress and metrics are saved in model/weights/.
remaining = 440 - (time.monotonic()-session_start)/60
assert remaining > 30
run("-m", "model.cloud_train", "--minutes", str(remaining), "--micro", "8",
    "--save-every", "1500", "--snapshot-every", "15000")
''')
cell('''
# Save the base and instruction checkpoints, metrics and tokenizer to this computer.
files.download(str(root/"savant_results.zip"))
''')
cell("""### Recovery
While training, use Colab's Files pane to download a numbered snapshot such as **model/weights/savant_base/latest-015000.pt**. Each numbered file stays fixed during transfer. The rolling latest.pt and best.pt files can change while downloading. Verify a snapshot locally with python -m tools.verify_checkpoint before using it.

If training has stopped and the runtime still has the original files, rerun the training cell to resume from the most recent optimizer checkpoint. A runtime reset removes those files. Select **Runtime → Disconnect and delete runtime** once the archive has been verified.""", True)

path = OUT/"Savant_Colab.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf8")
for entry in notebook["cells"]:
    if entry["cell_type"] == "code":
        compile("".join(entry["source"]), path.name, "exec")
print(path, path.stat().st_size, "bytes", sha256)
