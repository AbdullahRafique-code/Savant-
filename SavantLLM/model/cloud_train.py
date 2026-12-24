"""One GPU. Overlap CPU preparation with GPU updates and reserve time for SFT."""
import argparse
from pathlib import Path
import json
import subprocess
import sys
import time
import zipfile

from model.sources import DATA, MIX
from model.pre_training import RUNS, arguments, train
from model.streaming import LiveDataset
from model.Tokens_for_pretraining import digest
from model.sources import REVISIONS
from model.train_tokenizer import TOKENIZER


# Check the token counts against the planned split before reusing a corpus
def check_packed(folder, train_tokens, val_tokens):
    """Check prebuilt splits before replaying the same shuffled stream on another GPU."""
    manifest = json.loads((folder/"manifest.json").read_text())
    if [row["source"] for row in manifest] != list(MIX):
        raise ValueError("Unexpected corpus sources")
    for row in manifest:
        name = row["source"]
        if row["revision"] != REVISIONS[name][1] or row["tokenizer"] != digest(TOKENIZER):
            raise ValueError(f"Source revision or tokenizer changed for {name}")
        for split, total in (("train", train_tokens), ("val", val_tokens)):
            path = folder/f"{split}_{name}.bin"
            expected = total * MIX[name] // 100
            if row["counts"][split] != expected or path.stat().st_size != 2*expected:
                raise ValueError(f"Unexpected split size for {path}")
            if digest(path) != row["sha256"][split]:
                raise ValueError(f"Checksum mismatch for {path}")


# Reserve time for fine tuning after pretraining finishes
def launch(minutes, micro, total, validation_tokens, limit, sft_steps, save_every, prefix,
           continue_export=None, compile_model=False, snapshot_every=0, packed_data=None):
    if micro < 1 or 16 % micro:
        raise ValueError("Choose microbatch 1, 2, 4, 8 or 16")
    if minutes <= 0:
        raise ValueError("Specify a positive time budget")
    folder = packed_data or DATA/prefix
    base = RUNS/f"{prefix}_base"
    sft = RUNS/f"{prefix}_sft"
    end = time.monotonic() + minutes*60
    # Budget for SFT, export and download is separate from pretraining.
    reserve = min(minutes * 0.15, 10)
    if continue_export:
        previous = json.loads((continue_export.parent/"settings.json").read_text())
        if previous["stage"] != "pretrain" or previous["seed"] != 77 or previous["micro"]*previous["accum"] != 16:
            raise ValueError("Incompatible original training settings")
    if packed_data:
        check_packed(folder, total, validation_tokens)
        builder = None
    else:
        builder = subprocess.Popen([sys.executable, "-u", "-m", "model.Tokens_for_pretraining",
                                    "--name", prefix, "--remote", "--train", str(total),
                                    "--val", str(validation_tokens)])
    try:
        # Using the same window order when we resume a streamed run
        def dataset(split, count, only=None):
            totals = {s: count*p//100 for s, p in MIX.items()}
            return LiveDataset(folder, 2048, totals, split=split, only=only,
                               producer=builder, deadline=end-reserve*60)

        training = dataset("train", total)
        validation = {src: dataset("val", validation_tokens, src) for src in MIX}
        params = ["--run", base.name, "--micro", str(micro), "--accum", str(16//micro),
                  "--save-every", str(save_every), "--eval-batches", "1",
                  "--snapshot-every", str(snapshot_every),
                  "--steps", str(limit), "--minutes", str(max(.1,(end-time.monotonic())/60-reserve))]
        if compile_model:
            params += ["--compile"]
        if (base/"latest.pt").exists():
            params += ["--resume"]
        elif continue_export:
            if training.signature != previous["data"] or previous["steps"] != (len(training)+15)//16 or limit:
                raise ValueError("Different stream or schedule")
            params += ["--continue-export", str(continue_export)]
        try:
            train(arguments(params), (training, validation))
        except (TimeoutError, RuntimeError) as exc:
            if not (base/"best.pt").exists() or not ("Corpus" in str(exc)):
                raise
            print("PARTIAL PRETRAINING", exc, flush=True)
    finally:
        if builder is not None and builder.poll() is None:
            builder.terminate()
            builder.wait(timeout=30)
    if not (base/"best.pt").exists():
        raise RuntimeError("No valid base checkpoint available")
    sft_args = ["--run", sft.name, "--base", str(base/"best.pt"),
                "--micro", str(min(4, micro)), "--accum", str(max(1, 8//min(4, micro))),
                "--save-every", "100", "--eval-batches", "12", "--epochs", "2",
                "--steps", str(sft_steps), "--minutes", str(max(.1, (end-time.monotonic())/60))]
    if (sft/"latest.pt").exists():
        sft_args += ["--resume"]
    train(arguments(sft_args))
    with zipfile.ZipFile(f"{prefix}_results.zip", "w", allowZip64=True) as out:
        # Keep the original export format so the older Colab archives still import.
        out.write(TOKENIZER, "data/tokenizer.json")
        if (folder/"manifest.json").exists():
            out.write(folder/"manifest.json", f"data/{prefix}/manifest.json")
        for run in (base, sft):
            for name in ("best.pt", "metrics.jsonl", "settings.json", "continuation.json"):
                if (run/name).exists():
                    out.write(run/name, f"runs/{run.name}/{name}")
    print("Saved both stages in", f"{prefix}_results.zip", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--micro", type=int, default=8)
    parser.add_argument("--train", type=int, default=2_160_000_000)
    parser.add_argument("--val", type=int, default=40_000_000)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--sft-steps", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--prefix", default="savant")
    parser.add_argument("--continue-export", type=Path)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--snapshot-every", type=int, default=0)
    parser.add_argument("--packed-data", type=Path, help="Directory containing all six .bin files and manifest.json")
    args = parser.parse_args()
    launch(args.minutes, args.micro, args.train, args.val, args.steps, args.sft_steps,
           args.save_every, args.prefix, args.continue_export, args.compile, args.snapshot_every,
           args.packed_data)
