"""Shared training loop for next-token pretraining and response-only SFT."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import time
import zipfile

import torch
import torch.nn.functional as F
from model.dataloaders import SavantDataset, InstructionDataset
from model.model_config import SavantConfig
from model.modelARC import SavantLLM
from model.sources import DATA, MIX
from model.Tokens_for_pretraining import digest
from model.train_tokenizer import TOKENIZER

from model.paths import RUNS


# Linear warmup + cosine decay to 10% of the peak LR
def get_lr(step, steps, peak):
    warmup = min(2000, max(1, round(steps * 0.03)))

    # Gradually increasing the LR for the first few steps
    if step < warmup:
        return peak * (step+1) / warmup

    # Cosine decay for the remaining steps
    progress = (step+1-warmup) / (steps-warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


# Finish writing the new checkpoint before replacing the previous one
def save_atomic(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


# Map the saved tensors to CPU first so loading does not fill GPU memory
def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


# Checking for an incomplete or corrupted checkpoint
def check_archive(path):
    # An interrupted download can mix two checkpoints and still open in torch.load.
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"Checkpoint checksum failed for {bad}. Use an intact snapshot.")


# Keep the completed step available while latest.pt keeps changing
def snapshot(path, step):
    """Link a completed, atomically replaced save to a stable download name."""
    dest = path.with_name(f"{path.stem}-{step:06}.pt")
    if dest.exists():
        raise FileExistsError(dest)
    os.link(path, dest)
    print("Download", dest.name, "SHA256", digest(dest), flush=True)


# FP32 on CPU and older GPUs, BF16 or FP16 on newer GPUs
def precision(device):
    if device.type == "cpu" or torch.cuda.get_device_capability()[0] < 7:
        return torch.float32
    # A T4 can report emulated BF16 support. Use native FP16 on that card
    native_bf16 = torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
    return torch.bfloat16 if native_bf16 else torch.float16


# Flatten batch + sequence dimensions for cross entropy
def token_loss(logits, y):
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum",
                           ignore_index=-100)


# Forward pass with mixed precision on supported GPUs
def loss_sum(model, x, y, device, dtype, criterion=token_loss):
    x, y = x.to(device), y.to(device)
    amp = torch.autocast("cuda", dtype=dtype) if dtype != torch.float32 else nullcontext()
    with amp:
        logits = model(x)
        return criterion(logits, y)


# Validation loss per target token (ignoring the masked positions)
@torch.no_grad()
def evaluate(model, dataset, device, dtype, micro=1, batches=4):
    model.eval()
    total = torch.zeros((), device=device)
    tokens = 0
    try:
        for idx in range(0, min(len(dataset), batches*micro), micro):
            x, y = dataset.batch(idx, micro)
            total += loss_sum(model, x, y, device, dtype).float()
            tokens += (y != -100).sum().item()
        if not tokens:
            raise ValueError("No validation targets")
        value = total.item()/tokens
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite validation loss")
        return value
    finally:
        model.train()


# Parameters for pretraining and instruction fine tuning
def arguments(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data", default="pilot")
    p.add_argument("--base", type=Path, help="Base export to start instruction tuning")
    p.add_argument("--chat-data", type=Path, help="Separate directory with chat_train and chat_dev JSONL")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--steps", type=int, default=0, help="0 uses the whole split")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int, default=77)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--minutes", type=float, default=0, help="Soft training time limit")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--continue-export", type=Path, help="Continue the live stream from base weights with a new optimizer")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--snapshot-every", type=int, default=0,
                   help="Keep immutable download names every N steps, on a filesystem with hard links")
    args = p.parse_args(argv)
    if args.chat_data is not None and (not args.base or args.run != "savant_chat"):
        p.error("Chat training needs --base and its own --run savant_chat")
    if args.chat_data is None and args.run == "savant_chat":
        p.error("savant_chat requires --chat-data")
    if min(args.micro, args.accum, args.epochs, args.save_every, args.eval_batches) < 1:
        p.error("Batch size, accumulation, epochs and intervals must be positive")
    if args.steps < 0 or args.minutes < 0 or args.snapshot_every < 0:
        p.error("Use a nonnegative limit")
    if args.snapshot_every % args.save_every:
        p.error("Use a snapshot interval divisible by the save interval")
    return args


# Shared training loop for both stages
def train(args, stream=None):
    torch.set_num_threads(1)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Hardware check and precision selection
    device = torch.device(args.device)
    dtype = precision(device)
    run = RUNS / args.run
    if args.chat_data is not None:
        # Avoid following a link into either of the original weight directories
        if run.resolve() != RUNS.resolve() / "savant_chat":
            raise ValueError("Use a separate savant_chat folder")
        if run.exists() and not args.resume and any(run.iterdir()):
            raise FileExistsError("Move the previous chat run or use --resume")
    run.mkdir(parents=True, exist_ok=True)
    latest = run / "latest.pt"
    if latest.exists() and not args.resume:
        raise FileExistsError(f"{run} already exists. Resume or choose a different run.")
    tok_hash = digest(TOKENIZER)

    # Passing the pretrained checkpoint switches to instruction fine tuning
    sft = args.base is not None
    config = SavantConfig.tiny() if args.tiny else SavantConfig()
    if sft:
        check_archive(args.base)
        base = load(args.base)
        if base["tokenizer"] != tok_hash or base["stage"] != "pretrain":
            raise ValueError("Expected a matching pretrained model")
        config = SavantConfig(**base["config"])
        if args.chat_data is not None:
            dataset = InstructionDataset(args.chat_data/"chat_train.jsonl", config.context_length, args.seed)
            validation = {"chat": InstructionDataset(args.chat_data/"chat_dev.jsonl", config.context_length)}
        else:
            dataset = InstructionDataset(DATA/"sft_train.jsonl", config.context_length, args.seed)
            validation = {"sft": InstructionDataset(DATA/"sft_dev.jsonl", config.context_length)}
    elif stream is not None:
        dataset, validation = stream
    else:
        folder = DATA / args.data
        dataset = SavantDataset(folder, config.context_length, seed=args.seed)
        validation = {src: SavantDataset(folder, config.context_length, "val", only=src)
                      for src in MIX}

    # Effective batch size after gradient accumulation
    batch = args.micro * args.accum
    per_epoch = math.ceil(len(dataset)/batch)
    steps = min(args.steps or per_epoch*args.epochs, per_epoch*args.epochs)
    peak = args.lr or (3e-5 if sft else 5e-4)
    settings = dict(config=asdict(config), stage="sft" if sft else "pretrain",
                    tokenizer=tok_hash, data=dataset.signature, seed=args.seed,
                    steps=steps, micro=args.micro, accum=args.accum, peak=peak,
                    base=digest(args.base) if sft else None)
    if args.chat_data is not None:
        settings.update(stage="chat", dev=validation["chat"].signature)
    raw = SavantLLM(config)
    if sft:
        raw.load_state_dict(base["model"])
        del base
    raw.to(device)
    if args.chat_data is not None and not args.resume:
        # Measure the starting model on the same held-out prompts as the trained model
        baseline = evaluate(raw, validation["chat"], device, dtype, args.micro, args.eval_batches)
        (run/"baseline.json").write_text(json.dumps({"chat": baseline}))
        print("Initial chat response loss", baseline, flush=True)

    # Weight decay for the weight matrices only (skip biases and LayerNorm)
    groups = [{"params": [p for p in raw.parameters() if (p.ndim >= 2) == decay],
               "weight_decay": 0.1 if decay else 0.0} for decay in (True, False)]
    optimizer = torch.optim.AdamW(groups, lr=peak, betas=(0.9, 0.95),
                                  fused=device.type == "cuda" and dtype != torch.float32)

    # Gradient scaling for FP16
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    step = consumed = positions = 0
    best = float("inf")

    # Recovery from weights only, starting the optimizer again
    if args.continue_export:
        if args.resume or sft or stream is None:
            raise ValueError("Export continuation requires pretraining with the original streaming order")
        check_archive(args.continue_export)
        state = load(args.continue_export)
        if state["config"] != asdict(config) or state["tokenizer"] != tok_hash or state["stage"] != "pretrain":
            raise ValueError("Wrong base export")
        step = state["step"]
        consumed = positions = state["targets"]
        if consumed != step*batch*config.context_length or not 0 < step < steps:
            raise ValueError("Checkpoint does not align with the original stream or batch size")
        raw.load_state_dict(state["model"])
        del state
        print("Continuing from saved weights with fresh Adam moments at update", step, flush=True)
        (run/"continuation.json").write_text(json.dumps({"from_step":step, "from_targets":consumed,
            "optimizer":"reset", "sha256":digest(args.continue_export)}, indent=2))

    # Full checkpoint resume with the optimizer and step number
    if args.resume:
        check_archive(latest)
        ckpt = load(latest)
        if ckpt["settings"] != settings:
            raise ValueError("Resume settings or dataset have changed")
        raw.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler"])
        step, consumed, positions = ckpt["next_step"], ckpt["targets"], ckpt["positions"]
        best = ckpt["best"]
        random.setstate(ckpt["python_rng"])
        torch.set_rng_state(ckpt["cpu_rng"])
        if device.type == "cuda" and ckpt["gpu_rng"] is not None:
            torch.cuda.set_rng_state(ckpt["gpu_rng"])
        del ckpt

    # Optional speedup for training on a supported GPU
    model = torch.compile(raw) if args.compile else raw
    criterion = torch.compile(token_loss) if args.compile else token_loss
    model.train()
    print(args.run, sum(p.numel() for p in raw.parameters()), "parameters", device, dtype,
          "start", step, "planned", steps, flush=True)
    (run/"settings.json").write_text(json.dumps(settings, indent=2))
    start_time = last_time = time.monotonic()
    last_count = consumed
    retries = 0
    continuation = run/"continuation.json"
    restart_step = json.loads(continuation.read_text())["from_step"] if continuation.exists() else None

    # The training loop
    while step < steps:
        epoch, offset = divmod(step, per_epoch)
        if sft and (offset == 0 or getattr(dataset, "epoch", -1) != epoch):
            dataset.shuffle(epoch)
            dataset.epoch = epoch
        start = offset * batch
        stop = min(start + batch, len(dataset))
        chunks = [dataset.batch(i, min(args.micro, stop-i)) for i in range(start, stop, args.micro)]

        # Count only real targets across all the micro batches
        n = sum((y != -100).sum().item() for _, y in chunks)

        # Setting the LR for this step
        lr = get_lr(step, steps, peak)
        if restart_step is not None:
            lr *= min(1, (step-restart_step+1)/100)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # Clear old gradients once per optimizer step
        optimizer.zero_grad(set_to_none=True)
        running = torch.zeros((), device=device)

        # Forward + backward pass, accumulating the gradients
        for x, y in chunks:
            loss = loss_sum(model, x, y, device, dtype, criterion) / n
            scaler.scale(loss).backward()
            running += loss.detach()

        # Undo scaling before clipping the gradient norm
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0,
                                               error_if_nonfinite=not scaler.is_enabled())

        # Skip the step and retry if FP16 overflowed
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < old_scale:
            retries += 1
            if retries > 8:
                raise FloatingPointError("Repeated FP16 overflow")
            continue
        retries = 0
        step += 1
        consumed += n
        positions += sum(x.numel() for x, _ in chunks)
        timed_out = args.minutes and time.monotonic()-start_time >= args.minutes*60
        save = step == steps or step % args.save_every == 0 or timed_out

        # Training loss, tokens per second and GPU memory
        if step <= 3 or step % 10 == 0 or save:
            value = running.item()
            if not math.isfinite(value):
                raise FloatingPointError("Invalid training loss")
            now = time.monotonic()
            stats = dict(step=step, loss=round(value, 5), grad=round(norm.item(), 4),
                         lr=lr, targets=consumed, positions=positions,
                         tokens_sec=round((consumed-last_count)/max(1e-6, now-last_time)),
                         elapsed_seconds=round(now-start_time, 1))
            if device.type == "cuda":
                stats["peak_MiB"] = torch.cuda.max_memory_allocated()//2**20

            # Validation and checkpointing
            if save:
                losses = {k: evaluate(raw, v, device, dtype, args.micro, args.eval_batches)
                          for k, v in validation.items()}
                score = losses[settings["stage"]] if sft else sum(losses[k]*MIX[k]/100 for k in MIX)
                stats["validation"] = losses
                stats["validation_loss"] = score
                export = dict(model=raw.state_dict(), config=asdict(config), tokenizer=tok_hash,
                              stage=settings["stage"], step=step, targets=consumed,
                              validation=losses, base=settings["base"])

                # best.pt for inference, latest.pt for resuming training
                if score < best:
                    best = score
                    save_atomic(export, run/"best.pt")
                save_atomic(dict(model=raw.state_dict(), optimizer=optimizer.state_dict(),
                                 settings=settings, next_step=step, targets=consumed,
                                 positions=positions, best=best, scaler=scaler.state_dict(),
                                 python_rng=random.getstate(), cpu_rng=torch.get_rng_state(),
                                 gpu_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None),
                            latest)
                if args.snapshot_every and step % args.snapshot_every == 0:
                    snapshot(latest, step)
                if step == steps or timed_out:
                    save_atomic(export, run/"final.pt")
            if save or step <= 3 or step % 100 == 0:
                print(json.dumps(stats), flush=True)
            with (run/"metrics.jsonl").open("a") as f:
                f.write(json.dumps(stats)+"\n")
            last_time, last_count = time.monotonic(), consumed
        if timed_out:
            print("Time limit reached, saved partial training progress.")
            break


if __name__ == "__main__":
    train(arguments())
