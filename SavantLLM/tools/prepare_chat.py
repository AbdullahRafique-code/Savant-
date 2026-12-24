"""Prepare short, English conversations separately from the QASPER files."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer

from model.chat_format import chat_prompt
from model.instruction_finetuning import plain
from model.paths import TOKENIZER
from model.Tokens_for_pretraining import digest


# Pin both public datasets. One shard supplies the broader instruction examples
EVERYDAY = "smoltalk/resolve/5feaf2fd3ffca7c237fc38d1861bc30365d48ffa/data/everyday-conversations"
SMALL = "smol-smoltalk/resolve/f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc/data"
ALLOWED = {"smol-magpie-ultra-short", "openhermes-50k"}
CONTEXT = 384


# The full QASPER and pretraining folders are never part of this export
def source(folder, split, everyday):
    parts = 1 if everyday or split == "test" else 4
    name = f"{split}-00000-of-{parts:05}.parquet"
    path = folder / (("everyday-conversations_" if everyday else "") + name)
    if not path.exists():
        url = f"https://huggingface.co/datasets/HuggingFaceTB/{EVERYDAY if everyday else SMALL}/{name}"
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with path.with_suffix(".part").open("wb") as out:
                for chunk in response.iter_content(1024 * 1024):
                    out.write(chunk)
        path.with_suffix(".part").replace(path)
    return path


# Keep the opening and follow-ups from daily conversations. For general
# instructions only take the first self-contained question and response
def turns(path, everyday):
    for batch in pq.ParquetFile(path).iter_batches(1024):
        for item in batch.to_pylist():
            kind = "everyday" if everyday else item["source"]
            if not everyday and kind not in ALLOWED:
                continue
            messages = item["messages"]
            history = []
            for i in range(0, min(len(messages)-1, 8 if everyday else 2), 2):
                user, bot = messages[i:i+2]
                if (user["role"], bot["role"]) != ("user", "assistant"):
                    break
                question, reply = plain(user["content"]), plain(bot["content"])
                if not question or not reply or len(question) > 520 or len(reply) > 1100:
                    break
                if re.search(r"(?i)as an ai language model|chatgpt|openai|<\|.+?\|>|https?://|[\u4e00-\u9fff]|```",
                             question + " " + reply):
                    break
                yield question, reply, history, kind
                history.append((question, reply))


# Group identical prompts across splits to keep evaluation prompts out of training
def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOKENIZER))
    fingerprint = digest(TOKENIZER)
    seen, stats = set(), {}
    for split, label, limits in [("test", "dev", (128, 384)), ("train", "train", (6000, 18000))]:
        examples = []
        for everyday, cap in zip((True, False), limits):
            file = source(folder, split, everyday)
            count = 0
            for question, reply, history, kind in turns(file, everyday):
                target = tok.encode(reply + "[endturn]").ids
                if not 2 <= len(target) <= 256:
                    continue
                try:
                    prefix = chat_prompt(tok, question, history, CONTEXT+1-len(target))
                except ValueError:
                    continue
                if history and prefix.count(tok.token_to_id("[user]")) < 2:
                    continue
                key = tuple(prefix)
                if key in seen:
                    continue
                seen.add(key)
                examples.append(dict(ids=prefix+target, start=len(prefix), tokenizer=fingerprint,
                                     source=kind))
                count += 1
                if count >= cap:
                    break
        random.Random(77).shuffle(examples)
        if len(examples) < (200 if split == "test" else 5000):
            raise ValueError("Too few chat examples")
        save = folder / f"chat_{label}.jsonl"
        with save.open("w", encoding="utf8") as out:
            for row in examples:
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
        stats[label] = dict(examples=len(examples), sources=dict(Counter(r["source"] for r in examples)),
                            targets=sum(len(r["ids"])-r["start"] for r in examples), sha256=digest(save))
        print(label, stats[label], flush=True)
    (folder/"chat_data.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    prepare(p.parse_args().folder)
