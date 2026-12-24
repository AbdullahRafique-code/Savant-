"""One seeded permutation of packed windows. A cursor always points to the next window."""
import json
import math
import numpy as np
import torch
from model.Tokens_for_pretraining import digest
from model.train_tokenizer import TOKENIZER
from model.sources import MIX


class SavantDataset:
    # Memory mapping the packed files so we do not load 2.2B tokens into RAM
    def __init__(self, folder, context_length, split="train", seed=77, only=None):
        self.context = context_length
        self.arrays = []
        sizes = []
        manifest = json.loads((folder / "manifest.json").read_text())
        self.signature = digest(folder / "manifest.json")
        for info in manifest:
            source = info["source"]
            if only and source != only:
                continue
            if info["tokenizer"] != digest(TOKENIZER):
                raise ValueError("Tokenizer mismatch")
            path = folder / f"{split}_{source}.bin"
            if digest(path) != info["sha256"][split]:
                raise ValueError(f"Checksum mismatch: {path}")
            tokens = np.memmap(path, mode="r", dtype="<u2")
            if len(tokens) != info["counts"][split] or len(tokens) < 2:
                raise ValueError(f"Invalid token count in {path}")
            self.arrays.append(tokens)
            sizes.append(math.ceil((len(tokens)-1) / context_length))
        self.offsets = np.cumsum([0] + sizes)
        self.order = np.random.default_rng(seed).permutation(self.offsets[-1])

    # Total number of context windows across the sources
    def __len__(self):
        return len(self.order)

    # x is the input, y is shifted by 1 token (-100 for padding)
    def batch(self, start, count):
        indices = self.order[start:start+count]
        x = np.full((len(indices), self.context), 1, dtype=np.int64)
        y = np.full_like(x, -100)
        for i, idx in enumerate(indices):
            src = np.searchsorted(self.offsets, idx, side="right") - 1
            pos = (idx-self.offsets[src]) * self.context
            window = self.arrays[src][pos:pos+self.context+1]
            n = len(window)-1
            x[i, :n], y[i, :n] = window[:-1], window[1:]
        return torch.from_numpy(x), torch.from_numpy(y)


class InstructionDataset:
    # Reading the tokenized question and answer pairs
    def __init__(self, path, context_length, seed=77):
        self.signature = digest(path)
        self.rows = []
        self.context = context_length
        self.seed = seed
        with path.open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                if row["tokenizer"] != digest_cached():
                    raise ValueError("SFT tokenizer mismatch")
                if 1 < row["start"] < len(row["ids"]) <= context_length + 1:
                    self.rows.append(row)
        if not self.rows:
            raise ValueError("No instruction fits the context")
        self.shuffle(0)

    # Shuffle examples for each epoch with a fixed seed
    def shuffle(self, epoch):
        self.order = np.random.default_rng(self.seed+epoch).permutation(len(self.rows))

    # Each instruction example takes one row
    def __len__(self):
        return len(self.rows)

    # Mask the prompt and padding, only the answer contributes to the loss
    def batch(self, start, count):
        rows = [self.rows[i] for i in self.order[start:start+count]]
        length = max(len(r["ids"])-1 for r in rows)
        x = torch.full((len(rows), length), 1, dtype=torch.long)
        y = torch.full_like(x, -100)
        for i, row in enumerate(rows):
            ids = torch.tensor(row["ids"])
            x[i, :len(ids)-1] = ids[:-1]
            # Logit at start-1 predicts the first response token.
            y[i, row["start"]-1:len(ids)-1] = ids[row["start"]:]
        return x, y


from functools import lru_cache


# Hash the same tokenizer once for the instruction data
@lru_cache
def digest_cached():
    return digest(TOKENIZER)
