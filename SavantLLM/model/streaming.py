"""Read complete windows while the source builders write later parts of the corpus."""
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from model.sources import MIX, REVISIONS


class LiveDataset:
    # Plan the order of source windows while the token files are still being written
    def __init__(self, root, context, totals, seed=77, split="train", only=None,
                 producer=None, deadline=float("inf")):
        self.root = root
        self.context = context
        self.split = split
        self.producer = producer
        self.deadline = deadline
        self.sources = [only] if only else list(MIX)
        self.sizes = [totals[s] for s in self.sources]
        self.signature = hashlib.sha256(json.dumps([totals, REVISIONS, seed]).encode()).hexdigest()
        # Shuffle each group of 80 windows. The mix stays 3:1:1 across each full group.
        rng = np.random.default_rng(seed)
        windows = np.array([math.ceil((n-1)/context) for n in self.sizes])
        ids = []
        counts = np.zeros(len(windows), dtype=np.int64)
        stride = np.array([MIX[s]//20 * 16 for s in self.sources])
        while np.any(counts < windows):
            group = []
            for src, count in enumerate(counts):
                end = min(count+stride[src], windows[src])
                group.extend((src, i) for i in range(count, end))
                counts[src] = end
            if split == "train":
                rng.shuffle(group)
            ids.extend(group)
        self.order = np.asarray(ids, dtype=np.int32)

    # Total planned windows in this split
    def __len__(self):
        return len(self.order)

    # Wait for a complete window before reading the next token targets
    def window(self, src, index):
        start = int(index) * self.context
        n = min(self.context+1, self.sizes[src]-start)
        path = self.root/f"{self.split}_{self.sources[src]}.bin"
        while True:
            final = path.exists()
            candidate = path if final else path.with_suffix(".part")
            try:
                with candidate.open("rb") as f:
                    f.seek(2*start)
                    buf = f.read(2*n)
                if len(buf) == 2*n:
                    return np.frombuffer(buf, dtype="<u2")
                if final:
                    raise ValueError(f"Short data file: {candidate}")
            except FileNotFoundError:
                pass
            if self.producer and self.producer.poll() is not None and not path.exists():
                raise RuntimeError("Corpus preparation exited before reaching requested quota")
            if time.monotonic() > self.deadline:
                raise TimeoutError("Corpus did not keep up within the training budget")
            time.sleep(0.5)

    # Combining windows from the different sources into x and y
    def batch(self, start, count):
        indices = self.order[start:start+count]
        x = np.full((len(indices), self.context), 1, dtype=np.int64)
        y = np.full_like(x, -100)
        for i, (src, idx) in enumerate(indices):
            tokens = self.window(src, idx)
            n = len(tokens)-1
            x[i, :n], y[i, :n] = tokens[:-1], tokens[1:]
        return torch.from_numpy(x), torch.from_numpy(y)
