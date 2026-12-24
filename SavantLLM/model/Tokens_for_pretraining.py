"""Turn each split and source into a compact uint16 memory map."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from model.train_tokenizer import TOKENIZER, local_rows, is_validation, fingerprint
from model.sources import DATA, MIX, REVISIONS, clean, documents, qasper


# Checking file contents with SHA256
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# Remove duplicates before tokenizing batches of documents
def encode_documents(rows, tok, excluded):
    seen = set()
    texts, splits = [], []
    chars = 0
    for key, text in rows:
        if not text or key in excluded:
            continue
        text = clean(text)
        if len(text) < 200:
            continue
        uid = fingerprint(" ".join(text.lower().split()))
        if uid in seen:
            continue
        seen.add(uid)
        texts.append(text)
        splits.append("val" if is_validation(key, text) else "train")
        chars += len(text)
        if chars >= 256000:
            yield from zip(splits, tok.encode_batch_fast(texts))
            texts, splits, chars = [], [], 0
    if texts:
        yield from zip(splits, tok.encode_batch_fast(texts))


# Packing the token ids into train and validation files for one source
def prepare(source, root, counts, remote, excluded):
    tok = Tokenizer.from_file(str(TOKENIZER))
    eos = tok.token_to_id("[endoftext]")
    if eos is None or max(tok.get_vocab().values()) > 65535:
        raise ValueError("Tokenizer does not fit uint16 or lacks EOS")
    identity = dict(source=source, counts=counts, tokenizer=digest(TOKENIZER),
                    revision=REVISIONS[source][1], remote=remote)
    manifest = root / f"{source}.json"
    if manifest.exists():
        info = json.loads(manifest.read_text())
        if any(info[k] != v for k, v in identity.items()):
            raise ValueError(f"Different settings already exist in {root}")
        for split, checksum in info["sha256"].items():
            if digest(root / f"{split}_{source}.bin") != checksum:
                raise ValueError(f"Damaged data for {source}")
        return info
    files = {k: root / f"{k}_{source}.bin" for k in counts}
    totals = {k: 0 for k in counts}
    written = 0
    streams = {k: path.with_suffix(".part").open("wb") for k, path in files.items()}
    rows = documents(source) if remote else local_rows(source)
    try:
        for split, encoded in encode_documents(rows, tok, excluded):
            left = counts[split] - totals[split]
            if not left:
                continue
            ids = encoded.ids
            ids.append(eos)
            if len(ids) > left:
                ids = ids[:left]
                ids[-1] = eos
            streams[split].write(np.asarray(ids, dtype="<u2").tobytes())
            totals[split] += len(ids)
            if sum(totals.values()) // 5_000_000 > written:
                written += 1
                print(source, totals, flush=True)
            if totals == counts:
                break
        if totals != counts:
            raise RuntimeError(f"Exhausted {source} at {totals}, requested {counts}")
    finally:
        for stream in streams.values():
            stream.close()
    for path in files.values():
        path.with_suffix(".part").replace(path)
    identity["sha256"] = {k: digest(path) for k, path in files.items()}
    manifest.write_text(json.dumps(identity, indent=2))
    print("Ready", source, totals, flush=True)
    return identity


# Dividing both token budgets across FineWeb, Wikipedia and papers
def build(root, train, val, remote):
    if min(train, val) <= 0 or train % 5 or val % 5:
        raise ValueError("Use positive quotas divisible by five")
    root.mkdir(parents=True, exist_ok=True)
    excluded = set(qasper("train")) | set(qasper("dev"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(prepare, src, root, {"train": train*p//100, "val": val*p//100},
                            remote, excluded) for src, p in MIX.items()]
        summaries = [job.result() for job in jobs]
    (root / "manifest.json").write_text(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--remote", action="store_true", help="Stream beyond the BPE sample")
    p.add_argument("--name", default="pilot")
    p.add_argument("--train", type=int, default=3_000_000)
    p.add_argument("--val", type=int, default=12_000)
    args = p.parse_args()
    build(DATA / args.name, args.train, args.val, args.remote)
