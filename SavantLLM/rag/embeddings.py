"""Optional frozen MiniLM encoder. Only the separate Savant generator is trained here."""
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests
from tokenizers import Tokenizer

FOLDER = Path(__file__).resolve().parent/"minilm"
REPO = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FILES = {
    "encoder.onnx": ("onnx/model_quint8_avx2.onnx","b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"),
    "tokenizer.json": ("tokenizer.json","be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
}


# Get the fixed MiniLM encoder and its own tokenizer for retrieval
def download():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for local, (remote, sha) in FILES.items():
        path = FOLDER/local
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
            continue
        response = requests.get(f"{REPO}/{remote}", timeout=120)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != sha:
            raise ValueError(f"Checksum failed on {local}")
        path.write_bytes(response.content)


class Encoder:
    # Loading the ONNX encoder on CPU
    def __init__(self):
        import onnxruntime as ort
        self.tok = Tokenizer.from_file(str(FOLDER/"tokenizer.json"))
        self.tok.enable_padding()
        self.tok.enable_truncation(max_length=384)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(FOLDER/"encoder.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    # Convert questions and passages to normalized vectors for cosine similarity
    def encode(self, texts):
        batches = []
        for start in range(0, len(texts), 8):
            enc = self.tok.encode_batch(texts[start:start+8])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            states = self.session.run(None, {"input_ids":ids, "attention_mask":mask,
                                             "token_type_ids":np.zeros_like(ids)})[0]
            vectors = (states*mask[:,:,None]).sum(axis=1)/mask.sum(axis=1, keepdims=True)
            batches.append(vectors/np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True),1e-9))
        return np.vstack(batches)


# Reuse the encoder if installed, otherwise lexical search still works
@lru_cache(maxsize=1)
def encoder():
    if all((FOLDER/name).is_file() for name in FILES):
        return Encoder()
    return None


if __name__ == "__main__":
    download()
