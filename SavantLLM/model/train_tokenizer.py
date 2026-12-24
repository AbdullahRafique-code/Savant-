"""Train byte-level BPE on the training partition only."""
import hashlib
import json
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from model.sources import DATA, MIX
from model.paths import TOKENIZER

SPECIAL = ["[unk]", "[pad]", "[endoftext]", "[bos]", "[system]", "[user]",
           "[assistant]", "[context]", "[endturn]"]


# Same cleaned text gives the same hash every run
def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


# Keeping a document in the same split whenever we see it again
def is_validation(key, text):
    # Paper versions share an ID. Other sources split by cleaned document.
    return int(fingerprint(key or text)[:8], 16) % 100 < 2


# Reading the local sample for a single source
def local_rows(source):
    with (DATA / f"{source}.jsonl").open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


# Exclude validation documents before learning the BPE merges
def training_text():
    for source in MIX:
        for key, text in local_rows(source):
            if not is_validation(key, text):
                yield text


# Byte level BPE (starting with all 256 bytes + our special tokens)
def train_tokenizer(path=TOKENIZER, vocab_size=26624):
    if path.exists():
        raise FileExistsError(f"Keep the tokenizer paired with its checkpoints: {path}")
    tokenizer = Tokenizer(models.BPE(unk_token="[unk]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tokenizer.train_from_iterator(training_text(), trainer=trainer)
    if tokenizer.get_vocab_size() != vocab_size:
        raise ValueError("Increase the training sample for BPE")
    for text in ["A test — Δx² ≤ 0.001", r"\alpha_{ij} = \frac{a}{b}", " space\n😊 اردو"]:
        assert tokenizer.decode(tokenizer.encode(text).ids) == text
    temp = path.with_suffix(".tmp")
    tokenizer.save(str(temp))
    temp.replace(path)
    print("Saved", path, tokenizer.get_vocab_size(), "tokens", flush=True)


if __name__ == "__main__":
    train_tokenizer()
