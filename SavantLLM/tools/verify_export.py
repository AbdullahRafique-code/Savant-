"""Check the downloaded-style model against the original Savant weights, offline."""
import argparse
import os
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer
from model.generator import load_model
from model.instruction_finetuning import prompt
from model.paths import INSTRUCT, TOKENIZER


# Comparing the prompt, token ids, logits and greedy answers before and after export
@torch.inference_mode()
def verify(folder):
    source = Tokenizer.from_file(str(TOKENIZER))
    original, _ = load_model(INSTRUCT)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True).eval()
    for question, passages in (
        ("Which dataset was used?", ["We train and evaluate our model on the SQuAD dataset."]),
        ("How many models were evaluated?", ["We evaluated three models on the test set."]),
        ("Which metric was used?", ["The study used 50 papers.", "We measured accuracy."]),
    ):
        text = prompt(question, passages)
        numbered = "\n".join(f"[S{i}] {s}" for i, s in enumerate(passages, 1))
        messages = [{"role": "system", "content": numbered}, {"role": "user", "content": question}]
        if tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) != text:
            raise ValueError("Template mismatch")
        ids = source.encode(text).ids
        inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt")
        if inputs.input_ids.tolist() != [ids]:
            raise ValueError("Token ids changed")
        logits = original(inputs.input_ids)
        exported = model(**inputs).logits
        torch.testing.assert_close(exported, logits, rtol=2e-4, atol=2e-4)
        output = model.generate(**inputs, max_new_tokens=48, do_sample=False)[0, len(ids):]
        tokens = inputs.input_ids
        cache = [{} for _ in original.blocks]
        for token in output:
            next_id = original(tokens, last_only=True, cache=cache).argmax(-1)
            if next_id.item() != token.item():
                raise ValueError("Greedy answer changed")
            tokens = next_id
        print(len(ids), "prompt tokens, max logit difference", (logits-exported).abs().max().item())
        print(question, tokenizer.decode(output, skip_special_tokens=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
