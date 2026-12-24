"""Prepare real QASPER questions, gold evidence and answers for supervised fine-tuning."""
import json
import random
import re
from tokenizers import Tokenizer
from model.train_tokenizer import SPECIAL, TOKENIZER
from model.sources import DATA, qasper
from model.Tokens_for_pretraining import digest

ABSTAIN = "The supplied passages do not answer this question."
SYSTEM = "Use only the passages. Cite each answer with its source number. If evidence is missing, say so."


# Remove special markers from the question and paper so they cannot change the prompt
def plain(text):
    text = " ".join(text.split())
    for special in SPECIAL:
        text = text.replace(special, special[1:-1])
    return re.sub(r"\[S(\d+)\]", r"(source \1)", text)


# Same order for fine tuning and generation (system + context + question)
def prompt(question, passages):
    context = "\n".join(f"[S{i}] {plain(text)}" for i, text in enumerate(passages, 1))
    return (f"[bos][system]{SYSTEM}[endturn]\n[context]{context}[endturn]\n"
            f"[user]{plain(question)}[endturn]\n[assistant]")


# Convert the different QASPER answer types into text
def answer_text(a):
    if a["unanswerable"]:
        return ABSTAIN
    if a["yes_no"] is not None:
        return "Yes." if a["yes_no"] else "No."
    return a["free_form_answer"] or ", ".join(a["extractive_spans"])


# Mix the evidence with other paragraphs and number the sources after shuffling
def examples(paper, rng):
    paras = [s for section in paper["full_text"] for s in section["paragraphs"]
             if 150 < len(s) < 1200]
    for qa in paper["qas"]:
        for annotation in qa["answers"]:
            a = annotation["answer"]
            answer = answer_text(a).strip()
            if not answer or re.search(r"\b(BIBREF|TABREF|FIGREF)\d+", answer):
                continue
            evidence = list(dict.fromkeys(s.strip() for s in a["evidence"]
                         if s.strip() and "FLOAT SELECTED" not in s and s.strip() != "FLOAT"))
            if a["unanswerable"]:
                evidence = []
            elif not 1 <= len(evidence) <= 3:
                continue

            # Add unrelated paragraphs so the model has to find the evidence
            distractors = [p for p in paras if p.strip() not in evidence]
            count = min(len(distractors), rng.randint(1 if not evidence else 0, 3-len(evidence)))
            passages = evidence + rng.sample(distractors, count)
            if not passages:
                continue
            rng.shuffle(passages)
            if evidence:
                answer += " " + " ".join(f"[S{passages.index(e)+1}]" for e in evidence)
            yield qa["question"], passages, answer


# Save the ids and the position where the assistant response starts
def prepare_sft():
    tok = Tokenizer.from_file(str(TOKENIZER))
    tok_hash = digest(TOKENIZER)
    splits = {k: qasper(k) for k in ("train", "dev")}
    assert not set(splits["train"]).intersection(splits["dev"])
    for split, papers in splits.items():
        rng = random.Random(77)
        total = negatives = 0
        path = DATA / f"sft_{split}.jsonl"
        with path.open("w", encoding="utf8") as out:
            for key, paper in papers.items():
                for q, context, answer in examples(paper, rng):
                    prefix = tok.encode(prompt(q, context)).ids
                    reply = tok.encode(answer+"[endturn]").ids
                    if len(prefix)+len(reply) > 2049:
                        continue

                    # The loader masks everything before start when calculating the loss
                    row = {"paper": key, "ids": prefix+reply, "start": len(prefix),
                           "tokenizer": tok_hash}
                    out.write(json.dumps(row, separators=(",", ":"))+"\n")
                    total += 1
                    negatives += int(answer == ABSTAIN)
        print(split, len(papers), "papers", total, "examples", negatives, "unanswerable")


if __name__ == "__main__":
    prepare_sft()
