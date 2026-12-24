"""Evaluate free-form Savant answers separately from evidence retrieval."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from evaluation.evaluate import evidence_rank, normalize
from model.generator import generate
from model.instruction_finetuning import ABSTAIN, answer_text
from model.pre_training import RUNS
from rag.retriever import Paper, TOKEN, qasper_paper
from model.sources import qasper
from model.Tokens_for_pretraining import digest

from evaluation import RESULTS as ART


# Tokenizing the text for the word overlap score
def words(answer):
    return normalize(re.sub(r"\[S\d+\]", "", answer)).split()


# Word F1 using the predicted and reference answers
def overlap(answer, reference):
    a, b = words(answer), words(reference)
    common = sum((Counter(a) & Counter(b)).values())
    return 2 * common / (len(a) + len(b)) if common else 0.0


# Check model drafts against the annotated development answers
def measure(checkpoint, max_tokens):
    dev = qasper("dev")
    selection = json.loads((ART/"retrieval.json").read_text())
    results = []
    for key in selection["papers"]:
        paper = Paper(*qasper_paper(dev[key]))
        if not paper.encoder:
            raise RuntimeError("Hybrid retrieval requires the MiniLM encoder")
        for item in dev[key]["qas"]:
            answers = [row["answer"] for row in item["answers"] if not row["answer"]["unanswerable"]]
            refs = [answer_text(a) for a in answers]
            evidence = [s for a in answers for s in a["evidence"] if "FLOAT SELECTED" not in s]
            if evidence_rank([], evidence) is None:
                continue
            question = item["question"]
            extract, hits = paper.answer(question)
            draft = generate(checkpoint, TOKEN, question, [h["text"] for h in hits], max_tokens) if hits else {}
            text = draft.get("text", "")
            abstain = not text or words(text) == words(ABSTAIN)
            results.append({
                "paper": key, "question": question, "draft": text,
                "retrieved_evidence": bool(evidence_rank(hits, evidence)),
                "abstained_or_empty": abstain,
                "draft_f1": 0 if abstain else max(overlap(text, r) for r in refs),
                "extract_f1": 0 if extract == ABSTAIN else max(overlap(extract, r) for r in refs),
                "citation_ids_in_range": bool(draft.get("references_in_range")),
            })
        print(key, len(results), "questions", flush=True)
    if len(results) != selection["questions"]:
        raise ValueError("Questions differ from the retrieval experiment")
    summary = {k: sum(row[k] for row in results)/len(results) for k in
               ("draft_f1", "extract_f1", "abstained_or_empty", "citation_ids_in_range", "retrieved_evidence")}
    out = {"checkpoint": digest(checkpoint), "max_tokens": max_tokens, "questions": len(results),
           "summary": summary, "results": results}
    (ART/f"answers_{checkpoint.parent.name}.json").write_text(json.dumps(out, indent=2))
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=RUNS/"savant_sft"/"best.pt")
    p.add_argument("--max-tokens", type=int, default=96)
    args = p.parse_args()
    measure(args.checkpoint, args.max_tokens)
