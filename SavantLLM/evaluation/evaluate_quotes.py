"""Compare two ways to select one quoted sentence on the same development papers."""
import argparse
import json
from pathlib import Path
from evaluation.evaluate import evidence_rank
from evaluation.evaluate_answers import ART, overlap, answer_text
from model.generator import score_quotes
from rag.retriever import Paper, TOKEN, qasper_paper
from model.sources import qasper
from model.Tokens_for_pretraining import digest


# Compare the first retrieved quote with the one Savant selects
def compare(path):
    dev = qasper("dev")
    selection = json.loads((ART/"retrieval.json").read_text())
    rows = []
    for key in selection["papers"]:
        paper = Paper(*qasper_paper(dev[key]))
        if not paper.encoder:
            raise RuntimeError("Hybrid retrieval requires MiniLM")
        for qa in dev[key]["qas"]:
            gold = [a["answer"] for a in qa["answers"] if not a["answer"]["unanswerable"]]
            evidence = [s for a in gold for s in a["evidence"] if "FLOAT SELECTED" not in s]
            if evidence_rank([], evidence) is None:
                continue
            q = qa["question"]
            choices, hits = paper.candidates(q)
            passages = [p["text"] for p in hits]
            scores = score_quotes(path, TOKEN, q, passages, choices) if len(choices) > 1 else []
            model = max(range(len(scores)), key=scores.__getitem__) if scores else 0
            row = {"paper": key, "question": q, "choices": choices, "scores": scores}
            for name, i in (("retriever", 0), ("model", model)):
                text = choices[i] if choices else ""
                row[name+"_f1"] = max(overlap(text, answer_text(a)) for a in gold)
                row[name+"_hit"] = bool(evidence_rank([{"text":text}], evidence))
            rows.append(row)
        print(key, len(rows), flush=True)
    if len(rows) != selection["questions"]:
        raise ValueError("Different evaluation questions")
    summary = {k:sum(r[k] for r in rows)/len(rows)
               for k in ("retriever_hit", "model_hit", "retriever_f1", "model_f1")}
    report = dict(checkpoint=digest(path), questions=len(rows), summary=summary, results=rows)
    (ART/f"quotes_{path.parent.name}.json").write_text(json.dumps(report, indent=2))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    compare(parser.parse_args().checkpoint)
