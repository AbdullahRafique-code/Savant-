"""Evidence retrieval on a fixed set of held-out QASPER papers. No answers enter the index."""
import argparse
import json
import random
import re

from model.sources import qasper
from evaluation import RESULTS
from rag.retriever import Paper, qasper_paper


# Ignore case and punctuation when checking the retrieved evidence
def normalize(text):
    return " ".join(re.findall(r"\w+",text.casefold()))


# Find the first matching passage in the ranked results
def evidence_rank(passages, evidence):
    # Require either the complete annotation or a contiguous 12-word evidence match.
    fragments = set()
    for annotation in evidence:
        words = normalize(annotation).split()
        if len(words) < 5:
            continue
        for i in range(max(1,len(words)-11)):
            fragments.add(" ".join(words[i:i+12]))
    if not fragments:
        return None
    for rank, passage in enumerate(passages,1):
        candidate = normalize(passage["text"])
        if any(fragment in candidate for fragment in fragments):
            return rank
    return 0


# Compare lexical and hybrid search on the same development papers
def measure(count):
    dev = qasper("dev")
    ids = sorted(dev)
    random.Random(77).shuffle(ids)
    selected = ids[:count]
    ranks = {"lexical": [], "hybrid": []}
    for i, key in enumerate(selected):
        doc = dev[key]
        index = Paper(*qasper_paper(doc))
        if not index.encoder:
            raise RuntimeError("Run python -m rag.embeddings to enable the comparison")
        for qa in doc["qas"]:
            evidence = [s for entry in qa["answers"] for s in entry["answer"]["evidence"]
                        if not entry["answer"]["unanswerable"] and "FLOAT SELECTED" not in s]
            if not evidence:
                continue
            for mode in ranks:
                hits = index.search(qa["question"], k=3, semantic=mode=="hybrid")
                rank = evidence_rank(hits, evidence)
                if rank is not None:
                    ranks[mode].append(rank)
        if (i+1)%5 == 0:
            print(i+1, "papers evaluated", flush=True)
    results = {"papers":selected, "questions":len(ranks["hybrid"])}
    for mode, values in ranks.items():
        results[mode] = {
            "hit_at_1":sum(v==1 for v in values)/len(values),
            "hit_at_3":sum(v>0 for v in values)/len(values),
            "mrr_at_3":sum(1/v for v in values if v)/len(values),
        }
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS/"retrieval.json"
    path.write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--papers", type=int, default=30)
    measure(parser.parse_args().papers)
