"""Score the two selected checkpoints on all held-out prediction targets."""
import argparse
import json
import math
import torch
from model.dataloaders import InstructionDataset, SavantDataset
from evaluation import RESULTS
from model.modelARC import SavantLLM
from model.model_config import SavantConfig
from model.pre_training import DATA, MIX, RUNS, TOKENIZER, digest, evaluate, load, precision


# Evaluate the base and fine tuned weights on the saved validation data
def measure(prefix, folder, micro):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = precision(device)
    config = SavantConfig()
    model = SavantLLM(config).to(device)
    dev = InstructionDataset(DATA/"sft_dev.jsonl", config.context_length)
    report = {"precision": str(dtype), "examples": len(dev),
              "response_targets": sum(len(r["ids"]) - r["start"] for r in dev.rows)}

    # Calculate average loss and perplexity over valid target tokens
    def score(dataset):
        loss = evaluate(model, dataset, device, dtype, micro, math.ceil(len(dataset)/micro))
        return {"loss": loss, "perplexity": math.exp(loss)}

    for stage in ("base", "sft"):
        path = RUNS / f"{prefix}_{stage}" / "best.pt"
        state = load(path)
        if state["tokenizer"] != digest(TOKENIZER) or SavantConfig(**state["config"]) != config:
            raise ValueError("Model and tokenizer must match this project")
        if stage == "sft" and state["base"] != report["base"]["sha256"]:
            raise ValueError("Selected checkpoints came from different runs")
        model.load_state_dict(state["model"])
        result = {"step": state["step"], "sha256": digest(path), "dev": score(dev)}
        report[stage] = result
        if stage == "base":
            total, targets = 0.0, 0
            for source in MIX:
                data = SavantDataset(DATA/folder, config.context_length, "val", only=source)
                n = len(data.arrays[0]) - 1
                result[source] = dict(targets=n, **score(data))
                total += result[source]["loss"] * n
                targets += n
                print(source, result[source], flush=True)
            result["overall"] = dict(targets=targets, loss=total/targets,
                                     perplexity=math.exp(total/targets))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="savant")
    parser.add_argument("--data", default="full")
    parser.add_argument("--micro", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = measure(args.prefix, args.data, args.micro)
    path = RESULTS/f"loss_{args.prefix}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    print(report)
